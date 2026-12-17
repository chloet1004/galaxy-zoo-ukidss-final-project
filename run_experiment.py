"""Compare CNNs with and without augmentation at two training-set sizes."""

import argparse
import json
import statistics
from collections import Counter
from math import ceil
from pathlib import Path

import matplotlib
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn

from download_data import image_path, read_manifest
from src.model import DEFAULT_DROPOUT, LABELS, make_cnn
from src.utils import IMAGE_SIZE, read_rgb, rgb_tensor

matplotlib.use("Agg")
from matplotlib import pyplot as plt

SPLIT_SEED = 596
TRAIN_SEEDS = (596, 597, 598)
SMALL_SIZE = 240
BATCH_SIZE = 32
EPOCHS = 12
DEFAULT_LR = 0.001
DEFAULT_WEIGHT_DECAY = 0.0


def load_data(device, *, split_seed=SPLIT_SEED):
    manifest = read_manifest()
    if len({row["galaxy_id"] for row in manifest}) != len(manifest):
        raise ValueError("Each galaxy must have a unique ID before splitting.")
    if Counter(row["label"] for row in manifest) != dict.fromkeys(LABELS, 600):
        raise ValueError("Expected 600 labeled galaxies per class.")
    if any(int(row["votes"]) < 10 or float(row["vote_fraction"]) < 0.70 for row in manifest):
        raise ValueError("The manifest includes a label below the consensus threshold.")

    images = np.empty((len(manifest), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    for index, row in enumerate(manifest):
        images[index] = read_rgb(image_path(row))
    targets = np.array([LABELS.index(row["label"]) for row in manifest])
    large, held_out = train_test_split(
        np.arange(len(manifest)), test_size=0.30, random_state=split_seed, stratify=targets
    )
    validation, test = train_test_split(
        held_out, test_size=0.5, random_state=split_seed, stratify=targets[held_out]
    )
    small, _ = train_test_split(
        large, train_size=SMALL_SIZE, random_state=split_seed, stratify=targets[large]
    )
    return rgb_tensor(images, device), torch.from_numpy(targets).to(device), {
        "small": small, "large": large, "validation": validation, "test": test,
    }


def augment_batch(images, generator):
    # Randomly sample one of the eight square symmetries for each galaxy.
    transforms = torch.randint(0, 8, (len(images),), generator=generator)
    transformed = torch.empty_like(images)
    for transform in range(8):
        mask = (transforms == transform).to(images.device)
        selected = torch.rot90(images[mask], transform % 4, dims=(-2, -1))
        if transform >= 4:
            selected = selected.flip(-1)
        transformed[mask] = selected
    return transformed


def train_model(
    images, targets, train, validation, seed, augmented, *,
    updates=None, validate_every=None, lr=DEFAULT_LR, weight_decay=DEFAULT_WEIGHT_DECAY,
    dropout=DEFAULT_DROPOUT, epochs=EPOCHS,
):
    """Return the lowest-validation-loss checkpoint and its training metrics."""
    torch.manual_seed(seed)
    order_rng = torch.Generator().manual_seed(seed)
    augment_rng = torch.Generator().manual_seed(seed + 1000)
    device = images.device
    train, validation = (torch.as_tensor(indices, device=device) for indices in (train, validation))
    model = make_cnn(input_channels=images.shape[1], dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    best_loss = float("inf")
    validation_curve = []

    fixed_steps = updates is not None
    batches_per_epoch = ceil(len(train) / BATCH_SIZE)
    updates = updates if fixed_steps else epochs * batches_per_epoch
    validate_every = batches_per_epoch if validate_every is None else validate_every
    if updates <= 0 or validate_every <= 0:
        raise ValueError("Update count and validation interval must be positive.")

    def training_batches():
        while True:
            order = torch.randperm(len(train), generator=order_rng).to(device)
            yield from train[order].split(BATCH_SIZE)

    batches = training_batches()
    for start in range(0, updates, validate_every):
        stop = min(start + validate_every, updates)
        model.train()
        for _ in range(start, stop):
            indices = next(batches)
            inputs = images[indices]
            if augmented:
                inputs = augment_batch(inputs, augment_rng)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(inputs), targets[indices])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            val_logits = torch.cat([model(images[indices]) for indices in validation.split(BATCH_SIZE)])
            val_loss = loss_fn(val_logits, targets[validation]).item()
        if not np.isfinite(val_loss):
            raise RuntimeError("Validation loss became non-finite.")
        validation_curve.append(val_loss)
        if val_loss < best_loss:
            best_loss = val_loss
            best_update = stop
            checkpoint = {name: value.detach().clone() for name, value in model.state_dict().items()}

    model.load_state_dict(checkpoint)
    location = {"best_update": best_update} if fixed_steps else {"best_epoch": best_update // batches_per_epoch}
    return model, {**location, "validation_loss": validation_curve}


def evaluate(model, images, targets, indices):
    indices = torch.as_tensor(indices, device=images.device)
    model.eval()
    with torch.inference_mode():
        predictions = torch.cat([model(images[batch]).argmax(dim=1) for batch in indices.split(BATCH_SIZE)])
    truth, predictions = targets[indices].cpu().numpy(), predictions.cpu().numpy()
    recalls = recall_score(truth, predictions, labels=range(len(LABELS)), average=None, zero_division=0)
    return {
        "macro_f1": f1_score(truth, predictions, average="macro", zero_division=0),
        "per_class_recall": dict(zip(LABELS, recalls.tolist())),
        "confusion_matrix": confusion_matrix(truth, predictions, labels=range(len(LABELS))).tolist(),
    }


def fit(images, targets, train, validation, test, seed, augmented, *, updates=None, validate_every=None):
    model, training = train_model(
        images, targets, train, validation, seed, augmented, updates=updates, validate_every=validate_every
    )
    return {**training, **evaluate(model, images, targets, test)}


def write_figure(report, output):
    runs = report["runs"]
    metrics = (("Macro-F1", None), ("Recall · smooth", LABELS[0]), ("Recall · featured or disk", LABELS[1]))
    fig, axes = plt.subplots(1, len(metrics), figsize=(9.6, 3.5), sharey=True, layout="constrained")
    for ax, (title, label) in zip(axes, metrics):
        for augmented, color, marker, text in (
            (False, "#53647a", "o", "No augmentation"), (True, "#007d73", "s", "Rotations and flips")
        ):
            groups = []
            for size in ("small", "large"):
                matching = [run for run in runs if run["train_size"] == size and run["augmented"] == augmented]
                groups.append([run["macro_f1"] if label is None else run["per_class_recall"][label] for run in matching])
            ax.errorbar([0, 1], list(map(statistics.mean, groups)), yerr=list(map(statistics.stdev, groups)),
                        label=text, color=color, marker=marker, capsize=4, linewidth=2)
        ax.set_title(title)
        ax.set_xticks([0, 1], [str(report["split_counts"][size]) for size in ("small", "large")])
        ax.set_xlabel("Training images")
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(loc="lower right", fontsize="small")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    images, targets, splits = load_data(torch.device(args.device))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "split_seed": SPLIT_SEED,
        "label_order": list(LABELS),
        "split_counts": {name: len(indices) for name, indices in splits.items()},
        "device": args.device,
        "torch_version": torch.__version__,
        "epochs_per_run": EPOCHS,
        "runs": [],
    }
    print(f"Loaded {len(images)} images on {args.device}: {report['split_counts']}", flush=True)
    for size in ("small", "large"):
        for seed in TRAIN_SEEDS:
            for augmented in (False, True):
                result = fit(images, targets, splits[size], splits["validation"], splits["test"], seed, augmented)
                report["runs"].append(dict(train_size=size, seed=seed, augmented=augmented, **result))
                print(f"{size} seed={seed} augmented={augmented} macro-F1={result['macro_f1']:.4f}", flush=True)

    report["paired_macro_f1_delta"] = {}
    for size in ("small", "large"):
        scores = {(run["seed"], run["augmented"]): run["macro_f1"] for run in report["runs"] if run["train_size"] == size}
        changes = [scores[seed, True] - scores[seed, False] for seed in TRAIN_SEEDS]
        report["paired_macro_f1_delta"][size] = {"mean": statistics.mean(changes), "sample_std": statistics.stdev(changes)}
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_figure(report, args.output_dir / "augmentation_comparison.png")


if __name__ == "__main__":
    main()

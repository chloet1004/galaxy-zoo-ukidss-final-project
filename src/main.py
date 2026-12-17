"""Train the reference checkpoint or classify galaxy images on CPU."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from src.model import LABELS, make_cnn
from src.utils import IMAGE_SIZE, ROOT, read_rgb, rgb_tensor, write_json


CHECKPOINT = ROOT / "checkpoints" / "galaxy-cnn-rgb.pt"


def train(args):
    from download_data import MANIFEST
    from run_experiment import BATCH_SIZE, DEFAULT_LR, SPLIT_SEED, TRAIN_SEEDS, evaluate, load_data, train_model

    device = torch.device(args.device)
    images, targets, splits = load_data(device)
    training = {
        "split_seed": SPLIT_SEED, "seed": TRAIN_SEEDS[0], "train_size": len(splits["large"]),
        "validation_size": len(splits["validation"]), "test_size": len(splits["test"]),
        "optimizer": "Adam", "learning_rate": DEFAULT_LR, "batch_size": BATCH_SIZE,
        "optimizer_updates": 324, "validate_every_updates": 27, "augmentation": False,
        "device": str(device), "torch_version": str(torch.__version__),
        "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
    }
    model, selection = train_model(
        images, targets, splits["large"], splits["validation"], training["seed"], augmented=False,
        updates=training["optimizer_updates"], validate_every=training["validate_every_updates"],
    )
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with args.checkpoint.open("xb") as stream:
        torch.save({
            "model_state_dict": {name: tensor.cpu() for name, tensor in model.state_dict().items()},
            "label_order": list(LABELS), "image_size": IMAGE_SIZE, "training": {**training, **selection},
        }, stream)
    metrics = evaluate(model, images, targets, splits["test"])
    write_json(args.output, {"training": {**training, **selection}, "label_order": list(LABELS), **metrics})
    print(f"Test macro-F1 {metrics['macro_f1']:.4f}. Saved {args.checkpoint} and {args.output}.")


def predict(args):
    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint missing at {args.checkpoint}. Use the model download link in README.md.")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["label_order"] != list(LABELS) or checkpoint["image_size"] != IMAGE_SIZE:
        raise ValueError("Checkpoint metadata does not match the RGB CNN.")
    model = make_cnn()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    paths = args.images or sorted((ROOT / "demo").glob("*.jpg"))
    if not paths:
        raise SystemExit("No sample images found. Pass image paths after the predict command.")
    inputs = rgb_tensor(np.stack([read_rgb(path) for path in paths]))
    with torch.inference_mode():
        probabilities = model(inputs).softmax(dim=1)
    predictions = [
        {"image": path.name, "prediction": LABELS[int(scores.argmax())],
         "probabilities": dict(zip(LABELS, scores.tolist()))}
        for path, scores in zip(paths, probabilities)
    ]
    write_json(args.output, {"predictions": predictions})
    for row in predictions:
        print(f"{row['image']} -> {row['prediction']} ({row['probabilities'][row['prediction']]:.1%})")
    print(f"Saved {args.output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inference = commands.add_parser("predict", help="Classify the bundled samples or supplied images.")
    inference.add_argument("images", type=Path, nargs="*")
    inference.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    inference.add_argument("--output", type=Path, default=ROOT / "results/demo_predictions.json")
    inference.set_defaults(run=predict)
    trainer = commands.add_parser("train", help="Reproduce the reference RGB checkpoint.")
    trainer.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    trainer.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    trainer.add_argument("--output", type=Path, default=ROOT / "results/reference_model_metrics.json")
    trainer.set_defaults(run=train)
    args = parser.parse_args(argv)
    if args.command == "train":
        if args.checkpoint.exists():
            parser.error(f"Checkpoint already exists at {args.checkpoint}. Choose a new path.")
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA is unavailable. Use --device cpu.")
    torch.set_num_threads(4)
    args.run(args)


if __name__ == "__main__":
    main()

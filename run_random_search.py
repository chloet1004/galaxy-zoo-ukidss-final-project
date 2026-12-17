"""Search CNN hyperparameters using the unaugmented 840-image training split"""

import argparse
import hashlib
import json
import math
import os
import random
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import torch

from download_data import MANIFEST
from run_experiment import (
    BATCH_SIZE,
    DEFAULT_DROPOUT,
    DEFAULT_LR,
    DEFAULT_WEIGHT_DECAY,
    EPOCHS,
    SPLIT_SEED,
    TRAIN_SEEDS,
    evaluate,
    load_data,
    train_model,
)

LEARNING_RATE_BOUNDS = (3e-4, 3e-3)
NONZERO_WEIGHT_DECAY_BOUNDS = (1e-6, 1e-2)
ZERO_WEIGHT_DECAY_PROBABILITY = 0.2
DROPOUT_CHOICES = (0.0, 0.1, 0.2, 0.3, 0.4)
DEFAULT_TRIAL_COUNT = 15
DEFAULT_SEARCH_SEED = 2026


@contextmanager
def lock_search(directory):
    """Allow one writer per output directory and release the lock on process exit"""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".search.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"Could not lock {directory}. Another process may be using it.") from error
        yield


def write_json(path, document):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def sample_log_uniform(rng, bounds):
    lower, upper = bounds
    return 10 ** rng.uniform(math.log10(lower), math.log10(upper))


def sample_trials(count, seed):
    rng = random.Random(seed)
    trials = []
    for number in range(1, count + 1):
        lr = sample_log_uniform(rng, LEARNING_RATE_BOUNDS)
        weight_decay = 0.0
        if rng.random() >= ZERO_WEIGHT_DECAY_PROBABILITY:
            weight_decay = sample_log_uniform(rng, NONZERO_WEIGHT_DECAY_BOUNDS)
        trials.append({
            "trial_id": f"trial-{number:02d}",
            "lr": lr,
            "weight_decay": weight_decay,
            "dropout": rng.choice(DROPOUT_CHOICES),
        })
    return trials


def load_or_create_trial_plan(path, count, seed):
    if path.exists():
        plan = json.loads(path.read_text(encoding="utf-8"))
        if plan["search_seed"] != seed or plan["random_trial_count"] != count:
            raise ValueError(f"{path} uses a different trial count or search seed. Choose a different --output-dir.")
        if "trials" in plan:
            return plan["trials"]  # Earlier plans stored the baseline first in this list
        return [plan["baseline"], *plan["random_trials"]]

    baseline = {
        "trial_id": "baseline",
        "lr": DEFAULT_LR,
        "weight_decay": DEFAULT_WEIGHT_DECAY,
        "dropout": DEFAULT_DROPOUT,
    }
    random_trials = sample_trials(count, seed)
    plan = {
        "search_seed": seed,
        "random_trial_count": count,
        "search_space": {
            "lr": {"distribution": "log-uniform", "bounds": LEARNING_RATE_BOUNDS},
            "weight_decay": {
                "zero_probability": ZERO_WEIGHT_DECAY_PROBABILITY,
                "nonzero_distribution": "log-uniform",
                "nonzero_bounds": NONZERO_WEIGHT_DECAY_BOUNDS,
            },
            "dropout": {"distribution": "uniform", "choices": DROPOUT_CHOICES},
        },
        "baseline": baseline,
        "random_trials": random_trials,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, plan)
    return [baseline, *random_trials]


def load_runs(path, settings, trials):
    runs = dict.fromkeys(trial["trial_id"] for trial in trials)
    if not path.exists():
        return runs

    saved = json.loads(path.read_text(encoding="utf-8"))
    # Earlier reports predate the integrity hashes and per-trial status
    legacy = "status" not in saved
    mismatched = [
        key for key, value in settings.items()
        if saved.get(key) != value and not (legacy and key.endswith("_sha256") and key not in saved)
    ]
    if mismatched:
        raise ValueError(f"Cannot resume {path} with different settings ({', '.join(mismatched)}). "
                         "Use the original settings or choose a different --output-dir.")

    planned = {trial["trial_id"]: trial for trial in trials}
    for run in saved["runs"]:
        trial_id = run["trial_id"]
        if trial_id not in planned or any(run.get(key) != value for key, value in planned[trial_id].items()):
            raise ValueError(f"Saved trial {trial_id} does not match the trial plan in {path.parent}.")
        runs[trial_id] = run if "status" in run else {**run, "status": "completed"}
    return runs


def save_progress(path, settings, runs):
    recorded = [run for run in runs.values() if run is not None]
    ranked = sorted(
        (run for run in recorded if run["status"] == "completed"),
        key=lambda run: run["validation_macro_f1"],
        reverse=True,
    )
    write_json(path, {
        **settings,
        "status": "completed" if len(ranked) == len(runs) else "in_progress",
        "runs": recorded,
        "ranking": [run["trial_id"] for run in ranked],
    })


def run_search(args, plan_path, trials):
    output = args.output_dir / "search_results.json"
    torch.set_num_threads(4)
    images, targets, splits = load_data(torch.device(args.device))
    train, validation = splits["large"], splits["validation"]
    optimizer_steps = args.epochs * math.ceil(len(train) / BATCH_SIZE)
    settings = {
        "split_seed": SPLIT_SEED,
        "search_seed": args.search_seed,
        "trial_plan": plan_path.name,
        "trial_plan_sha256": hashlib.sha256(json.dumps(trials, sort_keys=True).encode()).hexdigest(),
        "sample_manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "train_seed": args.train_seed,
        "train_images": len(train),
        "validation_images": len(validation),
        "augmented": False,
        "device": args.device,
        "torch_version": str(torch.__version__),
        "batch_size": BATCH_SIZE,
        "epochs_per_run": args.epochs,
        "optimizer_steps_per_run": optimizer_steps,
    }
    runs = load_runs(output, settings, trials)
    checkpoint_dir = args.output_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    for trial in trials:
        trial_id = trial["trial_id"]
        checkpoint = checkpoint_dir / f"{trial_id}.pt"
        checkpoint_name = checkpoint.relative_to(args.output_dir).as_posix()
        previous = runs[trial_id]
        if (
            previous
            and previous["status"] == "completed"
            and previous.get("checkpoint") == checkpoint_name
            and checkpoint.is_file()
        ):
            print(f"{trial_id}: already completed, skipping", flush=True)
            continue

        run = {
            **trial,
            "split_seed": SPLIT_SEED,
            "train_seed": args.train_seed,
            "attempt": previous.get("attempt", 1) + 1 if previous else 1,
            "status": "running",
        }
        runs[trial_id] = run
        save_progress(output, settings, runs)
        started = perf_counter()
        try:
            model, training = train_model(
                images, targets, train, validation, args.train_seed, augmented=False,
                lr=trial["lr"], weight_decay=trial["weight_decay"], dropout=trial["dropout"], epochs=args.epochs,
            )
            temporary_checkpoint = checkpoint.with_suffix(".tmp")
            torch.save(model.state_dict(), temporary_checkpoint)
            model.load_state_dict(torch.load(temporary_checkpoint, map_location=images.device, weights_only=True))
            score = evaluate(model, images, targets, validation)["macro_f1"]
            temporary_checkpoint.replace(checkpoint)
        except (Exception, KeyboardInterrupt) as error:
            run.update(
                status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                elapsed_seconds=perf_counter() - started,
                error=f"{type(error).__name__}: {error}",
            )
            save_progress(output, settings, runs)
            raise

        run.update(
            **training,
            checkpoint=checkpoint_name,
            optimizer_steps=optimizer_steps,
            best_validation_loss=training["validation_loss"][training["best_epoch"] - 1],
            validation_macro_f1=score,
            elapsed_seconds=perf_counter() - started,
            status="completed",
        )
        save_progress(output, settings, runs)
        print(f"{trial_id}: validation macro-F1={score:.4f} ({run['elapsed_seconds']:.1f}s)", flush=True)

    best = max(runs.values(), key=lambda run: run["validation_macro_f1"])
    print(f"Highest validation macro-F1: {best['trial_id']} ({best['validation_macro_f1']:.4f})")
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIAL_COUNT, help="Random trials in addition to the baseline")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Epochs per trial, including the baseline.")
    parser.add_argument("--search-seed", type=int, default=DEFAULT_SEARCH_SEED)
    parser.add_argument("--train-seed", type=int, default=TRAIN_SEEDS[0])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("results/random_search"))
    parser.add_argument("--plan-only", action="store_true", help="Save or read the trial plan without training")
    args = parser.parse_args()
    if args.trials < 1 or args.epochs < 1:
        parser.error("--trials and --epochs must be at least 1.")

    plan_path = args.output_dir / "trial_plan.json"
    try:
        with lock_search(args.output_dir):
            trials = load_or_create_trial_plan(plan_path, args.trials, args.search_seed)
            if args.plan_only:
                print(f"Trial plan: {plan_path} ({len(trials) - 1} random candidates plus baseline)")
                return
            if args.device == "cuda" and not torch.cuda.is_available():
                parser.error("CUDA is unavailable. Use --device cpu or a CUDA-enabled PyTorch environment")
            run_search(args, plan_path, trials)
    except ValueError as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        parser.exit(130, "Search interrupted. Rerun the same command to resume\n")


if __name__ == "__main__":
    main()

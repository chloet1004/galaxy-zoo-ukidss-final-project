"""Reproduce the matched-update augmentation experiment from the recorded splits."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch

from download_data import MANIFEST
from run_experiment import fit, load_data
from src.utils import ROOT, write_json


SIZES = (120, 240, 480, 840)
SEEDS = (596, 597, 598)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", choices=SIZES, default=SIZES)
    parser.add_argument("--split-seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--train-seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--output", type=Path, default=Path("results/reproduction/augmentation.json"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists. Use a new output path.")

    recorded = json.loads((ROOT / "results/augmentation/metrics.json").read_text(encoding="utf-8"))
    manifest_hash = hashlib.sha256(MANIFEST.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if manifest_hash != recorded["config"]["manifest_sha256"]:
        raise ValueError("The saved split indices require the original sample manifest ordering.")
    updates = recorded["config"]["max_updates"]
    torch.set_num_threads(4)
    images, targets, _ = load_data(torch.device("cpu"))
    report = {
        "optimizer_updates": updates, "validation": "after every epoch and the last partial epoch",
        "torch_version": str(torch.__version__), "label_order": recorded["label_order"],
        "manifest_sha256": manifest_hash, "runs": [], "summary": [],
    }
    for size in args.sizes:
        split_deltas = []
        for split_seed in args.split_seeds:
            split = recorded["splits"][str(split_seed)]
            paired_deltas = []
            for seed in args.train_seeds:
                scores = []
                for augmented in (False, True):
                    metrics = fit(images, targets, split[str(size)], split["validation"], split["test"],
                                  seed, augmented, updates=updates)
                    report["runs"].append({
                        "train_size": size, "split_seed": split_seed, "seed": seed,
                        "augmented": augmented, **metrics,
                    })
                    scores.append(metrics["macro_f1"])
                    print(f"n={size} split={split_seed} seed={seed} augmented={augmented}: "
                          f"macro-F1={scores[-1]:.4f}", flush=True)
                    write_json(args.output, report)
                paired_deltas.append(scores[1] - scores[0])
            split_deltas.append(statistics.mean(paired_deltas))
        report["summary"].append({
            "train_size": size, "mean_delta": statistics.mean(split_deltas), "split_mean_deltas": split_deltas,
        })
    write_json(args.output, report)


if __name__ == "__main__":
    main()

"""Evaluate an explicitly selected random-search checkpoint on the test split"""

import argparse
import json
from pathlib import Path

import torch

from run_experiment import LABELS, SPLIT_SEED, evaluate, load_data, make_cnn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search-dir", type=Path, default=Path("results/random_search"))
    parser.add_argument("--trial-id", required=True, help="The locked trial ID, or baseline for the control.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu or a CUDA-enabled PyTorch environment.")

    search_results = args.search_dir / "search_results.json"
    if not search_results.is_file():
        parser.error(f"Search results not found at {search_results}.")
    report = json.loads(search_results.read_text(encoding="utf-8"))
    if report.get("status", "completed") != "completed":
        parser.error("The search is still in progress. Finish it and lock a trial before evaluating on the test split.")
    if report["split_seed"] != SPLIT_SEED:
        parser.error("The saved search used a different split seed.")
    trial = next((run for run in report["runs"] if run["trial_id"] == args.trial_id), None)
    if trial is None:
        parser.error(f"Unknown trial ID: {args.trial_id}")
    if "checkpoint" not in trial:
        parser.error("This search report has no saved checkpoint. Run the updated search first.")
    checkpoint = args.search_dir / trial["checkpoint"]
    if not checkpoint.is_file():
        parser.error(f"Checkpoint not found at {checkpoint}.")
    output = args.search_dir / f"test-{args.trial_id}.json"
    if output.exists():
        parser.error(f"Test results already exist at {output}.")

    torch.set_num_threads(4)
    device = torch.device(args.device)
    model = make_cnn(dropout=trial["dropout"]).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    images, targets, splits = load_data(device)
    test = splits["test"]
    metrics = evaluate(model, images, targets, test)
    result = {
        "trial_id": args.trial_id,
        "checkpoint": trial["checkpoint"],
        "best_epoch": trial["best_epoch"],
        "split_seed": report["split_seed"],
        "train_seed": report["train_seed"],
        "test_images": len(test),
        "label_order": list(LABELS),
        **metrics,
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"{args.trial_id}: test macro-F1={metrics['macro_f1']:.4f}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

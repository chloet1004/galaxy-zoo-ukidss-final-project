"""Compare RGB cutouts with Fourier representations on matched splits."""

import argparse
import json
from pathlib import Path

import torch

from run_experiment import BATCH_SIZE, LABELS, SPLIT_SEED, fit, load_data


def centered_fft(images):
    spectrum = torch.fft.fft2(images, dim=(-2, -1), norm="ortho")
    return torch.fft.fftshift(spectrum, dim=(-2, -1))


def to_fourier_input(images):
    return torch.log1p(centered_fft(images).abs())


def to_fourier_with_phase(images):
    spectrum = centered_fft(images)
    magnitude = spectrum.abs()
    divisor = torch.where(magnitude > 0, magnitude, 1.0)
    # Compress magnitude while preserving each complex coefficient's angle.
    compressed = spectrum * (torch.log1p(magnitude) / divisor)
    return torch.cat((compressed.real, compressed.imag), dim=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, choices=(240, 840), default=240)
    parser.add_argument("--seeds", type=int, nargs="+", default=[596])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--include-phase", action="store_true", help="Also train on real and imaginary FFT channels.")
    parser.add_argument("--include-rgb-fourier", action="store_true",
                        help="Also train on RGB and log-magnitude FFT concatenated along the channel dimension.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.include_rgb_fourier:
        suffix = "_with_phase" if args.include_phase else ""
        filename = f"rgb_fourier_{args.train_size}{suffix}.json"
    else:
        filename = "phase_comparison.json" if args.include_phase else "metrics.json"
    output = args.output or Path("results/fourier") / filename

    torch.set_num_threads(4)
    images, targets, splits = load_data(torch.device(args.device))
    train = splits["small" if args.train_size == 240 else "large"]
    validation, test = splits["validation"], splits["test"]
    frequency_images = to_fourier_input(images)
    if frequency_images.shape != images.shape or not torch.isfinite(frequency_images).all():
        raise RuntimeError("Fourier preprocessing must preserve input shape and yield finite values.")
    representations = {"rgb": images, "fourier": frequency_images}
    if args.include_rgb_fourier:
        representations["rgb_fourier"] = torch.cat((images, frequency_images), dim=1)
    if args.include_phase:
        phase_images = to_fourier_with_phase(images)
        expected_shape = (images.shape[0], images.shape[1] * 2, *images.shape[2:])
        if phase_images.shape != expected_shape or not torch.isfinite(phase_images).all():
            raise RuntimeError("Expected two finite phase-preserving channels per RGB channel.")
        representations["fourier_with_phase"] = phase_images

    report = {
        "split_seed": SPLIT_SEED,
        "train_size": len(train),
        "validation_size": len(validation),
        "test_size": len(test),
        "label_order": list(LABELS),
        "batch_size": BATCH_SIZE,
        "optimizer_updates": 324,
        "validation_interval_updates": 27,
        "augmented": False,
        "device": args.device,
        "torch_version": torch.__version__,
        "pairs": [],
    }
    if args.include_phase or args.include_rgb_fourier:
        report["input_channels"] = {name: inputs.shape[1] for name, inputs in representations.items()}
    if args.include_rgb_fourier:
        report["rgb_fourier_encoding"] = "Original RGB channels followed by per-channel centered log1p FFT magnitude"
    if args.include_phase:
        report["fourier_with_phase_encoding"] = "Centered log-magnitude complex FFT, stacked real and imaginary channels"
    for seed in args.seeds:
        pair = {"seed": seed}
        for name, inputs in representations.items():
            result = fit(inputs, targets, train, validation, test, seed, False,
                         updates=report["optimizer_updates"], validate_every=report["validation_interval_updates"])
            pair[name] = result
            print(f"seed={seed} {name}: macro-F1={result['macro_f1']:.4f}, best update={result['best_update']}", flush=True)
        pair["macro_f1_delta"] = pair["fourier"]["macro_f1"] - pair["rgb"]["macro_f1"]
        if args.include_rgb_fourier:
            combined_score = pair["rgb_fourier"]["macro_f1"]
            pair["rgb_fourier_vs_rgb_macro_f1_delta"] = combined_score - pair["rgb"]["macro_f1"]
            pair["rgb_fourier_vs_magnitude_macro_f1_delta"] = combined_score - pair["fourier"]["macro_f1"]
        if args.include_phase:
            phase_score = pair["fourier_with_phase"]["macro_f1"]
            pair["phase_vs_rgb_macro_f1_delta"] = phase_score - pair["rgb"]["macro_f1"]
            pair["phase_vs_magnitude_macro_f1_delta"] = phase_score - pair["fourier"]["macro_f1"]
        report["pairs"].append(pair)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

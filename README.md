# Galaxy Morphology with Limited Training Data

EE P 596 final project by Chloe Tao, Yangyang Hu, and Shuhua Zhang.

We trained a small CNN to classify Galaxy Zoo UKIDSS images as **smooth** or **featured-or-disk**. We studied whether rotation and reflection augmentation helps more when labels are scarce. We also evaluated hyperparameter random search and Fourier input representations.

## Setup

1. Run `git clone https://github.com/chloet1004/galaxy-zoo-ukidss-final-project.git`, then `cd galaxy-zoo-ukidss-final-project`.
2. Create a Python 3.11+ virtual environment with `python -m venv .venv`.
3. Activate it with `source .venv/bin/activate` on macOS/Linux or `\.venv\Scripts\Activate.ps1` in Windows PowerShell.
4. Install the dependencies with `python -m pip install -r requirements.txt`. The demo runs on CPU.

## Run the pretrained demo

1. [Download the pretrained RGB checkpoint](https://github.com/chloet1004/galaxy-zoo-ukidss-final-project/releases/download/v1.0.0/galaxy-cnn-rgb.pt).
2. Save it as `checkpoints/galaxy-cnn-rgb.pt`.
3. Run `python demo.py` from the repository root.

The script loads the saved model, classifies the two bundled galaxy images in [demo/](demo/), and writes the predicted label and both class probabilities to `results/demo_predictions.json`. It also prints a line per image. For example:

```text
featured-or-disk.jpg -> featured-or-disk (62.1%)
smooth.jpg -> smooth (89.1%)
```

The percentages are softmax scores for the predicted classes. For your own images, run `python demo.py image1.jpg image2.jpg`. The entry point `python -m src.main predict` accepts the same options, including `--checkpoint` and `--output`.

## Data and model

The pinned [sample manifest](sample_manifest.csv) identifies 1,200 galaxies, with 600 per class. Each example has at least 10 votes and at least 70% agreement for its label. The experiment uses stratified splits of 840 training, 180 validation, and 180 test images. Images are resized to 64 × 64 using bilinear interpolation, converted to RGB and scaled by 255.

The CNN uses convolutional blocks with 16, 32, and 48 channels. The first two use max pooling and the third uses adaptive average pooling to produce a 4 × 4 grid. A linear layer maps 768 features to two logits. Training uses Adam, cross-entropy loss, and batch size 32. Checkpoints are selected by validation loss. The primary test metric is macro-F1, with per-class recall and a confusion matrix also recorded.

## Reproduce training and experiments

Run `python download_data.py` once before training. It verifies and extracts the pinned Parquet shards, about 1.95 GB in total. The demo uses the bundled images and checkpoint.

### Reference model

```bash
python -m src.main train --checkpoint checkpoints/reproduced-rgb.pt --output results/reproduction/reference-model.json
```

The released model is the unaugmented RGB reference trained on 840 images, with split seed 596, training seed 596, Adam learning rate 0.001, zero weight decay, and no dropout. It uses 324 optimizer updates and evaluates validation loss every 27 updates. Its held-out macro-F1 is 0.7098 for that run. [Reference run metrics](results/reference_model_metrics.json)

### Augmentation

```bash
python run_augmentation.py
```

This reproduces the 72 CPU runs across four nested training sizes (120, 240, 480, 840), three split seeds (596, 597, 598), and three training seeds (596, 597, 598), with and without augmentation. The recorded indices recreate the original stratified partitions. Each run has 324 updates, uses learning rate 0.001, and validates after each epoch and the last partial epoch. Only augmented runs apply rotations and reflections during training. For a shorter check, add `--sizes 240 --split-seeds 596 --train-seeds 596`. [Archived metrics](results/augmentation/metrics.json) · [Augmentation figure](results/augmentation/augmentation_delta.png)

### Random search

```bash
python run_random_search.py --device cpu --output-dir results/reproduction/search
```

This runs the default CNN and 15 candidates using training seed 596 and search seed 2026. Each trial trains for 12 epochs (324 updates at 840 images). Learning rate is sampled log-uniformly from 0.0003 to 0.003. Weight decay is zero with probability 0.20 and log-uniformly sampled from 0.000001 to 0.01 otherwise. Dropout is sampled from 0.0, 0.1, 0.2, 0.3, and 0.4.

To reproduce the GPU comparisons, use `--device cuda` with a CUDA-capable PyTorch environment. The saved [GPU trial plans](results/random_search/) and [CPU trial plans](results/random_search_cpu/) include the three finalists for each device. For a confirmation seed, copy that seed's `trial_plan.json` into a fresh output directory and pass that directory as `--output-dir`, plus `--trials 3 --train-seed 597` or `--trials 3 --train-seed 598` as applicable. Select the configuration by mean validation macro-F1 across the three seeds before calling `python evaluate_random_search.py --search-dir PATH --trial-id ID` for the corresponding saved checkpoints. The GPU winner used learning rate 0.00191538974, weight decay 0.000113331382, and dropout 0. [GPU report](results/random_search/random_search_report.md) · [CPU report](results/random_search_cpu/random_search_report.md)

### Fourier inputs

```bash
python run_fourier_experiment.py --train-size 240 --seeds 596 597 598 --include-rgb-fourier --output results/reproduction/fourier-240.json
python run_fourier_experiment.py --train-size 840 --seeds 596 597 598 --include-rgb-fourier --output results/reproduction/fourier-840.json
```

Each command compares raw RGB, the centered log Fourier magnitude of each RGB channel, and the six-channel combination. All runs share split seed 596, 324 updates, validation every 27 updates, and no augmentation. The six-channel model has 1,200 extra weights in its first convolution. [240-image metrics](results/fourier/rgb_fourier_240.json) · [840-image metrics](results/fourier/rgb_fourier_840.json)

## Results at a glance

| Comparison | Mean change in test macro-F1 |
| --- | ---: |
| Augmentation at 120 / 240 / 480 / 840 images | +5.86 / +2.85 / −0.06 / −0.69 points |
| GPU random search winner vs. its default CNN | +3.90 points |
| Fourier magnitude vs. RGB at 240 / 840 images | −4.80 / −3.95 points |
| RGB + Fourier magnitude vs. RGB at 240 / 840 images | +1.35 / +2.06 points |

The augmentation gains are descriptive averages across the three splits. A fixed update budget produces more epochs and more checkpoint selection opportunities for smaller training sets under per-epoch validation. Fourier fusion improved the mean, and each training size included a seed with a decline. The dataset is balanced and excludes lower-agreement examples, so the results characterize this selected UKIDSS sample.

The released reference checkpoint was reproduced on Windows with Python 3.13.13 and PyTorch 2.14.1+cpu. The reference metrics matched the archived 840-image RGB run. A 240-image augmentation spot check at split seed 596 and training seed 596 matched the archived augmented macro-F1 (0.6944). The unaugmented score was 0.7222 in the rerun and 0.7111 in the archive. The archived results document the original experimental runs.

## Repository layout

- [src/](src/) contains the entry point, shared CNN, and preprocessing helpers.
- [demo/](demo/) contains two real test-set images and sample provenance, with [demo.py](demo.py) as the inference command.
- [checkpoints/](checkpoints/) is the local checkpoint directory. The released weights are a GitHub Release asset.
- [results/](results/) contains archived experimental outputs. Demo and reproduction commands write their own outputs here.

## Acknowledgments

We used the [Galaxy Zoo UKIDSS release](https://zenodo.org/records/13357341), its [Hugging Face dataset mirror](https://huggingface.co/datasets/mwalmsley/gz_ukidss), and the classifications contributed by Galaxy Zoo volunteers. The [demo image credits](demo/README.md) include the source and license for the bundled cutouts. Checkpoint saving and loading follow the [PyTorch state-dict guide](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html).

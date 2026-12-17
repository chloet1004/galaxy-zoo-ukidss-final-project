# Random search for CNN hyperparameters on CPU

We repeated the search on the fixed stratified split (seed 596) using 840 training images,
180 validation images, batch size 32, no augmentation, and 324 optimizer updates per run.
We saved checkpoints by minimum validation cross-entropy and selected the configuration
with the highest mean validation macro-F1 across three training seeds.

![CPU first-round search curve](random_search_convergence.png)

| Configuration | Seed 596 | Seed 597 | Seed 598 | Mean validation macro-F1 | Sample SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| trial-09 | 0.7833 | 0.8204 | 0.7822 | 0.7953 | 0.0218 |
| trial-04 | 0.7825 | 0.8141 | 0.7536 | 0.7834 | 0.0303 |
| baseline | 0.7321 | 0.7857 | 0.7609 | 0.7596 | 0.0268 |
| trial-02 | 0.7887 | 0.7879 | 0.6966 | 0.7577 | 0.0530 |

The CPU-selected configuration was `trial-09` with learning rate 0.00158574456, weight decay 0, and dropout 0.4.

## Paired tests

Each pair shows baseline / CPU-selected configuration on the same 180 test images.

| Seed | Test macro-F1 | Smooth recall | Featured-or-disk recall | Paired macro-F1 change |
| ---: | ---: | ---: | ---: | ---: |
| 596 | 0.7264 / 0.7667 | 0.8000 / 0.7667 | 0.6556 / 0.7667 | +0.0403 |
| 597 | 0.7697 / 0.7814 | 0.6667 / 0.6889 | 0.8778 / 0.8778 | +0.0117 |
| 598 | 0.7511 / 0.7491 | 0.6222 / 0.6889 | 0.8889 / 0.8111 | -0.0021 |

The mean paired change was +1.67 percentage points (sample SD 2.16 percentage points). Variation reflects training seeds on this fixed split.

[Validation results](validation_summary.json) · [Test results and confusion matrices](test_summary.json)

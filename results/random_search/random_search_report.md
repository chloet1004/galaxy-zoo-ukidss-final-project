# Random search for CNN hyperparameters

We used the shared CNN with 840 training images and no augmentation. Each run used Adam with batch size 32 and 324 optimizer updates. The stratified split (`split_seed=596`) contained 180 validation images and 180 test images. We saved the checkpoint at the lowest validation cross-entropy and scored it by validation macro-F1.

## Search and selection

We compared the default configuration with 15 randomly sampled configurations at training seed 596. With sampling seed 2026, we drew the learning rate log-uniformly from `3e-4` to `3e-3`. We set weight decay to zero with 20% probability and otherwise drew it log-uniformly from `1e-6` to `1e-2`. Dropout was sampled uniformly from `0.0`, `0.1`, `0.2`, `0.3`, and `0.4`.

![First-round random search convergence](random_search_convergence.png)

*The step curve shows the highest validation macro-F1 observed after each completed random trial at seed 596. The dashed line shows the default CNN score of 0.7268. `trial-02` reached 0.7988 in the first round.*

We reran the baseline and the three leading candidates at seeds 597 and 598. Across all three seeds, `trial-08` had the highest mean validation macro-F1 (0.7928, sample SD 0.0167), compared with 0.7496 for the baseline. We fixed this configuration before test evaluation. [Three-seed validation results](validation_summary.json)

| Configuration | Learning rate | Weight decay | Dropout |
| --- | ---: | ---: | ---: |
| Baseline | 0.001 | 0 | 0.0 |
| `trial-08` | 0.00191538974 | 0.000113331382 | 0.0 |

## Paired test results

We evaluated the saved baseline and `trial-08` checkpoints on the same 180 test images, with 90 images per class. Paired cells show baseline / `trial-08`. The final column is `trial-08` minus baseline.

| Training seed | Test macro-F1 | Smooth recall | Featured-or-disk recall | Paired Δ macro-F1 |
| ---: | ---: | ---: | ---: | ---: |
| 596 | 0.7264 / 0.7590 | 0.8000 / 0.6667 | 0.6556 / 0.8556 | +0.0326 |
| 597 | 0.7511 / 0.7797 | 0.6222 / 0.6556 | 0.8889 / 0.9111 | +0.0286 |
| 598 | 0.7233 / 0.7791 | 0.6000 / 0.6444 | 0.8556 / 0.9222 | +0.0558 |
| **Mean** | 0.7336 / 0.7726 | 0.6741 / 0.6556 | 0.8000 / 0.8963 | **+0.0390** |

The selected configuration improved test macro-F1 at all three seeds. The paired gain averaged **+3.90 percentage points** with a sample standard deviation of **1.47 percentage points**. Mean recall for `featured-or-disk` rose by 9.63 points, while mean recall for `smooth` fell by 1.85 points. The test set was also used in the augmentation pilot. Variation across these three runs describes sensitivity to training seeds on this fixed split.

[Seed 596 baseline](test-baseline.json) · [Seed 596 tuned](test-trial-08.json) · [Seed 597 baseline](seed-597/test-baseline.json) · [Seed 597 tuned](seed-597/test-trial-08.json) · [Seed 598 baseline](seed-598/test-baseline.json) · [Seed 598 tuned](seed-598/test-trial-08.json)

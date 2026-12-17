# Checkpoints

Save the [released RGB CNN weights](https://github.com/chloet1004/galaxy-zoo-ukidss-final-project/releases/download/v1.0.0/galaxy-cnn-rgb.pt) here as `galaxy-cnn-rgb.pt`. Run `python demo.py` from the repository root.

The checkpoint contains CPU tensors in a PyTorch state dictionary, the expected label order, image size, and training metadata. Run `python -m src.main train --checkpoint checkpoints/reproduced-rgb.pt` after preparing the dataset to reproduce it locally. The model and configuration are described in the [project README](../README.md).

Release asset SHA-256 is `70b119591596ccd209815779a72a1b1904c1e47724ae191b51f61865368fc0c8`.

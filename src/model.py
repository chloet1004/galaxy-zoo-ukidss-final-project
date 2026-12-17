"""CNN shared by training, the Fourier comparisons, and inference."""

from torch import nn


LABELS = ("smooth", "featured-or-disk")
DEFAULT_DROPOUT = 0.0


def make_cnn(input_channels=3, *, dropout=DEFAULT_DROPOUT):
    dropout_layers = (nn.Dropout(p=dropout),) if dropout else ()
    return nn.Sequential(
        nn.Conv2d(input_channels, 16, 5, stride=2, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 48, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
        nn.Flatten(), *dropout_layers, nn.Linear(48 * 4 * 4, len(LABELS)),
    )

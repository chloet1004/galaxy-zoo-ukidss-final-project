"""Shared image preprocessing and experiment output helpers."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


IMAGE_SIZE = 64
ROOT = Path(__file__).resolve().parent.parent


def read_rgb(path):
    with Image.open(path) as image:
        resized = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        return np.array(resized, dtype=np.uint8)


def rgb_tensor(images, device="cpu"):
    return (torch.from_numpy(images).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255).contiguous()


def write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")

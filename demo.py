"""Run the pretrained CNN on the sample images or supplied image paths."""

import sys

from src.main import main


if __name__ == "__main__":
    main(["predict", *sys.argv[1:]])

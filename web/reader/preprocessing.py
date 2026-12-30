"""Turn a drawing into the 28x28 image the models expect."""
import numpy as np
from PIL import Image


def shrink(drawing):
    """Shrink the whole pad to 28x28, keeping the digit where it was drawn."""
    small = Image.fromarray(drawing).resize((28, 28), Image.Resampling.BOX)
    return np.asarray(small, dtype="float32") / 255


def centre(drawing):
    """Prepare the drawing the way MNIST was made.

    Crop to the digit, scale its longest side to 20 pixels, then place it in a
    28x28 image so that its centre of mass is in the middle.
    """
    rows, cols = np.where(drawing > 50)
    if len(rows) == 0:
        return np.zeros((28, 28), dtype="float32")
    digit = drawing[rows.min():rows.max() + 1, cols.min():cols.max() + 1]

    scale = 20 / max(digit.shape)
    height, width = (max(1, round(side * scale)) for side in digit.shape)
    digit = Image.fromarray(digit).resize((width, height), Image.Resampling.BOX)
    digit = np.asarray(digit, dtype="float32") / 255

    # Where the top-left corner goes so the centre of mass lands in the middle
    total = digit.sum()
    centre_row = (digit.sum(axis=1) * np.arange(height)).sum() / total
    centre_col = (digit.sum(axis=0) * np.arange(width)).sum() / total
    top = int(np.clip(round(13.5 - centre_row), 0, 28 - height))
    left = int(np.clip(round(13.5 - centre_col), 0, 28 - width))

    image = np.zeros((28, 28), dtype="float32")
    image[top:top + height, left:left + width] = digit
    return image

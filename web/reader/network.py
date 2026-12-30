"""Run the two trained CNNs with NumPy only, because TensorFlow is too big for Vercel."""
from pathlib import Path

import numpy as np


def load(name):
    """Return the model's weights as a list with one entry per layer, in order."""
    layers = {}
    with np.load(Path(__file__).parent / f"{name}.npz") as file:
        for key in file.files:
            layer, _ = key.split("/")
            layers.setdefault(layer, []).append(file[key])
    return list(layers.values())


def conv(x, kernel):
    """3x3 convolution without padding."""
    windows = np.lib.stride_tricks.sliding_window_view(x, (3, 3), axis=(1, 2))
    n, h, w, channels = windows.shape[:4]
    windows = windows.transpose(0, 1, 2, 4, 5, 3).reshape(n * h * w, 9 * channels)
    return (windows @ kernel.reshape(9 * channels, -1)).reshape(n, h, w, -1)


def pool(x):
    n, h, w, channels = x.shape
    x = x[:, :h // 2 * 2, :w // 2 * 2]
    return x.reshape(n, h // 2, 2, w // 2, 2, channels).max(axis=(2, 4))


def dense_layers(x, hidden, output):
    x = np.maximum(x.reshape(len(x), -1) @ hidden[0] + hidden[1], 0) @ output[0] + output[1]
    x = np.exp(x - x.max(axis=1, keepdims=True))
    return x / x.sum(axis=1, keepdims=True)


def baseline(images, weights):
    x = np.asarray(images, dtype="float32")[..., np.newaxis]
    *convs, hidden, output = weights
    for i, (kernel, bias) in enumerate(convs):
        x = np.maximum(conv(x, kernel) + bias, 0)
        if i < 2:
            x = pool(x)
    return dense_layers(x, hidden, output)


def improved(images, weights):
    x = np.asarray(images, dtype="float32")[..., np.newaxis]
    for i in range(3):
        (kernel,), (gamma, beta, mean, variance) = weights[2 * i], weights[2 * i + 1]
        x = conv(np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0))), kernel)
        x = np.maximum((x - mean) / np.sqrt(variance + 0.001) * gamma + beta, 0)
        if i < 2:
            x = pool(x)
    return dense_layers(x, *weights[6:])

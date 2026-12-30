"""Copy the digit reader and the trained models into web/. Run again after changing either."""
import shutil
from pathlib import Path

import numpy as np
from tensorflow.keras import models

ROOT = Path(__file__).parent
READER = ROOT / "web" / "reader"

for name in ("photo.py", "preprocessing.py"):
    shutil.copyfile(ROOT / name, READER / name)

for name in ("baseline_cnn", "improved_cnn"):
    model = models.load_model(ROOT / "models" / f"{name}.keras")
    weights = {f"{layer.name}/{i}": value
               for layer in model.layers for i, value in enumerate(layer.get_weights())
               if not layer.name.startswith("random_")}
    np.savez_compressed(READER / f"{name}.npz", **weights)
    print("Exported", name, "with", sum(w.size for w in weights.values()), "numbers")

import os
import torch
from pathlib import Path
from depth_anything_3.api import DepthAnything3

# Set model cache directory to avoid repeated downloads
MODEL_CACHE_DIR = Path(__file__).parent.parent / "models"
MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(MODEL_CACHE_DIR)

# Enable progress bars for downloads (ensure tqdm is installed for progress display)
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"

model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE")
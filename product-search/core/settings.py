"""Folders and limits of the app."""
import os
from pathlib import Path

HERE = Path(__file__).parent.parent
MODEL_DIR = HERE / "models"          # the CLIP model is downloaded here when it is switched on
DB_FILE = Path(os.getenv("DATA_DIR", HERE / "data")) / "shop.db"
MAX_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 40_000_000              # stops a small file that opens into a huge image
MAX_FILES, MAX_PRODUCTS = 200, 20_000
PHOTO_SIZE = 320                     # photos are kept small, the models see only 224 pixels

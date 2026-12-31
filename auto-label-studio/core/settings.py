"""Folders and limits."""
import os
from pathlib import Path

HERE = Path(__file__).parent.parent
MODEL_DIR = HERE / "models"          # weights are downloaded here on first use
DB_FILE = Path(os.getenv("DATA_DIR", HERE / "data")) / "labels.db"
MAX_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 40_000_000              # stops a small file that opens into a huge image
MAX_FILES, MAX_PICTURES, MAX_OBJECTS = 50, 1000, 200
LOWEST_SCORE = 0.25                  # boxes below this are not shown at all
SAME_OBJECT = 0.8                    # two boxes that overlap this much are the same object

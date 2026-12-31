"""Folders and limits of the server."""
from pathlib import Path

HERE = Path(__file__).parent.parent
MODEL_DIR = HERE / "models"          # weights are downloaded here on first use
MAX_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 40_000_000              # stops a small file that opens into a huge image

MAX_BATCH = 32                       # pictures that go through the model together
MAX_WAIT = 0.005                     # seconds that the first request waits for others
MAX_WAITING = 128                    # more waiting requests are refused, so nobody waits for minutes

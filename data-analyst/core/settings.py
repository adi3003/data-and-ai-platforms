"""Settings, limits and the language model address."""
import os
from pathlib import Path

import httpx

HERE = Path(__file__).parent.parent
MAX_BYTES = 50 * 1024 * 1024
MAX_COLUMNS = 100
MAX_ROWS = 500           # rows of a result that are shown
MAX_SECONDS = 10         # a query that takes longer is stopped
MAX_TABLES = 5           # files that stay open at the same time
MAX_QUESTION = 500
MAX_TRIES = 3

# The language model is optional. Any server with the OpenAI chat format works, for example Ollama.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")
HTTP = httpx.Client(timeout=120)

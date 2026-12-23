"""Application configuration loaded from the project-root .env file."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-flash")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
EVAL_RESULTS = DATA_DIR / "eval_results.json"

# Retrieval / agent defaults
DEFAULT_TOP_K = 5
MAX_TURNS = 6
REQUEST_TIMEOUT_SECONDS = 120
MAX_INPUT_CHARS = 12_000

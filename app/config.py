"""Settings, read from env vars / .env"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = Path(os.getenv("DOCS_DIR", ROOT / "documents"))

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
TOP_K = int(os.getenv("TOP_K", "8"))   # passages sent to the LLM
MAX_SOURCES = 5                         # sources returned in the response

# Gemini supports the OpenAI API format, so the OpenAI client works with it.
PROVIDERS = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
        "model": "gemini-2.5-flash",
    },
}

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
if LLM_PROVIDER not in PROVIDERS:
    raise RuntimeError(f"LLM_PROVIDER must be one of {sorted(PROVIDERS)}, got {LLM_PROVIDER!r}")

provider = PROVIDERS[LLM_PROVIDER]
LLM_MODEL = os.getenv("LLM_MODEL") or provider["model"]
LLM_BASE_URL = provider["base_url"]
LLM_KEY_ENV = provider["key_env"]
LLM_API_KEY = os.getenv(LLM_KEY_ENV, "")

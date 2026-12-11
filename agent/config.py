"""Paths and settings."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
USERS_DIR = Path(os.getenv("NUTRITION_AGENT_USERS_DIR", DATA_DIR / "users"))

load_dotenv(ROOT / ".env")

# default model for recognition and chat
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
# label photos need a stronger model, gpt-4o-mini made up numbers it couldn't read
OPENAI_LABEL_MODEL = os.getenv("OPENAI_LABEL_MODEL", "gpt-4o")
_PLACEHOLDER_KEYS = {"", "your-key-here"}


def openai_key() -> str | None:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    return None if key in _PLACEHOLDER_KEYS else key


def has_openai_key() -> bool:
    return openai_key() is not None


def hpb_live() -> bool:
    """Look up unknown dishes on HPB at runtime (on by default)."""
    return os.getenv("NUTRITION_AGENT_HPB_LIVE", "1").strip().lower() not in ("0", "false", "no", "")

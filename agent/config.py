"""Paths and settings. Everything that can change between machines lives here."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
USERS_DIR = Path(os.getenv("NUTRITION_AGENT_USERS_DIR", DATA_DIR / "users"))

load_dotenv(ROOT / ".env")

# Model used for vision recognition, label reading and the coach chat.
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
# Reading a nutrition-label photo: small, sideways or folded print needs a stronger model. gpt-4o-mini
# filled unreadable rows with made-up numbers in testing; this is one call per label photo.
OPENAI_LABEL_MODEL = os.getenv("OPENAI_LABEL_MODEL", "gpt-4o")
_PLACEHOLDER_KEYS = {"", "your-key-here"}


def openai_key() -> str | None:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    return None if key in _PLACEHOLDER_KEYS else key


def has_openai_key() -> bool:
    return openai_key() is not None


def hpb_live() -> bool:
    """Look up dishes missing from our table on HPB SG FoodID at runtime (default on)."""
    return os.getenv("NUTRITION_AGENT_HPB_LIVE", "1").strip().lower() not in ("0", "false", "no", "")

"""Thin Anthropic client helper. The key comes from the ANTHROPIC_API_KEY env var or the sidebar."""
from __future__ import annotations

import os

DEFAULT_MODEL = "claude-sonnet-5-5"


def model_name() -> str:
    return os.environ.get("IPO_SCORER_MODEL", DEFAULT_MODEL)


def get_client(api_key: str | None = None):
    """Return an anthropic.Anthropic client, or None if no key is available."""
    key = (api_key or os.environ.get("ANTHROPIC_API_KEY") or "").strip()
    if not key:
        return None
    import anthropic

    return anthropic.Anthropic(api_key=key)

"""Tunable weights and thresholds. Edit in the app sidebar or data/config.json."""
from __future__ import annotations

import copy
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CONFIG_PATH = DATA_DIR / "config.json"

DEFAULT_CONFIG = {
    # Category weights per horizon (each set sums to 100).
    # "listing"   = will it pop / hold on listing day? Demand and mood dominate.
    # "long_term" = is it a good business at a fair price? Fundamentals dominate.
    "category_weights": {
        "listing": {
            "demand": 28, "valuation": 13, "market": 12, "gmp": 7, "offer": 9,
            "business": 8, "financials": 6, "governance": 5, "supply": 5, "buzz": 7,
        },
        "long_term": {
            "business": 22, "financials": 25, "valuation": 20, "governance": 15,
            "offer": 10, "demand": 3, "market": 2, "gmp": 0, "supply": 2, "buzz": 1,
        },
    },
    # Verdict thresholds on the 0-100 score.
    "verdict": {"apply": 72, "lean_apply": 60, "neutral": 45},
    # Caps applied when red flags trigger.
    "caps": {"hard": 39, "soft": 59},
    # Below this share of the weight being knowable, the verdict is "INSUFFICIENT DATA".
    "min_coverage": 0.2,
    # Below this coverage the score is shrunk toward 50 in proportion (coverage / this value),
    # and confidence is labelled Low (<0.4) or Medium. At or above it, no shrinkage ("High").
    "full_confidence_coverage": 0.7,
    # How much to trust subscription numbers before the issue closes.
    # QIBs bid mostly on the last day, so day-1/2 numbers say little.
    "live_sub_confidence": {"1": 0.0, "2": 0.25, "3": 0.6, "unknown": 0.5, "final": 1.0},
}


def load_config() -> dict:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        try:
            user = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            for k, v in user.items():
                if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                    for k2, v2 in v.items():
                        if isinstance(v2, dict) and isinstance(cfg[k].get(k2), dict):
                            cfg[k][k2].update(v2)
                        else:
                            cfg[k][k2] = v2
                else:
                    cfg[k] = v
        except (OSError, ValueError):
            pass  # fall back to defaults on a corrupt file
    return cfg


def save_config(cfg: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

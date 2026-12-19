"""Pre-calibrated defaults shipped with the package.

The defaults let a user classify rests and make clips for ONE match without the 20-match league that the parameters were
calibrated on. They live in ``data/defaults.json`` (package data) and hold the adopted model (defence variant, attacking
offside rule, horizon, replanning), the rest rule, the expected-threat surface, the damping of the other players' motion,
the reposition thresholds, the median physical profile per position group and the pass and loss models.

Every block of the file records where it comes from (``source``); ``scripts/build_defaults.py`` rebuilds the reposition thresholds
from the processed run of the adopted model. A field named ``PENDING_RECALIBRATION`` (and an entry in the top-level ``todo`` list)
would mark a value still to recompute.
"""
from __future__ import annotations

import copy
import json
from functools import lru_cache
from importlib import resources

import numpy as np

__all__ = ["DEFAULTS_SCHEMA_VERSION", "default_threat_surface", "load_defaults", "pending_todos"]

#: Version of the JSON layout (raise it when a field changes meaning).
DEFAULTS_SCHEMA_VERSION = 1
_FILE = "defaults.json"


@lru_cache(maxsize=1)
def _read() -> dict:
    text = resources.files("football_active_rest").joinpath("data", _FILE).read_text(encoding="utf-8")
    body = json.loads(text)
    if body.get("schema_version") != DEFAULTS_SCHEMA_VERSION:
        raise ValueError(f"unsupported defaults schema_version {body.get('schema_version')!r} (expected {DEFAULTS_SCHEMA_VERSION})")
    return body


def load_defaults() -> dict:
    """Return a fresh copy of the packaged defaults (safe to modify)."""
    return copy.deepcopy(_read())


def default_threat_surface() -> np.ndarray:
    """The expected-threat grid, shape (nx, ny), attacking towards +x, origin at the pitch centre.

    Pass it to ``football_active_rest.passing.XThreat(grid)`` to evaluate the surface at any point of the pitch.
    """
    block = _read()["threat_surface"]
    grid = np.asarray(block["values"], dtype=float)
    if list(grid.shape) != list(block["shape"]):
        raise ValueError(f"threat surface has shape {grid.shape}, the file declares {block['shape']}")
    return grid


def pending_todos() -> list[str]:
    """The ``PENDING_RECALIBRATION`` markers still open in the defaults (empty once every value is recomputed)."""
    return list(_read().get("todo", []))

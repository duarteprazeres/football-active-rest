"""The method's settings gathered in a writable (JSON) object: `Settings`.

NOTE (why it exists): the study parameters live as constants in `config.py`. For anyone using the package with their
own data, an object that can be read, changed, saved and loaded, and that travels with the results ("the result keeps
the settings it was computed with"), is needed. The default values are EXACTLY those of `config.py`
(a test guarantees it); this module does not change `config.py` nor the modules that use it.

Known limitation: the computation modules still read the constants of `config.py`. For now `Settings` is the record
(writable and validated) of the parameters and what the `cli` compares with the study values; wiring each module to
the object is future work.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

from football_active_rest import config

#: Version of the JSON format (bumped if the fields change meaning).
SETTINGS_SCHEMA_VERSION = 1
#: Environment variable that fixes the project root (takes priority over the automatic search).
ROOT_ENV_VAR = "FAR_ROOT"

# (field, type, minimum, maximum, exclusive minimum?): the accepted ranges. Outside these the value is almost certainly a
# mistake (e.g. 6 m/s instead of 6 km/h) and it is better to fail with a clear message than to compute garbage.
_RANGES: dict[str, tuple[type, float, float, bool]] = {
    "rest_speed_kmh": (float, 0.0, 15.0, True),
    "min_rest_s": (float, 0.0, 60.0, True),
    "min_conf": (float, 0.0, 1.0, False),
    "conf_tau_s": (float, 0.0, 600.0, True),
    "horizon_s": (float, 0.0, 10.0, True),
    "context_conf_min": (float, 0.0, 1.0, False),
    "sg_window_frames": (int, 3, 101, False),
    "sg_polyorder": (int, 1, 7, False),
    "max_gap_frames": (int, 0, 50, False),
    "seed": (int, 0, 2**32 - 1, False),
}


# WHAT IT DOES: finds the project root, in this order: (1) the FAR_ROOT environment variable; (2) the first folder with
#   `pyproject.toml` going up from `start` (the current folder by default) and, if none, from where the package is
#   installed (covers an editable install run from another folder); (3) the current folder.
# WHY: `config.project_root()` only looks at the current folder; outside the root (or inside a notebook in another
#   folder) it silently fell on the wrong folder. Here the environment variable is the explicit way out.
# INPUT -> OUTPUT: optional (start, env) -> absolute Path. Clear error if FAR_ROOT exists but is not a folder.
def resolve_root(start: Path | str | None = None, env: dict[str, str] | None = None) -> Path:
    environ = os.environ if env is None else env
    declared = environ.get(ROOT_ENV_VAR, "").strip()
    if declared:
        root = Path(declared).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"{ROOT_ENV_VAR}={declared!r} is not an existing directory")
        return root
    here = Path(start).expanduser().resolve() if start is not None else Path.cwd().resolve()
    for origin in (here, Path(__file__).resolve().parent):
        for folder in (origin, *origin.parents):
            if (folder / "pyproject.toml").is_file():
                return folder
    return here


def _check_number(name: str, value: Any, kind: type, low: float, high: float, low_open: bool) -> float | int:
    # bool is a subclass of int: True is not a valid numeric value for a parameter
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if kind is int:
        if isinstance(value, float) and not value.is_integer():
            raise TypeError(f"{name} must be an integer, got {value!r}")
        value = int(value)
    else:
        value = float(value)
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be finite, got {value!r}")
    below = value <= low if low_open else value < low
    if below or value > high:
        bracket = "(" if low_open else "["
        raise ValueError(f"{name}={value!r} outside the accepted range {bracket}{low}, {high}]")
    return value


# WHAT IT IS: the method's settings, immutable. Defaults = those of the study (`config.py`).
# FIELDS: rest threshold and duration, confidence, horizon, speed filter, seed and the project root
#   (`root=None` means "resolve on the spot", see `resolve_root`).
@dataclass(frozen=True)
class Settings:
    """Writable settings of the method (rest threshold, minimum duration, horizon, seeds, root)."""

    rest_speed_kmh: float = config.REST_SPEED_KMH
    min_rest_s: float = config.MIN_REST_S
    min_conf: float = config.MIN_CONF
    conf_tau_s: float = config.CONF_TAU_S
    horizon_s: float = config.SPACE_HORIZON_S
    context_conf_min: float = config.CONTEXT_CONF_MIN
    sg_window_frames: int = config.SG_WINDOW_FRAMES
    sg_polyorder: int = config.SG_POLYORDER
    max_gap_frames: int = config.MAX_GAP_FRAMES
    seed: int = config.SPACE_SEED
    root: str | None = None

    def __post_init__(self) -> None:
        for name, (kind, low, high, low_open) in _RANGES.items():
            clean = _check_number(name, getattr(self, name), kind, low, high, low_open)
            object.__setattr__(self, name, clean)  # int -> float where needed (6 -> 6.0)
        if self.sg_window_frames % 2 == 0:
            raise ValueError(f"sg_window_frames must be odd, got {self.sg_window_frames}")
        if self.sg_window_frames <= self.sg_polyorder:
            raise ValueError("sg_window_frames must be larger than sg_polyorder")
        if self.root is not None:
            if not isinstance(self.root, str):
                raise TypeError(f"root must be a string or None, got {type(self.root).__name__}")
            if not self.root.strip():
                raise ValueError("root must not be empty (use None to resolve it automatically)")

    # WHAT IT DOES: copy with some fields changed (and revalidated).
    def with_values(self, **changes: Any) -> Settings:
        unknown = set(changes) - {f.name for f in fields(self)}
        if unknown:
            raise ValueError(f"unknown setting(s): {sorted(unknown)}")
        return replace(self, **changes)

    # WHAT IT DOES: effective root folder (the saved one, or the one resolved on the spot).
    def resolved_root(self) -> Path:
        return Path(self.root).expanduser().resolve() if self.root else resolve_root()

    # WHAT IT DOES: the project's data paths for this root.
    def paths(self) -> config.Paths:
        return config.Paths(root=self.resolved_root())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    # WHAT IT DOES: stable JSON (sorted keys) with the format version; it is what is saved next to the results.
    def to_json(self) -> str:
        body = {"schema_version": SETTINGS_SCHEMA_VERSION, **self.to_dict()}
        return json.dumps(body, indent=2, sort_keys=True, ensure_ascii=False) + "\n"

    # WHAT IT DOES: short fingerprint of the method's values (without the root, which changes from machine to machine).
    def fingerprint(self) -> str:
        body = {k: v for k, v in self.to_dict().items() if k != "root"}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:12]

    # WHAT IT DOES: True if the method's parameters (without the root) are those of the study.
    def is_study_default(self) -> bool:
        return self.fingerprint() == Settings().fingerprint()

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(self.to_json(), encoding="utf-8")
        tmp.replace(target)  # atomic write: a half-written JSON is never left behind
        return target

    # WHAT IT DOES: builds from a dictionary. Missing fields keep their defaults; unknown fields are an error
    #   (a typo must not pass silently) and so is a newer format version.
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Settings:
        if not isinstance(data, dict):
            raise TypeError(f"settings must be a JSON object, got {type(data).__name__}")
        body = dict(data)
        version = body.pop("schema_version", SETTINGS_SCHEMA_VERSION)
        if version != SETTINGS_SCHEMA_VERSION:
            raise ValueError(f"unsupported settings schema_version {version!r} (expected {SETTINGS_SCHEMA_VERSION})")
        unknown = set(body) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown setting(s): {sorted(unknown)}")
        return cls(**body)

    @classmethod
    def load(cls, path: Path | str) -> Settings:
        source = Path(path)
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise FileNotFoundError(f"settings file not found: {source}") from None
        except json.JSONDecodeError as exc:
            raise ValueError(f"settings file {source} is not valid JSON: {exc}") from exc
        return cls.from_dict(data)

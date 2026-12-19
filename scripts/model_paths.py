"""Selection of paths per space model (`--model {d27,d34}`) for `run_phase4.py` and `run_phase5a.py`.

With `d27` (default) the paths are the usual ones. With `d34` the inputs that depend on the model come from `data/processed/d34/` and ALL outputs
(tables and report) go to their own files (`phase4_d34/`, `phase5_d34/`, `*_d34.md`): the d27 artefacts are never overwritten.
"""
from __future__ import annotations

from pathlib import Path

MODELS = ("d27", "d34")
DEFAULT_MODEL = "d27"


def check_model(model: str) -> str:
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r} (valid: {', '.join(MODELS)})")
    return model


# WHAT IT DOES: the folder from which `rests.parquet`, `instants.parquet`, ... of the model are read (data/processed/<model>/).
def input_dir(processed: Path, model: str) -> Path:
    return Path(processed) / check_model(model)


# WHAT IT DOES: the output folder of a phase: `phase4`/`phase5` with d27; `phase4_d34`/`phase5_d34` with d34.
def output_dir(processed: Path, phase: str, model: str) -> Path:
    return Path(processed) / (phase if check_model(model) == DEFAULT_MODEL else f"{phase}_{model}")


# WHAT IT DOES: where a phase 4 table that in d27 sits in the root of data/processed/ (exposure, rest_profile, ...) goes: with d34 it goes to the
#   phase's own folder, so as not to overwrite the d27 one.
def table_path(processed: Path, phase: str, model: str, name: str) -> Path:
    return Path(processed) / name if check_model(model) == DEFAULT_MODEL else output_dir(processed, phase, model) / name


# WHAT IT DOES: the phase report: `<stem>.md` with d27; `<stem>_d34.md` with d34 (never that of d27).
def report_path(root: Path, stem: str, model: str) -> Path:
    name = f"{stem}.md" if check_model(model) == DEFAULT_MODEL else f"{stem}_{model}.md"
    return Path(root) / "docs" / "results" / name


# WHAT IT DOES: relative path (for report text) of an output: `data/processed/<folder>/<name>` or, in the root, `data/processed/<name>`.
def display(processed: Path, target: Path) -> str:
    return "data/processed/" + Path(target).relative_to(processed).as_posix()

"""Rebuild blocks of ``src/football_active_rest/data/defaults.json`` from the processed files of the study.

Reproduction script. It reads the packaged defaults, recomputes the blocks it knows how to rebuild and writes the file back with
the same serialisation (``indent=1``, no trailing newline), so every block it does not touch stays byte-identical.

Blocks rebuilt:
  reposition_thresholds  median over the 20 leave-one-match-out values of ``data/processed/<model>/thresholds.parquet``
                         (tercile edges and delta, by moment x tercile of the ball's xT); the ``PENDING_RECALIBRATION`` marker is removed.

Usage:
  PYTHONPATH=src:scripts .venv/bin/python scripts/build_defaults.py [--model d34] [--processed data/processed] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from model_paths import MODELS, input_dir

REPO = Path(__file__).resolve().parents[1]
DEFAULTS_FILE = REPO / "src" / "football_active_rest" / "data" / "defaults.json"
N_MATCHES = 20
PENDING_MARKER = "PENDING_RECALIBRATION"  # same marker as ``football_active_rest.ghosts``
N_TERCILES = 3
DECIMALS = 6


# What it does: the block ``reposition_thresholds`` with the values of the model's thresholds table (same keys, same order as before).
def thresholds_block(old: dict, table: pd.DataFrame, model: str) -> dict:
    needed = {"moment", "match_id", "tercile", "edge1", "edge2", "delta"}
    if not needed <= set(table.columns):
        raise ValueError(f"thresholds table lacks the column(s) {sorted(needed - set(table.columns))}")
    if table["match_id"].nunique() != N_MATCHES:
        raise ValueError(f"expected {N_MATCHES} matches in the thresholds table, found {table['match_id'].nunique()}")
    by_moment = {}
    for moment in old["by_moment"]:
        part = table[table["moment"] == moment]
        count = part.groupby("tercile").size()
        if sorted(count.index) != list(range(N_TERCILES)) or (count != N_MATCHES).any():
            raise ValueError(f"{moment}: expected {N_MATCHES} values for each of the {N_TERCILES} terciles, got {count.to_dict()}")
        med = part.groupby("tercile")[["edge1", "edge2", "delta"]].median().round(DECIMALS)
        by_moment[moment] = {
            "tercile_edges": [float(med["edge1"].iloc[0]), float(med["edge2"].iloc[0])],
            "delta": [float(v) for v in med["delta"]],
        }
        if med["edge1"].nunique() != 1 or med["edge2"].nunique() != 1:
            raise ValueError(f"{moment}: the tercile edges differ between terciles")
    spread = table.groupby(["moment", "tercile"])["delta"].agg(lambda v: (v.max() - v.min()) / v.median()).max()
    block = {k: v for k, v in old.items() if k not in ("by_moment", "source") and k != PENDING_MARKER}
    block["by_moment"] = by_moment
    block["source"] = f"Median over the {N_MATCHES} leave-one-match-out values of the adopted space model (full range across matches up to {spread:.0%} of the median)."
    return block


# What it does: removes from the open-markers list the ones that the rebuilt blocks closed (and the list itself when it ends up empty).
def close_markers(body: dict, model: str) -> None:
    left = [t for t in body.get("todo", []) if not t.startswith(PENDING_MARKER)]
    if left:
        body["todo"] = left
    else:
        body.pop("todo", None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, default="d34")
    parser.add_argument("--processed", type=Path, default=REPO / "data" / "processed")
    parser.add_argument("--dry-run", action="store_true", help="print the new threshold block and do not write the file")
    args = parser.parse_args()

    body = json.loads(DEFAULTS_FILE.read_text(encoding="utf-8"))
    table = pd.read_parquet(input_dir(args.processed, args.model) / "thresholds.parquet")
    body["reposition_thresholds"] = thresholds_block(body["reposition_thresholds"], table, args.model)
    close_markers(body, args.model)
    text = json.dumps(body, indent=1)
    if args.dry_run:
        print(json.dumps(body["reposition_thresholds"], indent=1))
        return
    DEFAULTS_FILE.write_text(text, encoding="utf-8")
    print(f"wrote {DEFAULTS_FILE.relative_to(REPO)} (reposition_thresholds from {args.model})")


if __name__ == "__main__":
    main()

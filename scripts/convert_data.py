"""Converts data/raw/{id} into data/interim/{id}.parquet (normalised orientation) and builds the detection table.

NOTE: once more a thin shell over the package. For each match: converts, reads the
resulting Parquet and computes detection by position and speed band.
Writes the small detection CSV given by `--detection-out`.
`--skip-existing` saves time if the Parquet files already exist.
"""
import argparse

import pandas as pd

from football_active_rest.config import MATCH_IDS, Paths
from football_active_rest.detection import detection_summary
from football_active_rest.io import convert_match, load_interim
from football_active_rest.provenance import add_batch

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matches", type=int, nargs="*", default=list(MATCH_IDS))
    ap.add_argument("--skip-existing", action="store_true", help="do not reconvert existing parquet files")
    ap.add_argument("--detection-out", default="docs/results/detection_by_match.csv")
    args = ap.parse_args()

    paths = Paths()
    tables = []
    for mid in args.matches:
        out = convert_match(mid, paths, force=not args.skip_existing)
        print(f"{mid} -> {out}", flush=True)
        tables.append(detection_summary(load_interim(mid, paths)))
    if tables:
        from pathlib import Path

        Path(args.detection_out).parent.mkdir(parents=True, exist_ok=True)
        add_batch(pd.concat(tables)).to_csv(args.detection_out, index=False, float_format="%.2f")

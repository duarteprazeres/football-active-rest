"""Downloads the SkillCorner open data (tracking, events, phases, match.json, aggregates).

NOTE: the script is just a command-line "shell"; the logic lives in
`football_active_rest.download` (so it is testable and reusable).
Usage: `python scripts/download_data.py` (all matches) or `--matches 1886347` (a single one).
"""
import argparse

from football_active_rest.config import MATCH_IDS
from football_active_rest.download import download_all

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matches", type=int, nargs="*", default=list(MATCH_IDS), help="match ids (default: all)")
    args = ap.parse_args()
    download_all(args.matches)

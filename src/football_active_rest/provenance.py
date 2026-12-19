"""Data provenance: fingerprint of the downloaded files and the batch of each match.

NOTE (why two batches): in 10 of the 20 matches the event positions coincide with the tracking (within 5 cm); in the
other 10 they differ by 0.3-0.7 m on average, with no frame offset. The classification is in `config.BATCH_B_MATCHES` and is
MEASURED from the data (see `measured_batch`), so a validation can fail if the data contradict it. All per-match results carry the
`batch` column so that the analyses can report them by batch.

NOTE (manifest): `data/raw/MANIFEST.json` is the only file of `data/` that goes to git: it makes it possible to tell whether the
source repository changed or a local download is corrupted.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from football_active_rest.config import AGGREGATE_FILES, BATCH_B_MATCHES, BATCHES, MATCH_FILES, MATCH_IDS, Paths

MANIFEST_NAME = "MANIFEST.json"


# WHAT IT DOES: batch of a match: 'A' (events coincide with the tracking), 'B' (they differ), None if the match is not in the study.
def batch_of(match_id: int) -> str | None:
    if int(match_id) not in MATCH_IDS:
        return None
    return "B" if int(match_id) in BATCH_B_MATCHES else "A"


# WHAT IT DOES: adds the `batch` column (categorical A/B) to a table with `match_id`; empty for matches outside the study.
# INPUT -> OUTPUT: per-match table -> copy with `batch`.
def add_batch(df: pd.DataFrame, column: str = "match_id") -> pd.DataFrame:
    out = df.copy()
    ids = out[column]
    lookup = {mid: batch_of(mid) for mid in pd.unique(ids)}
    out["batch"] = pd.Categorical(ids.map(lookup).to_numpy(object), categories=list(BATCHES))
    return out


# WHAT IT DOES: distance (m) between the position of each event (`x_start`, `y_start`, in the perspective of the event's team) and that of the
#   same player in the tracking (orientation of the conversion step: home attacks +x) at the start frame of the event.
# WHY: it is the measure that separates the two batches.
# INPUT -> OUTPUT: tracking of a match, events (frame_start, player_id, team_id, x_start, y_start), home id -> array.
def event_position_error(tracking: pd.DataFrame, events: pd.DataFrame, home_team_id: int) -> np.ndarray:
    e = events.dropna(subset=["frame_start", "player_id", "team_id", "x_start", "y_start"])
    e = e.assign(frame=e["frame_start"].astype("int64"), player_id=e["player_id"].astype("int64"))
    t = tracking[["frame", "player_id", "x", "y"]].astype({"frame": "int64", "player_id": "int64"})
    m = e.merge(t, on=["frame", "player_id"], how="inner")
    sign = np.where(m["team_id"].to_numpy() == home_team_id, 1.0, -1.0)
    return np.hypot(sign * m["x_start"].to_numpy(float) - m["x"].to_numpy(float), sign * m["y_start"].to_numpy(float) - m["y"].to_numpy(float))


# WHAT IT DOES: measured batch: 'A' if practically all events (>= `exact`) fall within `tol_m` of the tracking.
def measured_batch(error_m: np.ndarray, tol_m: float = 0.05, exact: float = 0.99) -> str:
    return "A" if float((np.asarray(error_m) < tol_m).mean()) >= exact else "B"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()


# WHAT IT DOES: paths (relative to data/raw) of the files the study uses.
def expected_files(match_ids=MATCH_IDS) -> list[str]:
    files = [f"{mid}/{mid}_{name}" for mid in match_ids for name in MATCH_FILES]
    return files + [f"aggregates/{name}" for name in AGGREGATE_FILES]


# WHAT IT DOES: manifest of the local files: SHA-256, size and date (the file modification date, which is the download date).
# INPUT -> OUTPUT: data folder -> dictionary; fails if a file is missing (a partial manifest would mislead).
def build_manifest(paths: Paths | None = None, match_ids=MATCH_IDS) -> dict:
    paths = paths or Paths()
    files = {}
    for rel in expected_files(match_ids):
        path = paths.raw / rel
        if not path.exists():
            raise FileNotFoundError(f"missing data file {path}; run scripts/download_data.py")
        stat = path.stat()
        files[rel] = {
            "sha256": sha256_file(path),
            "bytes": stat.st_size,
            "downloaded": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d"),
        }
    return {
        "source": "https://github.com/SkillCorner/opendata (data/)",
        "batches": {b: [m for m in match_ids if batch_of(m) == b] for b in BATCHES},
        "files": files,
    }


def write_manifest(manifest: dict, paths: Paths | None = None) -> Path:
    paths = paths or Paths()
    out = paths.raw / MANIFEST_NAME
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return out


# WHAT IT DOES: compares local files with the manifest. `only` limits the check to some paths.
# INPUT -> OUTPUT: data folder -> list of problems (empty = all equal); None if there is no manifest.
def verify_manifest(paths: Paths | None = None, only=None) -> list[str] | None:
    paths = paths or Paths()
    path = paths.raw / MANIFEST_NAME
    if not path.exists():
        return None
    entries = json.loads(path.read_text(encoding="utf-8"))["files"]
    problems = []
    for rel in only if only is not None else sorted(entries):
        if rel not in entries:
            problems.append(f"{rel}: not in the manifest")
        elif not (paths.raw / rel).exists():
            problems.append(f"{rel}: missing")
        elif sha256_file(paths.raw / rel) != entries[rel]["sha256"]:
            problems.append(f"{rel}: SHA-256 differs from the manifest")
    return problems


# WHAT IT DOES: provenance line of a results file: commit, date and parameters.
# NOTE: "-dirty" warns that there were unsaved changes in src/ or scripts/ when the result was generated.
def result_header(params: dict, root: Path | None = None) -> str:
    root = root or Paths().root

    def git(*args) -> str:
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    commit = git("rev-parse", "--short", "HEAD") or "unknown"
    if git("status", "--porcelain", "--", "src", "scripts"):
        commit += "-dirty"
    listed = ", ".join(f"{k}={v}" for k, v in params.items())
    return f"Commit `{commit}`, generated on {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC. Parameters: {listed}.\n"

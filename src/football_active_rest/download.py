"""Downloads the SkillCorner open data into `data/raw`.

NOTE (trap discovered while testing): the `media.githubusercontent.com` URL does not work
for everything: that server only serves Git LFS files (the tracking, ~90 MB).
For the small files (match.json, events, phases, aggregates) it returns an EMPTY
body without an error. Those come from `raw.githubusercontent.com`.
"""
from __future__ import annotations

import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

from football_active_rest.config import AGGREGATE_FILES, MATCH_FILES, MATCH_IDS, Paths
from football_active_rest.provenance import verify_manifest

_BASE = "SkillCorner/opendata/master/data"
_RAW = f"https://raw.githubusercontent.com/{_BASE}"
_MEDIA = f"https://media.githubusercontent.com/media/{_BASE}"

_LFS_POINTER = b"version https://git-lfs.github.com"  # start of an unresolved LFS pointer


# WHAT IT DOES: downloads ONE URL to a local file, safely and with up to `attempts` attempts.
# HOW: first writes to a temporary file (.part) and only renames at the end, so that an interrupted download
#       never leaves a half-written file. Fails if the body comes back empty (wrong server) or if it is a
#       Git LFS "pointer" of ~130 bytes (the real file was not resolved). Network failures
#       (URLError/timeout) are retried with increasing wait.
# (internal function: the "_" in the name means "not meant to be used outside this file")
def _fetch(url: str, dest: Path, attempts: int = 3) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as f:
                shutil.copyfileobj(resp, f)  # copies in blocks: does not load 90 MB into memory
            break
        except (urllib.error.URLError, TimeoutError):
            tmp.unlink(missing_ok=True)
            if attempt == attempts:
                raise
            time.sleep(2 * attempt)
    with open(tmp, "rb") as f:
        head = f.read(len(_LFS_POINTER))
    if tmp.stat().st_size == 0 or head == _LFS_POINTER:
        tmp.unlink()
        raise RuntimeError(f"empty or unresolved Git LFS pointer from {url}")
    tmp.replace(dest)


# WHAT IT DOES: downloads the 4 files of a match (match.json, events, phases, tracking).
# HOW: skips the ones that already exist (you can run it again without repeating downloads). The tracking comes from the
#       LFS server; the rest from the normal server.
# INPUT -> OUTPUT: match id -> list of the paths of the 4 files.
def download_match(match_id: int, paths: Paths | None = None) -> list[Path]:
    """Downloads the four files of a match; existing, non-empty files are kept."""
    paths = paths or Paths()
    out = []
    for name in MATCH_FILES:
        dest = paths.raw_match(match_id) / f"{match_id}_{name}"
        if not (dest.exists() and dest.stat().st_size > 0):
            host = _MEDIA if name.endswith(".jsonl") else _RAW  # only the tracking is on LFS
            _fetch(f"{host}/matches/{match_id}/{match_id}_{name}", dest)
        out.append(dest)
    return out


# WHAT IT DOES: downloads the 3 league aggregate tables (physical, passes, ball).
# WHY: they are used for the validation (e.g. PSV99 per player).
def download_aggregates(paths: Paths | None = None) -> list[Path]:
    paths = paths or Paths()
    out = []
    for name in AGGREGATE_FILES:
        dest = paths.raw / "aggregates" / name
        if not (dest.exists() and dest.stat().st_size > 0):
            _fetch(f"{_RAW}/aggregates/{name}", dest)
        out.append(dest)
    return out


# WHAT IT DOES: downloads the aggregates and then all the requested matches, showing progress.
# It is the function called by scripts/download_data.py and by the notebook.
def download_all(match_ids=MATCH_IDS, paths: Paths | None = None, verbose: bool = True) -> None:
    paths = paths or Paths()
    download_aggregates(paths)
    for i, mid in enumerate(match_ids, 1):
        if verbose:
            print(f"[{i}/{len(match_ids)}] {mid}", flush=True)
        files = download_match(mid, paths)
        paths_ = paths or Paths()
        problems = verify_manifest(paths_, only=[f.relative_to(paths_.raw).as_posix() for f in files])
        if problems:  # warns, does not delete: the user decides what to do
            print("WARNING: data differ from data/raw/MANIFEST.json (did the source change?):\n  " + "\n  ".join(problems), flush=True)

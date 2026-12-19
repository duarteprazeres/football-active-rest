"""Data manifest and `batch` column. No network: files fabricated in a temporary folder."""
import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from football_active_rest.config import BATCH_B_MATCHES, INTERIM_COLUMNS, MATCH_IDS, Paths
from football_active_rest.provenance import (
    add_batch, batch_of, build_manifest, event_position_error, expected_files, measured_batch, sha256_file, verify_manifest,
    write_manifest,
)  # fmt: skip

ROOT = Path(__file__).resolve().parents[1]


# TEST: 10 matches in each batch; the two matches with body pose are in B; a match outside the study has no batch.
def test_batches_partition_the_study_matches():
    batches = [batch_of(m) for m in MATCH_IDS]
    assert batches.count("A") == 10 and batches.count("B") == 10 and set(BATCH_B_MATCHES) <= set(MATCH_IDS)
    assert batch_of(1925299) == batch_of(1996435) == "B" and batch_of(1874553) == "A" and batch_of(999) is None
    out = add_batch(pd.DataFrame({"match_id": [1874553, 1886347, 999]}))
    assert out["batch"].astype(object).tolist()[:2] == ["A", "B"] and pd.isna(out["batch"].iloc[2])
    assert list(out["batch"].cat.categories) == ["A", "B"] and "batch" in INTERIM_COLUMNS


# FACTORY: data/raw with the expected files of a match (invented content).
def fake_raw(tmp_path, match_id=1886347):
    paths = Paths(tmp_path)
    for rel in expected_files([match_id]):
        file = paths.raw / rel
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(rel.encode())
    return paths


# TEST: the manifest keeps hash, size and date of each file; the verification catches changes and missing files.
def test_manifest_detects_changes(tmp_path):
    paths = fake_raw(tmp_path)
    assert verify_manifest(paths) is None  # there is no manifest yet
    manifest = build_manifest(paths, [1886347])
    write_manifest(manifest, paths)
    entry = manifest["files"]["1886347/1886347_match.json"]
    assert entry["sha256"] == sha256_file(paths.raw / "1886347/1886347_match.json") and entry["bytes"] > 0 and len(entry["downloaded"]) == 10
    assert manifest["batches"] == {"A": [], "B": [1886347]} and verify_manifest(paths) == []
    (paths.raw / "1886347/1886347_match.json").write_text("changed")
    (paths.raw / "1886347/1886347_phases_of_play.csv").unlink()
    problems = verify_manifest(paths)
    assert len(problems) == 2 and any("differs" in p for p in problems) and any("missing" in p for p in problems)


# TEST: a partial manifest cannot be built.
def test_manifest_requires_every_file(tmp_path):
    paths = fake_raw(tmp_path)
    (paths.raw / "1886347/1886347_match.json").unlink()
    with pytest.raises(FileNotFoundError):
        build_manifest(paths, [1886347])


# TEST: MANIFEST.json is the only file in data/ that git does not ignore.
def test_only_the_manifest_is_versioned():
    def ignored(path):
        return subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT).returncode == 0

    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    assert not ignored("data/raw/MANIFEST.json")
    for path in ("data/raw/1886347/1886347_match.json", "data/interim/1886347.parquet", "data/processed/frames.parquet", "data/raw/aggregates/x.csv"):
        assert ignored(path)


# TEST: the versioned manifest covers the 20 matches and the aggregates.
def test_committed_manifest_is_complete():
    path = ROOT / "data" / "raw" / "MANIFEST.json"
    if not path.exists():
        pytest.skip("manifest not built yet")
    manifest = json.loads(path.read_text())
    assert set(manifest["files"]) == set(expected_files())
    assert all(len(f["sha256"]) == 64 for f in manifest["files"].values())


# TEST: the position error of the events rotates the away team (events come in the perspective of their team) and classifies the batch.
def test_event_position_error_and_measured_batch():
    tracking = pd.DataFrame({"frame": [1, 1], "player_id": [10, 20], "x": [5.0, 8.0], "y": [2.0, -3.0]})
    events = pd.DataFrame({"frame_start": [1, 1], "player_id": [10, 20], "team_id": [1, 2], "x_start": [5.0, -8.0], "y_start": [2.0, 3.0]})
    exact = event_position_error(tracking, events, home_team_id=1)
    assert exact.tolist() == [0.0, 0.0] and measured_batch(exact) == "A"
    shifted = event_position_error(tracking, events.assign(x_start=events["x_start"] + 0.4), home_team_id=1)
    assert shifted == pytest.approx([0.4, 0.4]) and measured_batch(shifted) == "B"

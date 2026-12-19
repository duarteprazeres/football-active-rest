"""`run_d34.py`: the prep (copy of the d27 prep), the origin of the parts and the timing log. All synthetic, no real data."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_d34 as run  # noqa: E402
from football_active_rest.config import MATCH_IDS  # noqa: E402


def fake_prep(matches) -> dict:
    return {"matches": [int(m) for m in matches], "damping_stored": {str(m): [1.0, 1.0, 1.0] for m in matches}, "estimators": {}, "damping_causal": {}}


@pytest.fixture
def tree(tmp_path, monkeypatch):
    processed = tmp_path / "processed"
    (processed / "d27").mkdir(parents=True)
    paths = SimpleNamespace(processed=processed)
    monkeypatch.setattr(run.base, "prep_choice_d27", lambda info, mid: (5, 1, {}))  # only the origin matters
    yield paths
    run.bind(Path(), False)


def test_the_official_prep_is_a_byte_copy_of_the_d27_one_with_its_checksum(tree):
    source = tree.processed / "d27" / "prep.json"
    source.write_text(json.dumps(fake_prep(MATCH_IDS)))
    run.bind(tree.processed / "d34", False)
    run.OUT.mkdir()
    run.run_prep(tree, 1, list(MATCH_IDS))
    assert (run.OUT / "prep.json").read_bytes() == source.read_bytes()
    assert json.loads((run.OUT / "prep_source.json").read_text())["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    _, _, _, origin = run.prep_for(tree, MATCH_IDS[0], False)
    assert origin == {"file": "prep.json", "matches": sorted(int(m) for m in MATCH_IDS)}  # the official origin: accepted by the official run
    assert source.read_text() == json.dumps(fake_prep(MATCH_IDS))  # the d27 one stays as it was


def test_the_official_prep_needs_the_20_matches_and_the_smoke_prep_accepts_fewer(tree):
    (tree.processed / "d27" / "prep.json").write_text(json.dumps(fake_prep(MATCH_IDS)))
    run.bind(tree.processed / "d34", False)
    run.OUT.mkdir()
    with pytest.raises(SystemExit, match="prep"):
        run.run_prep(tree, 1, list(MATCH_IDS)[:2])
    run.bind(tree.processed / "d34" / "smoke", True)
    run.OUT.mkdir()
    run.run_prep(tree, 1, list(MATCH_IDS)[:1], smoke=True)
    assert (run.OUT / "prep_smoke.json").exists() and not (run.OUT / "prep.json").exists()


def test_without_the_d27_prep_the_prep_is_computed_not_copied(tree, monkeypatch):
    run.bind(tree.processed / "d34", False)
    run.OUT.mkdir()
    called = []
    monkeypatch.setattr(run.base, "run_prep", lambda *args: called.append(args))
    run.run_prep(tree, 3, list(MATCH_IDS))
    assert len(called) == 1 and not (run.OUT / "prep.json").exists()


def test_a_match_without_a_prep_in_the_d34_folder_stops_instead_of_falling_back_to_the_d25_one(tree):
    run.bind(tree.processed / "d34", False)
    run.OUT.mkdir()
    (tree.processed / "d25").mkdir()
    (tree.processed / "d25" / "prep.json").write_text("{}")
    with pytest.raises(SystemExit, match="prep"):
        run.prep_for(tree, 1874553, False)
    run.bind(tree.processed / "d34" / "smoke", True)
    run.OUT.mkdir()
    with pytest.raises(SystemExit, match="prep"):
        run.prep_for(tree, 1874553, True)


def test_the_timings_are_kept_per_stage_and_per_match_without_losing_earlier_entries(tree):
    run.bind(tree.processed / "d34" / "smoke", True)
    run.OUT.mkdir(parents=True)
    run.log_time("instants", 100.04, 1, 50, {"processes": 8})
    run.log_time("instants", 90.0, 2, 40)
    run.log_time("classify", 3.0)
    data = json.loads((run.OUT / "timings.json").read_text())
    assert data["stages_s"] == {"classify": 3.0}
    assert data["matches"]["instants"] == {"1": {"s": 100.0, "rows": 50, "processes": 8}, "2": {"s": 90.0, "rows": 40}}


def test_the_shared_stages_write_in_the_d34_folder_never_in_the_default_one(tree):
    run.bind(tree.processed / "d34" / "smoke", True)
    assert run.base.OUT == tree.processed / "d34" / "smoke" and run.base.SMOKE is True
    assert run.base.folder(tree, "parts") == tree.processed / "d34" / "smoke" / "parts"

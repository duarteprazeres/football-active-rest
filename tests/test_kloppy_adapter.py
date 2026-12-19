"""Tests of the kloppy adapter: before the audit there were NONE (and ST/CF, dtypes and mixed ids slipped through)."""
import numpy as np
import pandas as pd
import pytest
from kloppy import skillcorner

from football_active_rest.config import INTERIM_COLUMNS
from football_active_rest.io import convert_match, load_interim
from football_active_rest.io.kloppy_adapter import from_kloppy
from football_active_rest.io.schema import apply_schema

from conftest import MATCH_ID


# FIXTURE: loads the synthetic match with kloppy and with the native reader, to compare them.
@pytest.fixture
def both(synthetic_paths):
    raw = synthetic_paths.raw_match(MATCH_ID)
    ds = skillcorner.load(
        meta_data=str(raw / f"{MATCH_ID}_match.json"),
        raw_data=str(raw / f"{MATCH_ID}_tracking_extrapolated.jsonl"),
        include_empty_frames=False,
    )
    convert_match(MATCH_ID, synthetic_paths)
    return from_kloppy(ds, MATCH_ID), load_interim(MATCH_ID, paths=synthetic_paths)


# TEST: the columns and types of the adapter are those of the native reader (except the flags, which admit empty).
def test_same_schema_and_dtypes(both):
    kl, nat = both
    assert list(kl.columns) == list(INTERIM_COLUMNS)
    differ = {c for c in kl.columns if kl[c].dtype != nat[c].dtype}
    assert differ == {"is_detected", "ball_is_detected"}
    assert str(kl["is_detected"].dtype) == "boolean" and kl["is_detected"].isna().all()  # kloppy does not know


# TEST: coordinates, ball, team, position and possession equal to those of the native reader, frame by frame.
#        Guarantees the same reference frame (home attacks +x) through both routes and the ST -> CF translation.
def test_matches_native_reader(both):
    kl, nat = both
    m = nat.merge(kl, on=["frame", "player_id"], suffixes=("", "_k"), validate="one_to_one")
    assert len(m) == len(nat) == len(kl)
    for col in ("x", "y", "ball_x", "ball_y", "ball_z"):
        assert np.allclose(m[col], m[col + "_k"], atol=1e-5), col
    assert (m["team"].astype(str) == m["team_k"].astype(str)).all()
    assert (m["role"] == m["role_k"]).all()  # CF (native) == kloppy ST after the translation
    assert set(m["role"]) == {"GK", "CB", "CF"}


# TEST: a dataset without useful frames gives an explicit error instead of an empty table that would go unnoticed.
def test_empty_dataset_raises(both, monkeypatch):
    raw_ds = type("DS", (), {})()
    raw_ds.metadata = type("M", (), {"teams": []})()
    raw_ds.transform = lambda **kw: raw_ds
    raw_ds.records = []
    with pytest.raises(ValueError, match="no frames"):
        from_kloppy(raw_ds, MATCH_ID)


# TEST (audit): player ids mixing numbers and text do not break the sorting; all become text.
def test_mixed_player_ids_do_not_crash():
    df = pd.DataFrame(
        {
            "match_id": 1, "frame": [1, 1], "period": 1, "player_id": ["7", "abc"], "team_id": ["1", "1"],
            "team": "home", "role": "CB", "x": 0.0, "y": 0.0, "is_detected": pd.NA, "ball_x": 0.0, "ball_y": 0.0, "ball_z": 0.0,
            "ball_is_detected": pd.NA, "possession_team": None,
        }
    )  # fmt: skip
    out = apply_schema(df, nullable_flags=True)
    assert set(out["player_id"]) == {"7", "abc"}


# TEST: the table of the kloppy adapter (`is_detected` empty) goes through the preprocessing: speed, confidence 1 and rests.
#   Before, it blew up in `add_kinematics` ("cannot convert to bool with missing values").
def test_kloppy_table_runs_phase1(both):
    from football_active_rest.player_profile import eligible_frames
    from football_active_rest.preprocessing import add_kinematics, add_position_group
    from football_active_rest.rest import extract_rest_periods

    kl, nat = both
    out = add_position_group(add_kinematics(kl))
    ref = add_kinematics(nat)
    assert (out["conf"] == 1.0).all() and (out["unseen_s"] == 0).all()  # unknown = detected
    np.testing.assert_allclose(out["speed"].to_numpy(), ref["speed"].to_numpy(), atol=1e-5, equal_nan=True)
    assert eligible_frames(out).dtype == bool
    out["moment"] = pd.Categorical(["off_org"] * len(out))
    rest = extract_rest_periods(out)  # does not blow up; `frac_detected` stays empty (unknown)
    assert list(rest.columns)[:3] == ["match_id", "player_id", "team"]

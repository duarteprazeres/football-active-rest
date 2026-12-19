"""Tests of the raw -> Parquet conversion: schema, counts, idempotence and errors."""
import pandas as pd

from football_active_rest.config import INTERIM_COLUMNS
from football_active_rest.io import convert_match, load_interim

import numpy as np

from conftest import BALL_Y, MATCH_ID, N_PER_PERIOD, _block, ball_detected, ball_z, dead_ball


# TEST: the converted table has the right columns and the right counts (6 players per frame,
#        empty frames discarded, a substitute who does not play is left out).
def test_schema_and_counts(synthetic_paths):
    # Proof: right columns, empty frames discarded, 6 players per frame (3+3; the substitute is left out)
    convert_match(MATCH_ID, synthetic_paths)
    df = load_interim(MATCH_ID, paths=synthetic_paths)
    assert list(df.columns) == list(INTERIM_COLUMNS)
    # 2 periods x N frames x 6 players on the pitch; empty / period-less frames dropped
    assert len(df) == 2 * N_PER_PERIOD * 6
    assert df.groupby("frame").size().eq(6).all()
    assert df["frame"].nunique() == 2 * N_PER_PERIOD
    assert set(df["period"]) == {1, 2}
    assert set(df["team"]) == {"home", "away"}
    assert 30 not in set(df["player_id"])  # unused sub never in the table
    assert df.loc[df["player_id"] == 22, "is_detected"].eq(False).all()
    assert df.loc[df["player_id"] == 12, "role"].eq("CF").all()


# TEST: converting twice gives byte-identical files (exit criterion).
def test_conversion_is_idempotent(synthetic_paths):
    # Proof: converting twice gives IDENTICAL files byte for byte (exit criterion)
    out = convert_match(MATCH_ID, synthetic_paths)
    first = out.read_bytes()
    convert_match(MATCH_ID, synthetic_paths)
    assert out.read_bytes() == first


# TEST: with force=False an already existing Parquet is not rewritten (saves time over the 20 matches).
def test_skip_existing_does_not_rewrite(synthetic_paths):
    # Proof: with force=False an existing Parquet is not rewritten (saves time over the 20 matches)
    out = convert_match(MATCH_ID, synthetic_paths)
    mtime = out.stat().st_mtime_ns
    convert_match(MATCH_ID, synthetic_paths, force=False)
    assert out.stat().st_mtime_ns == mtime


# TEST: a player in the tracking who is not in the match.json gives a clear error, instead of rows with an empty team.
def test_unknown_player_raises(synthetic_paths):
    # Proof: a player in the tracking missing from the match.json gives a clear error, instead of rows with empty team/role
    import json
    import pytest

    f = synthetic_paths.raw_match(MATCH_ID) / f"{MATCH_ID}_match.json"
    meta = json.loads(f.read_text())
    meta["players"] = [p for p in meta["players"] if p["id"] != 11]
    f.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="not in match.json"):
        convert_match(MATCH_ID, synthetic_paths)


# TEST (audit): the Parquet TYPES are those of the contract. Catches the float32*int64 -> float64 regression
#        that doubled the size of the 20 files without any test noticing.
def test_dtypes_follow_contract(synthetic_paths):
    convert_match(MATCH_ID, synthetic_paths)
    df = load_interim(MATCH_ID, paths=synthetic_paths)
    for col in ("x", "y", "ball_x", "ball_y", "ball_z"):
        assert df[col].dtype == "float32", col
    assert df["frame"].dtype == "int32" and df["player_id"].dtype == "int32" and df["team_id"].dtype == "int32"
    assert df["period"].dtype == "int8"
    assert df["is_detected"].dtype == bool and df["ball_is_detected"].dtype == bool
    assert str(df["team"].dtype) == "category" and str(df["possession_team"].dtype) == "category"


# TEST (audit): the VALUES of the ball and of possession (before, only the column names were tested).
#        Swapping home/away in possession, forcing ball_is_detected, or zeroing ball_x all passed the tests.
#        In the synthetic match the ball is at (±5, ±3): the 180° rotation of period 1 negates it, period 2 does not.
def test_ball_and_possession_values(synthetic_paths):
    convert_match(MATCH_ID, synthetic_paths)
    df = load_interim(MATCH_ID, paths=synthetic_paths).drop_duplicates("frame")
    for period, start, ball_y in ((1, 10, -BALL_Y), (2, 1000, BALL_Y)):  # period 1: rotated (y negated)
        d = df[df["period"] == period]
        assert (d["ball_x"] == 5.0).all()  # raw: ±5, rotated -> always +5 (the home team attacks +x)
        assert (d["ball_y"] == ball_y).all()
        expected_detected = np.array([ball_detected(f) for f in d["frame"]])
        assert (d["ball_is_detected"].to_numpy() == expected_detected).all()
        expected_poss = [None if dead_ball(f - start) else _block(f - start)[0] for f in d["frame"]]
        got = [None if pd.isna(v) else v for v in d["possession_team"].astype(object)]
        assert got == expected_poss
    # ball in a dead state (empty possession) really exists in the data: the test above is not trivial
    assert df["possession_team"].isna().any() and df["ball_is_detected"].nunique() == 2


# TEST (ball height): `ball_z` reaches the Parquet with the values of the raw file (including 0.0), per frame,
#        and is NOT altered by the 180° rotation of period 1 (the height does not change when rotating the pitch).
def test_ball_z_is_kept_and_not_rotated(synthetic_paths):
    convert_match(MATCH_ID, synthetic_paths)
    df = load_interim(MATCH_ID, paths=synthetic_paths).drop_duplicates("frame")
    expected = np.array([ball_z(int(f)) for f in df["frame"]], dtype="float32")
    assert np.array_equal(df["ball_z"].to_numpy(), expected)
    assert (df["ball_z"] == 0.0).any() and df["ball_z"].nunique() > 3  # there is ball on the ground and variable height
    p1 = df[df["period"] == 1]
    assert (p1["ball_z"] >= 0).all()  # if it had been negated by the rotation, there would be negative values


# TEST: a raw file without `z` on the ball gives NaN, not an error.
def test_missing_ball_z_gives_nan(synthetic_paths):
    import json

    f = synthetic_paths.raw_match(MATCH_ID) / f"{MATCH_ID}_tracking_extrapolated.jsonl"
    lines = [json.loads(line) for line in f.read_text().splitlines()]
    for d in lines:
        d["ball_data"].pop("z", None)
    f.write_text("\n".join(json.dumps(d) for d in lines))
    convert_match(MATCH_ID, synthetic_paths)
    assert load_interim(MATCH_ID, paths=synthetic_paths)["ball_z"].isna().all()

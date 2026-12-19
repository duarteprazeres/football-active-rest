"""Checks on the REAL SkillCorner files; skipped if data/raw does not exist (e.g. in CI).

NOTE: they complement the synthetic tests: those prove the code is right, these
prove the real data behaves as we assume. They only run on the first 3 matches
(each conversion takes ~4 s).
"""
import json

import pandas as pd
import pytest

from football_active_rest.config import MATCH_IDS, Paths
from football_active_rest.io import convert_match, load_interim, load_match_meta
from football_active_rest.orientation import attack_signs_from_phases, check_orientation, home_attack_sign

pytestmark = pytest.mark.data
PATHS = Paths()
AVAILABLE = [m for m in MATCH_IDS if (PATHS.raw_match(m) / f"{m}_tracking_extrapolated.jsonl").exists()]


# FIXTURE: provides, one at a time, the first real matches that exist in data/raw (or skips if there are none).
@pytest.fixture(params=AVAILABLE[:3] or [pytest.param(0, marks=pytest.mark.skip("no raw data"))])
def match_id(request, tmp_path):
    return request.param


# WHAT IT DOES: converts a real match into a temporary folder (without touching data/interim) and returns the table.
def _interim(match_id, tmp_path):
    # Converts into a temporary folder (the symlink points to the real raw data), without touching data/interim
    paths = Paths(root=tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "raw").symlink_to(PATHS.raw.resolve())
    convert_match(match_id, paths)
    return load_interim(match_id, paths)


# TEST: in the real data, there are at most 22 players per frame, only players who played appear,
#       and the coordinates are in plausible metres (a few metres outside the lines are allowed because of extrapolation).
def test_counts_match_metadata(match_id, tmp_path):
    df = _interim(match_id, tmp_path)
    meta = load_match_meta(PATHS.raw_match(match_id) / f"{match_id}_match.json")
    assert df.groupby("frame").size().max() <= 22
    used = meta.players  # players in table must all be squad members
    assert set(df["player_id"]) <= set(used["player_id"])
    raw = json.loads((PATHS.raw_match(match_id) / f"{match_id}_match.json").read_text())
    played = {p["id"] for p in raw["players"] if p["playing_time"] and p["playing_time"]["total"]}
    assert set(df["player_id"]) <= played
    # metres, centred origin; extrapolated players can sit a few metres outside the lines
    assert df[["x"]].abs().max().item() <= meta.pitch_length / 2 + 15
    assert df[["y"]].abs().max().item() <= meta.pitch_width / 2 + 15
    assert df["x"].abs().median() < meta.pitch_length / 2


# TEST: in the real data, the orientation passes the check (finish > build_up, GK < 0) and agrees
#       with the direction given in the game phases.
def test_orientation_on_real_match(match_id, tmp_path):
    df = _interim(match_id, tmp_path)
    meta = load_match_meta(PATHS.raw_match(match_id) / f"{match_id}_match.json")
    phases = pd.read_csv(PATHS.raw_match(match_id) / f"{match_id}_phases_of_play.csv")
    t = check_orientation(df, phases, meta.home_team_id)
    assert (t["mean_x_finish"] > t["mean_x_build_up"]).all()
    assert (t["gk_mean_x"] < 0).all()
    for (team, period), sign in attack_signs_from_phases(phases, meta.home_team_id).items():
        expect = home_attack_sign(meta.home_team_side, period) * (1 if team == "home" else -1)
        assert sign == expect


# TEST (audit): goes through ALL the Parquet files that exist in data/interim (the 20 matches, ~15 s) and checks
#       orientation (with realistic margins), 22 players per frame, contract types and no NaN in the positions.
#       The tests above only reconvert 3 matches; this one validates what is actually stored on disk.
@pytest.mark.parametrize("mid", [m for m in MATCH_IDS if PATHS.interim_file(m).exists() and (PATHS.raw_match(m) / f"{m}_phases_of_play.csv").exists()] or [pytest.param(0, marks=pytest.mark.skip("no interim data"))])
def test_all_interim_files(mid):
    df = load_interim(mid, PATHS)
    meta = load_match_meta(PATHS.raw_match(mid) / f"{mid}_match.json")
    phases = pd.read_csv(PATHS.raw_match(mid) / f"{mid}_phases_of_play.csv")
    assert (df.groupby("frame").size() == 22).all()
    assert df[["x", "y"]].notna().all().all()
    assert all(df[c].dtype == "float32" for c in ("x", "y", "ball_x", "ball_y", "ball_z"))
    t = check_orientation(df, phases, meta.home_team_id)
    assert len(t) == 4
    assert (t["mean_x_finish"] - t["mean_x_build_up"] > 10).all()  # measured on the 20 matches: minimum ~30 m
    assert (t["gk_mean_x"] < -25).all()


# TEST (pre-processing): in a real match, speed is physically plausible (< 1% invalid), the moments are complementary
#       between teams and every rest respects the rules (>= 3 s, <= 6 km/h, no goalkeepers).
def test_phase1_on_real_match(match_id, tmp_path):
    from football_active_rest.pipeline import process_match

    paths = Paths(root=tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "raw").symlink_to(PATHS.raw.resolve())
    convert_match(match_id, paths)
    res = process_match(match_id, paths)
    assert res.stats["pct_invalid"] < 1.0
    f = res.frames
    assert len(f) == len(load_interim(match_id, paths)) and f["position_group"].notna().sum() > 0
    iv = res.moments.groupby(["team", "moment"], observed=True)["n_frames"].sum()
    assert iv["home", "off_trans"] == iv["away", "def_trans"] and iv["home", "def_trans"] == iv["away", "off_trans"]
    r = res.rest
    assert len(r) > 500 and (r["duration"] >= 3.0).all() and (r["mean_speed"] * 3.6 <= 6.0).all()
    assert (res.transitions["duration_s"] <= 12.0).all()

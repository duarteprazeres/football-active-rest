"""Tests of the attack-direction normalisation (the central decision of the conversion step)."""
import numpy as np
import pandas as pd
import pytest

from football_active_rest.io import convert_match, load_interim
from football_active_rest.orientation import (
    attack_signs_from_phases,
    check_orientation,
    home_attack_sign,
    normalise_orientation,
    team_perspective,
)

from conftest import AWAY, HOME, MATCH_ID


# FIXTURE: converts the synthetic match and returns the already normalised interim table, ready for the tests.
@pytest.fixture
def df(synthetic_paths):
    convert_match(MATCH_ID, synthetic_paths)
    return load_interim(MATCH_ID, paths=synthetic_paths)


# TEST: after normalising, the home GK is at negative x and the away GK at positive x,
#        in BOTH halves (in the original the home team swapped sides at half-time).
def test_home_always_attacks_positive_x(df):
    # Proof: after normalising, the home GK defends -x and the away GK +x, in BOTH halves
    # (in the raw data the home team swapped sides at half-time)
    # home GK defends the -x goal in both periods, away GK the +x goal
    for period, g in df[df["role"] == "GK"].groupby("period"):
        assert g.loc[g["team"] == "home", "x"].mean() < -40
        assert g.loc[g["team"] == "away", "x"].mean() > 40


# TEST: in the view of either team (home or away), its GK is at negative x
#        and the striker is ahead of the centre-back.
@pytest.mark.parametrize("team", ["home", "away"])
def test_team_perspective_attacks_positive_x(df, team):
    # Proof: in the view of either team, its GK is at negative x and the striker ahead of the centre-back
    view = team_perspective(df, team)
    mine = view[view["team"] == team]
    assert mine.loc[mine["role"] == "GK", "x"].mean() < 0  # defends the negative goal
    assert mine.loc[mine["role"] == "CF", "x"].mean() > mine.loc[mine["role"] == "CB", "x"].mean()


# TEST: the control table gives finish > build_up and GK < 0 for every team and period.
def test_check_orientation_table(df, synthetic_paths):
    # Proof: the check table gives finish > build_up and GK < 0 for every team/period
    phases = pd.read_csv(synthetic_paths.raw_match(MATCH_ID) / f"{MATCH_ID}_phases_of_play.csv")
    t = check_orientation(df, phases, HOME)
    assert len(t) == 4  # 2 teams x 2 periods
    assert (t["mean_x_finish"] > t["mean_x_build_up"]).all()
    assert (t["gk_mean_x"] < 0).all()


# TEST: deliberately spoils the 2nd half (as if we forgot the half-time rotation) and requires the
#        check to FAIL. Guarantees the orientation test is not decorative.
def test_check_orientation_detects_wrong_flip(df, synthetic_paths):
    # Proof that the test is NOT decorative: we deliberately spoil the 2nd half (forgetting the half-time
    # flip) and the check must fail. A test that never fails protects nothing.
    phases = pd.read_csv(synthetic_paths.raw_match(MATCH_ID) / f"{MATCH_ID}_phases_of_play.csv")
    broken = df.copy()
    broken.loc[broken["period"] == 2, ["x", "y"]] *= -1  # simulate a missed half-time flip
    t = check_orientation(broken, phases, HOME)
    assert not (t["gk_mean_x"] < 0).all()


# TEST: the direction read from the phases of play matches that of the match.json (two independent sources).
def test_matches_phases_of_play(synthetic_paths):
    # Proof: the direction read from the phases of play matches that of the match.json (two independent sources)
    phases = pd.read_csv(synthetic_paths.raw_match(MATCH_ID) / f"{MATCH_ID}_phases_of_play.csv")
    from_phases = attack_signs_from_phases(phases, HOME)
    side = ["right_to_left", "left_to_right"]
    for period in (1, 2):
        assert from_phases[("home", period)] == home_attack_sign(side, period)
        assert from_phases[("away", period)] == -home_attack_sign(side, period)


# TEST: the normalisation is a 180° rotation (negates x and y), not a mirror on x only (which would swap the flanks).
def test_rotation_not_mirror(df):
    # Proof: the normalisation is a 180° ROTATION (negates x and y), not a mirror on x only (which would swap flanks)
    raw = pd.DataFrame({"period": [1], "x": [3.0], "y": [4.0], "ball_x": [1.0], "ball_y": [2.0]})
    out = normalise_orientation(raw, ["right_to_left", "left_to_right"])
    assert out.loc[0, ["x", "y", "ball_x", "ball_y"]].tolist() == [-3.0, -4.0, -1.0, -2.0]


# TEST: invalid inputs (non-existent period, team that is not home/away) raise an explicit error.
def test_invalid_inputs():
    # Proof: invalid inputs raise an explicit error
    with pytest.raises(ValueError):
        home_attack_sign(["left_to_right"], 2)
    with pytest.raises(ValueError):
        team_perspective(pd.DataFrame(), "both")


# TEST (audit): frames outside any phase do NOT inherit the phase or the possession of the previous phase
#        (it is what happened in the duplicated code of check_orientation, in ~28% of the real frames).
def test_frames_outside_phases_get_no_label(synthetic_paths):
    from football_active_rest.orientation import label_possession_phase, label_possession_team

    phases = pd.read_csv(synthetic_paths.raw_match(MATCH_ID) / f"{MATCH_ID}_phases_of_play.csv")
    frames = pd.Series([5, 10, 34, 35, 209, 210, 600, 1000, 1199, 1200])  # 5/210/600/1200: no phase
    labels = label_possession_phase(frames, phases)
    teams = label_possession_team(frames, phases, HOME)
    assert labels.isna().tolist() == [True, False, False, False, False, True, True, False, False, True]
    assert teams.isna().tolist() == labels.isna().tolist()
    assert labels.iloc[1] == "build_up" and labels.iloc[3] == "finish"  # frame 35 is already the next block


# TEST (audit): if the period of the frame does not match that of the phase, the frame does not get that phase.
def test_phase_period_must_match(synthetic_paths):
    from football_active_rest.orientation import label_possession_phase

    phases = pd.read_csv(synthetic_paths.raw_match(MATCH_ID) / f"{MATCH_ID}_phases_of_play.csv")
    frames = pd.Series([10, 10])
    out = label_possession_phase(frames, phases, pd.Series([1, 2]))
    assert out.iloc[0] == "build_up" and pd.isna(out.iloc[1])


# TEST (audit): normalise_orientation keeps float32 (multiplying by an int64 array promoted to float64).
def test_normalise_keeps_float32():
    raw = pd.DataFrame({"period": [1, 2], "x": np.float32([3, 3]), "y": np.float32([4, 4]), "ball_x": np.float32([1, 1]), "ball_y": np.float32([2, 2])})
    out = normalise_orientation(raw, ["right_to_left", "left_to_right"])
    assert all(out[c].dtype == np.float32 for c in ("x", "y", "ball_x", "ball_y"))
    assert out["x"].tolist() == [-3.0, 3.0]


# TEST (audit, round 2): an empty phases table (e.g. file without rows) does not blow up: no frame has a phase.
def test_empty_phases_give_no_labels():
    from football_active_rest.orientation import label_possession_phase, label_possession_team

    empty = pd.DataFrame({"frame_start": [], "frame_end": [], "team_in_possession_phase_type": [], "team_in_possession_id": [], "period": []})
    frames = pd.Series([1, 2, 3])
    assert label_possession_phase(frames, empty).isna().all()
    assert label_possession_team(frames, empty, HOME).isna().all()

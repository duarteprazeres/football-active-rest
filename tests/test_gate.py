"""Phase 2b: the validity gate on fabricated data, where the answer is known."""
import numpy as np
import pandas as pd
import pytest

from football_active_rest.gate import moment_passes, outcomes, rest_level_value, tercile_contrast
from football_active_rest.passing import XThreat


# FACTORY: rests from several matches in which the outcome depends on the VR with slope `effect` and on the context (third).
def synthetic_rests(effect, n_games=12, per_game=150, seed=0):
    rng = np.random.default_rng(seed)
    n = n_games * per_game
    third = rng.integers(0, 3, n)
    vr = rng.normal(0, 1, n) + 0.8 * third  # the context is confounded with the VR
    game = np.repeat(np.arange(n_games), per_game)
    y = 0.05 * third + effect * vr + rng.normal(0, 0.02, n) + rng.normal(0, 0.01, n_games)[game]
    return pd.DataFrame({"match_id": game, "vr": vr, "y": y, "third": third, "sub_phase": "create", "position_group": "centre_back"})


# TEST: with a planted effect the contrast has the right sign and the CI excludes 0; without effect, and despite the confounded context
#   (which the fixed effects absorb), the CI includes 0.
def test_tercile_contrast_recovers_effect_and_null():
    up = tercile_contrast(synthetic_rests(+0.01), n_boot=400)
    assert up["contrast"] > 0 and up["ci_low"] > 0 and moment_passes("off_org", up) and not moment_passes("def_org", up)
    down = tercile_contrast(synthetic_rests(-0.01), n_boot=400)
    assert down["ci_high"] < 0 and moment_passes("def_org", down) and not moment_passes("off_org", down)
    null = tercile_contrast(synthetic_rests(0.0), n_boot=400)
    assert null["ci_low"] < 0 < null["ci_high"] and not moment_passes("off_org", null) and not moment_passes("def_org", null)


# TEST: the bootstrap resamples MATCHES: with identical matches the interval has width 0; it is deterministic with the seed.
def test_bootstrap_resamples_whole_games():
    one = synthetic_rests(0.01, n_games=1, per_game=200)
    copies = pd.concat([one.assign(match_id=g) for g in range(5)], ignore_index=True)
    r = tercile_contrast(copies, n_boot=100)
    assert r["ci_high"] - r["ci_low"] == pytest.approx(0.0, abs=1e-10) and r["contrast"] == pytest.approx(r["ci_low"])
    data = synthetic_rests(0.002)
    assert tercile_contrast(data, n_boot=100) == tercile_contrast(data, n_boot=100)


# TEST: the VR of the rest is the mean of the frames of the moment at the START; those of another moment and rests without a moment do not enter.
def test_rest_level_value_uses_the_onset_moment():
    rest = pd.DataFrame({
        "match_id": [1, 1, 1], "player_id": [7, 7, 8], "start": [0, 100, 0], "end": [49, 149, 49],
        "moment_onset": ["def_org", None, "off_org"], "team": "home", "position_group": "centre_back",
    })  # fmt: skip
    scored = pd.DataFrame({
        "match_id": 1, "player_id": [7, 7, 7, 7, 8, 8], "frame": [0, 5, 45, 105, 10, 60],
        "moment": ["def_org", "def_org", "off_trans", "def_org", "off_org", "off_org"], "VR": [1.0, 2.0, 50.0, 9.0, -1.0, 99.0],
    })  # fmt: skip
    out = rest_level_value(rest, scored).set_index("player_id")
    assert out.loc[7, "vr"] == pytest.approx(1.5) and out.loc[7, "n_scored"] == 2
    assert out.loc[8, "vr"] == pytest.approx(-1.0) and len(out) == 2  # frame 60 is outside the rest


# TEST: the outcome is the maximum ball xT after the end of the rest, seen from the opponent when defending and from the own team when
#   attacking; the away team is rotated; a window with fewer than 50 frames is dropped.
def test_outcome_perspective_and_window():
    n = 300
    ball_x = np.zeros(n)
    ball_x[120] = 45.0  # near the +x goal (home attack)
    ball_x[130] = -45.0  # near the -x goal (away attack)
    frames = pd.DataFrame({"frame": np.arange(n), "period": 1, "ball_x": ball_x, "ball_y": 0.0})
    frames = pd.concat([frames.assign(team="home", sub_phase="create"), frames.assign(team="away", sub_phase="low_block")], ignore_index=True)
    rests = pd.DataFrame({
        "match_id": 1, "player_id": [1, 2, 3, 4], "start": [10, 10, 10, 200], "end": [99, 99, 99, 270],
        "team": ["home", "away", "home", "home"], "moment_onset": ["off_org", "def_org", "def_org", "off_org"], "vr": 0.0, "position_group": "centre_back",
    })  # fmt: skip
    xt = XThreat()
    out = outcomes(rests, frames, xt).set_index("player_id")
    near_plus, near_minus = float(xt.value(45.0, 0.0)), float(xt.value(45.0, 0.0))
    assert out.loc[1, "y"] == pytest.approx(near_plus)  # home attacking: its attack is +x
    assert out.loc[2, "y"] == pytest.approx(near_plus)  # away defending: the home attack
    assert out.loc[3, "y"] == pytest.approx(near_minus)  # home defending: the away attack (-x)
    assert 4 not in out.index  # 29 frames are left
    assert out.loc[1, "third"] == 1 and out.loc[1, "sub_phase"] == "create" and out.loc[2, "sub_phase"] == "low_block"
    quiet = outcomes(rests.assign(end=[135, 135, 135, 270]), frames, xt).set_index("player_id")  # the peaks were left behind
    assert quiet["y"].max() < near_plus

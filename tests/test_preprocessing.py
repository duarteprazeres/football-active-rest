"""Tests of speed/acceleration/confidence with synthetic series in which we KNOW the answer."""
import numpy as np
import pandas as pd
import pytest

from football_active_rest.config import FRAME_RATE_HZ, ROLE_TO_POSITION_GROUP
from football_active_rest.preprocessing import (
    add_kinematics,
    add_position_group,
    confidence_from_seconds,
    segment_bounds,
    speed_band,
    speed_kmh,
    unseen_run_seconds,
)

DT = 1 / FRAME_RATE_HZ


# FACTORY: one player, one period, given frames, position given by functions of t (seconds).
def _track(frames, fx, fy=lambda t: 0 * t, detected=None):
    frames = np.asarray(frames)
    t = (frames - frames[0]) * DT
    return pd.DataFrame(
        {
            "match_id": 1, "player_id": 7, "period": 1, "frame": frames,
            "x": fx(t).astype("float32"), "y": fy(t).astype("float32"),
            "is_detected": np.ones(len(frames), bool) if detected is None else detected,
        }
    )  # fmt: skip


# TEST: constant speed -> returns that speed at every frame (including at the ends); acceleration ≈ 0.
def test_constant_velocity():
    out = add_kinematics(_track(range(100), lambda t: 4.0 * t, lambda t: 3.0 * t))  # |v| = 5 m/s
    assert np.allclose(out["speed"], 5.0, atol=1e-3)
    assert np.allclose(out["vx"], 4.0, atol=1e-3) and np.allclose(out["vy"], 3.0, atol=1e-3)
    assert np.allclose(out["acc"], 0.0, atol=1e-2)
    assert out["valid"].all()


# TEST: pure acceleration x = ½·a·t² -> speed = a·t and acc = a (tangential, positive).
def test_pure_acceleration():
    a = 2.5
    out = add_kinematics(_track(range(100), lambda t: 0.5 * a * t**2))
    t = np.arange(100) * DT
    assert np.allclose(out["speed"], a * t, atol=1e-2)
    assert np.allclose(out["acc"][10:], a, atol=1e-2)  # in the first frames the speed is < 0.1 m/s and the magnitude is used


# TEST: when braking, the tangential acceleration is NEGATIVE.
def test_deceleration_is_negative():
    out = add_kinematics(_track(range(100), lambda t: 10 * t - 1.5 * t**2))  # v = 10 - 3t: stops at t = 3.33 s (frame 33)
    assert (out["acc"][:30] < 0).all() and np.allclose(out["acc"][:30], -3.0, atol=1e-2)


# TEST: abrupt stop (5 m/s -> standing): smooth (no overshoot) and the speed is never negative nor above 5 m/s.
def test_abrupt_stop_is_smooth():
    x = np.where(np.arange(100) < 50, 0.5 * np.arange(100), 25.0)  # 5 m/s until frame 50
    out = add_kinematics(_track(range(100), lambda t: x[(t / DT).round().astype(int)]))
    speed = out["speed"].to_numpy()
    assert speed.max() <= 5.0 + 1e-2 and speed.min() >= 0
    assert speed[20] == pytest.approx(5.0, abs=1e-2) and speed[80] == pytest.approx(0.0, abs=1e-2)
    assert (np.abs(np.diff(speed)) < 2.0).all()  # no abrupt jump: the window spreads the stop over ~1 s


# TEST: gap of 0.5 s (5 missing frames) with a position jump: we do NOT differentiate across it.
def test_gap_longer_than_threshold_is_not_bridged():
    frames = np.r_[np.arange(0, 40), np.arange(45, 100)]
    teleport = lambda t: np.where(t < 4.0, 0.0, 20.0)  # standing at 0 m and, after the gap, standing at 20 m
    out = add_kinematics(_track(frames, teleport))
    assert out["speed"].max() < 1e-3  # a 20 m jump in 0.5 s would give 40 m/s if we crossed the gap
    assert out["valid"].all()


# TEST: gap of 0.3 s (3 frames) is filled: the trajectory stays continuous and the speed correct.
def test_short_gap_is_interpolated():
    frames = np.r_[np.arange(0, 40), np.arange(43, 100)]  # frames 40..42 are missing (3 = 0.3 s): still the same segment
    out = add_kinematics(_track(frames, lambda t: 2.0 * t))
    assert np.allclose(out["speed"], 2.0, atol=1e-3)


# TEST: segment shorter than the window -> empty speed and `valid=False` (never an invented value).
def test_segment_shorter_than_window():
    frames = np.r_[np.arange(0, 60), np.arange(100, 105), np.arange(200, 260)]
    out = add_kinematics(_track(frames, lambda t: 1.0 * t))
    short = out[(out["frame"] >= 100) & (out["frame"] < 105)]
    assert short["speed"].isna().all() and not short["valid"].any()
    assert out.loc[out["frame"] < 60, "valid"].all()


# TEST: artefacts are flagged and NEVER altered: a 10 m jump in a single frame produces valid=False
#        (the speed goes above the limit; x and y stay equal to the input).
def test_artifacts_flagged_not_clipped():
    df = _track(range(100), lambda t: 0 * t)
    df.loc[50, "x"] = 10.0  # a single-position glitch
    out = add_kinematics(df)
    bad = ~out["valid"]
    assert bad.any() and out.loc[bad, "speed"].max() > 10.5 or out.loc[bad, "acc"].abs().max() > 8.0
    assert out.loc[48:52, "valid"].eq(False).any()
    assert (out["x"].to_numpy() == df["x"].to_numpy()).all()  # positions intact
    assert out.loc[10:30, "valid"].all()  # far from the glitch everything is valid


# TEST: the index and the order of the input rows (even shuffled) are preserved and players do not get mixed.
def test_row_order_and_players_are_independent():
    a = _track(range(60), lambda t: 2.0 * t)
    b = _track(range(60), lambda t: 0 * t).assign(player_id=8)
    df = pd.concat([a, b]).sample(frac=1, random_state=3)
    out = add_kinematics(df)
    assert (out.index == df.index).all()
    assert np.allclose(out.loc[out["player_id"] == 7, "speed"], 2.0, atol=1e-3)
    assert np.allclose(out.loc[out["player_id"] == 8, "speed"], 0.0, atol=1e-3)


# TEST: the same trajectory in two periods does not get mixed (the player "jumps" between periods).
def test_periods_are_separate_segments():
    p1 = _track(range(60), lambda t: 0 * t)
    p2 = _track(range(60, 120), lambda t: 0 * t + 30.0).assign(period=2)
    out = add_kinematics(pd.concat([p1, p2]))
    assert out["speed"].max() < 1e-3


# TEST: confidence: detected = 1; in an undetected period of 6 s all frames have exp(-6/τ), regardless of
#        whether they are at the start, middle or end (the duration of the period is what counts, not the position inside it).
def test_confidence_depends_on_unseen_run_length():
    detected = np.r_[np.ones(20, bool), np.zeros(60, bool), np.ones(20, bool)]
    out = add_kinematics(_track(range(100), lambda t: 0 * t, detected=detected), tau_s=3.0)
    assert (out.loc[:19, "conf"] == 1).all() and (out.loc[80:, "conf"] == 1).all()
    assert np.allclose(out.loc[20:79, "unseen_s"], 6.0)
    assert np.allclose(out.loc[20:79, "conf"], np.exp(-6.0 / 3.0), rtol=1e-5)  # the 1st and last frame of the period included
    short = np.r_[np.ones(20, bool), np.zeros(10, bool), np.ones(70, bool)]
    out = add_kinematics(_track(range(100), lambda t: 0 * t, detected=short), tau_s=3.0)
    assert np.allclose(out.loc[20:29, "conf"], np.exp(-1.0 / 3.0), rtol=1e-5)  # 1 s period: higher confidence


# TEST: duration of the undetected period: 0 where there is detection; counts missing frames inside the period; with no detection
#        at all, it is the whole segment.
def test_unseen_run_seconds():
    det = np.array([True, False, False, True, False, True])
    assert unseen_run_seconds(np.arange(6), det) == pytest.approx([0, 0.2, 0.2, 0, 0.1, 0])
    # missing frames (1-3) in the middle of the period count towards its length: 1,2,3,4 and 6 -> from 1 to 6 is 0.6 s
    assert unseen_run_seconds(np.array([0, 1, 2, 3, 4, 6, 7]), np.array([True, False, False, False, False, False, True]))[1:6] == pytest.approx([0.6] * 5)
    assert unseen_run_seconds(np.arange(10), np.zeros(10, bool)) == pytest.approx([1.0] * 10)
    assert (unseen_run_seconds(np.arange(4), np.ones(4, bool)) == 0).all()
    assert (confidence_from_seconds(np.array([0.0]), 3.0) == [1.0]).all()


# TEST: segmentation: cuts where more than 3 frames are missing; 3 missing (0.3 s) does not cut.
def test_segment_bounds():
    assert segment_bounds(np.array([0, 1, 2, 6, 7])) == [(0, 5)]  # 3 missing -> same segment
    assert segment_bounds(np.array([0, 1, 2, 7, 8])) == [(0, 3), (3, 5)]  # 4 missing -> cut
    assert segment_bounds(np.array([], dtype=int)) == []


# TEST: speed bands with the study limits (6 inclusive in rest).
def test_speed_bands():
    kmh = pd.Series([0, 6.0, 6.01, 15, 15.1, 20, 20.1, 25, 25.1, np.nan])
    band = speed_band(kmh / 3.6)
    assert band.tolist()[:9] == ["rest", "rest", "jog", "jog", "run", "run", "hsr", "hsr", "sprint"]
    assert pd.isna(band.iloc[9])


# TEST: position group: covers all roles, GK stays empty, unknown role raises an error.
def test_position_group():
    df = pd.DataFrame({"role": list(ROLE_TO_POSITION_GROUP)})
    out = add_position_group(df)
    assert out.loc[out["role"] == "GK", "position_group"].isna().all()
    assert out.loc[out["role"] == "LM", "position_group"].iloc[0] == "central_midfielder"
    assert out.loc[out["role"] == "RF", "position_group"].iloc[0] == "winger"
    assert out["position_group"].nunique() == 6
    with pytest.raises(ValueError, match="XX"):
        add_position_group(pd.DataFrame({"role": ["XX"]}))


# TEST: when braking to a stop, the acceleration is negative and is 0 (not positive) when the speed falls below 0.1 m/s.
def test_acceleration_has_no_sign_jump_at_stop():
    x = 12.5 - 0.5 * 4.0 * (5.0 - np.minimum(np.arange(120) * DT, 5.0)) ** 2  # stops at t = 5 s (frame 50), a = -4 m/s²
    out = add_kinematics(_track(range(120), lambda t: x[(t / DT).round().astype(int)]))
    braking = out.loc[(out["speed"] > 0.1) & (out.index < 50), "acc"]
    assert (braking < 0).all()
    assert (out.loc[out["speed"] <= 0.1, "acc"] == 0).all() and out["acc"].min() >= -4.5


# TEST: physical limits: 10.4 m/s is valid and 10.6 m/s is not; the value above the limit is not altered.
def test_speed_limit():
    ok = add_kinematics(_track(range(50), lambda t: 10.4 * t))
    bad = add_kinematics(_track(range(50), lambda t: 10.6 * t))
    assert ok["valid"].all() and not bad["valid"].any()
    assert np.allclose(bad["speed"], 10.6, atol=1e-3)


# TEST: acceleration limit (8 m/s²): constant braking of 7 m/s² is valid, of 9 m/s² is not (21 frames, |v| <= 9 m/s).
def test_acceleration_limit():
    for a, expected in ((7.0, True), (9.0, False)):
        out = add_kinematics(_track(range(21), lambda t: a * t - 0.5 * a * t**2))
        assert out["valid"].all() == expected, a


# TEST: CENTRIPETAL acceleration also counts for `valid`: a tight curve (r = 3 m at 6 m/s: 12 m/s²) is invalid
#        even with tangential acceleration ≈ 0; the same speed on a radius of 6 m (6 m/s²) is valid.
def test_centripetal_acceleration_invalidates():
    def circle(r, v=6.0, n=80):
        w = v / r
        return _track(range(n), lambda t: r * np.cos(w * t), lambda t: r * np.sin(w * t))

    tight, wide = add_kinematics(circle(3.0)).iloc[10:-10], add_kinematics(circle(6.0)).iloc[10:-10]
    assert np.allclose(tight["acc"], 0.0, atol=0.05) and not tight["valid"].any()
    assert wide["valid"].all()


# TEST: bands at the exact limits even with the speed stored as float32 (the 25 km/h case gave "sprint").
def test_speed_band_at_exact_limits_in_float32():
    for kmh, band in ((6.0, "rest"), (15.0, "jog"), (20.0, "run"), (25.0, "hsr")):
        f32 = pd.Series(np.array([kmh / 3.6], dtype="float32"))
        assert speed_band(f32).iloc[0] == band, kmh
        assert speed_kmh(f32).iloc[0] == kmh

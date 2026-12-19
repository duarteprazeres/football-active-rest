"""Tests of the physical profile per player: window eligibility, estimation with a known answer and reach functions."""
import numpy as np
import pandas as pd
import pytest

from football_active_rest.player_profile import (
    distance_after,
    eligible_frames,
    estimate_profiles,
    speed_after,
)

GROUPS = ["centre_back", "winger", "full_back"]


# FACTORY: frames of ONE continuous player (frames 0..n-1) with the given detection and validity flags.
def player_frames(n=40, player_id=7, match_id=1, period=1, detected=True, valid=True, frame0=0):
    return pd.DataFrame(
        {
            "match_id": match_id, "player_id": player_id, "period": period, "frame": np.arange(frame0, frame0 + n),
            "is_detected": np.full(n, detected) if np.isscalar(detected) else np.asarray(detected, dtype=bool),
            "valid": np.full(n, valid) if np.isscalar(valid) else np.asarray(valid, dtype=bool),
        }
    )  # fmt: skip


# FACTORY: synthetic player whose acceleration envelope is EXACTLY a(v) = a0 (1 - v/vmax).
# Discrete speeds at the middle of the bands (0.5; 1.5; ...; vmax; only 0.5% of the frames at vmax), acceleration = envelope * U(0,1) (70% of the frames) or
# braking -brake * U(0,1) (30%). Hence the 99.5th percentile of each band is 0.995 * envelope, and the recovered a0 must be
# 0.995 * a0 (the line anchored at v_max reaches it exactly, without the bias of the dispersion within the band).
def synth_player(player_id, group, a0, vmax, n=30000, seed=0, brake=5.0, detected=True, frame0=0):
    rng = np.random.default_rng(seed)
    levels = np.arange(0.5, vmax + 1e-9, 1.0)
    prob = np.full(len(levels), 0.995 / (len(levels) - 1))
    prob[-1] = 0.005  # the highest level (v_max) has only 0.5% of the frames: P99.9 catches it, P99 does not
    v = rng.choice(levels, n, p=prob)
    u = rng.uniform(0, 1, n)
    positive = rng.uniform(0, 1, n) < 0.7
    acc = np.where(positive, a0 * (1 - v / vmax) * u, -brake * u)
    df = player_frames(n=n, player_id=player_id, detected=detected, frame0=frame0)
    df["speed"] = v.astype("float32")
    df["acc"] = acc.astype("float32")
    df["position_group"] = pd.Categorical([group] * n, categories=GROUPS)
    return df


# --- eligibility -------------------------------------------------------------------------------------------------


# TEST: with everything detected, the first 5 and the last 5 frames are left out (the 11-frame window does not fit).
def test_edges_are_not_eligible():
    ok = eligible_frames(player_frames(40)).to_numpy()
    assert list(np.flatnonzero(ok)) == list(range(5, 35))


# TEST: a detected frame with an extrapolated neighbour is NOT eligible (the case in which `unseen_s == 0` is misleading: frame 17 was
# detected but its window 12..22 includes 20, extrapolated).
def test_detected_frame_next_to_extrapolated_neighbour_is_excluded():
    detected = np.ones(40, dtype=bool)
    detected[20] = False
    ok = eligible_frames(player_frames(40, detected=detected)).to_numpy()
    assert detected[17] and not ok[17]
    assert not ok[15:26].any()
    assert ok[5:15].all() and ok[26:35].all()


# TEST: an invalid speed excludes only the frame itself; the neighbours stay eligible.
def test_invalid_speed_excludes_only_that_frame():
    valid = np.ones(40, dtype=bool)
    valid[20] = False
    ok = eligible_frames(player_frames(40, valid=valid)).to_numpy()
    assert not ok[20] and ok[19] and ok[21]


# TEST (property): against a naive implementation, across several matches, players and periods, with frame gaps,
# random extrapolated frames and invalid speeds, and with the rows in shuffled order.
def test_eligibility_matches_naive_implementation():
    rng = np.random.default_rng(3)
    parts = []
    for match in (1, 2):
        for player in (10, 11):
            for period in (1, 2):
                n = 120
                df = player_frames(n, player_id=player, match_id=match, period=period)
                df["is_detected"] = rng.uniform(size=n) > 0.15
                df["valid"] = rng.uniform(size=n) > 0.05
                parts.append(df[rng.uniform(size=n) > 0.03])  # gaps of frames
    frames = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=5)  # shuffled order
    got = eligible_frames(frames)

    info = {(r.match_id, r.player_id, r.period, r.frame): (r.is_detected, r.valid) for r in frames.itertuples()}
    expected = []
    for r in frames.itertuples():
        window = [info.get((r.match_id, r.player_id, r.period, r.frame + k)) for k in range(-5, 6)]
        expected.append(all(w is not None and w[0] for w in window) and r.valid)
    assert got.to_numpy().tolist() == expected
    assert got.index.equals(frames.index)  # same index and order
    assert 0 < sum(expected) < len(expected)  # the test is not trivial


# TEST: windows that cross the boundary between two players, two periods or two matches are never eligible, even
# when the frame numbers are consecutive and everything is detected (only the comparison of the groups prevents it).
@pytest.mark.parametrize("field", ["player_id", "period", "match_id"])
def test_windows_do_not_cross_groups(field):
    a = player_frames(40, frame0=0)
    b = player_frames(40, frame0=40)  # continues exactly where A ends
    b[field] = b[field] + 1
    ok = eligible_frames(pd.concat([a, b], ignore_index=True)).to_numpy()
    assert not ok[35:45].any()  # windows that touch both sides
    assert ok[5:35].all() and ok[45:75].all()


# TEST: missing columns -> clear error.
def test_eligible_frames_requires_columns():
    with pytest.raises(ValueError, match="lacks columns"):
        eligible_frames(player_frames(20).drop(columns=["valid"]))


# --- estimation with a known answer ---------------------------------------------------------------------------------


# TEST: three players, each in their own position, recover v_max, a0 (0.995 * true) and the braking.
def test_known_profiles_are_recovered():
    truth = {1: ("winger", 6.0, 8.5), 2: ("centre_back", 5.0, 7.5), 3: ("full_back", 5.5, 6.5)}
    frames = pd.concat([synth_player(pid, g, a0, vmax, seed=pid, frame0=pid * 100000) for pid, (g, a0, vmax) in truth.items()], ignore_index=True)
    prof = estimate_profiles(frames).set_index("player_id")
    for pid, (g, a0, vmax) in truth.items():
        row = prof.loc[pid]
        assert row["v_max"] == pytest.approx(vmax, rel=0.01)
        assert row["a0"] == pytest.approx(0.995 * a0, rel=0.03)
        assert row["d_max"] == pytest.approx(0.995 * 5.0, rel=0.03)
        assert not row["shrunk"]
    # the fastest has the highest a0 and v_max: the order among players is preserved
    assert prof.loc[1, "v_max"] > prof.loc[2, "v_max"] > prof.loc[3, "v_max"]
    assert prof.loc[1, "a0"] > prof.loc[3, "a0"]


# TEST: extrapolated frames never enter, however large the accelerations they show.
def test_extrapolated_frames_are_ignored():
    base = synth_player(1, "centre_back", 5.0, 7.5, seed=1)
    junk = synth_player(1, "centre_back", 5.0, 7.5, n=20000, seed=2, detected=False, frame0=500000)
    junk["acc"] = 7.9  # huge acceleration in all the extrapolated frames
    junk["speed"] = np.float32(3.5)
    same = estimate_profiles(base)
    mixed = estimate_profiles(pd.concat([base, junk], ignore_index=True))
    assert mixed.loc[0, "a0"] == pytest.approx(same.loc[0, "a0"], rel=1e-9)
    assert mixed.loc[0, "v_max"] == pytest.approx(same.loc[0, "v_max"], rel=1e-9)


# TEST: the braking capacity ignores the slow frames (< 1 m/s): stopping from walking gives huge decelerations that do not
# measure the braking capacity of a player at speed.
def test_braking_ignores_slow_frames():
    frames = synth_player(1, "centre_back", 5.0, 7.5, seed=1)
    slow = frames["speed"] < 1.0
    assert slow.sum() > 1000
    frames.loc[slow, "acc"] = np.float32(-7.9)
    assert estimate_profiles(frames).loc[0, "d_max"] == pytest.approx(0.995 * 5.0, rel=0.03)


# TEST: goalkeepers (no position group) are left out.
def test_goalkeepers_are_excluded():
    gk = synth_player(9, "centre_back", 5.0, 7.5, seed=9)
    gk["position_group"] = pd.Categorical([None] * len(gk), categories=GROUPS)
    field = synth_player(1, "centre_back", 5.0, 7.5, seed=1, frame0=500000)
    assert estimate_profiles(pd.concat([gk, field], ignore_index=True))["player_id"].tolist() == [1]


# TEST: whoever has few eligible frames uses the position profile (median of the solid players).
def test_player_with_few_frames_gets_the_position_prior():
    solid = [synth_player(i, "centre_back", a0, vmax, seed=i, frame0=i * 100000) for i, (a0, vmax) in enumerate([(5.0, 6.5), (5.5, 7.5), (6.0, 8.5)], start=1)]
    short = synth_player(4, "centre_back", 9.0, 8.5, n=300, seed=4, frame0=900000)  # "liar" profile: only 300 frames
    prof = estimate_profiles(pd.concat([*solid, short], ignore_index=True)).set_index("player_id")
    assert prof.loc[4, "shrunk"] and prof.loc[4, "weight"] == 0.0
    solid_raw = prof.loc[[1, 2, 3]]
    assert prof.loc[4, "v_max"] == pytest.approx(solid_raw["v_max_raw"].median())
    assert prof.loc[4, "a0"] == pytest.approx(solid_raw["a0_raw"].median())


# TEST: the floor per position: a player with a low v_max just out of habit rises to the 25th percentile of their position.
def test_vmax_floor_lifts_a_low_observed_speed():
    frames = pd.concat(
        [synth_player(i, "centre_back", 5.0, 8.5, seed=i, frame0=i * 100000) for i in (1, 2, 3)]
        + [synth_player(4, "centre_back", 5.0, 6.5, seed=4, frame0=400000)],
        ignore_index=True,
    )
    prof = estimate_profiles(frames).set_index("player_id")
    assert prof.loc[4, "v_max_raw"] == pytest.approx(6.5, rel=0.01)
    assert prof.loc[4, "v_max"] > prof.loc[4, "v_max_raw"] + 0.5  # floor = 25th percentile of [6.5; 8.5; 8.5; 8.5] = 6.5 + 0.75 * 2 = 8.0
    assert prof.loc[4, "v_max"] == pytest.approx(8.0, rel=0.01)
    assert prof.loc[1, "v_max"] == pytest.approx(8.5, rel=0.01)  # the others are not touched


# TEST: `eligible=True` gives the same result as letting the function filter (it allows processing match by match).
def test_pre_filtered_input_gives_the_same_profiles():
    frames = synth_player(1, "centre_back", 5.0, 7.5, seed=1)
    a = estimate_profiles(frames)
    b = estimate_profiles(frames.loc[eligible_frames(frames).to_numpy()], eligible=True)
    pd.testing.assert_frame_equal(a, b)


# TEST: with no player with enough frames there is no possible prior: clear error.
def test_no_solid_player_raises():
    with pytest.raises(ValueError, match="eligible frames"):
        estimate_profiles(synth_player(1, "centre_back", 5.0, 7.5, n=300))


# --- straight-line reach -----------------------------------------------------------------------------------------


# TEST: values of the closed expression: a0 = 6, v_max = 8.5, from rest. Without reaction time, 6.43 m/s and 7.89 m at 2 s;
# with 0.25 s, t_effective = 1.75 s, 6.03 m/s and 6.33 m. Slow player (a0 = 5, v_max = 7.5): 5.52 m/s and 6.72 m.
def test_known_reach_values():
    assert speed_after(2.0, 0.0, 6.0, 8.5) == pytest.approx(6.428, abs=0.002)
    assert distance_after(2.0, 0.0, 6.0, 8.5) == pytest.approx(7.893, abs=0.002)
    assert speed_after(2.0, 0.0, 6.0, 8.5, reaction_time=0.25) == pytest.approx(6.029, abs=0.002)
    assert distance_after(2.0, 0.0, 6.0, 8.5, reaction_time=0.25) == pytest.approx(6.334, abs=0.002)
    assert speed_after(2.0, 0.0, 5.0, 7.5) == pytest.approx(5.523, abs=0.002)
    assert distance_after(2.0, 0.0, 5.0, 7.5) == pytest.approx(6.715, abs=0.002)


# TEST: the distance is the integral of the speed (fine numerical integration), with and without reaction time and with initial speed.
@pytest.mark.parametrize("v0,react", [(0.0, 0.0), (0.0, 0.3), (3.0, 0.0), (2.0, 0.25)])
def test_distance_is_the_integral_of_speed(v0, react):
    t = np.linspace(0, 3.0, 30001)
    v = speed_after(t, v0, 5.5, 8.0, reaction_time=react)
    numeric = float(np.sum((v[1:] + v[:-1]) / 2 * np.diff(t)))
    assert distance_after(3.0, v0, 5.5, 8.0, reaction_time=react) == pytest.approx(numeric, rel=1e-4)


# TEST: without acceleration, or already at top speed, the speed is kept; during the reaction time there is no start.
def test_no_acceleration_cases():
    assert speed_after(2.0, 3.0, 0.0, 8.0) == pytest.approx(3.0)
    assert distance_after(2.0, 3.0, 0.0, 8.0) == pytest.approx(6.0)
    assert speed_after(2.0, 8.0, 6.0, 8.0) == pytest.approx(8.0)
    assert distance_after(2.0, 8.0, 6.0, 8.0) == pytest.approx(16.0)
    assert speed_after(2.0, 9.0, 6.0, 8.0) == pytest.approx(9.0)  # faster than the estimated v_max: does not decelerate
    assert distance_after(2.0, 9.0, 6.0, 8.0) == pytest.approx(18.0)
    assert speed_after(0.2, 0.0, 6.0, 8.5, reaction_time=0.25) == 0.0
    assert distance_after(0.2, 1.0, 6.0, 8.5, reaction_time=0.25) == pytest.approx(0.2)


# TEST: the speed never exceeds v_max and more acceleration, more top speed and less reaction reach further.
def test_reach_is_monotone_and_capped():
    t = np.linspace(0, 6.0, 61)
    assert float(speed_after(t, 0.0, 6.0, 8.5).max()) <= 8.5
    base = distance_after(2.0, 0.0, 5.0, 8.0)
    assert distance_after(2.0, 0.0, 6.0, 8.0) > base
    assert distance_after(2.0, 0.0, 5.0, 9.0) > base
    assert distance_after(2.0, 0.0, 5.0, 8.0, reaction_time=0.3) < base


# TEST: they accept arrays (several players at once) and give the same as the scalar calculation.
def test_vectorised_reach():
    a0 = np.array([5.0, 6.0, 7.0])
    vmax = np.array([7.5, 8.5, 9.0])
    got = distance_after(2.0, 0.0, a0, vmax)
    assert got.shape == (3,)
    for i in range(3):
        assert got[i] == pytest.approx(float(distance_after(2.0, 0.0, a0[i], vmax[i])))

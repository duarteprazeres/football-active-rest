"""Tests of the value-model geometry: arrival times, frame state, pitch control, offside and local pressure."""
import numpy as np
import pandas as pd
import pytest

from football_active_rest.geometry import (
    FrameBuilder,
    FrameState,
    PitchControl,
    arrival_times,
    last_outfield_x,
    local_pressure,
    marking_assignment,
    offside_line,
    own_defensive_line,
    time_to_cover,
    time_to_reach,
)
from football_active_rest.player_profile import distance_after


# FACTORY: synthetic state. `own` and `opp` are lists of (x, y) or (x, y, vx, vy); `gk_own`/`gk_opp` mark goalkeepers by index.
def make_state(own, opp, ball=(0.0, 0.0), carrier=-1, v_max=8.0, a0=5.5, gk_opp=(), gk_own=()):
    pts = [(p, True, i in gk_own) for i, p in enumerate(own)] + [(p, False, i in gk_opp) for i, p in enumerate(opp)]
    n = len(pts)
    arr = lambda k: np.array([(list(p) + [0.0, 0.0])[k] for p, _, _ in pts], dtype=float)
    return FrameState(
        pid=np.arange(n), own=np.array([o for _, o, _ in pts]), is_gk=np.array([g for _, _, g in pts]),
        x=arr(0), y=arr(1), vx=arr(2), vy=arr(3), v_max=np.full(n, v_max), a0=np.full(n, a0), d_max=np.full(n, 4.3),
        conf=np.ones(n), role=np.array(["CB"] * n, dtype=object), group=np.array(["centre_back"] * n, dtype=object),
        ball_x=ball[0], ball_y=ball[1], carrier=carrier, possession_own=None, length=105.0, width=68.0, frame=1,
    )  # fmt: skip


# --- arrival times -------------------------------------------------------------------------------------------------


# TEST: `time_to_cover` is the exact inverse of `distance_after` from rest, for several profiles and times.
@pytest.mark.parametrize("a0,vmax", [(5.0, 7.5), (6.0, 8.5), (4.0, 7.0)])
def test_time_to_cover_inverts_distance_after(a0, vmax):
    t = np.array([0.2, 0.5, 1.0, 2.0, 4.0, 8.0])
    d = distance_after(t, 0.0, a0, vmax)
    assert time_to_cover(d, a0, vmax) == pytest.approx(t, rel=1e-3)


# TEST: distance 0 -> time 0; more distance, more time; faster arrives sooner; huge distances do not blow up.
def test_time_to_cover_basic_properties():
    assert time_to_cover(0.0, 5.0, 8.0) == 0.0
    d = np.linspace(0, 60, 50)
    t = time_to_cover(d, 5.5, 8.0)
    assert np.all(np.diff(t) > 0)
    assert time_to_cover(30.0, 6.0, 9.0) < time_to_cover(30.0, 5.0, 7.5)
    assert np.isfinite(time_to_cover(5000.0, 5.0, 8.0))


# TEST: with no initial speed, `time_to_reach` is `time_to_cover`; it is continuous at v_par = 0; whoever runs towards it arrives sooner and whoever
# moves away arrives later, the higher the speed.
def test_time_to_reach_basics():
    assert time_to_reach(20.0, 0.0, 5.5, 8.0, 4.3) == pytest.approx(time_to_cover(20.0, 5.5, 8.0))
    assert time_to_reach(20.0, 1e-9, 5.5, 8.0, 4.3) == pytest.approx(time_to_reach(20.0, -1e-9, 5.5, 8.0, 4.3), abs=1e-6)
    toward = [time_to_reach(20.0, v, 5.5, 8.0, 4.3) for v in (0.0, 2.0, 4.0, 6.0, 7.9)]
    away = [time_to_reach(20.0, -v, 5.5, 8.0, 4.3) for v in (0.0, 2.0, 4.0, 6.0)]
    assert all(a > b for a, b in zip(toward, toward[1:])) and all(a < b for a, b in zip(away, away[1:]))
    assert time_to_reach(0.0, -5.0, 5.5, 8.0, 4.3) == 0.0  # already there


# TEST: going towards it, against a numerical simulation of dv/dt = a0 (1 - v/vmax) from the initial speed.
@pytest.mark.parametrize("v0", [1.0, 3.0, 5.5])
def test_time_to_reach_matches_numerical_simulation(v0):
    a0, vm, target = 5.5, 8.0, 25.0
    dt, v, x, t = 1e-4, v0, 0.0, 0.0
    while x < target:
        v += a0 * (1 - v / vm) * dt
        x += v * dt
        t += dt
    assert time_to_reach(target, v0, a0, vm, 4.3) == pytest.approx(t, abs=2e-3)


# TEST: going away it brakes first: time = |v|/d_max + time from rest for the distance plus v²/(2 d_max).
# A player who brakes better (larger d_max) arrives sooner.
def test_time_to_reach_braking_uses_d_max():
    v, dm = 4.0, 4.0
    expected = v / dm + time_to_cover(20.0 + v**2 / (2 * dm), 5.5, 8.0)
    assert time_to_reach(20.0, -v, 5.5, 8.0, dm) == pytest.approx(expected)
    assert time_to_reach(20.0, -v, 5.5, 8.0, 6.0) < time_to_reach(20.0, -v, 5.5, 8.0, 3.0)


# TEST: in the arrival time of a player, whoever runs away from the point arrives later than one standing still, and the braking of the
# own profile counts; `moved` with a velocity now changes the time (the opportunity-cost model depends on this).
def test_arrival_time_penalises_running_away_and_uses_braking():
    still = make_state([(0, 0)], [])
    away = make_state([(0, 0, -6.0, 0.0)], [])
    toward = make_state([(0, 0, 6.0, 0.0)], [])
    t = lambda st: float(arrival_times(st, [20.0], [0.0])[0, 0])
    assert t(toward) < t(still) < t(away)
    strong = make_state([(0, 0, -6.0, 0.0)], [])
    strong.d_max[:] = 7.0
    assert t(strong) < t(away)
    assert t(still.moved(0, 0.0, 0.0, -6.0, 0.0)) == pytest.approx(t(away))


# TEST: the arrival time includes the reaction and grows with distance; a player already running towards the point arrives sooner.
def test_arrival_times_include_reaction_and_velocity():
    s = make_state([(0, 0), (0, 0, 6.0, 0.0)], [])
    t = arrival_times(s, [10.0], [0.0])
    assert t[0, 0] > 0.25  # reaction + run
    assert t[1, 0] < t[0, 0]  # the second one is already going at 6 m/s towards the point


# --- state: perspective --------------------------------------------------------------------------------------------


# TEST: `flipped` is an involution, swaps `own` and possession, and rotates ball and velocities.
def test_flipped_is_an_involution():
    s = make_state([(10, 5, 1.0, 2.0)], [(-20, -3)], ball=(4.0, -2.0), carrier=0)
    s.possession_own = True
    f = s.flipped()
    assert f.x[0] == -10 and f.y[0] == -5 and f.vx[0] == -1.0 and f.vy[0] == -2.0
    assert f.ball_x == -4.0 and f.ball_y == 2.0
    assert not f.own[0] and f.own[1] and f.possession_own is False
    g = f.flipped()
    for k in ("x", "y", "vx", "vy", "own"):
        np.testing.assert_array_equal(getattr(g, k), getattr(s, k))
    assert g.possession_own is True and g.carrier == 0


# TEST: `moved` changes only the kinematics of the given player and does not touch the original.
def test_moved_changes_only_that_player():
    s = make_state([(0, 0), (5, 5)], [(20, 0)])
    m = s.moved(1, 9.0, -3.0, 2.0, 1.0)
    assert (m.x[1], m.y[1], m.vx[1], m.vy[1]) == (9.0, -3.0, 2.0, 1.0)
    assert m.x[0] == s.x[0] and m.x[2] == s.x[2]
    assert s.x[1] == 5 and s.y[1] == 5


# TEST: `without` removes players and reindexes the carrier.
def test_without_reindexes_carrier():
    s = make_state([(0, 0), (5, 5), (8, 8)], [(20, 0)], carrier=2)
    w = s.without([0])
    assert w.n == 3 and w.carrier == 1 and w.x[w.carrier] == 8
    assert s.without([2]).carrier == -1


# --- FrameBuilder ----------------------------------------------------------------------------------------------------


def builder_frames():
    rows = []
    # frame 10: home A (x=30, y=5; extrapolated, conf 0.2, speed to be ignored), B (x=-10); away C (x=20), GK D (x=-45)
    for pid, team, role, group, x, y, vx, conf in [
        (1, "home", "CF", "centre_forward", 30.0, 5.0, 4.0, 0.2),
        (2, "home", "CB", "centre_back", -10.0, 0.0, 1.0, 1.0),
        (3, "away", "CB", "centre_back", 20.0, -2.0, -1.0, 1.0),
        (4, "away", "GK", None, 45.0, 0.0, 0.0, 1.0),
    ]:
        rows.append(dict(match_id=1, frame=10, player_id=pid, team=team, role=role, position_group=group, x=x, y=y, vx=vx, vy=0.0, conf=conf,
                         ball_x=28.0, ball_y=4.0, possession_team="home", moment="off_org"))  # fmt: skip
    df = pd.DataFrame(rows)
    df["team"] = pd.Categorical(df["team"], categories=["home", "away"])
    df["possession_team"] = pd.Categorical(df["possession_team"], categories=["home", "away"])
    df["position_group"] = pd.Categorical(df["position_group"], categories=["centre_back", "centre_forward"])
    return df


# TEST: the home team keeps the coordinates, the away team sees everything rotated 180° (and the ball too); `own` marks the team of interest.
def test_builder_perspective():
    b = FrameBuilder(builder_frames(), None, 105.0, 68.0)
    home = b.state(10, "home")
    away = b.state(10, "away")
    assert home.x[home.index_of(1)] == 30.0 and home.ball_x == 28.0
    assert away.x[away.index_of(1)] == -30.0 and away.y[away.index_of(1)] == -5.0 and away.ball_x == -28.0
    assert home.own[home.index_of(1)] and not home.own[home.index_of(3)]
    assert away.own[away.index_of(3)] and not away.own[away.index_of(1)]


# TEST: the speed of a player with `conf < 0.5` becomes 0 (it is not a measurement); with high conf it is kept (and rotated).
def test_builder_zeroes_velocity_of_low_confidence():
    b = FrameBuilder(builder_frames(), None, 105.0, 68.0)
    home = b.state(10, "home")
    assert home.vx[home.index_of(1)] == 0.0
    assert home.vx[home.index_of(2)] == 1.0
    assert b.state(10, "away").vx[b.state(10, "away").index_of(2)] == -1.0


# TEST: the carrier is the player of the team in possession closest to the ball, and possession comes in the right perspective.
def test_builder_carrier_and_possession():
    b = FrameBuilder(builder_frames(), None, 105.0, 68.0)
    home, away = b.state(10, "home"), b.state(10, "away")
    assert home.pid[home.carrier] == 1 and home.possession_own is True
    assert away.pid[away.carrier] == 1 and away.possession_own is False


# TEST: the goalkeeper has the fixed values; the others use the profile; without a profile, also the fixed values.
def test_builder_profiles_and_goalkeepers():
    prof = pd.DataFrame({"player_id": [1, 2], "v_max": [9.0, 7.0], "a0": [6.0, 5.0], "d_max": [4.5, 4.0]})
    s = FrameBuilder(builder_frames(), prof, 105.0, 68.0).state(10, "home")
    assert s.v_max[s.index_of(1)] == 9.0 and s.a0[s.index_of(2)] == 5.0
    assert s.is_gk[s.index_of(4)] and s.v_max[s.index_of(4)] == 7.0  # GK: fixed value
    assert s.v_max[s.index_of(3)] == 7.0 or s.v_max[s.index_of(3)] > 0  # without a profile: fixed value, never NaN


# TEST: non-existent frame -> clear error; several matches -> error.
def test_builder_errors():
    b = FrameBuilder(builder_frames(), None, 105.0, 68.0)
    with pytest.raises(KeyError):
        b.state(11, "home")
    df = builder_frames()
    df.loc[0, "match_id"] = 2
    with pytest.raises(ValueError, match="single match"):
        FrameBuilder(df, None)


# --- offside ---------------------------------------------------------------------------------------------------------


# TEST: the offside line is the 2nd deepest opponent, with the goalkeeper; the "last outfield defender" does not count him.
def test_offside_line_second_last_including_goalkeeper():
    s = make_state([(0, 0)], [(10, 0), (25, 5), (40, -5), (50, 0)], gk_opp=(3,))
    assert offside_line(s) == 40.0  # GK at 50, 2nd deepest = 40
    assert last_outfield_x(s, own=False) == 40.0  # last outfield defender (without GK)
    # advanced GK: the 2nd with GK is the last outfield player; the "outfield" one is still the deepest of the outfield players
    s2 = make_state([(0, 0)], [(10, 0), (25, 5), (40, -5), (30, 0)], gk_opp=(3,))
    assert offside_line(s2) == 30.0 and last_outfield_x(s2, own=False) == 40.0


# TEST: the own defensive line is the 2nd deepest (goalkeeper included) and the own last outfield defender is the deepest.
def test_own_defensive_line():
    s = make_state([(-50, 0), (-30, 4), (-20, -4), (0, 0)], [(10, 0)], gk_own=(0,))
    assert own_defensive_line(s) == -30.0
    assert last_outfield_x(s, own=True) == -30.0


# --- pitch control -----------------------------------------------------------------------------------------------------


# TEST: two against two mirrored in x: the control at (x, y) plus the control at (-x, y) gives 1 over the whole grid, and the
# control is always between 0 and 1. (The grid has no cell at x = 0, so the middle line is not tested directly.)
def test_pitch_control_is_symmetric():
    s = make_state([(-10, 5), (-10, -5)], [(10, 5), (10, -5)])
    pc = PitchControl(s)
    c = pc.control().reshape(pc.grid_shape)
    assert c.min() >= 0 and c.max() <= 1
    np.testing.assert_allclose(c + c[::-1, :], 1.0, atol=1e-9)


# TEST: next to a player the control belongs to his team.
def test_pitch_control_near_a_player():
    s = make_state([(-20, 0)], [(20, 0)])
    pc = PitchControl(s)
    c = pc.control()
    near_own = np.argmin(np.hypot(pc.cx + 20, pc.cy))
    near_opp = np.argmin(np.hypot(pc.cx - 20, pc.cy))
    assert c[near_own] > 0.9 and c[near_opp] < 0.1


# TEST (the central rule): removing a player by subtraction gives the same as recomputing the pitch control without him,
# be it from the `own` team or the opposing one.
@pytest.mark.parametrize("drop", [0, 1, 3])
def test_removing_a_player_by_subtraction_equals_recomputing(drop):
    s = make_state([(-15, 4), (-5, -8), (12, 0, 2.0, 1.0)], [(8, 6), (20, -10, -1.0, 0.0), (30, 3)])
    full = PitchControl(s)
    fast = full.control(drop=[drop])
    slow = PitchControl(s.without([drop])).control()
    np.testing.assert_allclose(fast, slow, atol=1e-9)
    assert not np.allclose(fast, full.control())  # the removed player really made a difference


# TEST: removing a teammate never increases the control of the team; removing an opponent never decreases it.
def test_removal_direction():
    s = make_state([(-5, 0), (10, 5)], [(5, -5), (15, 0)])
    pc = PitchControl(s)
    base = pc.control()
    assert np.all(pc.control(drop=[0]) <= base + 1e-12)
    assert np.all(pc.control(drop=[2]) >= base - 1e-12)


# --- local pressure ---------------------------------------------------------------------------------------------------


# TEST: pressure in (0, 1]; a closer opponent, or one running towards the player, gives more pressure.
def test_local_pressure_monotone():
    far = make_state([(0, 0)], [(15, 0)])
    near = make_state([(0, 0)], [(3, 0)])
    onto = make_state([(0, 0)], [(15, 0, -6.0, 0.0)])  # comes running towards the player
    away = make_state([(0, 0)], [(15, 0, 6.0, 0.0)])  # moves away
    p = lambda s: local_pressure(s, 0)
    assert 0 < p(far) < p(near) <= 1
    assert p(onto) > p(far) > p(away)


# TEST: the pressure is that of the FASTEST opponent to arrive: adding a distant opponent does not change it, and the closest one rules.
def test_local_pressure_is_set_by_the_nearest_opponent():
    one = make_state([(0, 0)], [(3, 0)])
    two = make_state([(0, 0)], [(3, 0), (40, 25)])
    swapped = make_state([(0, 0)], [(40, 25), (3, 0)])
    assert local_pressure(two, 0) == pytest.approx(local_pressure(one, 0))
    assert local_pressure(swapped, 0) == pytest.approx(local_pressure(one, 0))
    assert local_pressure(two, 0) > local_pressure(make_state([(0, 0)], [(40, 25)]), 0) + 0.2


# TEST: a faster opponent (better profile) presses more than a slow one at the same distance.
def test_local_pressure_uses_the_opponent_profile():
    s = make_state([(0, 0)], [(8, 0), (-30, 0)])
    slow = s.moved(1, -30, 0)
    fast = make_state([(0, 0)], [(8, 0)], v_max=9.5, a0=7.0)
    slow_opp = make_state([(0, 0)], [(8, 0)], v_max=6.5, a0=4.0)
    assert local_pressure(fast, 0) > local_pressure(slow_opp, 0)
    assert slow.n == 3


# --- marking assignment -------------------------------------------------------------------------------------------------


# TEST: each attacker gets the closest opponent when that is consistent; each defender marks only one.
def test_marking_assignment_nearest():
    s = make_state([(0, 10), (0, 0), (0, -10)], [(2, -10), (2, 10), (2, 0)])
    a = marking_assignment(s)
    assert a[0] == 4 and a[1] == 5 and a[2] == 3  # indices: attackers 0-2, defenders 3-5
    assert len(set(a[:3])) == 3
    assert np.all(a[3:] == -1)


# TEST: the global assignment resolves the conflict where the "closest" of two attackers is the same defender.
def test_marking_assignment_resolves_conflicts():
    s = make_state([(0, 0), (0, 3)], [(0, 1), (0, 20)])
    a = marking_assignment(s)
    assert a[0] != a[1] and set(a[:2]) == {2, 3}

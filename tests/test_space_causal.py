"""The past-only state, the ball transition, the "ball" value and the replanning without seeing the future."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from football_active_rest.geometry import FrameBuilder
from football_active_rest.passing import XThreat
from football_active_rest.space_causal import (
    BallTransition,
    causal_confidence,
    causal_estimators,
    causal_frames,
    causal_velocity,
    transition_loglik,
)
from football_active_rest.space_mpc import MPCConfig, RealWorld, lookahead_paths, replan, replan_many
from football_active_rest.space_value import SpaceWorld, ThreatGrid, candidate_paths
from test_phase3 import synthetic_match


def track(n=40, slope=2.0):
    t = np.arange(n) * 0.1
    return pd.DataFrame({"player_id": 1, "period": 1, "frame": np.arange(n), "x": slope * t, "y": -slope * t, "is_detected": True, "role": "CB"})


@pytest.mark.parametrize("window,order", causal_estimators())
def test_causal_velocity_is_exact_on_a_straight_line_and_ignores_the_future(window, order):
    f = track()
    vx, vy = causal_velocity(f, window, order)
    assert vx[0] == 0 and np.allclose(vx[1:], 2.0) and np.allclose(vy[1:], -2.0)
    g = f.copy()
    g.loc[g["frame"] > 20, ["x", "y"]] = 99.0
    assert np.array_equal(causal_velocity(g, window, order)[0][:21], vx[:21])


def test_causal_velocity_restarts_after_a_gap():
    f = track()
    f = f[(f["frame"] < 10) | (f["frame"] > 14)].reset_index(drop=True)
    vx, _ = causal_velocity(f, 7, 1)
    first = int(np.flatnonzero(f["frame"] == 15)[0])
    assert vx[first] == 0 and vx[first + 1] == pytest.approx(2.0)


def test_causal_confidence_counts_only_the_time_already_unseen():
    f = track(30)
    f.loc[(f["frame"] >= 5) & (f["frame"] < 25), "is_detected"] = False
    conf = causal_confidence(f, tau_s=1.0)
    assert conf[4] == 1.0 and conf[5] == pytest.approx(np.exp(-0.1)) and conf[14] == pytest.approx(np.exp(-1.0)) and conf[25] == 1.0


def pairs_towards(dx, n=400, seed=0):
    rng = np.random.default_rng(seed)
    start = np.column_stack([rng.uniform(-40, 40, n), rng.uniform(-30, 30, n)])
    end = start + np.column_stack([np.full(n, dx), np.sign(start[:, 1]) * -4.0]) + rng.normal(0, 1.0, (n, 2))
    return np.column_stack([start, end])


def test_ball_transition_is_a_mirrored_probability_that_beats_a_blurred_one():
    grid = ThreatGrid(105.0, 68.0, XThreat())
    model = BallTransition.fit(pairs_towards(-8.0), 1, 1, 2.0)
    up = model.density(0.0, 10.0, grid.cx, grid.cy)
    assert up.sum() == pytest.approx(1.0) and np.all(up > 0)
    assert np.allclose(up, model.density(0.0, -10.0, grid.cx, -grid.cy))  # mirror in y (the cell grid is not symmetric)
    assert (up * grid.cx).sum() < -5.0 and (up * grid.cy).sum() < 10.0
    test = pairs_towards(-8.0, seed=1)
    wide = BallTransition.fit(pairs_towards(-8.0), 1, 1, 8.0)
    assert transition_loglik(model, test, grid.cx, grid.cy).mean() > transition_loglik(wide, test, grid.cx, grid.cy).mean()


@pytest.fixture(scope="module")
def match():
    frames = synthetic_match(seed=5, frames=91)
    builder = FrameBuilder(frames)
    grid = ThreatGrid(builder.length, builder.width, XThreat())
    model = BallTransition.fit(pairs_towards(-6.0), 1, 1, 3.0)
    return frames, builder, grid, model


def test_the_neutral_ball_term_removes_danger_where_nobody_can_arrive(match):
    _, builder, grid, model = match
    st = builder.state(0, "home")
    away = st
    for j in range(st.n):  # everyone in a corner, the ball too
        away = away.moved(j, -45.0 + 0.1 * j, -28.0)
    away = replace(away, ball_x=-45.0, ball_y=-28.0)
    world = SpaceWorld(away, grid, 0.0, 1.0, defence="ball_n")
    weight, neutral = world.ball_terms("ball_n")
    far = int(np.argmax(np.hypot(grid.cx + 45, grid.cy + 28)))
    opp = world.opp_sum[far]
    assert opp / (opp + world.own_sum[far] + 1e-30) > 0.2  # the bare ratio invents control
    assert opp / (opp + world.own_sum[far] + neutral[far]) < 0.05
    with pytest.raises(ValueError):
        SpaceWorld(away, grid, 0.0, 1.0, defence="ball")


@pytest.mark.parametrize("mode", ["ball", "ball_t", "ball_n"])
def test_ball_modes_give_a_non_positive_value(match, mode):
    _, builder, grid, model = match
    st = builder.state(0, "home")
    i = int(st.outfield(True)[2])
    _, pos, vel = candidate_paths(st, i)
    v = SpaceWorld(st, grid, 2.0, 0.4, defence=mode, transition=model).evaluate(i, False, pos, vel)["v"]
    assert np.all(v <= 0) and np.ptp(v) > 0


def test_lookahead_walking_never_exceeds_six_kmh(match):
    _, builder, _, _ = match
    st = builder.state(0, "home")
    i = int(st.outfield(True)[0])
    kinds, pos, vel = lookahead_paths(st, i, np.array([0.0, 0.0]), np.zeros(2), 1.0)
    assert np.hypot(vel[kinds <= 1, :, 0], vel[kinds <= 1, :, 1]).max() <= 6.0 / 3.6 + 1e-9
    assert np.allclose(pos[:, 0], 0.0)


# TEST (the most important): changing the future does not change any decision taken before seeing it.
@pytest.mark.parametrize("attacking,mode", [(False, "walk"), (False, "run"), (True, "run")])
def test_the_replanned_ghost_never_sees_the_future(match, attacking, mode):
    frames, _, grid, model = match
    player = int(frames.loc[(frames["team"].astype(str) == "home") & (frames["role"] != "GK"), "player_id"].iloc[3])
    config = MPCConfig(step_s=0.2, delay_s=0.3)
    cut = 25
    rng = np.random.default_rng(1)
    changed = frames.copy()
    late = changed["frame"] > cut
    changed.loc[late, ["x", "y"]] += rng.normal(0, 6.0, (int(late.sum()), 2))
    changed.loc[late, "ball_x"] += 15.0
    run = lambda table: replan(FrameBuilder(causal_frames(table, 5, 1)), 10, "home", player, mode, attacking, (1.0, 0.5), grid, model, config)
    a, b = run(frames), run(changed)
    assert all(read <= 10 + 2 * k - 3 for k, read in enumerate(a["last_read"]))
    safe = sum(read <= cut for read in a["last_read"])  # steps that only read what did not change
    assert safe >= 8 and a["actions"][:safe] == b["actions"][:safe]
    assert np.allclose(a["pos"][: 2 * safe + 1], b["pos"][: 2 * safe + 1])
    assert len(a["pos"]) == 31


def test_real_world_yardsticks_along_a_path(match):
    frames, builder, grid, model = match
    st = builder.state(10, "home")
    i = int(st.outfield(True)[1])
    path = np.tile([st.x[i], st.y[i]], (31, 1))
    out = RealWorld(builder, grid, model).along(10, "home", int(st.pid[i]), path, np.zeros_like(path), False)
    assert set(out) == {"ball", "d22", "behind", "mate", "foe"} and all(len(v) == 30 for v in out.values()) and np.all(out["ball"] <= 0)
    out = RealWorld(builder, grid, model).along(10, "home", int(st.pid[i]), path, np.zeros_like(path), True)
    assert set(out) == {"off", "offside", "mate", "foe"} and np.all(out["offside"] >= 0)


# --- the constant floor and the joint replanning ---------------------------------------------------------------------


def test_the_constant_floor_becomes_the_d22_value_when_the_reach_is_huge_and_empties_dead_space(match):
    _, builder, grid, _ = match
    st = builder.state(0, "home")
    i = int(st.outfield(True)[2])
    _, pos, vel = candidate_paths(st, i)
    d22 = SpaceWorld(st, grid, 2.0, 0.4).evaluate(i, False, pos, vel)["v"]
    huge = SpaceWorld(st, grid, 2.0, 0.4, defence="floor", floor_s=40.0).evaluate(i, False, pos, vel)["v"]
    assert np.allclose(huge, d22, rtol=1e-6)
    tight, loose = (SpaceWorld(st, grid, 2.0, 0.4, defence="floor", floor_s=t).evaluate(i, False, pos, vel)["v"] for t in (2.0, 3.5))
    assert np.all(tight <= 0) and np.all(np.abs(tight) < np.abs(loose)) and np.all(np.abs(loose) < np.abs(d22))
    with pytest.raises(ValueError):
        SpaceWorld(st, grid, 2.0, 0.4, defence="floor")


@pytest.mark.parametrize("attacking,defence", [(False, "attackers"), (False, "floor"), (True, "attackers")])
def test_replanning_many_players_together_gives_the_same_ghosts(match, attacking, defence):
    frames, _, grid, _ = match
    builder = FrameBuilder(causal_frames(frames, 5, 1))
    players = frames.loc[(frames["team"].astype(str) == "home") & (frames["role"] != "GK"), "player_id"].unique()[:4]
    requests = [(int(p), mode) for p in players for mode in ("walk", "run")]
    config = MPCConfig(step_s=0.3, delay_s=0.3)
    kwargs = {"config": config, "defence": defence, "floor_s": 2.5 if defence == "floor" else None}
    worlds: dict = {}
    together = replan_many(builder, 20, "home", requests, attacking, (1.0, 0.5), grid, worlds=worlds, **kwargs)
    again = replan_many(builder, 20, "home", requests, attacking, (1.0, 0.5), grid, worlds=worlds, **kwargs)
    for (player, mode), a, b in zip(requests, together, again):
        alone = replan(builder, 20, "home", player, mode, attacking, (1.0, 0.5), grid, **kwargs)
        assert a["actions"] == alone["actions"] == b["actions"] and np.allclose(a["pos"], alone["pos"], atol=1e-9)


def test_along_many_matches_along(match):
    _, builder, grid, model = match
    st = builder.state(10, "home")
    i = int(st.outfield(True)[1])
    pid = int(st.pid[i])
    paths = [(np.tile([st.x[i] + k, st.y[i]], (31, 1)), np.zeros((31, 2)), None) for k in range(3)]
    for attacking in (False, True):
        world = RealWorld(builder, grid, model)
        many = world.along_many(10, "home", pid, paths, attacking)
        for path, out in zip(paths, many):
            alone = RealWorld(builder, grid, model).along(10, "home", pid, path[0], path[1], attacking)
            assert set(out) == set(alone) and all(np.allclose(out[k], alone[k], equal_nan=True) for k in out)
    bare = RealWorld(builder, grid, None).along_many(10, "home", pid, paths, False, rulers=())
    assert set(bare[0]) == {"behind", "mate", "foe"}

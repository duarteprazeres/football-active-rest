"""Synthetic tests of the compact defence (interior corridor, control of opponents, compactness) and dynamic offside."""
import numpy as np
import pytest

from football_active_rest.geometry import FrameState
from football_active_rest.passing import XThreat
from football_active_rest.simulate import RUN, SPRINT, STAY, WALK
from football_active_rest.space_d27 import CONFIG, MatchContext
from football_active_rest.space_d32 import (
    DEF_VARIANTS,
    RealWorldD32,
    SpaceWorldD32,
    compactness_score,
    corridor_weight,
    pressure_allowed,
    replan_d32,
    replan_many_d32,
)
from football_active_rest.space_mpc import replan_many
from football_active_rest.space_value import ThreatGrid
from test_phase3 import synthetic_match

DAMPING = {("causal", 1.3): (1.0, 0.5), ("stored", 1.3): (1.0, 0.5), ("causal", 1.0): (1.0, 0.5), ("stored", 1.0): (1.0, 0.5), ("causal", 3.0): (1.0, 0.5), ("stored", 3.0): (1.0, 0.5)}


def _state(own_xy, opp_xy, ball_xy, own_vel=None, opp_vel=None, own_gk=(0,), opp_gk=(0,), carrier=-1, possession_own=False):
    own_xy = np.asarray(own_xy, float)
    opp_xy = np.asarray(opp_xy, float)
    n_own, n_opp = len(own_xy), len(opp_xy)
    n = n_own + n_opp
    x = np.concatenate([own_xy[:, 0], opp_xy[:, 0]])
    y = np.concatenate([own_xy[:, 1], opp_xy[:, 1]])
    ov = np.zeros((n_own, 2)) if own_vel is None else np.asarray(own_vel, float)
    dv = np.zeros((n_opp, 2)) if opp_vel is None else np.asarray(opp_vel, float)
    vx = np.concatenate([ov[:, 0], dv[:, 0]])
    vy = np.concatenate([ov[:, 1], dv[:, 1]])
    own = np.array([True] * n_own + [False] * n_opp)
    is_gk = np.zeros(n, bool)
    for k in own_gk:
        is_gk[k] = True
    for k in opp_gk:
        is_gk[n_own + k] = True
    role = np.where(is_gk, "GK", "CM")
    return FrameState(
        pid=np.arange(1, n + 1, dtype=np.int64), own=own, is_gk=is_gk, x=x, y=y, vx=vx, vy=vy,
        v_max=np.full(n, 8.0), a0=np.full(n, 5.5), d_max=np.full(n, 4.5), conf=np.ones(n), role=role, group=role,
        ball_x=float(ball_xy[0]), ball_y=float(ball_xy[1]), carrier=carrier, possession_own=possession_own,
        length=105.0, width=68.0, frame=100, ball_state="controlled" if carrier >= 0 else None,
    )


def _const_path(xy_start, xy_end, steps=11, horizon=1.0):
    t = np.linspace(0.0, 1.0, steps)[:, None]
    pos = (1.0 - t) * np.asarray(xy_start, float)[None, :] + t * np.asarray(xy_end, float)[None, :]
    v = (np.asarray(xy_end, float) - np.asarray(xy_start, float)) / max(horizon, 1e-9)
    vel = np.tile(v, (steps, 1))
    return pos, vel


def test_corridor_weight_prefers_interior_over_touchline():
    w = corridor_weight(np.array([-20.0, -20.0, -20.0]), np.array([0.0, 14.0, 32.0]), ball_x=0.0, ball_y=0.0, length=105.0)
    assert w[0] == pytest.approx(1.0)
    assert w[0] > w[1] > w[2]
    assert w[2] < 0.30


def test_compactness_rewards_balanced_spacing_and_penalizes_gap_and_overlap():
    mates = np.array([[-25.0, -9.0], [-25.0, 9.0]])
    pts = np.array([
        [-25.0, 0.0],    # balanced between teammates (d1 = d2 = 9 m)
        [-25.0, 7.5],    # right on a teammate (d1 = 1.5 m, d2 = 16.5 m)
        [-25.0, 22.0],   # big gap on the wing (d1 = 13 m, d2 = 31 m)
        [10.0, 0.0],     # forward far from the block (saturates)
    ])
    c = compactness_score(pts, mates)
    assert c[0] > 0.90
    assert c[0] > c[1]
    assert c[0] > c[2]
    assert c[3] < 0.05


def test_compact_defence_prefers_closing_inside_over_sideline_empty_space():
    # Defensive line at x = -25: GK at -48, CB1 (-25, -8), CB2 (-25, 0), RB (-25, 9) = player 3.
    # Opposing carrier at (-5, 0), dangerous attacker in the interior corridor (-20, 4), empty space on the touchline (-25, 25).
    own_xy = [[-48.0, 0.0], [-25.0, -8.0], [-25.0, 0.0], [-25.0, 9.0], [-15.0, -4.0]]
    opp_xy = [[48.0, 0.0], [-5.0, 0.0], [-20.0, 4.0], [-14.0, 12.0]]
    st = _state(own_xy, opp_xy, ball_xy=(-5.0, 0.0), carrier=6, possession_own=False)
    grid = ThreatGrid(105.0, 68.0, XThreat())
    world = SpaceWorldD32(st, grid, 0.0, 1.0, horizon_s=1.0)

    # Option 0: stays compact / closes the interior (-24, 6); Option 1: drifts 6 m outwards onto the line (-25, 16)
    p_in, v_in = _const_path([-25.0, 9.0], [-24.0, 6.0])
    p_out, v_out = _const_path([-25.0, 9.0], [-25.0, 16.0])
    pos, vel = np.stack([p_in, p_out]), np.stack([v_in, v_out])

    ev = world.evaluate_d32(3, False, pos, vel, def_variant="compact")
    assert ev["v"][0] > ev["v"][1]
    assert ev["v_block"][0] > ev["v_block"][1]
    assert ev["v_opp"][0] > ev["v_opp"][1]


def test_dynamic_attack_offside_rewards_legal_run_in_behind_and_zeros_offside_start():
    # Opposing defensive line at x = 25 (GK at 48, two centre-backs at 25). Ball at x = 5, y = 0.
    # Attacker A (onside at t = 0: x = 23) starts a sprint to x = 35 in 2 s (t_flight ~ 2.3 s -> t_rel = 0 -> onside!).
    # Attacker B (already offside at t = 0: x = 28) runs to x = 35 (offside at t_rel = 0 -> gate ~ 0!).
    own_xy = [[-48.0, 0.0], [5.0, 0.0], [23.0, 4.0]]
    opp_xy = [[48.0, 0.0], [25.0, -5.0], [25.0, 5.0]]
    st = _state(own_xy, opp_xy, ball_xy=(5.0, 0.0), carrier=1, possession_own=True)
    grid = ThreatGrid(105.0, 68.0, XThreat())
    world = SpaceWorldD32(st, grid, 0.0, 1.0, horizon_s=2.0)

    p_legal, v_legal = _const_path([23.0, 4.0], [35.0, 4.0], steps=21, horizon=2.0)
    p_off, v_off = _const_path([28.0, 4.0], [35.0, 4.0], steps=21, horizon=2.0)
    pos, vel = np.stack([p_legal, p_off]), np.stack([v_legal, v_off])

    # Dynamic in SPRINT: a legal run in behind has gate ~ 1, whoever started offside has gate ~ 0
    ev_dyn = world.evaluate_d32(2, True, pos, vel, kinds=np.array([SPRINT, SPRINT]), attack_offside="dynamic", with_marker=False)
    ev_stat = world.evaluate_d32(2, True, pos, vel, kinds=np.array([SPRINT, SPRINT]), attack_offside="static", with_marker=False)
    assert ev_dyn["gate"][0] > 0.95
    assert ev_dyn["gate"][1] < 0.05
    assert ev_dyn["v"][0] > ev_dyn["v"][1]
    assert ev_dyn["v"][0] > ev_stat["v"][0]  # the static gate killed this run in behind

    # Safeguard in WALK: walking beyond the line is still blocked (gate ~ 0)
    ev_walk = world.evaluate_d32(2, True, pos[:1], vel[:1], kinds=np.array([WALK]), attack_offside="dynamic", with_marker=False)
    assert ev_walk["gate"][0] < 0.05


def test_dynamic_defence_offside_counts_onside_runner_in_behind():
    # Our line at x = -20 (GK -48, CB1 -20, CB2 -20). Ball at x = 0, y = 0.
    # Attacker 1 starts ONSIDE at x = -18 with vx = -7 m/s (reaches -25 in 1 s -> legal in behind!).
    # Attacker 2 is already OFFSIDE at x = -23 with vx = 0 (reaches -23 -> neutralised!).
    own_xy = [[-48.0, 0.0], [-20.0, -5.0], [-20.0, 5.0]]
    opp_xy = [[48.0, 0.0], [0.0, 0.0], [-18.0, 3.0], [-23.0, -3.0]]
    opp_vel = [[0.0, 0.0], [0.0, 0.0], [-7.0, 0.0], [0.0, 0.0]]
    st = _state(own_xy, opp_xy, ball_xy=(0.0, 0.0), opp_vel=opp_vel, carrier=4, possession_own=False)
    grid = ThreatGrid(105.0, 68.0, XThreat())
    world = SpaceWorldD32(st, grid, k=1.0, m=1.0, horizon_s=1.0)

    p_stay, _ = _const_path([-20.0, 5.0], [-20.0, 5.0], steps=11, horizon=1.0)
    gate = world.dynamic_opponent_gate(2, p_stay[None])  # (1, 4): indices 0=GK, 1=carrier, 2=legal run, 3=offside
    assert gate[0, 2] > 0.90  # started onside -> counts as a real threat!
    assert gate[0, 3] < 0.05  # was already offside -> neutralised!


def test_pressure_aware_line_rule():
    drop = np.array([0.0, 0.3, 2.0, 4.0])
    onside_safe = np.array([2, 2, 2, 3])  # action 2 drops 2 m without putting anyone onside; action 3 puts +1 onside

    # Pressed carrier (0.8 s <= 1.5 s): only allows a drop <= 0.5 m
    p_press = pressure_allowed(drop, onside_safe, carrier_s=0.8)
    assert np.array_equal(p_press, [True, True, False, False])

    # Free carrier (3.0 s > 1.5 s): allows action 2 (covers depth without putting anyone onside), but FORBIDS action 3!
    p_free = pressure_allowed(drop, onside_safe, carrier_s=3.0)
    assert np.array_equal(p_free, [True, True, True, False])

    # Without a carrier (NaN): conservative, same as pressed
    p_nan = pressure_allowed(drop, onside_safe, carrier_s=float("nan"))
    assert np.array_equal(p_nan, [True, True, False, False])


def test_d22_baseline_exact_regression_and_strict_causality():
    frames = synthetic_match(seed=7, frames=91)
    ctx = MatchContext.build(frames, None, 105.0, 68.0, 5, 1, DAMPING, XThreat())
    players = [int(p) for p in frames.loc[(frames["team"].astype(str) == "home") & (frames["role"] != "GK"), "player_id"].unique()[:3]]
    requests = [(p, mode) for p in players for mode in ("walk", "run")]

    # Exact regression: the d22/static mode reproduces replan_many of `space_d27`
    for attacking in (False, True):
        ref = replan_many(ctx.builders["causal"], 10, "home", requests, attacking, (1.0, 0.5), ctx.grid, None, CONFIG, "attackers")
        got = replan_many_d32(ctx.builders["causal"], 10, "home", requests, attacking, (1.0, 0.5), ctx.grid, CONFIG, def_variant="d22", attack_offside="static")
        for r0, g0 in zip(ref, got):
            assert np.allclose(r0["pos"], g0["pos"], atol=1e-12)
            assert r0["actions"] == g0["actions"]

    # Strict causality: changing any frame > 34 (the last step reads 10 + 9*3 - 3 = 34) does not change anything in the ghost
    rng = np.random.default_rng(11)
    perturbed = frames.copy()
    late = perturbed["frame"] > 34
    perturbed.loc[late, ["x", "y"]] += rng.normal(0.0, 8.0, (int(late.sum()), 2))
    perturbed.loc[late, "ball_x"] += 12.0
    ctx2 = MatchContext.build(perturbed, None, 105.0, 68.0, 5, 1, DAMPING, XThreat())

    for attacking in (False, True):
        g1 = replan_many_d32(ctx.builders["causal"], 10, "home", requests, attacking, (1.0, 0.5), ctx.grid, CONFIG, def_variant="compact", attack_offside="dynamic")
        g2 = replan_many_d32(ctx2.builders["causal"], 10, "home", requests, attacking, (1.0, 0.5), ctx2.grid, CONFIG, def_variant="compact", attack_offside="dynamic")
        for a, b in zip(g1, g2):
            assert np.array_equal(a["pos"], b["pos"])
            assert a["actions"] == b["actions"]


def test_real_world_d32_runs_cleanly_for_all_variants():
    frames = synthetic_match(seed=9, frames=60)
    ctx = MatchContext.build(frames, None, 105.0, 68.0, 5, 1, DAMPING, XThreat())
    pid = int(frames.loc[(frames["team"].astype(str) == "home") & (frames["role"] != "GK"), "player_id"].iloc[0])
    rw = RealWorldD32(ctx.builders["stored"], ctx.grid)
    for attacking in (False, True):
        g = replan_d32(ctx.builders["causal"], 10, "home", pid, "walk", attacking, (1.0, 0.5), ctx.grid, CONFIG)
        res = rw.along_many(
            10, "home", pid, [(g["pos"], g["vel"], g["marker"], False)], attacking,
            def_rulers=tuple(DEF_VARIANTS), attack_rulers=("static", "dynamic", "dynamic_d33"),
        )
        assert len(res) == 1
        for k in (tuple(DEF_VARIANTS) if not attacking else ("static", "dynamic", "dynamic_d33")):
            assert np.isfinite(res[0][k]).all()


def test_d33_dynamic_attack_gate_fixes_walk_and_short_horizon_offside():
    # Opposing defensive line at x = 25. Ball at x = 5, y = 0.
    own_xy = [[-48.0, 0.0], [5.0, 0.0], [23.0, 4.0]]
    opp_xy = [[48.0, 0.0], [25.0, -5.0], [25.0, 5.0]]
    st = _state(own_xy, opp_xy, ball_xy=(5.0, 0.0), carrier=1, possession_own=True)
    grid = ThreatGrid(105.0, 68.0, XThreat())

    # 1) Long horizon (h = 3 s): a pass of ~30 m has t_flight ~ 2.0 s -> t_rel ~ 1.0 s > 0.3 s.
    #    Legal run in behind: starts at x = 19 (onside at t_rel ~ 1.0 s: x ~ 24.1 < 25) and receives at x = 35!
    #    Whoever starts offside (28 -> 35) gets 0; whoever starts offside and drops back onside (28 -> 22) is rewarded.
    w3 = SpaceWorldD32(st, grid, 0.0, 1.0, horizon_s=3.0)
    p_legal, v_legal = _const_path([19.0, 4.0], [35.0, 4.0], steps=31, horizon=3.0)
    p_off, v_off = _const_path([28.0, 4.0], [35.0, 4.0], steps=31, horizon=3.0)
    p_back, v_back = _const_path([28.0, 4.0], [22.0, 4.0], steps=31, horizon=3.0)
    pos3 = np.stack([p_legal, p_off, p_back])
    vel3 = np.stack([v_legal, v_off, v_back])
    ev3 = w3.evaluate_d32(2, True, pos3, vel3, kinds=np.array([SPRINT, SPRINT, SPRINT]), attack_offside="dynamic_d33", with_marker=False)
    assert ev3["gate"][0] > 0.75  # legal run in behind rewarded (vs ~0 in the static one)
    assert ev3["gate"][1] < 0.05  # already offside -> 0
    assert ev3["gate"][2] > 0.95  # starts offside and returns onside -> rewarded by g_end!

    # 2) Short MPC horizon (h = 1 s): a pass > 20 m has t_flight ~ 1.9 s > 1.0 s -> t_rel <= 0.3 s -> falls back to g_end!
    #    In the first version, the clamp alpha = 0 gave gate ~ 1 when running 6 m offside; in the corrective one it gets gate ~ 0.
    w1 = SpaceWorldD32(st, grid, 0.0, 1.0, horizon_s=1.0)
    p_cross1, v_cross1 = _const_path([23.0, 4.0], [30.0, 4.0], steps=11, horizon=1.0)
    p_back1, v_back1 = _const_path([27.0, 4.0], [23.0, 4.0], steps=11, horizon=1.0)
    ev1_run = w1.evaluate_d32(2, True, p_cross1[None], v_cross1[None], kinds=np.array([SPRINT]), attack_offside="dynamic_d33", with_marker=False)
    assert ev1_run["gate"][0] < 0.05  # does not reward running offside when the pass does not arrive within 1 s

    # 3) Rest (WALK): dropping back from offside (27 -> 23) has gate ~ 1 (fixes min(g_rel, g_end) of the first version)
    ev1_walk_back = w1.evaluate_d32(2, True, p_back1[None], v_back1[None], kinds=np.array([WALK]), attack_offside="dynamic_d33", with_marker=False)
    ev1_walk_fwd = w1.evaluate_d32(2, True, p_cross1[None], v_cross1[None], kinds=np.array([WALK]), attack_offside="dynamic_d33", with_marker=False)
    assert ev1_walk_back["gate"][0] > 0.95
    assert ev1_walk_fwd["gate"][0] < 0.05


def test_d33_fixed_line_and_strict_causality():
    # All the corrective variants use a fixed line rule (pressure_line == False)
    for name in ("compact_half_fix", "interior_d33", "compact_q_d33", "compact_half_d33"):
        assert DEF_VARIANTS[name][2] is False

    frames = synthetic_match(seed=13, frames=91)
    ctx = MatchContext.build(frames, None, 105.0, 68.0, 5, 1, DAMPING, XThreat())
    players = [int(p) for p in frames.loc[(frames["team"].astype(str) == "home") & (frames["role"] != "GK"), "player_id"].unique()[:2]]
    requests = [(p, mode) for p in players for mode in ("walk", "run")]

    # Strict causality in the corrective variants
    rng = np.random.default_rng(17)
    perturbed = frames.copy()
    late = perturbed["frame"] > 34
    perturbed.loc[late, ["x", "y"]] += rng.normal(0.0, 8.0, (int(late.sum()), 2))
    perturbed.loc[late, "ball_x"] += 12.0
    ctx2 = MatchContext.build(perturbed, None, 105.0, 68.0, 5, 1, DAMPING, XThreat())

    for attacking in (False, True):
        g1 = replan_many_d32(ctx.builders["causal"], 10, "home", requests, attacking, (1.0, 0.5), ctx.grid, CONFIG, def_variant="compact_half_d33", attack_offside="dynamic_d33")
        g2 = replan_many_d32(ctx2.builders["causal"], 10, "home", requests, attacking, (1.0, 0.5), ctx2.grid, CONFIG, def_variant="compact_half_d33", attack_offside="dynamic_d33")
        for a, b in zip(g1, g2):
            assert np.array_equal(a["pos"], b["pos"])
            assert a["actions"] == b["actions"]

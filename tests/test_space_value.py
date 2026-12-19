"""Phase 3b: threat-weighted controlled space."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from football_active_rest.config import MOMENTS
from football_active_rest.energy import path_energy
from football_active_rest.geometry import FrameBuilder
from football_active_rest.opportunity import classify_rest
from football_active_rest.passing import XThreat
from football_active_rest.simulate import action_set, simulate_moves
from football_active_rest.space_choice import (
    ENERGY,
    TRAJECTORY,
    confirmatory,
    features,
    fit_utility,
    h5b_verdict,
    likelihood_moment,
    params_moment,
    peak_parts,
    scale_lambda,
    space_opportunity_cost,
)
from football_active_rest.space_readings import readings
from football_active_rest.space_value import (
    SpaceWorld,
    ThreatGrid,
    candidate_paths,
    chase,
    compute_space_instants,
    damping_for,
    line_allowed,
    permitted_actions,
    permitted_paths,
    turning_energy,
)
from test_phase3 import rest_table, synthetic_match


def candidate_kinds() -> np.ndarray:
    return action_set()[0]


def test_turning_energy_matches_path_energy_in_a_straight_line():
    t = np.linspace(0.0, 3.0, 31)
    speed = 1.0 + 1.5 * t
    vel = np.stack([speed * np.cos(0.7), speed * np.sin(0.7)], axis=-1)
    assert np.isclose(turning_energy(vel), path_energy(speed)[0])


def test_turning_at_constant_speed_costs_more_than_going_straight():
    angle = np.linspace(0.0, np.pi / 2, 31)
    curve = 4.0 * np.stack([np.cos(angle), np.sin(angle)], axis=-1)
    straight = np.tile([4.0, 0.0], (31, 1))
    assert turning_energy(curve) > turning_energy(straight) * 1.1


@pytest.fixture(scope="module")
def scene():
    frames = synthetic_match(seed=3, frames=71)
    builder = FrameBuilder(frames)
    st = builder.state(0, "home")
    return frames, builder, st, SpaceWorld(st, ThreatGrid(st.length, st.width, XThreat()), 2.0, 0.4)


def test_candidate_paths_end_where_simulate_moves_ends(scene):
    st = scene[2]
    i = int(st.outfield(True)[0])
    kinds, pos, vel = candidate_paths(st, i)
    moves = simulate_moves(st, i, horizon=3.0)
    assert np.allclose(pos[:, -1], np.column_stack([moves.x, moves.y]))
    assert np.allclose(vel[:, -1], np.column_stack([moves.vx, moves.vy]))
    assert np.array_equal(kinds, moves.kind)


@pytest.mark.parametrize("attacking", [True, False])
def test_a_factual_path_equal_to_a_candidate_gets_the_same_value(scene, attacking):
    st, world = scene[2], scene[3]
    i = int(st.outfield(True)[1])
    _, pos, vel = candidate_paths(st, i)
    out = world.evaluate(i, attacking, np.concatenate([pos, pos[7:8]]), np.concatenate([vel, vel[7:8]]))
    for key in ("v", "n", "x"):
        assert out[key][-1] == pytest.approx(out[key][7])


def test_marker_follows_only_when_attacking_and_never_exceeds_its_speed(scene):
    st, world = scene[2], scene[3]
    i = next((int(a) for a in st.outfield(True) if world.marker(int(a)) >= 0), None)
    assert i is not None, "the synthetic scene needs one attacker with a marker within range"
    _, pos, vel = candidate_paths(st, i)
    assert world.evaluate(i, True, pos, vel)["marked"] and not world.evaluate(i, False, pos, vel)["marked"]
    j = world.marker(i)
    end, speed = chase(st, j, np.array([st.x[j] - st.x[i], st.y[j] - st.y[i]]), pos, vel)
    assert np.all(np.hypot(speed[:, 0], speed[:, 1]) <= max(st.v_max[j], np.hypot(st.vx[j], st.vy[j])) + 1e-9)
    assert np.ptp(end[:, 0]) + np.ptp(end[:, 1]) > 1.0  # different paths take the marker to different places


def test_without_a_marker_both_worlds_give_the_same_value(scene):
    st, world = scene[2], scene[3]
    i = int(st.outfield(True)[0])
    _, pos, vel = candidate_paths(st, i)
    out = world.evaluate(i, False, pos, vel)
    assert np.array_equal(out["v"], out["n"])


def test_damping_leaves_the_match_out():
    sums = {1: (100.0, 100.0, 1.0), 2: (2.0, 1.0, 1.0), 3: (4.0, 1.0, 1.0)}
    assert damping_for(sums, 1) == (3.0, 1.0)


def test_compute_space_instants(scene):
    frames, builder = scene[0], scene[1]
    players = frames.loc[frames["role"] != "GK", "player_id"].unique()[:2]
    rest = rest_table(frames, players)
    runs = frames.loc[(frames["player_id"] == players[0]) & (frames["frame"] == 13), ["frame", "player_id"]]
    out = compute_space_instants(builder, frames, rest, XThreat(), 2.0, 0.4, runs=runs)
    assert len(out) and np.isfinite(out[[f"v{a}" for a in range(25)]].to_numpy()).all()
    defending = out["moment"].str.startswith("def")
    line = out[[f"{p}{a}" for p in ("d", "dr", "o") for a in (*range(25), "f")]]
    assert (line[~defending] == 0).all().all() and not out.loc[~defending, "line_player"].any()
    assert (out.loc[defending, [f"v{a}" for a in range(25)]] <= 0).all().all()
    assert (line[defending][[f"d{a}" for a in range(25)]] >= 0).all().all()
    grid = out[out["grid"]]
    assert (grid["frame"] % 10 == 0).all() and not out.loc[~out["grid"], ["is_rest", "in_choice"]].to_numpy().any()
    assert out.loc[out["in_choice"], "frame"].mod(30).eq(0).all()
    assert np.isfinite(out.loc[out["factual_eligible"], ["vf", "ef", "if"]].to_numpy()).all()


# FACTORY: synthetic choice instants with known beta, kappa and gamma.
def synthetic_choices(n=6000, beta=0.8, kappa=0.4, gamma=0.0, matches=6, seed=0, moment="def_org"):
    rng = np.random.default_rng(seed)
    v, x = rng.normal(0, 1, (n, 25)), rng.normal(0, 1, (n, 25))
    e, i = rng.uniform(0, 100, (n, 25)), rng.uniform(0, 10, (n, 25))
    u = beta * v - kappa * i - gamma * e
    chosen = (u + rng.gumbel(size=(n, 25))).argmax(axis=1)
    columns = {f"{p}{a}": m[:, a] for p, m in (("v", v), ("n", v), ("x", x), ("e", e), ("i", i), ("b", i)) for a in range(25)}
    rows = np.arange(n)
    return pd.DataFrame({
        "match_id": rows % matches + 1, "frame": rows * 10, "period": 1, "player_id": 7, "team": "home", "moment": moment, "position_group": "centre_back",
        "is_rest": rows % 2 == 0, "rest_start": np.where(rows % 2 == 0, 0, -1), "inside_rest": rows % 2 == 0, "in_choice": True, "grid": True, "is_obr": False,
        "context_conf": 1.0, "factual_eligible": True, "observed": chosen, "ball_xt": 0.1, "real_dir": 17, **columns,
        "vf": v[rows, chosen], "nf": v[rows, chosen], "xf": x[rows, chosen], "ef": e[rows, chosen], "if": i[rows, chosen], "bf": i[rows, chosen],
    })  # fmt: skip


def test_utility_recovers_the_cost_of_leaving_the_trajectory():
    t = synthetic_choices()
    fit = fit_utility(features(t), t["observed"].to_numpy(int))
    assert fit["usable"] and fit["kappa_ratio"] == pytest.approx(0.5, rel=0.1) and fit["gamma"] < 0.002


def test_gamma_is_never_negative():
    t = synthetic_choices(gamma=-0.01)
    fit = fit_utility(features(t), t["observed"].to_numpy(int))
    assert fit["gamma_free"] < 0 and fit["gamma"] == 0.0 and fit["lambda"] == 0.0


def test_h5b_needs_value_beyond_inertia_and_destination_threat():
    for beta, expected in ((0.8, True), (0.0, False)):
        gains, coefficients = [], []
        for k, moment in enumerate(MOMENTS):
            g, c = likelihood_moment((synthetic_choices(beta=beta, seed=k, moment=moment), moment, "confirmatory", 200))
            gains += g
            coefficients += c
        assert h5b_verdict(pd.DataFrame(gains), pd.DataFrame(coefficients))[0] is expected


def test_seen_matches_stay_out_of_the_confirmatory_sample():
    t = pd.DataFrame({"match_id": [1874553, 1886347, 1899585]})
    assert confirmatory(t)["match_id"].tolist() == [1899585]


def test_opportunity_cost_identities_and_classes():
    t = synthetic_choices(n=1200)
    params = pd.DataFrame(params_moment((t, "def_org", "v", TRAJECTORY)))
    co = space_opportunity_cost(t, params)
    assert np.allclose(co["co"], co["co_walk"] + co["co_run"]) and (co["delta"] > 0).all()
    assert np.allclose(co["co"], co["d_value"] + co["d_inertia"] + co["d_energy"], atol=1e-4)
    own = params.set_index("match_id")
    assert own.loc[1, "delta"] != own.loc[2, "delta"]  # each match uses the others
    assert set(classify_rest(co.sort_values("frame"))["class"].dropna()) <= {"right", "acceptable", "costly_reposition", "costly_run"}


def test_energy_utility_has_no_inertia_and_its_lambda_can_be_scaled():
    t = synthetic_choices(n=1200, gamma=0.02)
    params = pd.DataFrame(params_moment((t, "def_org", "v", ENERGY)))
    assert (params["kappa_ratio"] == 0).all() and (params["lambda"] > 0).all()
    co = space_opportunity_cost(t, params)
    assert np.allclose(co["d_inertia"], 0.0)
    doubled = scale_lambda(t, params, 2.0)
    assert np.allclose(doubled["lambda"], 2.0 * params["lambda"]) and not np.allclose(doubled["delta"], params["delta"])
    t["rest_start"] = np.where(t["is_rest"], 0, -1)
    t["frame"] = np.arange(len(t)) // 6 * 10
    t["match_id"] = np.arange(len(t)) % 6 + 1
    t = t.sort_values(["match_id", "frame"]).reset_index(drop=True)
    co = space_opportunity_cost(t, params)
    rests = classify_rest(co)
    parts = peak_parts(rests, co)
    assert len(parts) == rests["class"].notna().sum() and np.allclose(parts["co_peak"], parts[["d_value", "d_inertia", "d_energy"]].sum(axis=1), atol=1e-4)


# TEST (offside gate): moving the marker never puts onside someone who was beyond the line: the player in an offside position does not count, and what
#   is left of his V is the team's control without him (with the marker where he ended up).
def test_the_marker_cannot_play_a_runner_onside(scene):
    base = scene[2]
    i = int(base.outfield(True)[0])
    others = base.outfield(False)
    j = int(others[np.argmin(np.abs(base.x[others]))])
    st = base.moved(i, 18.0, 0.0).moved(j, 22.0, 0.0)  # the marker between the forward and the goal, next to the line
    world = SpaceWorld(st, ThreatGrid(st.length, st.width, XThreat()), 2.0, 0.4)
    assert world.marker(i) == j
    line = world.offside_line
    target = min(line + 6.0, st.length / 2 - 0.5)
    assert target > line + 2.0 and line > max(0.0, st.ball_x)  # the scenario allows offside
    t = np.linspace(0.0, 1.0, 31)[:, None]
    pos = (np.array([18.0, 0.0]) + t * [target - 18.0, 0.0])[None]
    vel = np.tile([(target - 18.0) / 3.0, 0.0], (31, 1))[None]
    out = world.evaluate(i, True, pos, vel)
    assert out["marked"] and out["marker_end"][0, 0] > line  # the marker went back, beyond the stationary line
    assert out["x"][0] < 1e-3  # and even so the player is in an offside position
    own_without = np.clip(world.own_sum - world.influence[i], 0.0, None)
    plain = (own_without / (own_without + world.opp_sum + 1e-30) @ world.grid.attack) * world.grid.area
    assert out["v"][0] == pytest.approx(plain + out["drag"][0], rel=1e-3)


# --- the value when defending with the own team's offside line --------------------------------------------


def defending_world(st, mode, k=0.0, m=0.0):
    return SpaceWorld(st, ThreatGrid(st.length, st.width, XThreat()), k, m, defence=mode)


# FACTORY: defender `i` next to his last line, an attacker in an offside position behind it and the ball further ahead.
@pytest.fixture(scope="module")
def back_line(scene):
    base = scene[2]
    keeper = int(np.flatnonzero(base.own & base.is_gk)[0])
    mates = [int(a) for a in base.outfield(True)]
    st = base.moved(keeper, -48.0, 0.0)
    for k, a in enumerate(mates):
        st = st.moved(a, -30.0 if k < 4 else -15.0, -20.0 + 4.0 * k)
    opponents = [int(a) for a in st.outfield(False)]
    for k, a in enumerate(opponents):
        st = st.moved(a, -36.0 if k == 0 else -20.0 + 3.0 * k, -16.0 + 4.0 * k)
    return replace(st, ball_x=-10.0), mates[0], opponents[0]


def straight(start, end):
    t = np.linspace(0.0, 1.0, 31)[:, None]
    pos = (np.asarray(start) + t * (np.asarray(end) - start))[None]
    return pos, np.zeros_like(pos)


def test_own_line_is_the_second_deepest_with_the_player_where_he_goes(back_line):
    st, i, _ = back_line
    world = defending_world(st, "cells")
    assert np.allclose(world.own_line(i, [-20.0, -30.0, -36.0, -60.0]), [-30.0, -30.0, -36.0, -48.0])
    xs = np.sort(np.r_[world.x[st.own & (np.arange(st.n) != i)], -36.0])
    assert world.own_line(i, -36.0) == xs[1]


def test_opponent_gate_mirrors_the_attacking_gate(back_line):
    st, i, _ = back_line
    ours, theirs = defending_world(st, "cells"), defending_world(st.flipped(), "field")
    x = np.linspace(-50.0, 50.0, 101)
    line = -theirs.offside_line  # the line the opponent defends, seen from our perspective
    assert np.allclose(ours.opponent_gate(line, x)[0], theirs.offside_gate(-x))


def test_nobody_is_offside_beyond_the_ball_or_halfway(back_line):
    st, i, _ = back_line
    world = defending_world(st, "cells")
    assert np.all(world.opponent_gate(-30.0, [-10.0, -5.0, 0.0, 20.0]) == 1.0)
    assert world.opponent_gate(-30.0, [-40.0])[0, 0] < 1e-6 and world.offside_limit(5.0) == -10.0


@pytest.mark.parametrize("mode", ["cells", "attackers"])
def test_conceded_danger_is_negative_value_and_marker_free(back_line, mode):
    st, i, _ = back_line
    _, pos, vel = candidate_paths(st, i)
    out = defending_world(st, mode).evaluate(i, False, pos, vel)
    assert np.all(out["v"] <= 0) and np.array_equal(out["v"], out["n"])


def test_without_anyone_offside_the_attacker_mode_is_the_current_value_minus_a_constant(back_line):
    st, i, offside = back_line
    st = st.moved(offside, -5.0, 0.0)
    _, pos, vel = candidate_paths(st, i)
    old = defending_world(st, "field").evaluate(i, False, pos, vel)["v"]
    new = defending_world(st, "attackers").evaluate(i, False, pos, vel)["v"]
    assert np.allclose(new - old, (new - old)[0], atol=1e-6)


# TEST: dropping behind the last line puts onside someone who was offside, and it costs in both variants.
@pytest.mark.parametrize("mode", ["cells", "attackers"])
def test_breaking_the_line_plays_the_offside_attacker_on(back_line, mode):
    st, i, offside = back_line
    world = defending_world(st, mode)
    start = np.array([st.x[i], st.y[i]])
    hold = straight(start, start)
    drop = straight(start, np.array([st.x[offside] - 5.0, start[1]]))
    gate = lambda path: world.opponent_gate(world.own_line(i, path[0][0, -1, 0]), [world.x[offside]])[0, 0]
    assert gate(hold) < 1e-3 and gate(drop) > 1 - 1e-3
    v = lambda path: world.evaluate(i, False, *path)["v"][0]
    assert v(drop) < v(hold)


def test_the_default_defence_value_is_the_one_of_d22_and_d9_stays_available(scene):
    st = scene[2]
    assert scene[3].defence == "attackers"
    world = defending_world(st, "field", 2.0, 0.4)
    i = int(st.outfield(True)[1])
    _, pos, vel = candidate_paths(st, i)
    own = np.clip(world.own_sum - world.influence[i], 0.0, None)[None, :]
    out = world.evaluate(i, False, pos, vel)
    expected = (((own + out["influence"]) / (own + out["influence"] + world.opp_sum + 1e-30)) @ world.grid.defend) * world.grid.area
    assert np.allclose(out["v"], expected)
    with pytest.raises(ValueError):
        SpaceWorld(st, world.grid, 2.0, 0.4, defence="nope")


# --- do not suggest dropping behind the teammates' line --------------------------------------------------------


def test_line_allowed_and_its_fallback():
    drop = np.array([[0.0, 0.4, 0.6, 5.0], [3.0, 3.4, 3.6, 8.0], [0.3, 0.7, 0.9, 1.0]])
    assert line_allowed(drop).tolist() == [[True, True, False, False], [True, True, False, False], [True, False, False, False]]


def test_line_drop_counts_only_what_moves_the_offside_limit(back_line):
    st, i, _ = back_line
    world = defending_world(st, "attackers")
    assert np.allclose(world.line_drop(i, [-10.0, -30.0, -34.0]), [0.0, 0.0, 4.0])
    ball_deeper = defending_world(replace(st, ball_x=-40.0), "attackers")
    assert np.allclose(ball_deeper.line_drop(i, [-34.0, -39.0, -43.0]), [0.0, 0.0, 3.0])


def test_the_restriction_holds_in_both_readings_and_comes_from_the_drop_columns():
    t = synthetic_choices(n=300, moment="def_org")
    drops = np.where(np.arange(25) % 2 == 0, 0.0, 3.0)  # the odd actions drop the line
    t = t.assign(**{f"{p}{a}": (drops[a] if p == "d" else 0.0 if p == "dr" else 5.0) for p in ("d", "dr", "o") for a in range(25)}, df=3.0, drf=0.0, of=6.0)
    free, tied = readings(t, allowed=np.ones((len(t), 25), bool)), readings(t)
    assert (tied["best_walk"] % 2 == 0).all() and (tied["best_run"] % 2 == 0).all() and (tied["walk_drop"] == 0).all() and (tied["run_drop"] == 0).all()
    assert (tied["co_walk"] <= free["co_walk"] + 1e-12).all() and (tied["co_walk"] < free["co_walk"]).any()
    v = t[[f"v{a}" for a in range(25)]].to_numpy()
    rows = np.arange(len(t))
    assert np.allclose(tied["dv_run"], v[rows, tied["best_run"]] - v[rows, tied["best_walk"]])
    with pytest.raises(ValueError):
        readings(t, allowed=np.zeros((len(t), 25), bool))


def test_permitted_actions_apply_the_rule_to_resting_and_running_separately():
    kinds = candidate_kinds()
    drop = np.where(kinds <= 1, 0.0, 4.0)
    drop[np.flatnonzero(kinds > 1)[3]] = 4.3  # when running nobody meets it: the minimum possible + 0.5 m remains
    drop[np.flatnonzero(kinds > 1)[5]] = 4.8
    drop[np.flatnonzero(kinds <= 1)[2]] = 0.7
    ok = permitted_actions(drop)
    assert ok[np.flatnonzero(kinds > 1)[3]] and not ok[np.flatnonzero(kinds > 1)[5]] and not ok[np.flatnonzero(kinds <= 1)[2]]
    assert ok.sum() == len(kinds) - 2


def test_permitted_paths_leave_attacking_alone(back_line):
    st, i, _ = back_line
    world = defending_world(st, "attackers")
    _, pos, _ = candidate_paths(st, i)
    every = np.ones(len(pos), bool)
    assert permitted_paths(world, i, True, pos, every).all()
    ok = permitted_paths(world, i, False, pos, every)
    assert np.array_equal(ok, line_allowed(world.line_drop(i, pos[:, -1, 0]))) and not ok.all()


def test_the_real_line_drop_uses_the_observed_team_mates(back_line):
    st, i, _ = back_line
    world = defending_world(st, "attackers")
    assert np.allclose(world.real_drop(i, [-30.0, -34.0], st), world.line_drop(i, [-30.0, -34.0]))
    mates = [int(a) for a in st.outfield(True) if int(a) != i]
    later = st
    for a in mates:
        later = later.moved(a, st.x[a] - 5.0, st.y[a])
    assert np.allclose(world.real_drop(i, [-30.0, -34.0], later), 0.0)  # the teammates dropped together

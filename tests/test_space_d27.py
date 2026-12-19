"""The final configuration (causal replanning at 0.3 s) and the readings at the instants. All synthetic."""
import json
from functools import partial

import numpy as np
import pandas as pd
import pytest

from football_active_rest import space_mpc
from football_active_rest.passing import XThreat
from football_active_rest.space_d27 import (
    ALL_MATCHES,
    CONFIG,
    INCONCLUSIVE,
    MatchContext,
    attach_peak,
    bench_folder,
    choice_features,
    SOURCES,
    class_sensitivity,
    classify_table,
    cohen_kappa,
    compare_column,
    exclusion_summary,
    h5b_cell,
    h5b_gains,
    h5b_matches,
    h5b_paired,
    h5b_tables,
    inconclusive_comparison,
    is_official_origin,
    locate_prep,
    offside_check,
    output_folder,
    path_measures,
    prep_difference,
    prep_filename,
    prep_origin,
    readings_d27,
    repro_passes,
    require_matches,
    require_origin,
    require_prep_matches,
    run_reading,
    score_group,
    select_estimator,
    sensitivity_matches,
    step_sensitivity,
)
from football_active_rest.space_mpc import MPCConfig, replan_many
from football_active_rest.space_readings import CLASSES
from football_active_rest.space_value import DEFENCE_DEFAULT, N_ACTIONS, SpaceWorld
from test_phase3 import synthetic_match

classify = partial(classify_table, expected=None)  # the tests have 3 matches: only smoke mode accepts fewer than 20

DAMPING = {("causal", 1.3): (1.0, 0.5), ("stored", 1.3): (1.0, 0.5), ("causal", 1.0): (1.0, 0.5), ("stored", 1.0): (1.0, 0.5), ("causal", 3.0): (1.0, 0.5), ("stored", 3.0): (1.0, 0.5)}


def context(frames):
    return MatchContext.build(frames, None, 105.0, 68.0, 5, 1, DAMPING, XThreat())


@pytest.fixture(scope="module")
def frames():
    return synthetic_match(seed=5, frames=91)


@pytest.fixture(scope="module")
def ctx(frames):
    return context(frames)


def home_players(frames, n=4):
    return [int(p) for p in frames.loc[(frames["team"].astype(str) == "home") & (frames["role"] != "GK"), "player_id"].unique()[:n]]


def test_the_default_config_is_the_final_one():
    assert CONFIG == MPCConfig(step_s=0.3, delay_s=0.3, look_s=1.0) and CONFIG.predict_s == pytest.approx(1.3) and CONFIG.window_s == 3.0
    assert DEFENCE_DEFAULT == "attackers"


# --- strict causality -----------------------------------------------------------------------------------------------------


def change_after(frames, cut, seed=1):
    rng = np.random.default_rng(seed)
    out = frames.copy()
    late = out["frame"] > cut
    out.loc[late, ["x", "y"]] += rng.normal(0, 6.0, (int(late.sum()), 2))
    out.loc[late, "ball_x"] += 15.0
    out.loc[late & (out["player_id"] % 2 == 0), "is_detected"] = False
    return out


def replan_both(frames, attacking, cut):
    players = home_players(frames)
    requests = [(p, mode) for p in players for mode in ("walk", "run")]  # several players and both ways, together
    run = lambda table: replan_many(context(table).builders["causal"], 10, "home", requests, attacking, (1.0, 0.5), context(table).grid, None, CONFIG, DEFENCE_DEFAULT)
    return requests, run(frames), run(change_after(frames, cut))


def schedule(frames):
    return int(round(CONFIG.step_s / 0.1)), int(round(CONFIG.delay_s * 10)), set(frames["frame"])


# WHAT IT DOES: check 1 (record of the readings): each step k reads EXACTLY the largest existing frame <= t + k Δ − delay (equality, no slack).
def check_reads(frames, attacking):
    per_step, delay, existing = schedule(frames)
    before = replan_both(frames, attacking, 10)[1]
    for k, read in enumerate(before[0]["last_read"]):
        assert read == max(f for f in existing if f <= 10 + per_step * k - delay), (k, read)


# WHAT IT DOES: check 2 (behaviour, independent of `last_read`): changing the world after the cut changes no step whose PREDICTED
#   reading (the schedule t + k Δ − delay, and not what the code says it read) is <= cut; and after the cut the ghost changes (the test is not vacuous).
#   The player's own state at t and the marker are those of t (stated).
def check_divergence(frames, attacking, cut):
    per_step, delay, _ = schedule(frames)
    requests, before, after = replan_both(frames, attacking, cut)
    safe = sum(10 + per_step * k - delay <= cut for k in range(len(before[0]["actions"])))
    assert safe >= 2
    differ = 0
    for request, a, b in zip(requests, before, after):
        assert a["actions"][:safe] == b["actions"][:safe], request
        assert np.array_equal(a["pos"][: per_step * safe + 1], b["pos"][: per_step * safe + 1]) and np.array_equal(a["vel"][: per_step * safe + 1], b["vel"][: per_step * safe + 1])
        differ += int(not np.allclose(a["pos"], b["pos"]))
    assert differ > 0


@pytest.mark.parametrize("attacking", [False, True])
def test_each_step_reads_exactly_the_latest_observed_frame_at_or_before_its_delayed_instant(frames, attacking):
    check_reads(frames, attacking)


@pytest.mark.parametrize("attacking", [False, True])
@pytest.mark.parametrize("cut", [10, 20])
def test_changing_frames_after_the_cut_never_changes_the_steps_that_read_before_it(frames, attacking, cut):
    check_divergence(frames, attacking, cut)


# TEST: both checks catch a leak, EACH ON ITS OWN. A reading of the current frame (+0 frames: the old fallback), of +3 and
#   of +6 frames (the future) is injected. Both checks must fail with each one; the behaviour one does not look at `last_read`.
def leak(monkeypatch, extra):
    delay = int(round(CONFIG.delay_s * 10))
    monkeypatch.setattr(space_mpc, "_observed", lambda builder, wanted, first=None: wanted + delay + extra)


@pytest.mark.parametrize("extra", [0, 3, 6])
@pytest.mark.parametrize("attacking", [False, True])
def test_the_reads_check_catches_an_injected_leak(frames, monkeypatch, extra, attacking):
    leak(monkeypatch, extra)
    with pytest.raises(AssertionError):
        check_reads(frames, attacking)


@pytest.mark.parametrize("extra", [0, 3, 6])
@pytest.mark.parametrize("attacking", [False, True])
@pytest.mark.parametrize("cut", [10, 20])
def test_the_behaviour_check_catches_an_injected_leak_without_looking_at_the_reads(frames, monkeypatch, extra, attacking, cut):
    leak(monkeypatch, extra)
    with pytest.raises(AssertionError):
        check_divergence(frames, attacking, cut)


def test_the_same_ghost_comes_from_many_players_together_and_from_one(ctx, frames):
    players = home_players(frames, 3)
    requests = [(p, mode) for p in players for mode in ("walk", "run")]
    for attacking in (False, True):
        together = replan_many(ctx.builders["causal"], 10, "home", requests, attacking, (1.0, 0.5), ctx.grid, None, CONFIG, DEFENCE_DEFAULT)
        for request, ghost in zip(requests, together):
            alone = replan_many(ctx.builders["causal"], 10, "home", [request], attacking, (1.0, 0.5), ctx.grid, None, CONFIG, DEFENCE_DEFAULT)[0]
            assert ghost["actions"] == alone["actions"] and np.allclose(ghost["pos"], alone["pos"], atol=1e-9)


# --- behaviour of the replanning --------------------------------------------------------------------------------------------


def runner_scene(side: float, turn_after: int | None = None, deep: bool = False):
    f = synthetic_match(seed=3, frames=91).copy().sort_values(["player_id", "frame"]).reset_index(drop=True)
    for pid, g in f.groupby("player_id"):
        k = pid % 100 - 1
        home = g["team"].iloc[0] == "home"
        x = (-48.0 if home else 48.0) if k == 0 else (-20.0 - k if home else 35.0 + k % 3)
        f.loc[g.index, "x"], f.loc[g.index, "y"] = x, 0.0 if k == 0 else (-30.0 + 6.0 * k if home else -25.0 + 5.0 * k)
    me = f.index[f.player_id == 4]
    f.loc[me, "x"], f.loc[me, "y"] = -25.0, 0.0
    runner = f.index[f.player_id == 105]
    t = f.loc[runner, "frame"].to_numpy() * 0.1
    y = side * (12.0 - 2.0 * t)
    if turn_after is not None:  # after turn_after the runner reverses to the other side
        late = f.loc[runner, "frame"].to_numpy() > turn_after
        y = np.where(late, side * (12.0 - 2.0 * turn_after * 0.1) + side * 8.0 * (t - turn_after * 0.1), y)
    f.loc[runner, "x"], f.loc[runner, "y"] = (-22.0 - 3.7 * t if deep else -10.0 - 3.0 * t), y  # `deep`: enters through the space behind the line
    f["ball_x"], f["ball_y"] = -5.0, 0.0
    for c in ("x", "y"):
        f["v" + c] = f.groupby("player_id")[c].diff().fillna(0.0) * 10
    f["speed"] = np.hypot(f.vx, f.vy)
    return f


# WHAT IT DOES: swaps the value for "minus the distance to where the runner will be, according to the observed world": a known
#   answer to test only the replanning (delay, prediction, steps).
def chase_the_space(monkeypatch):
    def evaluate(self, i, attacking, pos, vel, with_marker=True, follower=None):
        j = int(np.flatnonzero(self.st.pid == 105)[0])
        return {"v": -np.hypot(pos[:, -1, 0] - self.x[j], pos[:, -1, 1] - self.y[j])}

    monkeypatch.setattr(SpaceWorld, "evaluate", evaluate)


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_the_ghost_runs_to_the_space_the_opponent_is_heading_to(monkeypatch, side):
    chase_the_space(monkeypatch)
    f = runner_scene(side)
    c = context(f)
    ghost = replan_many(c.builders["causal"], 10, "home", [(4, "run")], True, (1.0, 0.5), c.grid, None, CONFIG, DEFENCE_DEFAULT)[0]
    target = f[(f.player_id == 105) & (f.frame == 40)][["x", "y"]].to_numpy()[0]
    start = ghost["pos"][0]
    assert np.hypot(*(ghost["pos"][-1] - target)) < 0.5 * np.hypot(*(start - target))  # gets much closer than standing still
    assert np.sign(ghost["pos"][-1, 1] - start[1]) == side and abs(ghost["pos"][-1, 1] - start[1]) > 3.0  # and to the right side
    assert len(ghost["pos"]) == 31


def test_the_replanned_ghost_reacts_to_what_it_saw_not_to_what_comes(monkeypatch):
    chase_the_space(monkeypatch)
    run = lambda table: replan_many(context(table).builders["causal"], 10, "home", [(4, "run")], True, (1.0, 0.5), context(table).grid, None, CONFIG, DEFENCE_DEFAULT)[0]
    straight, turning = run(runner_scene(1.0)), run(runner_scene(1.0, turn_after=22))
    safe = sum(read <= 22 for read in straight["last_read"])
    assert safe >= 5 and straight["actions"][:safe] == turning["actions"][:safe]
    assert np.array_equal(straight["pos"][: 3 * safe + 1], turning["pos"][: 3 * safe + 1])
    assert not np.allclose(straight["pos"], turning["pos"])  # the change shows up later, with the delay


# TEST (when defending): an opponent enters a space behind the line; the ghost follows him, but with the line restriction active (0.5 m)
#   it does not go past the teammates' line, and without the restriction it does. It does not depend on the future.
def defend(frames):
    c = context(frames)
    return replan_many(c.builders["causal"], 10, "home", [(4, "run")], False, (1.0, 0.5), c.grid, None, CONFIG, DEFENCE_DEFAULT)[0]


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_the_defending_ghost_follows_the_runner_but_the_line_rule_holds_it_back(monkeypatch, side):
    chase_the_space(monkeypatch)
    f = runner_scene(side, deep=True)
    mates = np.sort(f[(f.team == "home") & (f.frame == 0) & (f.player_id != 4)]["x"].to_numpy())
    line = mates[1]  # the 2nd deepest of the teammates without the player (the goalkeeper is the 1st)
    held = defend(f)
    assert held["fallback"] == 0 and np.sign(held["pos"][-1, 1] - held["pos"][0, 1]) == side  # goes to the opponent's side
    assert held["pos"][:, 0].min() >= line - 0.5 - 1e-6 and held["pos"][-1, 0] < held["pos"][0, 0] - 1.0  # drops back, but only to the line - 0.5 m
    monkeypatch.setattr(space_mpc, "line_allowed", lambda drop, margin=0.5: np.ones(np.shape(drop), bool))
    free = defend(f)
    assert free["pos"][:, 0].min() < line - 0.5 - 1.0  # without the rule, it went deeper: the restriction was active


def test_the_defending_ghost_reacts_to_what_it_saw_not_to_what_comes(monkeypatch):
    chase_the_space(monkeypatch)
    straight, turning = defend(runner_scene(1.0, deep=True)), defend(runner_scene(1.0, turn_after=22, deep=True))
    safe = sum(read <= 22 for read in straight["last_read"])
    assert safe >= 5 and straight["actions"][:safe] == turning["actions"][:safe]
    assert np.array_equal(straight["pos"][: 3 * safe + 1], turning["pos"][: 3 * safe + 1])
    assert not np.allclose(straight["pos"], turning["pos"])


# --- instants without an observed world ----------------------------------------------------------------------------------------


def two_periods(frames):
    first = frames[frames["frame"] <= 40]
    second = first.copy()
    second["frame"] += 45  # the 2nd period starts at frame 45; frames 41 to 44 do not exist
    second["period"] = 2
    return pd.concat([first, second], ignore_index=True)


def test_a_step_without_an_observed_frame_is_marked_and_never_reads_the_current_frame(frames):
    c = context(frames)
    players = home_players(frames, 2)
    requests = [(p, mode) for p in players for mode in ("walk", "run")]
    for attacking in (False, True):
        glued = replan_many(c.builders["causal"], 1, "home", requests, attacking, (1.0, 0.5), c.grid, None, CONFIG, DEFENCE_DEFAULT, None, None, 0)  # t = 1, delay 3: wanted = -2
        normal = replan_many(c.builders["causal"], 10, "home", requests, attacking, (1.0, 0.5), c.grid, None, CONFIG, DEFENCE_DEFAULT, None, None, 0)
        for g, n in zip(glued, normal):
            assert g["unobserved"] == 1 and g["actions"][0] == -1 and g["last_read"][0] == -1 and g["fallback"] == 0
            assert len(g["pos"]) == 31 and len(g["actions"]) == 10 and np.isfinite(g["pos"]).all()
            assert all(read <= 1 + 3 * k - 3 for k, read in enumerate(g["last_read"]) if read >= 0)
            assert n["unobserved"] == 0 and min(n["last_read"]) >= 7
    assert normal[0]["last_read"][0] == 7


def test_the_search_for_an_observed_frame_does_not_cross_into_the_previous_period(frames):
    c = context(two_periods(frames))
    assert c.first_frame == {1: 0, 2: 45}
    requests = [(home_players(frames, 1)[0], "walk")]
    limited = replan_many(c.builders["causal"], 46, "home", requests, False, (1.0, 0.5), c.grid, None, CONFIG, DEFENCE_DEFAULT, None, None, c.first_frame[2])[0]
    open_ = replan_many(c.builders["causal"], 46, "home", requests, False, (1.0, 0.5), c.grid, None, CONFIG, DEFENCE_DEFAULT)[0]
    assert limited["unobserved"] == 1 and limited["last_read"][0] == -1 and limited["last_read"][1] >= 45
    assert open_["unobserved"] == 0 and open_["last_read"][0] == 40  # without the limit it would read the end of the previous period


def test_the_marked_instants_are_excluded_from_the_measures_and_the_co(frames):
    c = context(two_periods(frames))
    rows = [(p, 2) for p in home_players(frames, 2)]
    for attacking in (False, True):
        edge = score_group(c, 46, "home", attacking, rows)
        inside = score_group(c, 50, "home", attacking, rows)
        for e, i in zip(edge, inside):
            assert e["walk_unobserved"] == e["run_unobserved"] == 1 and i["walk_unobserved"] == i["run_unobserved"] == 0
            assert np.isnan([e["walk_v"], e["run_v"], e["walk_signal_m"], e["run_end_x"]]).all() and np.isfinite(e["fact_v"])
            assert np.isfinite([i["walk_v"], i["run_v"]]).all()
        table = pd.DataFrame([{"factual_eligible": True, "is_rest": True, **e} for e in edge])
        assert readings_d27(table)["co_walk"].isna().all() and readings_d27(table)["dv_run"].isna().all()


# --- validation 5, matches, samples and prep ------------------------------------------------------------------------------------------


def attacking_table(parts):
    rows = []
    for match, (walk_out, run_out, n, unseen) in parts.items():
        for k in range(n):
            ok = k >= unseen
            rows.append({
                "match_id": match, "is_rest": True, "moment": "off_org", "walk_signal_m": (1.0 if k < walk_out else 0.0) if ok else np.nan,
                "run_signal_m": (1.0 if k < run_out else 0.0) if ok else np.nan, "walk_unobserved": 0 if ok else 1, "run_unobserved": 0 if ok else 1,
            })  # fmt: skip
    rows.append({"match_id": 5, "is_rest": True, "moment": "def_org", "walk_signal_m": 9.0, "run_signal_m": 9.0, "walk_unobserved": 0, "run_unobserved": 0})  # when defending: left out
    return pd.DataFrame(rows)


def test_the_offside_check_gives_the_fraction_per_match_counts_nans_and_flags_more_than_double_the_reference():
    t = attacking_table({1874553: (1, 2, 100, 0), 7: (1, 2, 100, 0), 8: (3, 2, 100, 0), 9: (1, 1, 100, 5)})  # 8: 3% against 1% of 1874553
    out = offside_check(t, expected=None).set_index("match_id")
    assert set(out.index) == {5, 7, 8, 9, 1874553}  # 5 only has a defending rest: it gets the flagged row, without a fraction
    assert out.loc[1874553, "offside, rest"] == pytest.approx(0.01) and out.loc[1874553, "offside, run"] == pytest.approx(0.02)
    assert bool(out.loc[8, "more than double 1874553"]) and not bool(out.loc[7, "more than double 1874553"]) and not bool(out.loc[1874553, "more than double 1874553"])
    assert out.loc[9, "no observed world, rest"] == 5 and out.loc[9, "NaN, rest"] == 0 and bool(out.loc[9, "no NaN"])  # the excluded ones are not unexpected NaN
    assert out.drop(index=5)["attacking rest instants"].tolist() == [100] * 4 and bool(out.loc[5, "no attacking rests"]) and not out.drop(index=5)["no attacking rests"].any()
    t.loc[t.index[t["match_id"] == 7][3], "walk_signal_m"] = np.nan  # unexpected NaN (the instant is marked as observed)
    broken = offside_check(t, expected=None).set_index("match_id")
    assert broken.loc[7, "NaN, rest"] == 1 and not bool(broken.loc[7, "no NaN"])


def test_the_offside_check_has_a_row_for_each_of_the_20_matches_and_marks_those_without_attacking_rests():
    t = attacking_table({1874553: (1, 2, 100, 0), 7: (1, 2, 100, 0)})  # 5 only has a defending rest
    out = offside_check(t).set_index("match_id")
    assert set(out.index) == set(ALL_MATCHES) | {5, 7}  # the 20, plus those the table brings
    empty = out.drop(index=[7, 1874553])
    assert empty["no attacking rests"].all() and (empty["attacking rest instants"] == 0).all() and empty["offside, rest"].isna().all() and empty["no NaN"].all()
    assert not bool(out.loc[1874553, "no attacking rests"]) and not bool(out.loc[7, "no attacking rests"])
    assert set(offside_check(t, expected=None)["match_id"]) == {5, 7, 1874553}  # without `expected` only the present ones (tests and smoke)
    table, rests = closing_inputs()
    summary = exclusion_summary(table, rests, offside_check(table))
    assert summary["matches without attacking rests"] == sorted((set(ALL_MATCHES) - {1874553}) | {5})


def test_the_h5b_main_sample_has_18_matches_and_the_sensitivity_has_all_20():
    from football_active_rest.config import MATCH_IDS

    main, every = h5b_matches("18", MATCH_IDS), h5b_matches("20", MATCH_IDS)
    assert len(main) == 18 and 1874553 not in main and 1886347 not in main and every == [int(m) for m in MATCH_IDS] and len(every) == 20
    with pytest.raises(ValueError):
        h5b_matches("19", MATCH_IDS)


def test_the_official_run_needs_all_20_matches_and_only_smoke_accepts_fewer():
    t = instants(calibration_rows())  # 3 matches
    with pytest.raises(ValueError, match="requires all 20"):
        classify_table(t)
    with pytest.raises(ValueError, match="requires all 20"):
        class_sensitivity(t, classify(t)[2])
    assert len(classify_table(t, expected=None)) == 3 and len(classify_table(t, expected={1, 2, 3})) == 3
    require_matches(pd.DataFrame({"match_id": sorted(ALL_MATCHES)}))
    with pytest.raises(ValueError):
        require_matches(pd.DataFrame({"match_id": sorted(ALL_MATCHES)[:19]}))


def test_the_prep_difference_reports_the_estimator_and_the_largest_damping_gap():
    a = (7, 2, {("causal", 1.3): (1.0, 0.5), ("stored", 1.3): (2.0, 0.4)})
    assert prep_difference(a, a) == {"same estimator": True, "dampings compared": 2, "largest difference (k, m)": 0.0, "only in one of the sources": []}
    b = (5, 1, {("causal", 1.3): (1.0, 0.7), ("causal", 3.0): (1.0, 0.5)})
    out = prep_difference(a, b)
    assert not out["same estimator"] and out["dampings compared"] == 1 and out["largest difference (k, m)"] == pytest.approx(0.2) and len(out["only in one of the sources"]) == 2


# --- choice test: V gains per state, pairing and the two samples --------------------------------------------------------------


def fake_ll(shift_base=0.0, shift_with=0.0, n=6):
    """ll per (state, model): the stored state is the reference; the causal one shifts the baseline and/or the models with V."""
    ll = {}
    for source, (base_shift, v_shift) in (("stored", (0.0, 0.0)), ("causal", (shift_base, shift_with))):
        for attrs, level in ((("E", "I"), -3.0), (("V", "E", "I"), -2.5), (("X", "E", "I"), -2.9), (("V", "X", "E", "I"), -2.4)):
            ll[(source, attrs)] = np.full(n, level) + np.arange(n) * 0.01 + (v_shift if "V" in attrs else base_shift)
    return ll


# TEST (the error found in review): a difference ONLY in the baseline (E + I) does not show up as a difference in the V gain. With the causal
#   baseline 0.5 lower and the models with V also 0.5 lower, the V gain is the same in both states: the difference of the gains is 0 (the
#   difference of the total likelihoods with V, which was used, would give −0.5).
def test_a_difference_only_in_the_baseline_is_not_a_difference_in_the_gain_of_v():
    ll = fake_ll(shift_base=-0.5, shift_with=-0.5)
    assert np.allclose(ll[("causal", ("V", "E", "I"))] - ll[("stored", ("V", "E", "I"))], -0.5)  # what was (wrongly) measured
    paired = h5b_paired(h5b_gains(ll))
    assert set(paired) == {"V over E + I", "V over xT + E + I"} and all(np.allclose(d, 0.0) for d in paired.values())


def test_the_paired_difference_is_the_gain_of_v_in_the_causal_state_minus_the_gain_in_the_stored_state():
    ll = fake_ll(shift_base=0.0, shift_with=0.2)  # only the model with V improves by 0.2 in the causal one: gain +0.2 in both comparisons
    gains = h5b_gains(ll)
    assert set(gains) == set(SOURCES) and np.allclose(gains["stored"]["V over E + I"], 0.5) and np.allclose(gains["causal"]["V over E + I"], 0.7)
    paired = h5b_paired(gains)
    assert np.allclose(paired["V over E + I"], 0.2) and np.allclose(paired["V over xT + E + I"], 0.2)


def h5b_arrays(n, seed, informative=True):
    rng = np.random.default_rng(seed)
    v = rng.normal(0, 1, (n, N_ACTIONS + 1))
    noise = lambda: rng.normal(0, 1, (n, N_ACTIONS + 1))
    chosen = np.argmax(3.0 * v[:, :N_ACTIONS] * informative + rng.gumbel(0, 1, (n, N_ACTIONS)), axis=1)
    return {"v": v, "e": noise(), "i": np.abs(noise()), "x": noise(), "observed": chosen}


def h5b_meta(matches, per_match, moment="off_org"):
    return pd.DataFrame({
        "match_id": np.repeat([int(m) for m in matches], per_match), "period": 1, "frame": np.tile(np.arange(per_match) * 100, len(matches)), "moment": moment,
    })  # fmt: skip


MEAN_CI = lambda diff, blocks: (float(diff.mean()), float(diff.mean()) - 0.5, float(diff.mean()) + 0.5)


def test_the_h5b_tables_have_the_18_game_main_sample_and_the_20_game_sensitivity():
    from football_active_rest.config import MATCH_IDS

    meta = h5b_meta(MATCH_IDS, 12)
    data = h5b_arrays(len(meta), 1)
    arrays = {"causal": data, "stored": data}
    gains, paired = h5b_tables(meta, lambda h: arrays, ("18", "20"), MEAN_CI, 5, 300, horizons=(1.0,))
    by = gains.groupby(["sample", "state"])["n"].first()
    assert by["18 matches (main)", SOURCES["causal"]] == 18 * 12 and by["20 matches (sensitivity)", SOURCES["stored"]] == 20 * 12
    assert sorted(gains["sample"].unique()) == ["18 matches (main)", "20 matches (sensitivity)"] and len(gains) == 4 and len(paired) == 2
    assert {"V over E + I", "V over E + I|mean", "V over xT + E + I|low", "β de V"} <= set(gains.columns)
    only18 = h5b_tables(meta, lambda h: arrays, ("18",), MEAN_CI, 5, 300, horizons=(1.0,))[0]
    assert only18["n"].unique().tolist() == [18 * 12] and (only18["V over E + I|mean"] > 0).all()  # informative V: positive gain


def test_the_h5b_gain_difference_is_zero_with_equal_states_and_equals_the_difference_of_the_means_otherwise():
    from football_active_rest.config import MATCH_IDS

    meta = h5b_meta(MATCH_IDS, 12)
    same = h5b_arrays(len(meta), 2)
    other = {**same, "e": np.random.default_rng(9).normal(0, 1, same["e"].shape)}  # only the causal state has another energy
    equal = h5b_tables(meta, lambda h: {"causal": same, "stored": same}, ("20",), MEAN_CI, 5, 300, horizons=(1.0,))[1]
    assert np.allclose(equal[["V over E + I|mean", "V over xT + E + I|mean"]].to_numpy(), 0.0)
    gains, paired = h5b_tables(meta, lambda h: {"causal": other, "stored": same}, ("20",), MEAN_CI, 5, 300, horizons=(1.0,))
    g = gains.set_index("state")
    for label in ("V over E + I", "V over xT + E + I"):
        assert paired[f"{label}|mean"].iloc[0] == pytest.approx(g.loc[SOURCES["causal"], f"{label}|mean"] - g.loc[SOURCES["stored"], f"{label}|mean"], abs=1e-12)
    assert paired["comparison"].iloc[0].startswith("gain of causal V")


def test_a_h5b_cell_needs_enough_finite_rows_and_loads_the_arrays_once_per_horizon():
    meta = h5b_meta([1, 2, 3], 50)
    data = h5b_arrays(len(meta), 3)
    blocks = np.arange(len(meta)) // 5
    assert h5b_cell({"causal": data, "stored": data}, np.ones(len(meta), bool), blocks, 5)["n"] == 150
    few = np.zeros(len(meta), bool)
    few[:60] = True
    assert h5b_cell({"causal": data, "stored": data}, few, blocks, 5) is None  # fewer than 100 rows
    broken = {**data, "v": data["v"].copy()}
    broken["v"][:10, 3] = np.nan
    assert h5b_cell({"causal": broken, "stored": data}, np.ones(len(meta), bool), blocks, 5)["n"] == 140  # rows with NaN leave in both states
    calls = []
    load = lambda h: calls.append(h) or {"causal": data, "stored": data}
    h5b_tables(meta, load, ("18", "20"), MEAN_CI, 5, 300, horizons=(1.0, 3.0))
    assert calls == [1.0, 3.0]  # once per h, and not per sample × moment


def test_the_h5b_tables_are_empty_when_no_cell_has_enough_rows():
    meta = h5b_meta([1, 2], 10)
    data = h5b_arrays(len(meta), 4)
    gains, paired = h5b_tables(meta, lambda h: {"causal": data, "stored": data}, ("20",), MEAN_CI, 5, 300, horizons=(1.0,))
    assert len(gains) == 0 and len(paired) == 0


# --- closing the classification: exclusions and validation 5 ---------------------------------------------------------------------------------


def closing_inputs(reference_walk=1, reference_run=2, nan_walk_v=0, marked=0, nan_run_v=0):
    table = attacking_table({1874553: (reference_walk, reference_run, 100, 0), 7: (1, 2, 100, marked)})
    table["walk_v"], table["run_v"] = 1.0, 1.0
    table.loc[table.index[(table["match_id"] == 7)][:marked], ["walk_v", "run_v"]] = np.nan  # the marked ones: expected NaN
    table.loc[table.index[(table["match_id"] == 7) & (table["walk_unobserved"] == 0)][:nan_walk_v], "walk_v"] = np.nan  # unmarked: unexpected NaN
    table.loc[table.index[(table["match_id"] == 7) & (table["run_unobserved"] == 0)][:nan_run_v], "run_v"] = np.nan
    rests = pd.DataFrame({"peak_frame": [10.0, 20.0, np.nan, 30.0], "inconclusive": pd.array([True, False, None, None], dtype="boolean")})  # the last one: peak without a signal
    return table, rests


def test_the_exclusion_summary_counts_the_marked_instants_the_unexpected_nans_and_the_peaks_without_a_signal():
    table, rests = closing_inputs(marked=5, nan_walk_v=2, nan_run_v=1)
    check = offside_check(table)
    summary = exclusion_summary(table, rests, check)
    assert summary["instants without an observed world (excluded)"] == 5 and summary["at rest"] == 5 and summary["outside rest"] == 0 and summary["instants"] == len(table)
    assert summary["NaN in walk_v (unmarked)"] == 2 and summary["NaN in run_v (unmarked, rests only)"] == 1
    assert summary["rests with a peak and no signal (walk_signal_m NaN)"] == 1
    assert summary["reference 1874553, offside when attacking (rest, run)"] == pytest.approx([0.01, 0.02]) and summary["warnings"] == []
    assert summary["matches with NaN when attacking"] == [7]  # the unmarked V NaN of 7 fails validation 5
    import json

    assert json.loads(json.dumps(summary)) == summary  # serialisable like exclusions.json


def test_the_exclusion_summary_warns_when_the_reference_fraction_is_zero_or_missing():
    table, rests = closing_inputs(reference_walk=0, reference_run=2)
    summary = exclusion_summary(table, rests, offside_check(table))
    assert len(summary["warnings"]) == 1 and "rest" in summary["warnings"][0] and "0" in summary["warnings"][0]
    no_reference = table[table["match_id"] != 1874553]
    missing = exclusion_summary(no_reference, rests, offside_check(no_reference))
    assert len(missing["warnings"]) == 2 and all("NaN" in w for w in missing["warnings"]) and missing["reference 1874553, offside when attacking (rest, run)"] == [None, None]


def test_the_offside_check_counts_unexpected_nan_in_v_but_not_in_the_marked_instants():
    table, _ = closing_inputs(marked=5)
    clean = offside_check(table).set_index("match_id")
    assert clean.loc[7, "NaN of V, rest"] == 0 and bool(clean.loc[7, "no NaN"])  # the 5 NaN of the marked ones do not count
    table.loc[table.index[(table["match_id"] == 7) & (table["walk_unobserved"] == 0)][0], "run_v"] = np.nan
    broken = offside_check(table).set_index("match_id")
    assert broken.loc[7, "NaN of V, run"] == 1 and not bool(broken.loc[7, "no NaN"]) and bool(broken.loc[1874553, "no NaN"])


# --- prep and reproduction -----------------------------------------------------------------------------------------------------------------


def test_the_official_prep_needs_the_20_matches_and_the_smoke_prep_never_uses_the_official_file():
    from football_active_rest.config import MATCH_IDS

    require_prep_matches(MATCH_IDS)
    with pytest.raises(ValueError, match="requires all 20"):
        require_prep_matches(list(MATCH_IDS)[:19])
    with pytest.raises(ValueError):
        require_prep_matches([])
    require_prep_matches(list(MATCH_IDS)[:3], smoke=True)
    assert prep_filename(False) == "prep.json" and prep_filename(True) != prep_filename(False)


def write_prep(folder, name, matches, key="damping_stored"):
    (folder / name).write_text(json.dumps({"matches": list(matches), key: {str(m): [] for m in matches}} if key == "damping_stored" else {key: {str(m): {} for m in matches}}))


@pytest.fixture
def preps(tmp_path):
    out, old = tmp_path / "d27", tmp_path / "prep_d25.json"
    out.mkdir()
    return out, old


def test_the_official_prep_is_only_the_complete_d27_file_and_never_falls_back_in_silence(preps):
    out, old = preps
    write_prep(out.parent, old.name, sorted(ALL_MATCHES), key="damping")
    with pytest.raises(ValueError, match="missing prep"):
        locate_prep(out, old, 1874553)  # 1874553 does not use the earlier trial's in the official run, even if it exists
    write_prep(out, "prep_smoke.json", sorted(ALL_MATCHES))
    with pytest.raises(ValueError, match="missing prep"):
        locate_prep(out, old, 7)  # the smoke one never serves the official run
    write_prep(out, "prep.json", sorted(ALL_MATCHES)[:5])
    with pytest.raises(ValueError, match="requires all 20"):
        locate_prep(out, old, 1874553)
    write_prep(out, "prep.json", sorted(ALL_MATCHES))
    info, origin, kind = locate_prep(out, old, 1874553)
    assert kind == "d27" and origin == prep_origin("prep.json", ALL_MATCHES) and is_official_origin(origin)


def test_the_smoke_prep_uses_its_own_file_and_only_the_reference_match_may_use_the_d25_one_declared(preps):
    out, old = preps
    write_prep(out.parent, old.name, sorted(ALL_MATCHES), key="damping")
    write_prep(out, "prep.json", sorted(ALL_MATCHES))  # the official one exists, but smoke does not touch it
    with pytest.raises(ValueError, match="missing prep"):
        locate_prep(out, old, 7, smoke=True)  # it falls back neither on the official one nor on the earlier trial's (only 1874553 may)
    info, origin, kind = locate_prep(out, old, 1874553, smoke=True)
    assert kind == "d25" and origin["file"] == "d25/prep.json" and not is_official_origin(origin)  # explicit case, with the origin declared
    write_prep(out, "prep_smoke.json", [7, 8, 1874553])
    for mid in (7, 1874553):
        info, origin, kind = locate_prep(out, old, mid, smoke=True)
        assert kind == "d27" and origin == prep_origin("prep_smoke.json", [7, 8, 1874553]) and not is_official_origin(origin)


def test_the_reproduction_may_use_the_d25_prep_for_the_reference_match_only_when_asked(preps):
    out, old = preps
    write_prep(out.parent, old.name, sorted(ALL_MATCHES), key="damping")
    with pytest.raises(ValueError):
        locate_prep(out, old, 1874553)
    assert locate_prep(out, old, 1874553, d25=True)[2] == "d25"
    with pytest.raises(ValueError):
        locate_prep(out, old, 7, d25=True)


def test_the_bench_does_not_need_the_official_prep_and_writes_only_in_the_smoke_folder(preps, tmp_path):
    out, old = preps
    write_prep(out.parent, old.name, sorted(ALL_MATCHES), key="damping")
    info, origin, kind = locate_prep(out, old, 1874553, d25=True)  # the bench asks for the earlier trial's (without d27/prep.json)
    assert kind == "d25" and not is_official_origin(origin)
    with pytest.raises(ValueError, match="missing prep"):
        locate_prep(out, old, 1874553)  # the official one (instants/classify/choice test) still refuses without the prep of the 20 matches
    assert bench_folder(tmp_path) == tmp_path / "d27" / "smoke" != output_folder(tmp_path, None, False)


def test_the_smoke_output_goes_to_its_own_folder_by_default_and_never_to_the_official_one(tmp_path):
    assert output_folder(tmp_path, None, False) == tmp_path / "d27"
    assert output_folder(tmp_path, None, True) == tmp_path / "d27" / "smoke"
    assert output_folder(tmp_path, tmp_path / "x", True) == tmp_path / "x"
    with pytest.raises(ValueError, match="official folder"):
        output_folder(tmp_path, tmp_path / "d27", True)
    with pytest.raises(ValueError, match="smoke folder"):
        output_folder(tmp_path, tmp_path / "d27" / "smoke", False)


def test_a_part_is_only_accepted_with_the_origin_of_the_prep_in_use_and_the_official_run_refuses_smoke_and_d25_parts():
    official, smoke = prep_origin("prep.json", ALL_MATCHES), prep_origin("prep_smoke.json", [7, 8])
    require_origin(official, official)
    require_origin(smoke, smoke, smoke=True)
    with pytest.raises(ValueError, match="no recorded prep origin"):
        require_origin(None, official)
    with pytest.raises(ValueError, match="no recorded prep origin"):
        require_origin(None, smoke=True)
    with pytest.raises(ValueError, match="official run only accepts"):
        require_origin(smoke)  # smoke part in the official run
    with pytest.raises(ValueError, match="official run only accepts"):
        require_origin(prep_origin("d25/prep.json", ALL_MATCHES), prep_origin("d25/prep.json", ALL_MATCHES))  # nor the earlier trial's
    with pytest.raises(ValueError, match="official run only accepts"):
        require_origin(prep_origin("prep.json", sorted(ALL_MATCHES)[:5]))  # nor an incomplete official prep
    with pytest.raises(ValueError, match="cannot be reused"):
        require_origin(smoke, prep_origin("prep_smoke.json", [7, 8, 9]), smoke=True)  # `--resume` with another prep (other matches)
    with pytest.raises(ValueError, match="cannot be reused"):
        require_origin(smoke, prep_origin("d25/prep.json", [7, 8]), smoke=True)  # ... or another file
    assert json.loads(json.dumps(official)) == official  # serialisable (saved next to the part)


def good_repro():
    ok = compare_column([1.0, 2.0], [1.0, 2.0])
    return {"walk.end_x": ok, "run.end_x": ok, "factual.end_x": ok}, {"walk": 0, "run": 0}, {"walk": 2, "run": 2, "factual": 2}


def test_the_reproduction_passes_only_with_zero_differences_zero_action_switches_and_compared_rows():
    columns, switches, compared = good_repro()
    assert repro_passes(columns, switches, compared, 0, True)
    assert not repro_passes(columns, {**switches, "run": 1}, compared, 0, True)  # differing action switches
    assert not repro_passes(columns, {}, compared, 0, True) and not repro_passes(columns, switches, {}, 0, True)
    assert not repro_passes(columns, switches, {**compared, "walk": 0}, 0, True)  # no row compared
    assert not repro_passes(columns, switches, compared, 1, True) and not repro_passes(columns, switches, compared, 0, False)
    assert not repro_passes({}, switches, compared, 0, True)


def test_a_column_without_comparable_pairs_or_with_a_nan_difference_fails_instead_of_counting_as_zero():
    empty = compare_column([np.nan, np.nan], [np.nan, np.nan])
    assert np.isnan(empty["largest difference"]) and empty["compared"] == 0 and empty["NaN on only one side"] == 0
    columns, switches, compared = good_repro()
    assert not repro_passes({**columns, "walk.mate_min": empty}, switches, compared, 0, True)
    lopsided = compare_column([1.0, np.nan], [1.0, 2.0])
    assert lopsided["NaN on only one side"] == 1 and not repro_passes({**columns, "x": lopsided}, switches, compared, 0, True)
    assert not repro_passes({**columns, "y": compare_column([1.0], [1.001])}, switches, compared, 0, True)  # difference above the tolerance


# --- what is measured in the real world ---------------------------------------------------------------------------------------------


def test_score_group_scores_ghosts_and_the_real_path_with_one_yardstick(ctx, frames):
    players = home_players(frames, 3)
    rows = [(p, 1) for p in players]
    for attacking in (False, True):
        scored = score_group(ctx, 10, "home", attacking, rows)
        assert len(scored) == 3
        for pid, row in zip(players, scored):
            assert {"fact_v", "walk_v", "run_v", "walk_signal_m", "run_signal_m", "fact_corridor", "walk_action0", "run_switches"} <= set(row)
            assert np.isfinite([row["fact_v"], row["walk_v"], row["run_v"]]).all() and (attacking or row["walk_v"] <= 0)
            pos, vel = ctx.real_path(10, "home", pid, 1)
            along = ctx.real.along_many(10, "home", pid, [(pos, vel, None)], attacking, rulers=("d22",))[0]
            assert row["fact_v"] == pytest.approx(np.nanmean(along["off" if attacking else "d22"]))
        alone = score_group(ctx, 10, "home", attacking, rows[:1], modes=("walk",))[0]
        assert "run_v" not in alone and alone["walk_v"] == pytest.approx(scored[0]["walk_v"]) and alone["fact_v"] == pytest.approx(scored[0]["fact_v"])


def test_the_real_line_signal_is_the_distance_behind_the_observed_mates_when_defending_and_offside_when_attacking(ctx, frames):
    pid = home_players(frames, 1)[0]
    along = {"d22": np.zeros(30), "off": np.zeros(30), "mate": np.full(30, 5.0), "behind": np.zeros(30), "offside": np.zeros(30)}
    vel = np.zeros((31, 2))
    later = ctx.builders["stored"].state(40, "home")
    mates = np.sort(later.x[later.own & (later.pid != pid)])
    ball = ctx.builders["stored"].state(10, "home").ball_x  # the ball at t (not that of t + 3 s)
    # when defending: ends behind all the teammates, and the line of the observed teammates is ahead of the ball at t -> drops back
    deep = np.tile([mates[0] - 5.0, 0.0], (31, 1))
    back = path_measures(ctx, 10, "home", pid, deep, vel, along, False)
    shallow = np.tile([mates[1] + 2.0, 0.0], (31, 1))
    keep = path_measures(ctx, 10, "home", pid, shallow, vel, along, False)
    assert back["signal_m"] >= keep["signal_m"] >= 0.0 and keep["signal_m"] == pytest.approx(0.0)
    assert np.isfinite(ball) and back["signal_m"] == pytest.approx(max(min(mates[1], min(ball, 0.0)) - min(mates[0], min(ball, 0.0)), 0.0))
    # when attacking: offside (margin 0 m) is what goes past the line of the observed opponents, with the ball at t
    opponents = np.sort(later.x[~later.own])
    line = max(opponents[-2], ctx.builders["stored"].state(10, "home").ball_x, 0.0)
    out = path_measures(ctx, 10, "home", pid, np.tile([line + 3.0, 0.0], (31, 1)), vel, along, True)
    inside = path_measures(ctx, 10, "home", pid, np.tile([line - 3.0, 0.0], (31, 1)), vel, along, True)
    assert out["signal_m"] == pytest.approx(3.0) and inside["signal_m"] == 0.0


# TEST: the signal's ball is that of t, never that of t + 3 s, when attacking and when defending: with the ball at t + 3 s very elsewhere,
#   the signal does not change (and when defending it coincides with the formula with the ball at t).
def ball_moved_scenes(frames, ball_t, ball_later):
    scene = frames.copy()
    scene.loc[scene["frame"] < 40, "ball_x"] = ball_t
    scene.loc[scene["frame"] >= 40, "ball_x"] = ball_later
    return context(scene)


def signal_inputs(c, pid):
    along = {"d22": np.zeros(30), "off": np.zeros(30), "mate": np.full(30, 5.0), "behind": np.full(30, 0.2), "offside": np.full(30, 0.2)}
    later = c.builders["stored"].state(40, "home")
    return np.zeros((31, 2)), along, later


def test_the_attacking_signal_uses_the_ball_at_t_never_the_ball_three_seconds_later(frames):
    a, b = ball_moved_scenes(frames, 5.0, 20.0), ball_moved_scenes(frames, 5.0, 50.0)
    pid = home_players(frames, 1)[0]
    vel, along, later = signal_inputs(a, pid)
    line = max(np.sort(later.x[~later.own])[-2], a.builders["stored"].state(10, "home").ball_x, 0.0)
    path = np.tile([line + 2.0, 0.0], (31, 1))
    first, second = path_measures(a, 10, "home", pid, path, vel, along, True), path_measures(b, 10, "home", pid, path, vel, along, True)
    assert first["signal_m"] == pytest.approx(2.0) and second["signal_m"] == pytest.approx(2.0)
    assert first["signal_share"] == 1.0 and second["signal_share"] == 1.0  # 0.2 m offside counts when attacking (margin 0 m)...
    defending = path_measures(a, 10, "home", pid, path, vel, along, False)
    assert defending["signal_share"] == 0.0  # ...and does not count when defending (margin 0.5 m)


def test_the_attacking_signal_changes_when_the_ball_at_t_is_ahead_of_the_second_last_opponent(frames):
    behind, ahead = ball_moved_scenes(frames, 0.0, 20.0), ball_moved_scenes(frames, 52.0, 20.0)  # the ball at t behind the line and ahead of it
    pid = home_players(frames, 1)[0]
    vel, along, later = signal_inputs(behind, pid)
    penultimate = float(np.sort(later.x[~later.own])[-2])
    assert 0.0 <= penultimate < 49.0  # the opponents' line stays behind the ball at t and the end point
    path = np.tile([penultimate + 2.0, 0.0], (31, 1))
    first, second = (path_measures(c, 10, "home", pid, path, vel, along, True)["signal_m"] for c in (behind, ahead))
    assert first == pytest.approx(2.0)  # the line is the opponents'
    assert second == 0.0 and first != second  # with the ball at t ahead of the second-to-last opponent the line is the ball's: the signal changes


def test_the_defending_signal_uses_the_ball_at_t_never_the_ball_three_seconds_later(frames):
    pid = home_players(frames, 1)[0]
    near, far = ball_moved_scenes(frames, -40.0, -10.0), ball_moved_scenes(frames, -40.0, 40.0)  # the ball at t + 3 s changes from one extreme to the other
    vel, along, later = signal_inputs(near, pid)
    mates = np.sort(later.x[later.own & (later.pid != pid)])
    path = np.tile([mates[0] - 5.0, 0.0], (31, 1))
    a, b = (path_measures(c, 10, "home", pid, path, vel, along, False)["signal_m"] for c in (near, far))
    ball = near.builders["stored"].state(10, "home").ball_x
    assert ball == pytest.approx(-40.0) and a == pytest.approx(b) and a == pytest.approx(max(min(mates[1], min(ball, 0.0)) - min(mates[0], min(ball, 0.0)), 0.0)) and a > 0.0
    changed_now = ball_moved_scenes(frames, 30.0, -10.0)  # the ball at t does change the signal: the test is not vacuous
    assert path_measures(changed_now, 10, "home", pid, path, vel, along, False)["signal_m"] != pytest.approx(a)


# TEST: without two observed opponents (NaN) at t + 3 s there is no line: the signal when attacking is NaN, not an invented number.
def test_the_attacking_signal_is_nan_without_two_finite_opponents(frames):
    scene = frames.copy()
    away = scene["team"].astype(str) == "away"
    scene.loc[away & (scene["frame"] == 40) & (scene["player_id"] != scene.loc[away, "player_id"].iloc[0]), ["x", "y"]] = np.nan
    c = context(scene)
    pid = home_players(frames, 1)[0]
    vel, along, _ = signal_inputs(c, pid)
    assert np.isnan(path_measures(c, 10, "home", pid, np.tile([30.0, 0.0], (31, 1)), vel, along, True)["signal_m"])


def test_choice_features_have_one_value_per_action_and_the_observed_one(ctx, frames):
    pid = home_players(frames, 1)[0]
    worlds: dict = {}
    for source in ("causal", "stored"):
        for attacking in (False, True):
            out = choice_features(ctx, 10, "home", pid, 1, attacking, 3.0, source, worlds)
            assert out["v"].shape == out["x"].shape == out["i"].shape == out["e"].shape == (26,) and 0 <= out["observed"] < 25
            assert np.isfinite(out["v"]).all() and (attacking or np.all(out["v"] <= 0))


# --- δ, classes and readings -------------------------------------------------------------------------------------------------------


def instants(rows):
    out = []
    for r in rows:
        rest = r.get("rest", True)
        out.append({
            "match_id": r.get("match", 1), "frame": r["frame"], "period": 1, "player_id": r.get("player", 7), "team": "home", "moment": r.get("moment", "def_org"),
            "is_rest": rest, "rest_start": r.get("rest_start", 0) if rest else -1, "in_choice": not rest, "ball_xt": r.get("xt", 0.1), "factual_eligible": r.get("eligible", True),
            "fact_v": 0.0, "walk_v": r.get("co", 0.0), "run_v": r.get("co", 0.0) + r.get("dv", 0.0), "walk_energy": 5.0, "run_energy": 5.0 + r.get("de", 0.0), "walk_action0": 1,
            "walk_signal_m": r.get("signal", 0.0), "walk_foe_end": r.get("foe", 5.0), "walk_corridor": r.get("corridor", 1.0), "fact_corridor": 1.0, "walk_mate_end": r.get("mate", 8.0),
        })  # fmt: skip
    return readings_d27(pd.DataFrame(out))


def calibration_rows(moments=("def_org",)):
    rows = []
    for match in (1, 2, 3):
        for moment in moments:
            for k in range(100):
                rows.append({"frame": 1000 + k * 10, "match": match, "rest": False, "co": float(k) / 10.0, "moment": moment})  # δ (P90) ≈ 8.9 in each match
    return rows


def test_co_is_the_ghost_of_rest_minus_what_the_player_did_and_the_run_reading_is_run_minus_rest():
    t = instants([{"frame": 0, "co": 1.5, "dv": 4.0, "de": 90.0}, {"frame": 10, "co": 0.5, "eligible": False, "dv": 2.0}])
    assert t["co_walk"].iloc[0] == pytest.approx(1.5) and np.isnan(t["co_walk"].iloc[1])  # without an eligible factual there is no CO
    assert t["dv_run"].tolist() == pytest.approx([4.0, 2.0]) and t["de_run"].iloc[0] == pytest.approx(90.0)
    reading = run_reading(t)
    assert len(reading) == 1 and reading["run_dv"].iloc[0] == pytest.approx(3.0) and reading["run_frame"].iloc[0] == 0


def test_delta_is_the_p90_of_the_other_matches_and_the_classes_need_two_consecutive_valid_instants():
    rows = calibration_rows() + [
        {"frame": 0, "co": 20.0}, {"frame": 10, "co": 20.0},  # rest A: far above δ -> reposition
        {"frame": 0, "co": 1.0, "rest_start": 5}, {"frame": 10, "co": 2.0, "rest_start": 5},  # B: below -> well positioned (another rest of the player)
        {"frame": 0, "co": 50.0, "player": 9}, {"frame": 30, "co": 50.0, "player": 9},  # C: two instants but not consecutive -> no class
    ]
    table, thresholds, rests = classify(instants(rows))
    delta = thresholds[(thresholds["match_id"] == 1) & (thresholds["moment"] == "def_org")]["delta"]
    assert delta.iloc[0] == pytest.approx(np.quantile(np.r_[np.arange(100) / 10.0, np.arange(100) / 10.0], 0.9))
    by = rests.set_index(["player_id", "rest_start"])["class"].astype(object)
    assert by[(7, 0)] == CLASSES[1] and by[(7, 5)] == CLASSES[0] and pd.isna(by[(9, 0)])


def test_class_sensitivity_changes_with_the_quantile():
    rows = calibration_rows() + [{"frame": 0, "co": 8.0}, {"frame": 10, "co": 8.0}]  # between P75 (7.4) and P90 (8.9)
    t = instants(rows)
    main = classify(t)[2]
    sens = class_sensitivity(t, main, expected=None).set_index("variant")
    assert main["class"].astype(object).iloc[0] == CLASSES[0] and sens.loc["δ at P75", "reposition"] > sens.loc["main (P90, moment x tercile)", "reposition"]
    assert sens.loc["main (P90, moment x tercile)", "change class vs the main one"] == 0.0


# --- real-line signals and INCONCLUSIVE ---------------------------------------------------------------------------------------


def test_inconclusive_marks_the_rests_whose_suggestion_ends_beyond_the_real_line_at_the_peak():
    rows = calibration_rows() + [
        {"frame": 0, "co": 20.0, "signal": 0.1}, {"frame": 10, "co": 22.0, "signal": 0.8, "foe": 12.0, "corridor": 3.0, "mate": 1.0},  # the peak is the 2nd instant: signal 0.8 -> INCONCLUSIVE
        {"frame": 0, "co": 20.0, "signal": 3.0, "rest_start": 5, "player": 8}, {"frame": 10, "co": 20.0, "signal": 0.2, "rest_start": 5, "player": 8},  # peak at the 1st (tie): signal 3.0
        {"frame": 0, "co": 30.0, "signal": 0.2, "rest_start": 9, "player": 6}, {"frame": 10, "co": 30.0, "signal": 0.2, "rest_start": 9, "player": 6},
    ]
    t = instants(rows)
    table, _, rests = classify(t)
    marked = attach_peak(rests, table[table["is_rest"]])
    by = marked.set_index(["player_id", "rest_start"])
    assert bool(by.loc[(7, 0), "inconclusive"]) and by.loc[(7, 0), "peak_signal_m"] == pytest.approx(0.8)
    assert bool(by.loc[(7, 0), "peak_empty"]) and bool(by.loc[(7, 0), "peak_away"]) and bool(by.loc[(7, 0), "peak_overlap"])
    assert bool(by.loc[(8, 5), "inconclusive"]) and not bool(by.loc[(6, 9), "inconclusive"])
    sure = marked[marked["inconclusive"].notna()]
    assert marked["inconclusive"].dtype == "boolean" and len(sure) == len(marked)
    comparison = inconclusive_comparison(marked).set_index("rests to reposition (defending)")
    assert comparison["n"].tolist() == [3, 1, 2] and list(comparison.index) == ["all", f"without {INCONCLUSIVE}", f"only {INCONCLUSIVE}"]
    assert comparison.loc[f"only {INCONCLUSIVE}", "behind the real line (m, median)"] == pytest.approx(1.9)


# TEST: each flag is NA (and not false) when any of its OWN inputs is not finite, and the fractions of the comparison
#   ignore the NA instead of counting them as false.
def test_each_flag_is_na_when_its_own_inputs_are_not_finite_and_the_comparison_ignores_the_na():
    nan = np.nan
    rows = calibration_rows() + [
        {"frame": 0, "co": 20.0, "player": 7, "foe": 12.0}, {"frame": 10, "co": 20.0, "player": 7, "foe": 12.0},  # empty: yes
        {"frame": 0, "co": 20.0, "player": 8, "foe": 3.0}, {"frame": 10, "co": 20.0, "player": 8, "foe": 3.0},  # empty: no
        {"frame": 0, "co": 20.0, "player": 9, "foe": nan}, {"frame": 10, "co": 20.0, "player": 9, "foe": nan},  # empty: NA (the other flags exist)
        {"frame": 0, "co": 20.0, "player": 6, "mate": nan}, {"frame": 10, "co": 20.0, "player": 6, "mate": nan},  # overlap: NA
    ]
    table, _, rests = classify(instants(rows))
    marked = attach_peak(rests, table[table["is_rest"]]).set_index("player_id")
    assert bool(marked.loc[7, "peak_empty"]) and not bool(marked.loc[8, "peak_empty"]) and pd.isna(marked.loc[9, "peak_empty"])
    assert not pd.isna(marked.loc[9, "peak_away"]) and not pd.isna(marked.loc[9, "peak_overlap"]) and not pd.isna(marked.loc[9, "inconclusive"])
    assert pd.isna(marked.loc[6, "peak_overlap"]) and not pd.isna(marked.loc[6, "peak_empty"]) and not pd.isna(marked.loc[6, "peak_away"])
    comparison = inconclusive_comparison(attach_peak(rests, table[table["is_rest"]])).set_index("rests to reposition (defending)")
    assert comparison.loc["all", "n"] == 4 and comparison.loc["all", "empty space (> 10 m)"] == pytest.approx(1 / 3)  # 1 yes out of 3 known (the NA does not count as false)
    assert comparison.loc["all", "< 2 m from a teammate (t+3)"] == pytest.approx(0.0)  # 3 known, none yes


# TEST: when attacking the margin is 0 m (any offside counts); when defending it is 0.5 m.
def test_the_attacking_margin_is_zero_and_the_defending_margin_is_half_a_metre():
    def rest(player, moment, signal):
        return [{"frame": 0, "co": 20.0, "signal": signal, "moment": moment, "player": player}, {"frame": 10, "co": 20.0, "signal": signal, "moment": moment, "player": player}]

    rows = calibration_rows(("off_org", "def_org")) + rest(7, "off_org", 0.2) + rest(8, "def_org", 0.2) + rest(9, "off_org", 0.0) + rest(6, "def_org", 0.6)
    table, _, rests = classify(instants(rows))
    marked = attach_peak(rests, table[table["is_rest"]]).set_index("player_id")
    assert bool(marked.loc[7, "inconclusive"]) and not bool(marked.loc[8, "inconclusive"]) and not bool(marked.loc[9, "inconclusive"]) and bool(marked.loc[6, "inconclusive"])


def test_a_rest_without_a_peak_has_no_flag():
    rests = pd.DataFrame({"match_id": [1], "player_id": [7], "period": [1], "rest_start": [0], "peak_frame": [np.nan], "class": pd.Categorical([None], categories=list(CLASSES)), "peak_moment": [None]})
    marked = attach_peak(rests, instants([{"frame": 0}]))
    assert marked["inconclusive"].isna().all()


# --- step sensitivity --------------------------------------------------------------------------------------------------------


def test_cohen_kappa():
    a = ["x", "x", "y", "y"]
    assert cohen_kappa(a, a) == 1.0 and cohen_kappa(a, ["y", "y", "x", "x"]) == -1.0 and cohen_kappa(["x"] * 4, ["x"] * 4) == 1.0
    assert cohen_kappa(["x", "x", "y", "y"], ["x", "y", "x", "y"]) == pytest.approx(0.0)


def test_the_step_sensitivity_passes_when_the_finer_step_agrees_and_fails_when_it_does_not():
    rows = calibration_rows() + [{"frame": k * 10, "co": 20.0 if k < 6 else 1.0, "rest_start": 0, "player": 7 + k // 3} for k in range(12)]
    main = classify(instants(rows))[0]
    keys = ["match_id", "player_id", "period", "frame"]
    rest = main[main["is_rest"]]
    same = rest[keys].assign(co_walk=rest["co_walk"] + 0.05)
    ok = step_sensitivity(main, same)
    assert ok["passes"] and ok["kappa"] == 1.0 and ok["ratio"] < 0.1 and ok["instants"] == 12
    flipped = rest[keys].assign(co_walk=np.where(rest["co_walk"] > 10, 1.0, 30.0))
    bad = step_sensitivity(main, flipped)
    assert not bad["passes"] and bad["kappa"] < 0.8


def test_the_sensitivity_matches_are_drawn_with_seed_27_without_repeats():
    ids = [1874553, 1886347, 1899585, 1925299, 1927964, 1953632, 1959846, 1986691, 1996435, 1996436]
    drawn = sensitivity_matches(ids)
    assert drawn == sensitivity_matches(ids) and len(set(drawn)) == 3 and set(drawn) <= set(ids) and drawn == sorted(drawn)


# --- causal estimator per match ---------------------------------------------------------------------------------------------------------


def test_the_causal_estimator_of_a_match_is_chosen_with_the_other_matches():
    # sum dp.v, sum v.v, sum dp.dp, n: the error with the best k is (dp.dp − (dp.v)² / v.v) / n
    good = {1: [10.0, 10.0, 10.0, 1.0], 2: [10.0, 10.0, 10.0, 1.0], 3: [100.0, 1.0, 1.0, 1.0]}
    bad = {1: [1.0, 10.0, 50.0, 1.0], 2: [1.0, 10.0, 50.0, 1.0], 3: [1.0, 10.0, 1.0, 1.0]}
    sums = {"5_1": bad, "7_2": good}
    assert select_estimator(sums, 3) == (7, 2)  # with match 3 left out 7_2 wins; match 3 does not count for its own choice
    assert select_estimator({"5_1": {1: [1.0, 10.0, 1.0, 1.0], 2: [1.0, 10.0, 1.0, 1.0], 3: [100.0, 1.0, 1.0, 1.0]}, "7_2": {1: [1.0, 10.0, 5.0, 1.0], 2: [1.0, 10.0, 5.0, 1.0], 3: [1.0, 1.0, 1.0, 1.0]}}, 3) == (5, 1)

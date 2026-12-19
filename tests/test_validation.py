"""Phase 5, H1 and Block A on fabricated data, where the answer is known."""
import numpy as np
import pandas as pd

from football_active_rest import validation as v
from football_active_rest.passing import XThreat

MOMENT = "off_org"


# ---------------------------------------------------------------------------------------------------------------------
# Small pieces
# ---------------------------------------------------------------------------------------------------------------------

# TEST: third and corridor from the team perspective (away attacks -x) and -1 with no ball.
def test_third_and_corridor():
    assert v.ball_third([-30.0, 0.0, 30.0, np.nan], [1, 1, 1, 1]).tolist() == [0, 1, 2, -1]
    assert v.ball_third([-30.0, 30.0], [-1, -1]).tolist() == [2, 0]  # the away team sees the pitch the other way round
    assert v.ball_third([17.5, -17.5], [1, 1]).tolist() == [2, 1]  # the boundary: 17.5 belongs to the attacking third
    assert v.ball_corridor([0.0, 11.33, -11.34, 30.0, np.nan]).tolist() == [0, 0, 1, 1, -1]


# TEST: the classical Holm: p = (0.01, 0.04, 0.03) with m = 3 gives (0.03, 0.06, 0.06); it is monotone and capped at 1.
def test_holm():
    assert np.allclose(v.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(v.holm([0.5, 0.9]), [1.0, 1.0])
    assert np.allclose(v.holm([0.001, np.nan, 0.5]), [0.003, 1.0, 1.0])
    p = np.random.default_rng(1).random(30)
    adj = v.holm(p)
    assert (adj >= p - 1e-12).all() and (adj <= 1).all()
    assert (np.diff(adj[np.argsort(p)]) >= -1e-12).all()


# TEST: the p-value formula: 2 (1 + #on the other side of 0) / (B + 1), capped at 1.
def test_boot_p_formula():
    boot = np.r_[np.full(95, 1.0), np.full(5, -1.0)]
    assert np.isclose(v.boot_p(1.0, boot), 2 * 6 / 101)
    assert v.boot_p(1.0, np.full(10, -1.0)) == 1.0
    assert np.isclose(v.boot_p(-1.0, np.r_[boot, [np.nan]]), 1.0)  # NaN sai


# TEST: the score state only uses events with frame_end <= frame, and is inverted for the opponent's team.
def test_result_state_causal_and_perspective():
    ev = pd.DataFrame({"frame_end": [10, 50, 90], "team_id": [1, 1, 2], "team_score": [0, 1, 0], "opponent_team_score": [0, 0, 1]})
    s = v.result_state(ev, [5, 10, 49, 50, 89, 90, 500], [1] * 7)
    assert s.tolist() == [0, 0, 0, 1, 1, 1, 1]  # the home team (id 1) goes ahead at 50; the event at 90 (id 2) is the same 1-0
    assert v.result_state(ev, [60, 60], [1, 2]).tolist() == [1, -1]  # the opponent sees the opposite
    changed = ev.copy()
    changed.loc[changed["frame_end"] > 60, ["team_score", "opponent_team_score"]] = [9, 0]
    assert v.result_state(changed, [60], [1]).tolist() == [1]  # changing the future changes nothing


# TEST: whoever is «at rest» at frame f needs >= 3 s already elapsed and to still be at rest at f.
def test_resting_at():
    assert v.resting_at([100, 100, 100], [200, 129, 300], 129).tolist() == [True, True, True]
    assert v.resting_at([101], [300], 129).tolist() == [False]  # only 29 frames elapsed
    assert v.resting_at([100], [128], 129).tolist() == [False]  # had already ended


# ---------------------------------------------------------------------------------------------------------------------
# H1
# ---------------------------------------------------------------------------------------------------------------------

# FACTORY: rest and movement frames in 12 matches, 6 positions x 4 moments x 3 players; the rest adds `delta` to the VR
#   only in the `planted` cells (set of (position, moment)).
def h1_frames(planted, delta=0.4, seed=0, n_games=12):
    rng = np.random.default_rng(seed)
    rows_r, rows_m = [], []
    for g in range(n_games):
        for pos in v.POSITIONS:
            for mom in v.MOMENTS4:
                for k in range(3):
                    player = g * 1000 + v.POSITIONS.index(pos) * 10 + k
                    base = rng.normal(0, 0.05)
                    for third in (0, 1):
                        add = delta if (pos, mom) in planted else 0.0
                        for _ in range(6):
                            rows_r.append((g, player, mom, third, pos, base + add + rng.normal(0, 0.3)))
                        for _ in range(9):
                            rows_m.append((g, player, mom, third, pos, base + rng.normal(0, 0.3)))
    cols = ["match_id", "player_id", "moment", "third", "position_group", "VR"]
    return pd.DataFrame(rows_r, columns=cols), pd.DataFrame(rows_m, columns=cols)


# TEST: H1 recovers the planted difference (and only it, under Holm over 24) and gives null without a difference.
def test_h1_recovers_planted_difference_and_null():
    planted = {("centre_back", "def_org"), ("winger", "off_trans")}
    rest, move = h1_frames(planted)
    cells = v.h1_cells(v.h1_strata(rest, move), range(12), n_boot=1500)
    assert len(cells) == 24
    hit = cells.loc[cells["passes"], ["position_group", "moment"]].apply(tuple, axis=1).tolist()
    assert set(hit) == planted
    assert v.h1_verdict(cells) == "confirmed"
    row = cells.set_index(["position_group", "moment"]).loc[("centre_back", "def_org")]
    assert abs(row["estimate"] - 0.4) < 0.1 and row["ci_low"] < 0.4 < row["ci_high"]
    rest0, move0 = h1_frames(set(), seed=3)
    null = v.h1_cells(v.h1_strata(rest0, move0), range(12), n_boot=1500)
    assert not null["passes"].any() and v.h1_verdict(null) == "refuted"
    assert (null["estimate"].abs() < 0.1).all()


# TEST: a significant difference but with |d| < 0.1 does not confirm; a cell without strata stays untested and counts as p = 1.
def test_h1_threshold_and_untested_cells():
    rest, move = h1_frames({("centre_back", "def_org")}, delta=0.05)
    rest = rest.loc[~((rest["position_group"] == "full_back") & (rest["moment"] == "off_org"))]  # cell without rest
    cells = v.h1_cells(v.h1_strata(rest, move), range(12), n_boot=1500)
    assert not cells["passes"].any()
    empty = cells.set_index(["position_group", "moment"]).loc[("full_back", "off_org")]
    assert not empty["tested"] and empty["p_holm"] == 1.0


# TEST: a cell that in many replicates has no strata (only 1 match with data) is not tested (< 95% valid replicates).
def test_h1_cell_with_few_valid_replicas_not_tested():
    rest, move = h1_frames(set())
    keep = (rest["position_group"] != "winger") | (rest["moment"] != "def_trans") | (rest["match_id"] == 0)
    rest = rest.loc[keep]
    cells = v.h1_cells(v.h1_strata(rest, move), range(12), n_boot=1000)
    row = cells.set_index(["position_group", "moment"]).loc[("winger", "def_trans")]
    assert row["valid_replicas"] < 0.95 and not row["tested"]


# ---------------------------------------------------------------------------------------------------------------------
# Desfechos
# ---------------------------------------------------------------------------------------------------------------------

# FACTORY: short match of 600 frames in a single period; ball at a fixed point; switchable possession.
def make_series(poss, bx=None, n=600, xt=None):
    frame = np.arange(n)
    ball = pd.DataFrame({
        "frame": frame, "period": 1, "ball_x": 40.0 if bx is None else bx, "ball_y": 0.0,
        "possession_team": poss,
    })  # fmt: skip
    return v.match_series(ball, xt or XThreat())


# TEST: the outcome is truncated at the end of the possession: the high xT that the ball reaches after the possession changes does not count for whoever
#   lost it; outside possession the contribution is 0; a window that ends early only truncates (it is never excluded).
def test_outcome_truncated_at_possession_end():
    xt = XThreat()
    bx = np.where(np.arange(600) < 130, 0.0, 40.0)  # the ball only reaches the dangerous zone of the home team at 130
    poss = np.array(["home"] * 120 + ["away"] * 480, dtype=object)  # the home team loses the ball at 120
    s = make_series(poss, bx)
    y_home, k_home = v.window_outcome(s, v.HOME, 101, 201, 1)
    assert k_home == 19 and np.isclose(y_home, float(xt.value(0.0, 0.0)))
    assert y_home < float(xt.value(40.0, 0.0))  # the high xT (from 130 on) is never counted: the home team no longer has the ball
    y_away, k_away = v.window_outcome(s, v.AWAY, 101, 201, 1)
    assert k_away == 100 - 19
    assert np.isclose(y_away, max(float(xt.value(0.0, 0.0)), float(xt.value(-40.0, 0.0))))  # the away team sees the ball the other way round
    nobody = make_series(np.array([None] * 600, dtype=object), np.full(600, 40.0))
    assert v.window_outcome(nobody, v.HOME, 101, 201, 1) == (0.0, 0)  # no possession: 0
    assert v.window_outcome(s, v.AWAY, 550, 650, 1)[1] == 50  # the window ends before time: it only truncates


# TEST: the outcome of the rests: attacking looks at the xT of the own team with possession; defending at that of the opponent, only
#   while the opponent has the ball (otherwise 0); y_prior looks at the 10 s before the start.
def test_rest_outcomes_perspective():
    poss = np.array(["home"] * 300 + ["away"] * 300, dtype=object)
    bx = np.where(np.arange(600) < 300, 30.0, -30.0)  # the home team attacks with the ball at +30; the away team with the ball at -30
    s = make_series(poss, bx)
    rests = pd.DataFrame({
        "match_id": 1, "player_id": [10, 11, 12], "team": ["home", "home", "away"], "period": 1,
        "moment_onset": ["off_org", "def_org", "def_org"], "start": [100, 100, 400], "end": [140, 140, 440],
    })  # fmt: skip
    out = v.rest_outcomes(rests, s)
    top = float(XThreat().value(30.0, 0.0))
    assert np.isclose(out["y"].iloc[0], top)  # attacking: xT of the home team with possession
    assert out["y"].iloc[1] == 0.0  # defending: the away team does not have the ball in [141, 241)
    assert out["y"].iloc[2] == 0.0  # the away team defends at 441-541 and possession is the away team's own: the opponent (home) does not have it
    assert np.isclose(out["y_prior"].iloc[0], top)  # the 10 s before the start (frames 0-99), home team with the ball
    assert out["xt_s"].iloc[0] == out["xt_e"].iloc[0] == s.xt[0, 100]


# TEST: specification I reads no frame after the start: changing the series and the events after the start of the rest
#   changes no start column (third, corridor, xT, score state, teammates VR).
def test_spec_i_reads_nothing_after_start():
    poss = np.array(["home"] * 600, dtype=object)
    bx = np.full(600, 10.0)
    s1 = make_series(poss, bx)
    bx2 = bx.copy()
    bx2[101:] = -40.0  # after the start (100)
    s2 = make_series(poss, bx2)
    rests = pd.DataFrame({"match_id": [1], "player_id": [10], "team": ["home"], "period": 1, "moment_onset": ["off_org"], "start": [100], "end": [140]})
    a, b = v.rest_outcomes(rests, s1), v.rest_outcomes(rests, s2)
    for col in ("xt_s", "third_s", "corr_s"):
        assert a[col].iloc[0] == b[col].iloc[0]
    assert a["xt_e"].iloc[0] != b["xt_e"].iloc[0]  # the end, that one, changes (it is specification F)
    # teammates VR: teammate 11 rests in [50, 400] with VR 1 until 100 and VR 100 afterwards: at f = 100 only the past counts
    all_rests = pd.DataFrame({"match_id": 1, "team": "home", "player_id": [10, 11], "start": [100, 50], "end": [140, 400]})
    scored = pd.DataFrame({"match_id": 1, "player_id": 11, "frame": np.arange(50, 400, 5), "VR": np.where(np.arange(50, 400, 5) <= 100, 1.0, 100.0)})
    m1, none1 = v.mate_vr(rests, all_rests, scored, "start")
    scored2 = scored.copy()
    scored2.loc[scored2["frame"] > 100, "VR"] = -7.0
    m2, _ = v.mate_vr(rests, all_rests, scored2, "start")
    assert m1[0] == m2[0] == 1.0 and none1[0] == 0.0
    # the same holds for the score state (tested in test_result_state_causal_and_perspective) and with no teammates it gives 0 and indicator 1
    alone = v.mate_vr(rests, all_rests.iloc[:1], scored.iloc[:0], "start")
    assert alone[0][0] == 0.0 and alone[1][0] == 1.0


# ---------------------------------------------------------------------------------------------------------------------
# Placebos
# ---------------------------------------------------------------------------------------------------------------------

# TEST: the temporal placebo never uses a rest less than 60 s earlier (nor a later one), is the most recent eligible, of the same
#   player and moment, and with none the VR is empty.
def test_temporal_placebo_only_past_and_60s_gap():
    rng = np.random.default_rng(0)
    starts = np.sort(rng.integers(0, 20000, 60))
    rests = pd.DataFrame({"match_id": 1, "player_id": 7, "moment_onset": MOMENT, "start": starts, "vr": rng.normal(size=60)})
    other = rests.assign(player_id=8, vr=999.0)
    both = pd.concat([rests, other], ignore_index=True)
    vr, used = v.temporal_placebo(both)
    ok = np.isfinite(used)
    assert (both["start"].to_numpy()[ok] - used[ok] >= 600).all()  # never less than 60 s away and never later
    assert (vr[: len(rests)][np.isfinite(vr[: len(rests)])] != 999.0).all()  # does not fetch the VR of another player
    first = rests["start"].iloc[0]
    assert not np.isfinite(vr[0]) or starts[starts <= first - 600].size > 0
    for i in np.flatnonzero(ok[: len(rests)]):  # is the most recent eligible
        eligible = starts[starts <= starts[i] - 600]
        assert used[i] == eligible.max()
        assert vr[i] == rests["vr"].iloc[np.flatnonzero(starts == used[i])[0]]
    # another moment does not count
    mixed = rests.copy()
    mixed["moment_onset"] = np.where(np.arange(60) % 2 == 0, "off_org", "def_org")
    vr2, used2 = v.temporal_placebo(mixed)
    for i in np.flatnonzero(np.isfinite(used2)):
        j = np.flatnonzero(starts == used2[i])[0]
        assert mixed["moment_onset"].iloc[j] == mixed["moment_onset"].iloc[i]


# TEST: the teammate is chosen only with data of the start frame: only the same line, same moment, another player, at rest for
#   >= 3 s and still at rest; changing what happens after the start (end of the teammate's rest, VR) does not change the choice.
def test_colleague_choice_uses_only_the_start_frame():
    base = {"match_id": 1, "team": "home", "moment_onset": MOMENT}
    all_rests = pd.DataFrame([
        {**base, "player_id": 1, "position_group": "centre_back", "start": 1000, "end": 1100},  # the real rest
        {**base, "player_id": 2, "position_group": "full_back", "start": 900, "end": 1500},  # teammate of the same line, eligible
        {**base, "player_id": 3, "position_group": "centre_back", "start": 960, "end": 1500},  # eligible
        {**base, "player_id": 4, "position_group": "winger", "start": 900, "end": 1500},  # another line
        {**base, "player_id": 5, "position_group": "centre_back", "start": 990, "end": 1500},  # only 11 frames of rest
        {**base, "player_id": 6, "position_group": "centre_back", "start": 900, "end": 990},  # had already ended
        {**base, "player_id": 7, "position_group": "centre_back", "start": 1050, "end": 1500},  # starts later
        {**base, "player_id": 8, "position_group": "centre_back", "start": 900, "end": 1500, "moment_onset": "def_org"},  # another moment
    ])  # fmt: skip
    targets = all_rests.iloc[:1]
    seen = set()
    for seed in range(40):
        pick = v.pick_colleagues(targets, all_rests, seed)
        seen.add(int(all_rests["player_id"].iloc[pick[0]]))
    assert seen == {2, 3}
    changed = all_rests.copy()
    changed.loc[changed["player_id"] == 2, "end"] = 1001  # the future of teammate 2 changes, it is still at rest at 1000
    for seed in range(10):
        assert v.pick_colleagues(targets, all_rests, seed)[0] == v.pick_colleagues(targets, changed, seed)[0]
    assert v.pick_colleagues(targets, all_rests, 5)[0] == v.pick_colleagues(targets, all_rests, 5)[0]  # deterministic
    alone = v.pick_colleagues(targets, all_rests.iloc[:1], 1)
    assert alone[0] == -1


# ---------------------------------------------------------------------------------------------------------------------
# H3 and H4 in the rests of one moment
# ---------------------------------------------------------------------------------------------------------------------

# FACTORY: rests of one moment in 14 matches, with the outcome depending on the VR in steps: `slope` per unit of VR,
#   plus an extra `dip` in the bottom decile, with the ball third confounded with the VR.
def rest_table(slope=0.01, dip=0.0, n_games=14, per_game=160, seed=0, prior_slope=0.0):
    rng = np.random.default_rng(seed)
    n = n_games * per_game
    third = rng.integers(0, 3, n)
    vr = rng.normal(0, 1, n) + 0.5 * third
    cut10 = np.quantile(vr, 0.1)
    game = np.repeat(np.arange(n_games), per_game)
    y = 0.02 * third + slope * vr + dip * (vr <= cut10) + rng.normal(0, 0.03, n) + rng.normal(0, 0.01, n_games)[game]
    y_prior = 0.02 * third + prior_slope * vr + rng.normal(0, 0.03, n)
    return pd.DataFrame({
        "match_id": game, "vr": vr, "y": y, "y_prior": y_prior, "third_s": third, "corr_s": rng.integers(0, 2, n),
        "xt_s": rng.random(n) * 0.1, "state_s": rng.integers(-1, 2, n), "quarter": rng.choice(["p1q0", "p1q1", "p2q0", "p2q1"], n),
        "position_group": rng.choice(["centre_back", "full_back", "winger"], n), "batch": np.where(game % 2 == 0, "A", "B"),
        "duration": rng.random(n) * 10 + 3, "mate_s": rng.normal(size=n), "mate_none_s": (rng.random(n) < 0.1).astype(float),
    })  # fmt: skip


# TEST: with a planted effect the high - low contrast has the right sign, the CI excludes 0, the trend follows and monotonicity
#   holds; without an effect the CI includes 0; the bottom decile with an extra drop shows up in H4.
def test_fit_moment_recovers_effects():
    plan = v.Plan.make(range(14), 600)
    up = v.fit_moment(rest_table(0.02), plan)
    assert up["h3"]["ci_low"] > 0 and up["slope"]["ci_low"] > 0 and up["monotone"]
    null = v.fit_moment(rest_table(0.0, seed=2), plan)
    assert null["h3"]["ci_low"] < 0 < null["h3"]["ci_high"] and null["slope"]["ci_low"] < 0 < null["slope"]["ci_high"]
    dip = v.fit_moment(rest_table(0.0, dip=-0.05, seed=4), plan)
    assert dip["h4"]["estimate"] < 0 and dip["h4"]["ci_high"] < 0
    assert up["n_by_category"][0] < up["n_by_category"][1] < up["n_by_category"][3] + up["n_by_category"][2]


# TEST: the VR cut points only depend on the full sample: the replicates do not recompute them (same categories in all); and the
#   same plan gives identical replicates, so that the difference real - placebo is paired.
def test_shared_plan_gives_paired_replicates():
    plan = v.Plan.make(range(14), 300)
    t = rest_table(0.02)
    a, b = v.fit_moment(t, plan), v.fit_moment(t, plan)
    assert np.array_equal(a["h3"]["boot"], b["h3"]["boot"])
    t["vr_colleague"] = t["vr"]
    paired = v.paired_placebo(t, plan, "off_org")
    assert paired["diff"]["estimate"] == 0.0 and paired["diff"]["ci_low"] == 0.0 == paired["diff"]["ci_high"]
    assert not paired["passes"]


# TEST: in the paired placebo the real one passes when the placebo is noise and the real one has an effect (predicted sign of each moment).
def test_paired_placebo_passes_with_real_effect():
    plan = v.Plan.make(range(14), 600)
    t = rest_table(0.02)
    t["vr_colleague"] = np.random.default_rng(9).permutation(t["vr"].to_numpy())
    up = v.paired_placebo(t, plan, "off_org")
    assert up["passes"] and up["placebo_null"] and up["diff"]["ci_low"] > 0
    down = v.paired_placebo(t.assign(y=-t["y"]), plan, "def_org")  # negative effect, predicted sign negative
    assert down["passes"]


# TEST: the «previous outcome» placebo is null without association and the moment is evaluable; if the VR predicts the past, it is not.
def test_moment_flags_and_verdicts():
    plan = v.Plan.make(range(14), 600)
    t = rest_table(0.02)
    main = v.fit_moment(t, plan)
    clean = v.fit_moment(t, plan, "vr", "y_prior")
    flag = v.moment_flags("off_org", main, clean)
    assert flag["evaluable"] and flag["counts_h3"] and flag["h3_expected"] and not flag["h3_opposite"]
    dirty = v.fit_moment(rest_table(0.02, prior_slope=0.02), plan, "vr", "y_prior")
    assert not v.moment_flags("off_org", main, dirty)["evaluable"]
    assert v.moment_flags("def_org", main, clean)["h3_opposite"]  # against the predicted sign in defence

    def flags(*rows):
        return [{"moment": f"m{i}", "evaluable": e, "counts_h3": c, "h3_expected": x, "h3_opposite": o, "h4_worse": w, "h4_opposite": wo, "h4_includes_zero": z}
                for i, (e, c, x, o, w, wo, z) in enumerate(rows)]  # fmt: skip

    ok = (True, True, True, False, True, False, False)
    nul = (True, False, False, False, False, False, True)
    unmet = (False, False, False, False, False, False, True)
    assert v.verdict_h3(flags(ok, ok, nul, unmet)) == ("confirmed", False)
    assert v.verdict_h3(flags(nul, nul, unmet, unmet)) == ("refuted", False)
    assert v.verdict_h3(flags(ok, nul, nul, nul)) == ("partial", False)
    assert v.verdict_h3(flags(ok, unmet, unmet, unmet)) == ("inconclusive", False)
    opposite = (True, False, False, True, False, True, False)
    assert v.verdict_h3(flags(opposite, nul, unmet, unmet)) == ("refuted", False)
    assert v.verdict_h3(flags(ok, ok, opposite, unmet)) == ("partial", True)  # conflict: flagged
    assert v.verdict_h4(flags(ok, ok, nul, unmet)) == ("confirmed", False)
    assert v.verdict_h4(flags(nul, nul, nul, unmet)) == ("refuted", False)
    assert v.verdict_h4(flags(ok, nul, (True, False, False, False, False, False, False), unmet))[0] == "partial"
    assert v.verdict_h4(flags(ok, unmet, unmet, unmet))[0] == "inconclusive"


# ---------------------------------------------------------------------------------------------------------------------
# T4
# ---------------------------------------------------------------------------------------------------------------------

# TEST: the sprint count only counts teammates who ENTER the 10 m radius while sprinting in the next 5 s (not those who were already there,
#   nor opponents, nor sprints after the 5 s).
def test_sprint_entries():
    f0 = 100
    rows = []
    for fr in range(f0, f0 + 80):
        rows += [(fr, "home", 1, 0.0, 0.0), (fr, "home", 2, 30.0, 0.0), (fr, "home", 3, 5.0, 0.0), (fr, "home", 4, 40.0, 0.0), (fr, "away", 9, 30.0, 0.0)]
    rows_df = pd.DataFrame(rows, columns=["frame", "team", "player_id", "x", "y"])
    allx = v.FrameIndex(rows_df)
    sp = rows_df.copy()
    sp.loc[(sp["player_id"] == 2) & (sp["frame"] >= f0 + 10), "x"] = 6.0  # enters sprinting at 1 s
    sp.loc[(sp["player_id"] == 4) & (sp["frame"] >= f0 + 60), "x"] = 6.0  # would enter, but only at 6 s
    sprints = v.FrameIndex(sp.loc[sp["player_id"].isin([2, 3, 4, 9])])
    sp.loc[sp["player_id"] == 9, "x"] = 3.0  # opponent: never counts
    n = v.sprint_entries(allx, v.FrameIndex(sp.loc[sp["player_id"].isin([2, 3, 4, 9])]), "home", 1, f0)
    assert n == 1  # only no. 2: no. 3 was already at 5 m at the start, no. 4 arrives late, no. 9 is an opponent
    assert v.sprint_entries(allx, sprints, "home", 99, f0) is None


# TEST: under the null (T4 independent of the counts, but with sprints shared within the play) the p-value of the permutation within the
#   play is approximately uniform. With a planted effect p is small.
def test_t4_permutation_is_uniform_under_null():
    rng = np.random.default_rng(11)
    pvals = []
    for sim in range(120):
        n_plays = 40
        play = np.repeat(np.arange(n_plays), 3)
        shared = rng.normal(0, 2.0, n_plays)[play]  # shared sprints: the whole play moves together
        count = np.round(np.maximum(0, 3 + shared + rng.normal(0, 0.3, len(play))))
        t4 = rng.normal(size=len(play)) + 0.0 * shared
        pvals.append(v.t4_permutation(t4, count, play, n_perm=200, seed=sim)["p_two_sided"])
    p = np.array(pvals)
    assert 0.35 < p.mean() < 0.65 and (p < 0.1).mean() < 0.2 and (p < 0.5).mean() > 0.35
    assert np.isclose(np.quantile(p, 0.5), 0.5, atol=0.15)
    play = np.repeat(np.arange(40), 3)
    t4 = rng.normal(size=120)
    count = 5 - 2 * (t4 > np.quantile(t4, 0.5)) + rng.normal(0, 0.5, 120)
    res = v.t4_permutation(t4, count, play, n_perm=300, seed=1)
    assert res["observed"] > 0 and res["p_one_sided"] < 0.05


# TEST: plays with a single rest drop out and are counted; the permutation does not swap values between plays.
def test_t4_permutation_drops_single_rest_lances_and_keeps_blocks():
    play = np.array([0, 0, 1, 2, 2, 2])
    t4 = np.array([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
    count = np.array([5.0, 0.0, 9.0, 1.0, 2.0, 3.0])
    res = v.t4_permutation(t4, count, play, n_perm=50, seed=0)
    assert res["n"] == 5 and res["n_dropped_single"] == 1 and res["n_plays"] == 2


# TEST: the first scored frame of the rest only counts if it is of the start moment and falls in the first 4 frames.
def test_first_scored_frame():
    rests = pd.DataFrame({"match_id": 1, "player_id": [1, 2, 3], "start": [100, 100, 100], "end": [200, 200, 200], "moment_onset": ["def_trans"] * 3})
    rows = [(1, 1, f, "def_trans", 1.0, 5.0 + f) for f in (100, 105, 110)]  # frame 100: eligible
    rows += [(1, 2, f, "def_trans", 1.0, 5.0 + f) for f in (105, 110)]  # first at 105: 5 frames later, out
    rows += [(1, 3, f, "def_trans" if f > 100 else "off_org", 1.0, 0.0) for f in (100, 104)]  # the one at 100 is of another moment; the one at 104 counts
    scored = pd.DataFrame(rows, columns=["match_id", "player_id", "frame", "moment", "VR", "T4"])
    out = v.first_scored_frame(rests, scored, ["T4"])
    assert out.set_index("player_id")["onset_frame"].to_dict() == {1: 100, 3: 104}
    assert out.set_index("player_id")["T4"].to_dict() == {1: 105.0, 3: 0.0}


# TEST: without the moment restriction (sensitivity) the teammate of another start moment can also come out.
def test_colleague_choice_without_moment_restriction():
    base = {"match_id": 1, "team": "home", "position_group": "centre_back", "start": 900, "end": 1500}
    all_rests = pd.DataFrame([
        {**base, "player_id": 1, "moment_onset": MOMENT, "start": 1000, "end": 1100},
        {**base, "player_id": 2, "moment_onset": "def_org"},
    ])  # fmt: skip
    assert v.pick_colleagues(all_rests.iloc[:1], all_rests, 1)[0] == -1
    assert v.pick_colleagues(all_rests.iloc[:1], all_rests, 1, same_moment=False)[0] == 1


# TEST: without the moment requirement (literal reading of the pre-registration) the temporal placebo fetches the closest rest of any
#   moment, always with >= 60 s of past; with the requirement, only of the same moment.
def test_temporal_placebo_without_moment_restriction():
    rests = pd.DataFrame({
        "match_id": 1, "player_id": 7, "moment_onset": ["off_org", "def_org", "off_org"], "start": [0, 1000, 2000], "vr": [1.0, 2.0, 3.0],
    })  # fmt: skip
    vr_same, used_same = v.temporal_placebo(rests)
    assert np.isnan(vr_same[1]) and vr_same[2] == 1.0 and used_same[2] == 0  # only the off_org of the start
    vr_any, used_any = v.temporal_placebo(rests, same_moment=False)
    assert np.isnan(vr_any[0]) and vr_any[1] == 1.0 and vr_any[2] == 2.0  # the most recent with >= 60 s, of any moment
    assert (rests["start"].to_numpy()[np.isfinite(used_any)] - used_any[np.isfinite(used_any)] >= 600).all()


# TEST: with equal frame_end, the score state is deterministic: the event with the most total goals wins, whatever
#   the input order of the rows.
def test_result_state_tie_on_frame_end_is_deterministic():
    ev = pd.DataFrame({"frame_end": [50, 50], "team_id": [1, 1], "team_score": [1, 0], "opponent_team_score": [0, 0]})  # 1-0 and 0-0 in the same frame
    assert v.result_state(ev, [60], [1]).tolist() == [1]
    assert v.result_state(ev.iloc[::-1], [60], [1]).tolist() == [1]
    other = pd.DataFrame({"frame_end": [50, 50], "team_id": [1, 2], "team_score": [2, 0], "opponent_team_score": [1, 1]})  # 2-1 (home) and 1-0 (away)
    assert v.result_state(other, [60], [1]).tolist() == [1]
    assert v.result_state(other.iloc[::-1], [60], [1]).tolist() == [1]


# TEST: estimate exactly 0: there is no «other side of 0», the p-value is 1.
def test_boot_p_zero_estimate_is_one():
    assert v.boot_p(0.0, np.r_[np.full(50, 1.0), np.full(50, -1.0)]) == 1.0
    assert v.boot_p(0.0, np.full(100, 1.0)) == 1.0


# TEST (regression): the Plan of a subset has exactly the matches of the subset, and in each replicate only those matches
#   are resampled (total draws = number of matches of the subset); with the 20-match Plan the total over the subset varies.
def test_subset_plan_resamples_only_subset_games():
    t = rest_table(0.02)
    sub = t.loc[t["batch"] == "A"]
    games = sorted(sub["match_id"].unique())
    plan = v.Plan.make(games, 200)
    assert plan.games.tolist() == games and plan.counts.shape == (200, len(games))
    assert (plan.counts.sum(axis=1) == len(games)).all()
    full = v.Plan.make(range(14), 200)
    on_subset = full.counts[:, full.index(games)].sum(axis=1)
    assert on_subset.std() > 0  # using the 20-match Plan leaves the weight of the subset varying
    res = v.fit_moment_subset(sub, n_boot=200)
    assert res["games"] == len(games) and res["h3"]["boot"].shape == (200,)
    direct = v.fit_moment(sub, plan)
    assert np.array_equal(res["h3"]["boot"], direct["h3"]["boot"])

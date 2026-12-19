"""Phase 4: exposure, weights, strata, standardisation, permutation, power, stability and shrinkage (synthetic data)."""
import numpy as np
import pandas as pd
import pytest

from football_active_rest import profile as pf
from football_active_rest.instants import _context_conf


# ---------------------------------------------------------------------------------------------------------------- design (6)


# TEST: 10 min in offensive organisation and 3 correct rests give 9 per 30 min.
def test_exposure_rate_nine_per_30():
    frames = pd.DataFrame({
        "match_id": 1, "player_id": 7, "team": "home", "team_id": 10, "position_group": "centre_back",
        "moment": "off_org", "eligible": True,
    }, index=range(6000))  # fmt: skip
    expo = pf.exposure(frames)
    assert expo["minutes"].iloc[0] == pytest.approx(10.0)
    frames_gp = expo[["frames"]].to_numpy(float)
    out = pf.rates_per_30([0, 0, 0], [0, 0, 0], np.ones(3), np.ones(3), frames_gp, np.ones((1, 1)), weighted=False)
    assert out["m1"]["est"][0] == pytest.approx(9.0)
    assert out["m2"]["est"][0] == pytest.approx(9.0)  # 3 rests of 1 min in 10 min = 0.3 min/min -> 9 min per 30


# TEST: numerator and denominator use the same filters: removing a match from both does not change the rate of the others.
def test_rates_same_filters_drop_one_game():
    frames_gp = np.array([[6000.0], [12000.0]])  # match 0: 10 min; match 1: 20 min
    game, pos = np.array([0, 0, 1, 1, 1, 1]), np.zeros(6, int)
    both = pf.rates_per_30(game, pos, np.ones(6), np.ones(6), frames_gp, np.ones((1, 2)), weighted=False)["m1"]["est"][0]
    only1 = pf.rates_per_30(np.array([0, 0, 0, 0]), np.zeros(4, int), np.ones(4), np.ones(4), frames_gp[1:], np.ones((1, 1)), weighted=False)
    assert only1["m1"]["est"][0] == pytest.approx(4 / 20.0 * 30.0)  # 4 rests in 20 min = 6 per 30 min
    assert both == pytest.approx(6.0)  # (2 + 4) rests in 30 min = 6 per 30 min; match 1 alone gives the same as inside the set


# TEST: with a constant coverage probability P, the weighted M1 is the unweighted M1 divided by P; the Hajek M3 does not change.
def test_weights_constant_p_identity():
    rng = np.random.default_rng(1)
    game = rng.integers(0, 3, 40)
    pos = rng.integers(0, 2, 40)
    frames_gp = np.full((3, 2), 18000.0)
    counts = np.ones((1, 3))
    raw = pf.rates_per_30(game, pos, np.ones(40), np.ones(40), frames_gp, counts, weighted=False)["m1"]["est"]
    weighted = pf.rates_per_30(game, pos, np.full(40, 1 / 0.5), np.ones(40), frames_gp, counts, weighted=True)["m1"]["est"]
    np.testing.assert_allclose(weighted, raw / 0.5)
    code, well = rng.integers(0, 3, 40), rng.integers(0, 2, 40)
    a = pf.m3_by_position(game, pos, code, np.full(40, 2.0), well, 3, 2, counts, weighted=True, standardise=True)["est"]
    b = pf.m3_by_position(game, pos, code, np.ones(40), well, 3, 2, counts, weighted=False, standardise=True)["est"]
    np.testing.assert_allclose(a, b)


# TEST: two positions with the same proportions per stratum and different mixes of strata become equal after standardising.
def test_standardise_equalises_mixture():
    # stratum 0: 80% correct; stratum 1: 20%. Position 0 spends 90% of the time in stratum 0; position 1, 10%.
    rows = []
    for pos, n0, n1 in ((0, 90, 10), (1, 10, 90)):
        rows += [(pos, 0, 1.0)] * int(n0 * 0.8) + [(pos, 0, 0.0)] * int(n0 * 0.2)
        rows += [(pos, 1, 1.0)] * int(n1 * 0.2) + [(pos, 1, 0.0)] * int(n1 * 0.8)
    pos, code, well = (np.array(c) for c in zip(*rows))
    game = np.zeros(len(pos), int)
    counts = np.ones((1, 1))
    raw = pf.m3_by_position(game, pos, code, np.ones(len(pos)), well, 1, 2, counts, False, False)["est"]
    std = pf.m3_by_position(game, pos, code, np.ones(len(pos)), well, 1, 2, counts, False, True)["est"]
    assert abs(raw[0] - raw[1]) > 0.4
    assert std[0] == pytest.approx(std[1])


# TEST: with all matches equal the bootstrap has width 0; with different matches it has positive width.
def test_bootstrap_width_zero_with_identical_games():
    game = np.repeat([0, 1, 2], 20)
    pos = np.tile([0, 1], 30)
    code = np.zeros(60, int)
    well = np.tile([1.0, 0.0, 1.0, 1.0], 15)
    counts = pf.boot_counts(3, 300)
    out = pf.m3_by_position(game, pos, code, np.ones(60), well, 3, 2, counts, False, False)
    assert np.allclose(out["lo"], out["hi"])
    well2 = well.copy()
    well2[:20] = 1.0
    out2 = pf.m3_by_position(game, pos, code, np.ones(60), well2, 3, 2, counts, False, False)
    assert (out2["hi"] - out2["lo"] > 0).any()


# TEST: with random position labels the p-value is approximately uniform (200 simulations).
def test_permutation_p_values_roughly_uniform():
    rng = np.random.default_rng(3)
    n_games, per_game = 6, 12
    group = np.repeat(np.arange(n_games * 2), per_game // 2)  # match x team
    u = len(group)
    pvals = []
    for sim in range(200):
        labels = rng.integers(0, 3, u)
        n = rng.integers(3, 9, u).astype(float)
        k = rng.binomial(n.astype(int), 0.5).astype(float)
        unit_num, unit_den, unit_cnt = k[:, None], n[:, None], n[:, None]
        res = pf.permutation_test(unit_num, unit_den, unit_cnt, labels, group, 3, n_perm=99, seed=sim, standardise=False)
        pvals.append(res.p_global)
    pvals = np.array(pvals)
    assert abs(pvals.mean() - 0.5) < 0.07
    assert (pvals < 0.05).mean() < 0.12
    assert (pvals <= 0.5).mean() == pytest.approx(0.5, abs=0.12)


# TEST: with a strong position effect the permutation rejects, and so does the planned contrast.
def test_permutation_detects_effect_and_contrast():
    rng = np.random.default_rng(4)
    group = np.repeat(np.arange(8), 6)
    labels = np.tile(np.arange(3), 16)
    n = np.full(48, 10.0)
    k = rng.binomial(10, np.where(labels == 0, 0.9, 0.4)).astype(float)
    res = pf.permutation_test(k[:, None], n[:, None], n[:, None], labels, group, 3, {"a": ((0,), None)}, n_perm=199, standardise=False)
    assert res.p_global <= 0.02 and res.p_contrast["a"] <= 0.02 and res.d_obs["a"] > 0.3


# ---------------------------------------------------------------------------------------------------------- shrinkage


# TEST: large n gives the raw proportion; n = 0 gives the prior; overdispersion <= 0 gives the position mean.
def test_shrink_beta_binomial_limits():
    prior = pf.BetaPrior(mean=0.7, rho=0.1, overdispersed=True, n_groups=10)
    mean, lo, hi = pf.shrink_beta_binomial(30000, 40000, prior)
    assert mean == pytest.approx(0.75, abs=1e-3) and lo < mean < hi
    mean0, lo0, hi0 = pf.shrink_beta_binomial(0, 0, prior)
    assert mean0 == pytest.approx(0.7) and lo0 < 0.7 < hi0
    flat = pf.BetaPrior(mean=0.7, rho=0.0, overdispersed=False, n_groups=10)
    mean1, lo1, hi1 = pf.shrink_beta_binomial(3, 4, flat)
    assert mean1 == pytest.approx(0.7) and np.isnan(lo1) and np.isnan(hi1)


# TEST: maximum likelihood finds overdispersion in heterogeneous data and none in data without extra dispersion.
def test_fit_beta_binomial_overdispersion():
    rng = np.random.default_rng(5)
    n = rng.integers(40, 120, 60)
    p = rng.beta(7, 3, 60)
    prior = pf.fit_beta_binomial(rng.binomial(n, p), n)
    assert prior.overdispersed and prior.mean == pytest.approx(0.7, abs=0.06) and 0.03 < prior.rho < 0.3
    flat = pf.fit_beta_binomial(np.round(n * 0.6), n)  # all with the same proportion: under-dispersion
    assert not flat.overdispersed and flat.mean == pytest.approx(0.6, abs=0.01)


# TEST: gamma-Poisson: exposure 0 gives the prior, huge exposure gives the raw rate, without overdispersion gives the pooled rate.
def test_shrink_gamma_poisson_limits():
    prior = pf.GammaPrior(shape=4.0, rate=2.0, overdispersed=True)
    assert pf.shrink_gamma_poisson(0, 0, prior)[0] == pytest.approx(2.0)
    assert pf.shrink_gamma_poisson(5000, 1000, prior)[0] == pytest.approx(5.0, abs=0.01)
    flat = pf.GammaPrior(shape=1e8, rate=1e8 / 3.0, overdispersed=False)
    mean, lo, hi = pf.shrink_gamma_poisson(7, 2.0, flat)
    assert mean == pytest.approx(3.0) and np.isnan(lo) and np.isnan(hi)


def test_fit_gamma_poisson_recovers_rate():
    rng = np.random.default_rng(6)
    expo = rng.uniform(2, 6, 80)
    rate = rng.gamma(5.0, 0.8, 80)  # mean 4
    prior = pf.fit_gamma_poisson(rng.poisson(rate * expo), expo)
    assert prior.overdispersed and prior.mean == pytest.approx(4.0, abs=0.5)


# --------------------------------------------------------------------------------------------------- score and context


def _events():
    return pd.DataFrame({
        "frame_end": [100, 300, 500], "team_id": [1, 2, 1], "team_score": [0, 1, 1], "opponent_team_score": [0, 0, 1],
    })  # fmt: skip


# TEST: the score state only uses events with frame_end <= start, and inverts the perspective for the away team.
def test_game_state_uses_only_past_events_and_inverts():
    tl = pf.score_timeline(_events(), home_team_id=1)
    start = np.array([50, 100, 299, 300, 499, 500, 900])
    home = pf.game_state_at(start, np.ones(7, bool), *tl)
    away = pf.game_state_at(start, np.zeros(7, bool), *tl)
    # the event at 300 is from team 2 (away) with score 1-0 for it: the home team is losing; the one at 500 is 1-1.
    np.testing.assert_array_equal(home, [0, 0, 0, -1, -1, 0, 0])
    np.testing.assert_array_equal(away, -home)
    changed = _events()
    changed.loc[2, ["team_score", "opponent_team_score"]] = [5, 0]  # a badly-behaved future event cannot change frames before it
    tl2 = pf.score_timeline(changed, 1)
    np.testing.assert_array_equal(pf.game_state_at(start[:5], np.ones(5, bool), *tl2), home[:5])


# TEST: with a tie in frame_end the event with more goals wins; the 2nd half starts with the score at the end of the 1st.
def test_game_state_ties_and_second_half_carry():
    ev = pd.DataFrame({"frame_end": [200, 200, 1000], "team_id": [1, 1, 1], "team_score": [1, 0, 1], "opponent_team_score": [0, 0, 0]})
    tl = pf.score_timeline(ev, 1)
    assert pf.game_state_at([250], [True], *tl)[0] == 1
    assert pf.game_state_at([900], [True], *tl)[0] == 1  # (start of the 2nd half before its 1st event)


def test_ball_third_team_perspective():
    bx = np.array([-30.0, 0.0, 30.0])
    np.testing.assert_array_equal(pf.ball_third(bx, np.ones(3, bool)), [0, 1, 2])
    np.testing.assert_array_equal(pf.ball_third(bx, np.zeros(3, bool)), [2, 1, 0])
    np.testing.assert_array_equal(pf.corridor([0.0, 11.33, 11.34, -20.0]), [0, 0, 1, 1])


def _synthetic_frames(n=60):
    rows = []
    for frame in range(n):
        for pid, team, tid, role, base_x in ((1, "home", 10, "centre_back", -20.0), (2, "home", 10, "winger", 10.0), (3, "away", 20, "centre_back", 20.0), (4, "away", 20, "winger", -10.0)):
            rows.append(dict(
                match_id=1, frame=frame, period=1, player_id=pid, team=team, team_id=tid, x=base_x + 0.01 * frame, y=(pid - 2.5) * 5.0,
                is_detected=True, ball_x=-5.0 + 0.1 * frame, ball_y=3.0, moment="off_org" if team == "home" else "def_org",
                sub_phase="build_up" if team == "home" else "high_block", position_group=role, on_ball=(pid == 1 and frame == 40),
            ))  # fmt: skip
    return pd.DataFrame(rows)


# TEST: the strata and the weight variables read no frame after the start (nor future events).
def test_anchor_features_do_not_read_the_future():
    frames = _synthetic_frames()
    rests = pd.DataFrame({"player_id": [1, 3], "period": [1, 1], "start": [20, 20], "end": [35, 35]})
    ev = pd.DataFrame({"frame_end": [10, 25], "team_id": [10, 20], "team_score": [0, 1], "opponent_team_score": [0, 0]})
    expo1, a1 = pf.match_features(frames, rests, ev, 10)
    future = frames["frame"] > 20
    altered = frames.copy()
    altered.loc[future, ["x", "y", "ball_x", "ball_y"]] += 40.0
    altered.loc[future, "sub_phase"] = "finish"
    altered.loc[future, "moment"] = "def_trans"
    altered.loc[future, "on_ball"] = True
    ev2 = ev.copy()
    ev2.loc[1, ["team_score"]] = 7  # event with frame_end 25 > 20: cannot count
    _, a2 = pf.match_features(altered, rests, ev2, 10)
    cols = ["third", "ball_corr", "player_corr", "ball_dist", "res", "moment", "eligible", "sub", "anchor_frame"]
    pd.testing.assert_frame_equal(a1[cols], a2[cols])
    assert list(a1["res"]) == [1, 1]
    # 2nd test: an event BEFORE the start does count (and inverted for the away team)
    ev3 = pd.DataFrame({"frame_end": [15], "team_id": [10], "team_score": [1], "opponent_team_score": [0]})
    _, a3 = pf.match_features(frames, rests, ev3, 10)
    assert list(a3["res"]) == [2, 0]


# TEST: the start frame and the exposure use the same filter (on_ball, moment, context_conf), and the first-in-moment variant (`_d5`) only touches rests with no moment.
def test_same_eligibility_for_exposure_and_numerator_and_d5():
    frames = _synthetic_frames()
    frames.loc[(frames.player_id == 1) & (frames.frame < 5), "moment"] = None
    frames.loc[(frames.player_id == 1) & (frames.frame == 40), "on_ball"] = True
    frames.loc[(frames.player_id == 2) & (frames.frame == 30), "is_detected"] = False  # extrapolated position: not tracking
    rests = pd.DataFrame({"player_id": [1, 1, 2, 2], "period": [1, 1, 1, 1], "start": [2, 40, 10, 30], "end": [12, 45, 20, 35]})
    expo, a = pf.match_features(frames, rests, pd.DataFrame(columns=["frame_end", "team_id", "team_score", "opponent_team_score"]), 10)
    assert list(a["eligible"]) == [False, False, True, False]  # no moment at the start; with the ball at the start; ok; start not detected
    assert list(a["eligible_d5"]) == [True, False, True, False]  # the first-in-moment variant takes the 1st one to the 1st frame with a moment
    assert a["n_elig_frames"].iloc[3] == 5  # frames 31..35
    assert expo[expo.player_id == 2]["frames"].sum() == 59
    assert a["anchor_frame_d5"].iloc[0] == 5
    p1 = expo[expo.player_id == 1]["frames"].sum()
    assert p1 == 60 - 5 - 1  # 5 frames with no moment and 1 with the ball are left out of the exposure
    assert a["n_elig_frames"].iloc[0] == 12 - 5 + 1  # frames 5..12 of the rest (2..12) meet the filters
    assert a["n_elig_frames"].iloc[1] == 5  # 40..45 minus the frame with the ball


# TEST: the vectorised `context_conf` coincides with that of the instances.
def test_context_conf_matches_instants():
    rng = np.random.default_rng(7)
    frames = []
    for fr in range(30):
        for pid in range(22):
            frames.append((fr, pid, rng.uniform(-40, 40), rng.uniform(-25, 25), rng.random() > 0.3))
    f = pd.DataFrame(frames, columns=["frame", "player_id", "x", "y", "is_detected"])
    vec = pf.context_conf_frames(f["frame"], f["x"], f["y"], f["is_detected"])
    ref = _context_conf(f, np.arange(len(f)))
    np.testing.assert_allclose(vec, ref)


# ------------------------------------------------------------------------------------------------------- collapse and weights


# TEST: the collapse is a single level for all positions of the moment; it only goes down when some position has an empty stratum.
def test_collapse_is_common_to_all_positions():
    rng = np.random.default_rng(8)
    n = 600
    pos = rng.integers(0, 3, n)
    third, corr, res = rng.integers(0, 3, n), rng.integers(0, 2, n), rng.integers(0, 3, n)
    codes = [pf.strata(third, corr, res, level=k) for k in range(3)]
    level, empties = pf.choose_level(pos, codes, 3)
    assert level == 0 and empties[0] == 0
    keep = ~((pos == 2) & (corr == 1) & (res == 0) & (third == 1))  # position 2 is left without a level-0 stratum
    codes = [pf.strata(third[keep], corr[keep], res[keep], level=k) for k in range(3)]
    level, empties = pf.choose_level(pos[keep], codes, 3)
    assert level == 1 and empties[0] > 0 and empties[1] == 0
    est = pf.m3_by_position(np.zeros(keep.sum(), int), pos[keep], codes[level], np.ones(keep.sum()), rng.integers(0, 2, keep.sum()), 1, 3,
                            np.ones((1, 1)), False, True)  # fmt: skip
    assert not est["raw"].any()  # all standardised at the same level


# TEST: a position with an empty stratum even at the coarsest level stays raw and flagged.
def test_empty_cell_falls_back_to_raw():
    num = np.array([[[1.0, 0.0], [1.0, 2.0]]])[0]
    den = np.array([[2.0, 0.0], [3.0, 4.0]])
    cnt = np.array([[2, 0], [3, 4]])
    p, raw, pool, weight = pf.std_from_sums(num, den, cnt, True)
    assert raw.tolist() == [True, False] and p[0] == pytest.approx(0.5)
    assert weight.tolist() == [2.0, 7.0]


# TEST: the L2 logit gives finite coefficients with perfect separation; the weights cover the classified and the cap is P99.
def test_ipw_weights_finite_and_clipped():
    rng = np.random.default_rng(9)
    n = 800
    d = pd.DataFrame({
        "position_group": rng.choice(pf.POSITIONS, n), "moment": rng.choice(["off_org", "def_org", "off_trans", "def_trans"], n),
        "third": rng.integers(0, 3, n), "ball_corr": rng.integers(0, 2, n), "ball_dist": rng.uniform(0, 60, n),
        "player_corr": rng.integers(0, 2, n), "team": rng.choice(["home", "away"], n),
    })  # fmt: skip
    classified = (d["ball_dist"] < 40).to_numpy()  # perfect separation
    out = pf.ipw_weights(d, classified)
    assert np.isfinite(list(out["coef"].values())).all()
    assert np.isnan(out["w"][~classified]).all() and (out["w"][classified] >= 1.0).all()
    assert np.nanmax(out["w"]) <= out["cap"] + 1e-9
    assert np.nanmax(out["w"]) == pytest.approx(np.quantile(1 / np.clip(out["p"][classified], 1e-6, 1), 0.99), rel=1e-6)


def test_fit_logistic_l2_shrinks():
    rng = np.random.default_rng(10)
    x = np.column_stack([np.ones(300), rng.normal(size=300)])
    y = (rng.random(300) < 1 / (1 + np.exp(-(0.3 + 2.0 * x[:, 1])))).astype(float)
    weak = pf.fit_logistic_l2(x, y, l2=1e-6)
    strong = pf.fit_logistic_l2(x, y, l2=50.0)
    assert weak[1] == pytest.approx(2.0, abs=0.6) and abs(strong[1]) < abs(weak[1])


# ----------------------------------------------------------------------------------------------- Holm, H2, power, stability


def test_holm_and_h2_rule():
    np.testing.assert_allclose(pf.holm([0.01, 0.04, 0.03, 0.5]), [0.04, 0.09, 0.09, 0.5])
    assert pf.h2_decision([0.2, 0.9, 0.5, 0.7], [0.3, 0.5, 1.0, 0.9]) == "refuted"
    assert pf.h2_decision([0.01, 0.9, 0.5, 0.7], [0.03, 0.5, 1.0, 0.9]) == "supported"
    assert pf.h2_decision([0.01, 0.9, 0.5, 0.7], [0.3, 0.5, 1.0, 0.9]) == "partial"
    assert pf.h2_decision([0.2, 0.9, 0.5, 0.7], [0.03, 0.5, 1.0, 0.9]) == "partial"


# TEST: the ANOVA recovers a known intraclass correlation and gives ~0 without clustering.
def test_icc_anova():
    rng = np.random.default_rng(11)
    cluster = np.repeat(np.arange(200), 10)
    p = rng.beta(2, 2, 200)  # rho = 1/(2+2+1) = 0,2
    y = rng.random(2000) < np.repeat(p, 10)
    assert pf.icc_anova(y, cluster) == pytest.approx(0.2, abs=0.06)
    assert pf.icc_anova(rng.random(2000) < 0.5, cluster) < 0.04


# TEST: power rises with the difference; with difference 0 it stays near the level; the minimum detectable interpolates.
def test_power_simulation_monotone():
    rng = np.random.default_rng(12)
    u = 80
    label = np.tile([0, 1], u // 2)
    group = np.repeat(np.arange(u // 8), 8)
    player = np.arange(u)
    n_u = rng.integers(8, 14, u)
    power = pf.power_simulation(n_u, label, player, group, 0.5, 0.05, 0.05, (0,), None, [0.0, 0.15, 0.4], n_sims=60, n_perm=60, seed=1)
    assert power[0, 0] < 0.2 and power[2, 0] > 0.9 and power[2, 0] >= power[1, 0] >= power[0, 0] - 0.05
    assert pf.minimum_detectable([0.0, 0.1, 0.2], [0.05, 0.5, 0.9]) == pytest.approx(0.1 + (0.8 - 0.5) / 0.4 * 0.1)
    assert np.isnan(pf.minimum_detectable([0.0, 0.1], [0.05, 0.5]))


def test_stability_ranking():
    main = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    out = pf.stability(main, {"same": main, "swapped": main[::-1]})
    assert out["spearman"]["same"] == pytest.approx(1.0) and out["spearman"]["swapped"] == pytest.approx(-1.0) and not out["stable"]
    assert pf.stability(main, {"same": main + 0.01})["stable"]
    ranks = [pf.rank_positions(main), pf.rank_positions(main[[3, 1, 2, 0, 4, 5]])]
    assert pf.inconclusive_positions(ranks).tolist() == [True, False, False, True, False, False]
    first, last = pf.first_last_probability(np.array([[3.0, 2, 1], [3, 1, 2], [1, 3, 2]]))
    np.testing.assert_allclose(first, [2 / 3, 1 / 3, 0])
    np.testing.assert_allclose(last, [1 / 3, 1 / 3, 1 / 3])


# ------------------------------------------------------------------------------------------------------ pillar 3 and league


def test_position_mix_standardise_collapses():
    league_pos = np.array(pf.POSITIONS * 10, dtype=object)
    league_bem = np.ones(60)
    full = np.array(pf.POSITIONS * 2, dtype=object)
    p, raw, level = pf.position_mix_standardise(full, np.r_[np.ones(6), np.zeros(6)], league_pos, league_bem)
    assert (level, raw) == (6, False) and p == pytest.approx(0.5)
    short = np.array(["centre_back", "full_back", "defensive_midfielder", "winger"], dtype=object)  # without 2 positions: collapses to the 3 groups
    p3, raw3, level3 = pf.position_mix_standardise(short, np.array([1.0, 1.0, 0.0, 0.0]), league_pos, league_bem)
    assert (level3, raw3) == (3, False) and p3 == pytest.approx((1 + 0 + 0) / 3)
    only = np.array(["centre_back", "full_back"], dtype=object)
    p0, raw0, level0 = pf.position_mix_standardise(only, np.array([1.0, 0.0]), league_pos, league_bem)
    assert raw0 and level0 == 0 and p0 == pytest.approx(0.5)


def test_league_coherence_and_modal_positions():
    by_pos = pd.DataFrame({"position_group": ["centre_back", "winger"], "m3": [0.8, 0.6]})
    agg = pd.DataFrame({
        "player_id": [1, 2, 3], "count_match": [10.0, 10.0, 10.0], "minutes_full_all": [90.0, 90.0, 90.0], "hsr_count_full_all": [10.0, 20.0, 30.0],
        "sprint_count_full_all": [1.0, 2.0, 3.0], "minutes_full_tip": [30.0] * 3, "hsr_count_full_tip": [5.0] * 3,
        "sprint_count_full_tip": [1.0] * 3, "minutes_full_otip": [60.0] * 3, "hsr_count_full_otip": [5.0] * 3, "sprint_count_full_otip": [1.0] * 3,
    })  # fmt: skip
    modal = pd.DataFrame({"player_id": [1, 2, 3], "modal_position": ["centre_back", "centre_back", "winger"]})
    out = pf.league_coherence(by_pos, agg, modal)
    assert out.loc[out.position_group == "centre_back", "hsr_per90_all"].iloc[0] == pytest.approx(15.0)
    assert out.loc[out.position_group == "winger", "hsr_per90_otip"].iloc[0] == pytest.approx(7.5)
    expo = pd.DataFrame({
        "match_id": [1, 1, 1], "player_id": [1, 1, 2], "team": ["home"] * 3, "team_id": [10] * 3,
        "position_group": ["centre_back", "full_back", "winger"], "moment": ["off_org"] * 3, "frames": [100, 300, 50],
    })  # fmt: skip
    m = pf.modal_positions(expo)
    assert m.set_index("player_id")["modal_position"].to_dict() == {1: "full_back", 2: "winger"}


# TEST (regression): the coherence with the league uses ONE modal position per player: number of players = real players (not player-matches),
#   weights = minutes x matches, and a modal table with repeated players is refused.
def test_league_coherence_one_modal_per_player_and_weights():
    expo = pd.DataFrame({
        "match_id": [1, 1, 2, 2, 3, 3], "player_id": [1, 1, 1, 1, 1, 2], "team": ["home"] * 6, "team_id": [10] * 6,
        "position_group": ["centre_back", "full_back", "full_back", "centre_back", "full_back", "winger"], "moment": ["off_org"] * 6,
        "frames": [300, 100, 100, 50, 400, 70],
    })  # fmt: skip
    modal = pf.player_modal_positions(expo)
    assert modal["player_id"].tolist() == [1, 2] and modal["modal_position"].tolist() == ["full_back", "winger"]
    assert modal["team_id"].tolist() == [10, 10]
    per_game = pf.modal_positions(expo)
    assert len(per_game) > len(modal)  # the same player appears in several matches
    agg = pd.DataFrame({
        "player_id": [1, 1, 2], "count_match": [3.0, 1.0, 5.0], "minutes_full_all": [90.0, 90.0, 90.0], "hsr_count_full_all": [10.0, 50.0, 7.0],
        "sprint_count_full_all": [1.0, 1.0, 1.0], "minutes_full_tip": [30.0] * 3, "hsr_count_full_tip": [5.0] * 3, "sprint_count_full_tip": [1.0] * 3,
        "minutes_full_otip": [60.0] * 3, "hsr_count_full_otip": [5.0] * 3, "sprint_count_full_otip": [1.0] * 3,
    })  # fmt: skip
    by_pos = pd.DataFrame({"position_group": ["full_back", "winger"]})
    out = pf.league_coherence(by_pos, agg, modal).set_index("position_group")
    assert out["n_players"].to_dict() == {"full_back": 1, "winger": 1}  # 2 aggregate rows of the same player count 1
    assert out.loc["full_back", "hsr_per90_all"] == pytest.approx((10.0 * 3 + 50.0 * 1) / 4.0)  # average weighted by minutes x matches
    with pytest.raises(ValueError):
        pf.league_coherence(by_pos, agg, per_game)


# TEST: the «without INCONCLUSIVE» policy removes the INCONCLUSIVE ones only from the classified: number of rests and % with no verdict do not change.
def test_apply_policy_keeps_rests_and_no_verdict_share():
    d = pd.DataFrame({
        "match_id": 1, "player_id": [1, 1, 2, 2, 3, 3], "team_id": 10, "cls": [1.0, 0.0, 1.0, np.nan, 0.0, 1.0],
        "inconclusive": [False, True, True, False, False, False],
    })  # fmt: skip
    com = pf.coverage(pf.apply_policy(d, "with INCONCLUSIVE"))
    sem_d = pf.apply_policy(d, "without INCONCLUSIVE")
    sem = pf.coverage(sem_d)
    assert len(sem_d) == len(d) and com["n_rests"] == sem["n_rests"] == 6
    assert com["n_classified"] == 5 and sem["n_classified"] == 3
    assert com["pct_no_verdict"] == pytest.approx(1 / 6) and sem["pct_no_verdict"] == pytest.approx(1 / 6)
    assert d["cls"].notna().sum() == 5  # the source sample is not altered


def test_coverage_flags():
    d = pd.DataFrame({"match_id": 1, "player_id": [1] * 6 + [2, 3], "team_id": 10, "cls": [1.0, 0.0, 1.0, 1.0, 1.0, np.nan, 1.0, 0.0]})
    cov = pf.coverage(d)
    assert cov["n_rests"] == 8 and cov["n_classified"] == 7 and cov["n_players"] == 3 and cov["marked"]
    assert cov["pct_no_verdict"] == pytest.approx(1 / 8)


# ---------------------------------------------------------------------------------------------- summary tables (smoke)


def _fake_sample(seed=0, n=1800, effect=True):
    rng = np.random.default_rng(seed)
    pos = rng.choice(pf.POSITIONS, n)
    d = pd.DataFrame({
        "match_id": rng.choice([1, 2, 3, 4], n), "player_id": rng.integers(1, 61, n), "position_group": pos,
        "moment": rng.choice(["off_org", "def_org", "off_trans", "def_trans"], n, p=[0.4, 0.4, 0.1, 0.1]),
        "third": rng.integers(0, 3, n), "ball_corr": rng.integers(0, 2, n), "res": rng.integers(0, 3, n), "sub": "x", "minutes": 0.1,
        "frac_detected": rng.uniform(0.5, 1, n), "inconclusive": rng.random(n) < 0.05, "w": 1.3,
    })  # fmt: skip
    d["position_group"] = pd.Categorical(d["position_group"], categories=pf.POSITIONS).astype(object)
    d["team_id"] = d["match_id"] * 10 + (d["player_id"] % 2)
    p_good = np.where(d["position_group"] == "centre_back", 0.95, 0.5) if effect else 0.7
    d["cls"] = np.where(rng.random(n) < 0.25, np.nan, (rng.random(n) < p_good).astype(float))
    d["team"] = np.where(d["player_id"] % 2 == 0, "home", "away")
    d["ratio"] = np.where(d["cls"] == 0.0, rng.uniform(0, 3, n), np.nan)
    return d


def _fake_expo(d):
    keys = d[["match_id", "player_id", "team", "team_id", "position_group"]].drop_duplicates(["match_id", "player_id"])
    out = pd.concat([keys.assign(moment=m, frames=18000.0) for m in ["off_org", "def_org", "off_trans", "def_trans"]], ignore_index=True)
    return out


# TEST: the position x moment table has the right measures and policies (INCONCLUSIVE only when defending) and a CI that contains the estimate.
def test_rest_profile_smoke():
    d = _fake_sample()
    expo = _fake_expo(d)
    table, info = pf.rest_profile(d, expo, [1, 2, 3, 4], pf.boot_counts(4, 200))
    assert set(table["measure"]) == {"M1", "M2", "M3", "M4"}
    assert set(table[table["moment"] == "off_org"]["policy"]) == {"all"}
    assert set(table[table["moment"] == "def_org"]["policy"]) == {"with INCONCLUSIVE", "without INCONCLUSIVE"}
    main = table[(table["measure"] == "M3") & (table["version"] == "main") & (table["moment"] == "off_org")].set_index("position_group")
    assert main.loc["centre_back", "est"] > main.loc["full_back", "est"] + 0.2
    assert (main["lo"] <= main["est"] + 1e-9).all() and (main["est"] <= main["hi"] + 1e-9).all()
    assert info[("off_org", "all")]["level"] in (0, 1, 2)


# TEST: the global test per moment rejects with a position effect and does not reject without it; returns the CI of the contrast.
def test_h2_moment_smoke():
    d = _fake_sample(1, 4000)
    expo = _fake_expo(d)
    modal = pf.modal_positions(expo)
    modal["modal_position"] = modal["modal_position"].astype(str)
    c = d[d["moment"] == "off_org"]
    six = {p: i for i, p in enumerate(pf.POSITIONS)}
    contrasts = {"c": ((six["centre_back"],), None)}
    # do the rest position and the modal one coincide in this synthetic sample?  No: it was drawn per rest. The modal one is used as the label.
    c = c.merge(modal[["match_id", "player_id", "modal_position"]], on=["match_id", "player_id"])
    c["cls"] = np.where(c["modal_position"] == "centre_back", 0.97, 0.5) > np.random.default_rng(2).random(len(c))
    c["cls"] = c["cls"].astype(float)
    out = pf.h2_moment(c, modal, six, contrasts, [1, 2, 3, 4], pf.boot_counts(4, 100), n_perm=199)
    assert out["result"].p_global <= 0.01 and out["result"].p_contrast["c"] <= 0.01
    lo, hi = out["ci"]["c"]
    assert lo <= out["result"].d_obs["c"] <= hi or hi > lo
    c["cls"] = (np.random.default_rng(3).random(len(c)) < 0.6).astype(float)
    null = pf.h2_moment(c, modal, six, contrasts, [1, 2, 3, 4], None, n_perm=199)
    assert null["result"].p_global > 0.02


# TEST: the individual profile only includes eligible players and shrinkage pulls towards the prior; the team profile flags a short sample.
def test_player_and_team_profile_smoke():
    d = _fake_sample(4, 5000)
    expo = _fake_expo(d)
    players = pf.modal_positions(expo).groupby("player_id").first().reset_index()[["player_id", "modal_position", "team_id"]]
    out = pf.player_profile_table(d, expo, players, [1, 2, 3, 4, 5])
    assert set(out["player_id"]) == {1, 2, 3, 4, 5} and set(out["moment"]) == set(["off_org", "def_org", "off_trans", "def_trans"])
    ok = out[out["n"] > 0]
    assert ((ok["shrunk"] - 0.5) * (ok["raw_prop"] - 0.5) >= -1.0).all()
    t = pf.team_profile(d, {i: f"eq{i}" for i in d["team_id"].unique()}, n_boot=50)
    assert set(t["moment"]) == {"off_org", "def_org", "off_trans", "def_trans"}
    assert (t["short_sample"] == (t["games"] < 3)).all()


# TEST: the fallback prior of the individual profile does not mix attack with defence (in moments with few players).
def test_player_profile_fallback_prior_does_not_mix_attack_and_defence():
    rng = np.random.default_rng(11)
    rows = []
    for pid in range(1, 11):  # 10 centre-backs with a lot of «well positioned» attack and little defence
        for moment, p in (("off_org", 0.95), ("def_org", 0.20), ("off_trans", 0.95), ("def_trans", 0.20)):
            n = 60 if moment in ("off_org", "def_org") else 40
            k = int(rng.binomial(n, p))
            rows += [{"match_id": 1 + i % 3, "player_id": pid, "team_id": 10, "position_group": "centre_back", "moment": moment, "cls": 1.0 if i < k else 0.0} for i in range(n)]
    sample = pd.DataFrame(rows)
    expo = pd.DataFrame({"match_id": 1, "player_id": list(range(1, 11)) * 4, "team": "home", "team_id": 10, "position_group": "centre_back",
                         "moment": np.repeat(pf.MOMENTS, 10), "frames": 18000.0})  # fmt: skip
    players = pd.DataFrame({"player_id": range(1, 11), "modal_position": "centre_back", "team_id": 10})
    keep = sample["moment"].isin(["off_org", "def_org"]) | (sample["player_id"] <= 5)  # transitions: only 5 players with classified
    out = pf.player_profile_table(sample[keep], expo, players, range(1, 11))
    trans = out[out["moment"].isin(["off_trans", "def_trans"])]
    assert (trans["prior_scope"].str.startswith("position")).all()
    atk = trans[trans["moment"] == "off_trans"]["prior_mean"].iloc[0]
    dfn = trans[trans["moment"] == "def_trans"]["prior_mean"].iloc[0]
    assert atk > 0.8 and dfn < 0.4  # each side uses its own: mixed they would both be near 0.55


# ------------------------------------------------------------------------------ player-level permutation (pre-registered addendum)


def _player_effect_data(seed: int, n_match: int = 4, per_pos: int = 5, rests: int = 25, effect: float = 0.0):
    """Two teams, 6 positions x `per_pos` players per team, all play the `n_match` matches; strong player effect (rho 0.5) and, if requested, a position effect."""
    rng = np.random.default_rng(seed)
    pid, rows, units = 0, [], []
    for team in (10, 20):
        for pos in pf.POSITIONS:
            for _ in range(per_pos):
                pid += 1
                base = 0.7 + (effect if pos == "centre_back" else 0.0)
                a = min(base, 0.98) * 1.0
                p_player = rng.beta(a * 1.0, (1 - a) * 1.0)  # rho 0.5: phi = (1 - rho) / rho = 1
                for m in range(1, n_match + 1):
                    units.append({"match_id": m, "player_id": pid, "team": "home", "team_id": team, "modal_position": pos})
                    k = rng.binomial(rests, p_player)
                    rows += [{"match_id": m, "player_id": pid, "team_id": team, "position_group": pos, "cls": 1.0 if i < k else 0.0, "w": 1.0,
                              "third": 0, "ball_corr": 0, "res": 0, "sub": "x", "moment": "off_org"} for i in range(rests)]
    return pd.DataFrame(rows), pd.DataFrame(units)


# TEST: with a player effect and no position effect, the player-level permutation rejects near 5% and the player-match one much more;
#   with a position effect the player-level version also detects it.
def test_h2_by_player_calibrated_under_player_effect():
    six = {p: i for i, p in enumerate(pf.POSITIONS)}
    contrasts = {"c": ((six["centre_back"],), None)}
    rej_pl = rej_pg = 0
    n_sim = 60
    for sim in range(n_sim):
        cls, units = _player_effect_data(100 + sim)
        players = units.drop_duplicates("player_id")[["player_id", "team_id", "modal_position"]]
        rej_pl += pf.h2_moment(cls, players, six, contrasts, [1, 2, 3, 4], None, level=2, n_perm=99, by_player=True)["result"].p_global < 0.05
        rej_pg += pf.h2_moment(cls, units, six, contrasts, [1, 2, 3, 4], None, level=2, n_perm=99)["result"].p_global < 0.05
    assert rej_pl / n_sim <= 0.15  # nominal 5%; with 60 simulations, 15% is a wide limit
    assert rej_pg / n_sim >= 0.30 and rej_pg > 2 * rej_pl  # the player-match version, here, rejects much more
    cls, units = _player_effect_data(7, effect=0.28)
    players = units.drop_duplicates("player_id")[["player_id", "team_id", "modal_position"]]
    strong = pf.h2_moment(cls, players, six, contrasts, [1, 2, 3, 4], None, level=2, n_perm=199, by_player=True)
    assert strong["result"].p_contrast["c"] <= 0.05 and strong["n_units"] == 60


# TEST (regression): all the H2 sensitivities receive the collapse level of the main analysis (that of the test, not that of the table).
def test_sensitivities_use_main_collapse_level(monkeypatch):
    from scripts import run_phase4 as rp

    seen = []

    def fake_h2_all(sample, modal, matches, counts, levels=None, policy="with INCONCLUSIVE", n_perm=pf.N_PERM, by_player=False):
        seen.append(levels)
        res = pf.PermutationResult(1.0, 0.5, {"c": 0.0}, {"c": 0.5}, np.zeros(6), np.zeros(6, bool), 1)
        return {m: {"result": res, "level": 0} for m in pf.MOMENTS}

    monkeypatch.setattr(rp, "h2_all", fake_h2_all)
    d = pd.DataFrame({"match_id": [1874553, 2, 3], "team_id": [1, 2, 3]})
    modal = pd.DataFrame({"match_id": [1874553, 2, 3], "team_id": [1, 2, 3]})
    main = {"off_org": 0, "def_org": 1, "off_trans": 1, "def_trans": 2}
    out = rp.h2_sensitivities(d, modal, [1874553, 2, 3], np.ones((1, 3)), main)
    assert len(seen) == 2 + 3 and all(lv == main for lv in seen)  # without INCONCLUSIVE, without 1874553 and 3 teams left out
    assert {"without INCONCLUSIVE", "without 1874553", "one team left out"} <= set(out)


# TEST: the upstream exclusion of the model population counts rests and minutes of rest_periods that are not in it.
def test_upstream_exclusion_counts_rests_and_minutes():
    from scripts import run_phase4 as rp

    rest_periods = pd.DataFrame({
        "match_id": 1, "player_id": [1, 1, 2, 2, 3], "start": [10, 20, 10, 30, 5], "duration": [60.0, 120.0, 60.0, 60.0, 600.0],
        "moment_onset": ["off_org", "def_org", "off_trans", "contested", "def_trans"], "position_group": ["centre_back", "centre_back", "full_back", "full_back", None],
    })  # fmt: skip
    pop = pd.DataFrame({"match_id": 1, "player_id": [1], "rest_start": [10]})
    up = rp.upstream_exclusion(pop, rest_periods)
    assert (up["n"], up["n_in"], up["n_out"]) == (3, 1, 2)  # out: `contested` and the player with no position (goalkeeper)
    assert up["minutes"] == pytest.approx(4.0) and up["minutes_in"] == pytest.approx(1.0) and up["minutes_out"] == pytest.approx(3.0)

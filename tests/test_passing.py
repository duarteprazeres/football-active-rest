"""Tests of the Phase 2 passing pieces: xT, lane interception, blocking, pass model and the carrier's options."""
import numpy as np
import pytest

from football_active_rest.passing import (
    PassModel,
    XThreat,
    compute_options,
    PASS_SIGNS,
    fit_pass_model,
    fit_xthreat,
    lane_arrays,
    lane_block,
    lane_interception,
    pass_features,
    xt_prior,
)
from tests.test_geometry import make_state


# --- xT ------------------------------------------------------------------------------------------------------------


# TEST: the starting xT grows towards the opponent's goal and is symmetric in y.
def test_xt_prior_grows_towards_goal():
    assert xt_prior(40, 0) > xt_prior(0, 0) > xt_prior(-40, 0)
    assert xt_prior(45, 10) == pytest.approx(xt_prior(45, -10))


# TEST: the default surface is symmetric in y and at each node coincides with the prior (regression: the node spacing).
def test_default_surface_is_symmetric_and_matches_prior_at_nodes():
    xt = XThreat()
    gx = -53.0 + xt.dx * np.arange(xt.nx)
    gy = -34.0 + xt.dy * np.arange(xt.ny)
    node = xt.value(gx[15], gy[3])
    assert node == pytest.approx(float(xt_prior(gx[15], gy[3])))
    for y in (3.0, 11.0, 27.0):
        assert xt.value(20.0, y) == pytest.approx(xt.value(20.0, -y), rel=1e-9)


# TEST: the interpolation returns the node value at the grid nodes, interpolates in the middle and uses the edge outside the pitch.
def test_xthreat_interpolation_and_borders():
    g = np.zeros((22, 14))
    g[11, 7] = 1.0
    xt = XThreat(g)
    cx, cy = 11 * xt.dx - 53.0, 7 * xt.dy - 34.0  # coordinates of node (11, 7), with the real node spacing
    assert xt.value(cx, cy) == pytest.approx(1.0)
    assert xt.value(cx + xt.dx / 2, cy) == pytest.approx(0.5)
    assert xt.value(cx, cy - xt.dy / 2) == pytest.approx(0.5)
    assert xt.value(500.0, 500.0) == pytest.approx(g[-1, -1])
    assert xt.value(np.array([cx, cx + 5.0]), np.array([cy, cy])).shape == (2,)


# TEST: a grid of the wrong shape is rejected.
def test_xthreat_rejects_wrong_shape():
    with pytest.raises(ValueError, match="grid must be"):
        XThreat(np.zeros((3, 3)))


# TEST: the fit pulls the surface towards the observed values where there are many events and leaves the prior where there are none.
def test_fit_xthreat_follows_data_where_there_is_data():
    rng = np.random.default_rng(0)
    x = rng.uniform(-25, 25, 20000)
    y = rng.uniform(-25, 25, 20000)
    fitted = fit_xthreat(x, y, np.full(20000, 0.3))
    assert fitted.value(0.0, 0.0) == pytest.approx(0.3, abs=0.03)
    assert fitted.value(-40.0, 25.0) == pytest.approx(XThreat().value(-40.0, 25.0), abs=0.02)  # no data: prior


# --- interception ---------------------------------------------------------------------------------------------------------


SRC, DST = (0.0, 0.0), (30.0, 0.0)


# TEST: without defenders, or with defenders far from the lane, the pass arrives (~1); a defender right on the lane cuts it (~0).
def test_lane_free_and_blocked():
    far = make_state([(0, 0)], [(15, 40)])
    on = make_state([(0, 0)], [(15, 0)])
    r_far = lane_interception(far, SRC, DST, far.team(False))
    r_on = lane_interception(on, SRC, DST, on.team(False))
    assert r_far.p_clean > 0.99
    assert r_on.p_clean < 0.05 and r_on.margin[0] < 0
    assert lane_interception(far, SRC, DST, []).p_clean == 1.0


# TEST: the closer the defender is to the lane, the less likely the pass is to arrive.
def test_lane_p_clean_decreases_as_defender_approaches():
    probs = []
    for off in (12.0, 8.0, 5.0, 3.0, 1.0, 0.0):
        s = make_state([(0, 0)], [(15, off)])
        probs.append(lane_interception(s, SRC, DST, s.team(False)).p_clean)
    assert all(a >= b - 1e-12 for a, b in zip(probs, probs[1:])) and probs[0] > probs[-1] + 0.5


# TEST: a fast defender cuts more than a slow one at the same distance; one who runs towards the lane cuts more than one who runs away.
def test_lane_uses_defender_speed_and_profile():
    fast = make_state([(0, 0)], [(15, 6)], v_max=9.5, a0=7.0)
    slow = make_state([(0, 0)], [(15, 6)], v_max=6.5, a0=4.0)
    assert lane_interception(fast, SRC, DST, fast.team(False)).p_clean < lane_interception(slow, SRC, DST, slow.team(False)).p_clean
    # the design case: defender 1 m away moving off vs defender 4 m away approaching
    away = make_state([(0, 0)], [(15, 1, 0.0, 6.0)])
    toward = make_state([(0, 0)], [(15, 4, 0.0, -8.0)])
    assert lane_interception(away, SRC, DST, away.team(False)).p_clean > lane_interception(toward, SRC, DST, toward.team(False)).p_clean


# TEST: a longer pass, which goes through the same points as the short one and some more, is never less risky (and sampling at
#   fixed intervals does not let a 60 m pass miss a defender 2 m from the lane).
def test_lane_longer_pass_is_riskier():
    s = make_state([(0, 0)], [(8, 6)])
    short = lane_interception(s, SRC, (16.0, 0.0), s.team(False)).p_clean
    long_ = lane_interception(s, SRC, (60.0, 0.0), s.team(False)).p_clean
    assert long_ <= short + 1e-12
    s2 = make_state([(0, 0)], [(41.0, 2.0)])  # defender 2 m from the lane, in the middle of a 60 m pass
    assert lane_interception(s2, SRC, (60.0, 0.0), s2.team(False)).p_clean < 0.6


# TEST: `lane_arrays` with several destinations gives the same as calling one by one.
def test_lane_arrays_matches_single_calls():
    s = make_state([(0, 0)], [(15, 3), (20, -8), (5, 12)])
    dsts = np.array([[30.0, 0.0], [25.0, 15.0], [10.0, -20.0]])
    q, margin, flight = lane_arrays(s, SRC, dsts, s.team(False))
    for r, d in enumerate(dsts):
        one = lane_interception(s, SRC, d, s.team(False))
        np.testing.assert_allclose(q[r], one.q)
        np.testing.assert_allclose(margin[r], one.margin)
        assert flight[r] == pytest.approx(one.flight)
        assert one.p_clean == pytest.approx(float(np.prod(1 - q[r])))


# --- blocking by teammates ---------------------------------------------------------------------------------------------


# TEST: a teammate on the segment blocks it (1); far away he does not block (~0); beyond the end of the segment the distance to the tip counts.
def test_lane_block():
    assert lane_block(15, 0, SRC, [DST])[0] == pytest.approx(1.0)
    assert lane_block(15, 10, SRC, [DST])[0] < 1e-6
    assert lane_block(15, 1.0, SRC, [DST])[0] == pytest.approx(np.exp(-0.5))
    assert lane_block(33, 0, SRC, [DST])[0] == pytest.approx(np.exp(-0.5 * 9))  # 3 m beyond the tip
    assert lane_block(-3, 0, SRC, [DST])[0] == pytest.approx(np.exp(-0.5 * 9))  # 3 m before the origin
    assert lane_block(5, 5, SRC, np.array([[30.0, 0.0], [0.0, 30.0]])).shape == (2,)


# --- pass model ----------------------------------------------------------------------------------------------------------


# TEST: IRLS recovers the true coefficients from noiseless data (fractional target).
def test_fit_pass_model_recovers_coefficients():
    rng = np.random.default_rng(1)
    n = 4000
    X = pass_features(rng.uniform(3, 40, n), rng.uniform(0.05, 0.99, n), rng.uniform(-1.5, 1.5, n), rng.uniform(0, 1, n), rng.uniform(-1, 1, n))
    true = np.array([0.8, -0.6, -0.02, 0.5, 0.3, -1.0, 0.4])  # respects the signs of PASS_SIGNS
    y = 1 / (1 + np.exp(-X @ true))
    fitted = fit_pass_model(X, y)
    np.testing.assert_allclose(fitted.coef, true, atol=0.02)
    np.testing.assert_allclose(fitted.predict(X), y, atol=1e-3)


# TEST: a FIXED coefficient enters the calculation without being fitted or sign-tested: the others are recovered, the fixed one stays as
# given, and an open lane comes to be worth less at 55 m than at 8 m (the defect the fit to the events had).
def test_fit_pass_model_with_a_fixed_distance_coefficient():
    rng = np.random.default_rng(8)
    n = 6000
    X = pass_features(rng.uniform(3, 50, n), rng.uniform(0.05, 0.99, n), rng.uniform(-1.5, 1.5, n), rng.uniform(0, 1, n), rng.uniform(-1, 1, n))
    true = np.array([1.5, -0.6, 0.0, 0.5, 0.3, -1.0, 0.1])
    y = 1 / (1 + np.exp(-X @ true))
    fit = fit_pass_model(X, y, fixed={1: -0.6, 2: 0.0})
    assert fit.coef[1] == -0.6 and fit.coef[2] == 0.0
    np.testing.assert_allclose(fit.coef[[0, 3, 4, 5]], true[[0, 3, 4, 5]], atol=0.05)
    near, far = (fit.predict(pass_features([d], [0.98], [1.0], [0.05], [1.0]))[0] for d in (8.0, 55.0))
    assert far < near - 0.2
    # without the fixed coefficient, data without the distance effect give the same probability at 8 m and at 55 m
    flat = 1 / (1 + np.exp(-(X @ np.array([1.5, 0.0, 0.0, 0.5, 0.3, -1.0, 0.1]))))
    free = fit_pass_model(X, flat)
    assert free.coef[1] == pytest.approx(0.0, abs=0.05)


# TEST: with data in which pressure INCREASES the probability (selection bias of the events), the fit with sign constraints
# does not accept that coefficient (it stays at 0) and all the signs respect PASS_SIGNS; without constraints, it accepted it.
def test_fit_pass_model_enforces_sign_constraints():
    rng = np.random.default_rng(2)
    n = 5000
    X = pass_features(rng.uniform(3, 40, n), rng.uniform(0.05, 0.99, n), rng.uniform(-1.5, 1.5, n), rng.uniform(0, 1, n), rng.uniform(-1, 1, n))
    wrong = np.array([0.5, -0.4, 0.0, 0.8, 0.3, +1.2, 0.2])  # pressure with the wrong sign
    y = 1 / (1 + np.exp(-X @ wrong))
    free = fit_pass_model(X, y, signs=None)
    assert free.coef[5] > 0.5  # without a constraint, it accepts it
    con = fit_pass_model(X, y)
    signs = np.array(PASS_SIGNS)
    assert np.all(signs * con.coef >= -1e-12)
    assert con.coef[5] == 0.0


# TEST (the reason for the constraints): with correctly signed coefficients, removing a defender never worsens the probability of any
# pass, so the coverage shadow (P without the defender - P with him) is >= 0.
def test_removing_a_defender_never_hurts_with_constrained_coefficients():
    s = options_state()
    good = PassModel(np.array([0.2, -0.4, -0.05, 0.6, 0.4, -0.3, 0.0]))
    for drop in (4, 5):
        full, without = compute_options(s, XThreat(), good), compute_options(s, XThreat(), good, drop_defender=drop)
        assert np.all(without.p >= full.p - 1e-12)


# TEST: the default model's probabilities are in (0, 1) and fall with distance and with pressure.
def test_default_pass_model_is_sensible():
    m = PassModel()
    base = dict(p_clean=0.8, margin_min=0.5, cos_forward=0.5)
    near = m.predict(pass_features([8.0], pressure_recv=[0.1], **base))[0]
    far = m.predict(pass_features([40.0], pressure_recv=[0.1], **base))[0]
    pressed = m.predict(pass_features([8.0], pressure_recv=[0.9], **base))[0]
    assert 0 < far < near < 1 and pressed < near


# TEST: saving and loading the model changes nothing.
def test_pass_model_roundtrip(tmp_path):
    m = PassModel(np.arange(7) / 10)
    m.save(tmp_path / "m.json")
    np.testing.assert_allclose(PassModel.load(tmp_path / "m.json").coef, m.coef)


# --- carrier options -----------------------------------------------------------------------------------------------


def options_state():
    # carrier (index 0) at (0, 0); teammates: 1 free at (20, -10), 2 with a defender on the lane at (20, 10), 3 is the GK (left out)
    s = make_state([(0, 0), (20, -10), (20, 10), (-40, 0)], [(10, 5), (30, 20)], ball=(0.5, 0.0), carrier=0, gk_own=(3,))
    s.possession_own = True
    return s


# TEST: the options are the outfield teammates minus the carrier and the goalkeeper; the value is p * xT; the blocked receiver is worth less.
def test_options_exclude_carrier_and_goalkeeper_and_rank_open_receivers():
    s = options_state()
    o = compute_options(s, XThreat(), PassModel())
    assert sorted(o.idx.tolist()) == [1, 2]
    np.testing.assert_allclose(o.v, o.p * o.xt)
    free, covered = o.p[o.idx == 1][0], o.p[o.idx == 2][0]
    assert free > covered
    assert o.q.shape == (2, 2) and o.dst.shape == (2, 2)


# TEST: removing the defender who blocks a receiver increases the probability of that pass; the other receivers do not get worse.
def test_options_drop_defender_helps_the_covered_receiver():
    s = options_state()
    full = compute_options(s, XThreat(), PassModel())
    without = compute_options(s, XThreat(), PassModel(), drop_defender=4)  # the defender at (10, 5) blocks the pass to (20, 10)
    k = list(full.idx).index(2)
    assert without.p[k] > full.p[k] + 0.05
    assert np.all(without.p >= full.p - 1e-9)


# TEST: without a carrier, or with an opposing team's carrier, there are no options; seen from the other side there are.
def test_options_require_a_carrier_of_the_own_team():
    s = options_state()
    assert compute_options(s.flipped(), XThreat(), PassModel()) is None  # the carrier is now an opponent
    s.carrier = -1
    assert compute_options(s, XThreat(), PassModel()) is None
    opp = make_state([(10, 5), (30, 20)], [(0, 0), (20, -10), (20, 10)], ball=(0.5, 0.0), carrier=2)
    assert compute_options(opp.flipped(), XThreat(), PassModel()) is not None  # the carrier's team becomes `own`

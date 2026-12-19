"""Tests of the ball-loss probability model (p_loss) and of the `rest_value` API."""
import numpy as np
import pandas as pd
import pytest

from football_active_rest.config import P_LOSS_DEFAULT
from football_active_rest.factors import FrameContext
from football_active_rest.loss import LOSS_FEATURES, LossModel, auc_score, loss_features
from football_active_rest.passing import fit_pass_model
from football_active_rest.reference import FactorReference
from football_active_rest.rest_value import compute_raw, rest_value, score
from football_active_rest.geometry import FrameBuilder
from tests.test_geometry import make_state
from tests.test_rest_value import full_frames, unit_reference


def carrier_scene(opp, ball=(0.0, 0.0), v=(0.0, 0.0)):
    own = [(0.0, 0.0, v[0], v[1]), (20, 10), (20, -10)]
    s = make_state(own, opp, ball=ball, carrier=0)
    s.possession_own = True
    return s


# TEST: the features exist only if the team has the ball; more opponents close by give more pressure and more opponents within 8 m.
def test_loss_features_depend_on_pressure():
    free = loss_features(FrameContext(carrier_scene([(40, 25), (35, -25)])))
    pressed = loss_features(FrameContext(carrier_scene([(1.5, 0.5), (3.0, -2.0)])))
    assert len(free) == len(LOSS_FEATURES) and free[0] == 1.0
    assert pressed[1] > free[1] and pressed[2] > free[2]  # pressure and opponents within 8 m
    s = carrier_scene([(10, 0)])
    s.possession_own = False
    assert loss_features(FrameContext(s)) is None
    s.possession_own, s.carrier = True, -1
    assert loss_features(FrameContext(s)) is None


# TEST: the pressure on the carrier in the loss model is STATIC: an opponent running towards the carrier or moving away gives the same
# pressure feature as a stationary one at the same distance (the opponents' velocity does not enter); the distance does.
def test_loss_pressure_ignores_opponent_velocity():
    base = loss_features(FrameContext(carrier_scene([(12.0, 0.0)])))
    toward = loss_features(FrameContext(carrier_scene([(12.0, 0.0, -7.0, 0.0)])))
    away = loss_features(FrameContext(carrier_scene([(12.0, 0.0, 7.0, 0.0)])))
    assert toward[1] == pytest.approx(base[1]) and away[1] == pytest.approx(base[1])
    nearer = loss_features(FrameContext(carrier_scene([(4.0, 0.0)])))
    assert nearer[1] > base[1]


# TEST: the carrier's velocity and position enter the features.
def test_loss_features_speed_and_position():
    still = loss_features(FrameContext(carrier_scene([(30, 20)])))
    fast = loss_features(FrameContext(carrier_scene([(30, 20)], v=(5.0, 0.0))))
    assert fast[6] > still[6] == 0.0
    assert still[3] == pytest.approx(0.0)  # carrier at x = 0


# TEST: the model recovers known coefficients (binary target) and predicts probabilities in (0, 1); saving and loading changes nothing.
def test_loss_model_fit_predict_roundtrip(tmp_path):
    rng = np.random.default_rng(4)
    X = np.column_stack([np.ones(6000), rng.uniform(0, 1, 6000), rng.integers(0, 4, 6000) / 3, rng.uniform(-1, 1, 6000), rng.uniform(0, 1, 6000), rng.integers(0, 5, 6000) / 5, rng.uniform(0, 1, 6000)])
    true = np.array([-2.5, 2.0, 1.0, -0.2, -1.5, -0.3, 0.8])
    y = (rng.uniform(size=6000) < 1 / (1 + np.exp(-X @ true))).astype(float)
    m = LossModel(fit_pass_model(X, y, signs=None).coef)
    np.testing.assert_allclose(m.coef, true, atol=0.45)
    p = m.predict_features(X)
    assert 0 < p.min() and p.max() < 1 and abs(p.mean() - y.mean()) < 0.01
    m.save(tmp_path / "l.json")
    np.testing.assert_allclose(LossModel.load(tmp_path / "l.json").coef, m.coef)
    ctx = FrameContext(carrier_scene([(40, 25)]))
    assert 0 < m.predict(ctx) < 1
    s = carrier_scene([(10, 0)])
    s.possession_own = False
    assert m.predict(FrameContext(s)) is None


# TEST: AUC = 1 with perfect separation, 0.5 at random, 0 inverted; ties count half.
def test_auc():
    y = np.array([0, 0, 1, 1], dtype=bool)
    assert auc_score(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert auc_score(np.array([0.9, 0.8, 0.2, 0.1]), y) == 0.0
    assert auc_score(np.array([0.5, 0.5, 0.5, 0.5]), y) == 0.5
    assert np.isnan(auc_score(np.array([0.1, 0.2]), np.array([False, False])))


# TEST: the frame's p_loss enters the row, and the offensive VR uses it: with a high p_loss balance weighs more.
def test_compute_raw_records_p_loss_and_score_uses_it():
    b = FrameBuilder(full_frames(), None, 105.0, 68.0)
    targets = pd.DataFrame({"frame": [10], "player_id": [4], "team": ["home"], "moment": ["off_org"], "position_group": ["centre_back"]})
    low = LossModel(np.array([-6.0, 0, 0, 0, 0, 0, 0]))
    high = LossModel(np.array([+6.0, 0, 0, 0, 0, 0, 0]))
    r_low, r_high = compute_raw(b, targets, loss_model=low), compute_raw(b, targets, loss_model=high)
    assert r_low.loc[0, "p_loss"] < 0.01 and r_high.loc[0, "p_loss"] > 0.99
    ref = unit_reference()
    s_low, s_high = score(r_low, ref), score(r_high, ref)
    assert s_low.loc[0, "VR"] == pytest.approx(s_low.loc[0, "V_attack"], abs=0.02)
    assert s_high.loc[0, "VR"] == pytest.approx(s_high.loc[0, "V_equilibrium"], abs=0.02)


# TEST: the public API accepts the moment names, filters by moment and rejects unknown names and calls without rests.
def test_rest_value_api():
    frames = full_frames()
    frames["conf"] = 1.0
    rest = pd.DataFrame({"player_id": [4, 15], "period": [1, 1], "start": [10, 10], "end": [15, 15]})
    ref = unit_reference()
    out = rest_value(frames, rest, ref, moment="offensive_organisation", length=105.0, width=68.0)
    assert set(out["moment"]) == {"off_org"} and out["VR"].notna().all() and set(out["player_id"]) == {4}
    both = rest_value(frames, rest, ref, length=105.0, width=68.0)
    assert set(both["moment"]) == {"off_org", "def_org"}
    assert set(rest_value(frames, rest, ref, moment="def_org")["moment"]) == {"def_org"}
    with pytest.raises(ValueError, match="unknown moment"):
        rest_value(frames, rest, ref, moment="pressing")
    with pytest.raises(ValueError, match="rest periods"):
        rest_value(frames, None, ref)


# TEST (Phase 2b correction): where the model does not apply (here: the evaluated team does not have the ball) the MODEL MEAN is used, which
#   travels in the file, and the row is flagged. Before, a constant on another scale remained (0.243, that of `xloss`).
def test_default_loss_probability_is_the_model_mean(tmp_path):
    model = LossModel(np.array([-6.0, 0, 0, 0, 0, 0, 0]), mean_p=0.42)
    model.save(tmp_path / "l.json")
    model = LossModel.load(tmp_path / "l.json")
    assert model.mean_p == pytest.approx(0.42)
    b = FrameBuilder(full_frames(), None, 105.0, 68.0)
    targets = pd.DataFrame({"frame": [10, 10], "player_id": [4, 15], "team": ["home", "away"], "moment": ["off_org", "def_org"], "position_group": ["centre_back", "centre_back"]})
    raw = compute_raw(b, targets, loss_model=model).set_index("team")
    assert not raw.loc["home", "p_loss_default"] and raw.loc["home", "p_loss"] < 0.01
    assert raw.loc["away", "p_loss_default"] and raw.loc["away", "p_loss"] == pytest.approx(0.42)


# TEST: without a model, the fallback constant is on the scale of the loss within 5 s (about 0.1) and not that of `xloss` (0.243).
def test_fallback_constant_is_on_the_loss_scale():
    assert 0.07 < P_LOSS_DEFAULT < 0.12

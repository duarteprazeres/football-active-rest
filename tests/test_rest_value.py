"""Tests of the Phase 2 scoring layer: frozen reference, z-scores, families, VR and decomposition, and the end-to-end calculation."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr, ndtri

from football_active_rest.factors import BY_NAME, factors_for
from football_active_rest.geometry import FrameBuilder
from football_active_rest.reference import REFERENCE_COLUMNS, FactorReference, ReferencePositions, norm_group, sample_frames
from football_active_rest.rest_value import all_families, compute_raw, factor_breakdown, fit_reference, reference_targets, rest_targets, score, to_long


# FACTORY: "identity" reference for ALL the requested factors/groups/moments: z = value (clipped at ±3) and families with
#   standard deviation `family_sd`. The knots describe a normal: mean rank of v = Phi(v).
GROUPS = ("centre_back", "defenders", "winger", "forwards", "midfielders", "full_back", "central_midfielder")
KNOTS_X = np.linspace(-3.5, 3.5, 70001)
KNOTS_R = ndtr(KNOTS_X)


def unit_reference(moments=("off_org", "def_org", "off_trans", "def_trans"), groups=GROUPS, family_sd=1.0):
    rows = [("factor", f.name, g, f.moment, 100, 0.0, 0.0, 1.0, KNOTS_X, KNOTS_R) for f in BY_NAME.values() if f.moment in moments for g in groups]
    ref = FactorReference(pd.DataFrame(rows, columns=list(REFERENCE_COLUMNS)))
    return ref.with_families((fam, g, m, 100, family_sd) for m in moments for fam in all_families(m) for g in groups)


# FACTORY: a row of raw values of a moment: all the factors at `default` with weight 1, and the indicated ones overridden.
def raw_row(moment, group="centre_back", default=0.0, **overrides):
    row = {"frame": 1, "player_id": 7, "team": "home", "moment": moment, "position_group": group}
    for f in factors_for(moment):
        row[f"raw__{f.name}"], row[f"w__{f.name}"] = default, 1.0
    for k, v in overrides.items():
        value, w = v if isinstance(v, tuple) else (v, 1.0)
        row[f"raw__{k}"], row[f"w__{k}"] = value, w
    return pd.DataFrame([row])


# --- reference ----------------------------------------------------------------------------------------------------


def long_table(values, factor="f", w=1.0):
    return pd.DataFrame({"factor": factor, "group": "centre_back", "moment": "off_org", "value": values, "w": w})


# TEST: the fit only uses values with w > 0.5; for a normal the z is the distance to the mean in standard deviations, clipped at ±3 (up
#   to the rescaling); a cell without a reference, a constant factor and a small sample give NaN.
def test_reference_fit_and_z():
    rng = np.random.default_rng(0)
    vals = rng.normal(10.0, 2.0, 4000)
    junk = long_table(np.full(500, 1e6), w=0.0)  # not applicable: ignored
    ref = FactorReference.fit(pd.concat([long_table(vals), junk], ignore_index=True))
    assert ref.z("f", "centre_back", "off_org", 10.0) == pytest.approx(0.0, abs=0.1)
    assert ref.z("f", "centre_back", "off_org", 12.0) == pytest.approx(1.0, abs=0.1)
    assert ref.z("f", "centre_back", "off_org", 1e9) == pytest.approx(3.0, abs=0.05)
    assert ref.z("f", "centre_back", "off_org", -1e9) == pytest.approx(-3.0, abs=0.05)
    assert np.isnan(ref.z("f", "winger", "off_org", 1.0))  # cell without a reference
    assert np.isnan(FactorReference.fit(long_table(np.ones(100), "g")).z("g", "centre_back", "off_org", 2.0))  # constant
    assert np.isnan(FactorReference.fit(long_table(rng.normal(size=10), "h")).z("h", "centre_back", "off_org", 0.0))  # small sample
    arr = ref.z("f", "centre_back", "off_org", np.array([8.0, 10.0, 12.0]))
    assert arr.shape == (3,) and arr[0] < arr[1] < arr[2]


# TEST (Phase 2b correction): on the reference itself the z has mean 0 for any factor and standard deviation ~1, symmetric,
#   asymmetric or with many zeros; and it is monotonic in the value.
@pytest.mark.parametrize("kind", ["normal", "lognormal", "half_zeros", "mostly_zeros"])
def test_reference_z_has_mean_zero_and_unit_sd_over_its_own_sample(kind):
    rng = np.random.default_rng(10)
    n = 20000
    v = {"normal": rng.normal(3.0, 1.0, n), "lognormal": rng.lognormal(0.0, 1.0, n),
         "half_zeros": np.where(rng.uniform(size=n) < 0.5, 0.0, rng.exponential(1.0, n)),
         "mostly_zeros": np.where(rng.uniform(size=n) < 0.8, 0.0, rng.exponential(1.0, n))}[kind]  # fmt: skip
    ref = FactorReference.fit(long_table(v))
    z = ref.z("f", "centre_back", "off_org", v)
    assert z.mean() == pytest.approx(0.0, abs=2e-3)
    assert z.std() == pytest.approx(1.0, abs=0.06)
    assert np.abs(z).max() <= 3.0
    grid = ref.z("f", "centre_back", "off_org", np.linspace(v.min(), v.max(), 5000))
    assert np.all(np.diff(grid) >= -1e-12)


# TEST: in a zero-inflated factor the zeros stay at their mean rank and the non-zero values remain GRADED (the
#   old z, median 0 and mean-deviation scale, saturated almost all of them at 3: nearly binary).
def test_zero_inflated_factor_stays_graded():
    rng = np.random.default_rng(3)
    v = np.where(rng.uniform(size=20000) < 0.8, 0.0, rng.exponential(1.0, 20000))
    ref = FactorReference.fit(long_table(v))
    nonzero = v[v > 0]
    z = ref.z("f", "centre_back", "off_org", nonzero)
    assert (z >= 3.0 - 1e-9).mean() < 0.15
    q = ref.z("f", "centre_back", "off_org", np.quantile(nonzero, [0.1, 0.5, 0.9]))
    assert q[1] - q[0] > 0.2 and q[2] - q[1] > 0.2
    cell = ref.table.loc[("factor", "f", "centre_back", "off_org")]
    expected = (ndtri((v == 0).mean() / 2) - cell["shift"]) / cell["scale"]  # mean rank of the zeros = fraction of zeros / 2
    assert ref.z("f", "centre_back", "off_org", 0.0) == pytest.approx(expected, abs=1e-6)


# TEST (stated limit): with 90% zeros the mean remains 0, but the standard deviation cannot reach 1 without making the
#   factor binary; it stays below and the non-zero values remain distinguishable.
def test_extreme_zero_inflation_keeps_grading_over_unit_sd():
    rng = np.random.default_rng(4)
    v = np.where(rng.uniform(size=20000) < 0.9, 0.0, rng.exponential(1.0, 20000))
    ref = FactorReference.fit(long_table(v))
    z = ref.z("f", "centre_back", "off_org", v)
    assert z.mean() == pytest.approx(0.0, abs=2e-3) and 0.5 < z.std() < 0.95
    assert len(np.unique(np.round(z[v > 0], 2))) > 30


# TEST (regression of A3): "almost zero" values (Gaussian tails of 1e-15) are zero; they are not ordered as if they were different.
def test_reference_snaps_numerical_zeros():
    rng = np.random.default_rng(6)
    tiny = np.exp(-rng.uniform(30, 40, 3000))
    v = np.where(rng.uniform(size=3000) < 0.7, tiny, rng.uniform(0.001, 0.05, 3000))
    ref = FactorReference.fit(long_table(v))
    assert ref.z("f", "centre_back", "off_org", 1e-14) == ref.z("f", "centre_back", "off_org", 0.0) == ref.z("f", "centre_back", "off_org", 1e-17)
    assert ref.z("f", "centre_back", "off_org", 0.02) > 0.3


# TEST: saving and loading a fitted reference (with families) gives the same z and standard deviations.
def test_reference_roundtrip(tmp_path):
    rng = np.random.default_rng(8)
    ref = FactorReference.fit(long_table(rng.lognormal(size=5000))).with_families([("A", "centre_back", "off_org", 5000, 0.7)])
    ref.save(tmp_path / "r.parquet")
    back = FactorReference.load(tmp_path / "r.parquet")
    x = np.linspace(0.0, 8.0, 50)
    np.testing.assert_allclose(back.z("f", "centre_back", "off_org", x), ref.z("f", "centre_back", "off_org", x))
    assert back.family_sd("A", "centre_back", "off_org") == pytest.approx(0.7) and np.isnan(back.family_sd("B", "centre_back", "off_org"))
    with pytest.raises(ValueError, match="refit"):
        FactorReference(pd.DataFrame({"factor": ["f"], "median": [0.0]}))


# FACTORY: `n` rows of raw values of a moment, with independent random values in all the factors.
def random_raw(moment, n=4000, group="centre_back", seed=1):
    rng = np.random.default_rng(seed)
    raw = pd.DataFrame({"frame": np.arange(n), "player_id": 7, "team": "home", "moment": moment, "position_group": group, "p_loss": 0.1}, index=np.arange(n))
    for f in factors_for(moment):
        raw[f"raw__{f.name}"], raw[f"w__{f.name}"] = rng.normal(size=n), 1.0
    return raw


# TEST (Phase 2b correction): on the reference, ALL the families end up with standard deviation 1 +- 0.02, whether they have one factor or four, and
#   none dominates the VR (|rho| <= 0.7). Without the standardisation the single-factor family had twice the deviation.
@pytest.mark.parametrize("moment", ["off_org", "def_org", "def_trans", "off_trans"])
def test_families_have_unit_sd_in_the_reference(moment):
    raw = random_raw(moment)
    reference = fit_reference(raw)
    out = score(raw, reference)
    group = norm_group("centre_back", moment)
    for fam in all_families(moment):
        s = out[f"S__{moment}_{fam}"]
        assert s.std(ddof=0) == pytest.approx(1.0, abs=0.02), fam
        assert abs(np.corrcoef(out["VR"], s)[0, 1]) <= 0.7, fam
        assert reference.family_sd(fam, group, moment) > 0


# TEST: `score` divides the family score by the reference standard deviation; without a standard deviation and with a non-zero
#   score the VR is left empty (a missing scale is never used to score).
def test_score_divides_by_the_family_sd():
    row = raw_row("def_trans", **{"dtr_T1_contain": 1.0, "dtr_T3_vertical": 0.5})
    base, halved = score(row, unit_reference()), score(row, unit_reference(family_sd=2.0))
    assert halved.loc[0, "S__def_trans_containment"] == pytest.approx(base.loc[0, "S__def_trans_containment"] / 2)
    assert halved.loc[0, "VR"] == pytest.approx(base.loc[0, "VR"] / 2)
    bare = FactorReference(unit_reference().table.reset_index().query("kind == 'factor'"))
    assert np.isnan(score(row, bare).loc[0, "VR"])


# TEST (Phase 2b correction): B1 is suspended: it is computed and shown, but it changes neither the VR nor family B.
def test_b1_is_suspended():
    low, high = (score(raw_row("off_org", **{"atk_B1_open_support": v, "atk_B2_free_space": 1.5}), unit_reference(), p_loss=0.2) for v in (-3.0, 3.0))
    assert low.loc[0, "VR"] == high.loc[0, "VR"] and high.loc[0, "z__atk_B1_open_support"] == pytest.approx(3.0)
    assert high.loc[0, "c__atk_B1_open_support"] == 0.0
    assert high.loc[0, "S__off_org_B"] == pytest.approx(1.5 / 3)  # B2, B3 and B4: B1 also leaves the denominator
    b = factor_breakdown(high.iloc[0]).set_index("factor")
    assert b.loc["atk_B1_open_support", "suspended"] and b.loc["atk_B1_open_support", "vr_share"] == 0.0


# TEST: the VR parts (`v__<factor>`) add up to the VR in all moments, also with the convex combination and with standardised families.
@pytest.mark.parametrize("moment", ["off_org", "def_org", "def_trans", "off_trans"])
def test_vr_shares_add_up(moment):
    raw = random_raw(moment, n=500)
    out = score(raw, fit_reference(raw), p_loss=np.linspace(0, 0.9, 500))
    total = out[[f"v__{f.name}" for f in factors_for(moment)]].sum(axis=1)
    np.testing.assert_allclose(total, out["VR"], atol=1e-12)


# TEST: in transitions normalisation is in 3 groups; in the other moments, in 6.
def test_norm_group():
    assert norm_group("centre_back", "def_trans") == norm_group("full_back", "def_trans") == "defenders"
    assert norm_group("winger", "off_trans") == norm_group("centre_forward", "off_trans") == "forwards"
    assert norm_group("defensive_midfielder", "off_trans") == "midfielders"
    assert norm_group("centre_back", "off_org") == "centre_back" and norm_group("full_back", "def_org") == "full_back"


# TEST: the reference sample is one frame every `step`.
def test_sample_frames():
    assert sample_frames(np.arange(100), 25).tolist() == [0, 25, 50, 75]


# --- score -----------------------------------------------------------------------------------------------------------


# TEST: z, sign and contribution of each factor (sign -1 inverts), and S_F of a family with a single applicable factor.
def test_score_signs_and_family_average():
    row = raw_row("def_trans", **{"dtr_T1_contain": 1.0, "dtr_T3_vertical": 0.5})
    out = score(row, unit_reference())
    assert out.loc[0, "z__dtr_T1_contain"] == pytest.approx(1.0)
    assert out.loc[0, "c__dtr_T1_contain"] == pytest.approx(1.0)
    assert out.loc[0, "S__def_trans_containment"] == pytest.approx(1.0)
    assert out.loc[0, "S__def_trans_closing"] == pytest.approx(0.5)
    # balance has T2 and T4 (both 0): mean of two factors at 0
    assert out.loc[0, "S__def_trans_balance"] == pytest.approx(0.0)
    assert out.loc[0, "VR"] == pytest.approx((1.0 + 0.0 + 0.5) / 3)
    neg = score(raw_row("off_trans", **{"otr_O4_support": 0.8}), unit_reference())
    assert neg.loc[0, "c__otr_O4_support"] == pytest.approx(-0.8)  # sign -1: a high raw value (problem) penalises


# TEST: a family with several applicable factors gives the simple mean; with a factor of weight 0.5 it gives half (continuity).
def test_family_denominator_and_continuity():
    both = score(raw_row("def_trans", **{"dtr_T2_balance": 1.0, "dtr_T4_zone_cover": 0.5}), unit_reference())
    assert both.loc[0, "S__def_trans_balance"] == pytest.approx(0.75)
    vals = []
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        r = raw_row("def_trans", **{"dtr_T1_contain": (2.0, w)})
        vals.append(score(r, unit_reference()).loc[0, "S__def_trans_containment"])
    assert vals == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0])  # linear in w: no jumps
    assert all(a <= b for a, b in zip(vals, vals[1:]))


# TEST: a factor without a reference (small cell) leaves the calculation: it contributes 0 and does not count in the denominator.
def test_factor_without_reference_is_excluded():
    ref = unit_reference()
    t = ref.table.reset_index()
    t = t[~((t["name"] == "dtr_T4_zone_cover") & (t["group"] == "defenders"))]
    out = score(raw_row("def_trans", group="centre_back", **{"dtr_T2_balance": 1.0, "dtr_T4_zone_cover": 9.0}), FactorReference(t))
    assert np.isnan(out.loc[0, "z__dtr_T4_zone_cover"]) and out.loc[0, "c__dtr_T4_zone_cover"] == 0.0
    assert out.loc[0, "S__def_trans_balance"] == pytest.approx(1.0)  # only T2 counts, without dilution


# TEST: not applicable (w = 0) contributes 0 and a family without applicable factors is worth 0.
def test_not_applicable_contributes_zero():
    row = raw_row("def_org", **{"def_B2_cover_presser": (5.0, 0.0), "def_B3_block_advance": (5.0, 0.0), "def_B1_direct_opponent": (5.0, 0.0)})
    out = score(row, unit_reference())
    assert out.loc[0, "c__def_B2_cover_presser"] == 0.0 and out.loc[0, "S__def_org_B"] == 0.0


def s_e_expected(e1):
    return e1 / 3


# TEST (convex combination): with p_loss = 0, VR = V_attack; with p = 1, VR = V_equilibrium; the scale does not depend on p; the additive
# sum is the variant.
def test_offensive_convex_combination():
    row = raw_row("off_org", **{"atk_A1_option_value": 3.0, "atk_B2_free_space": 0.45, "atk_C1_pinning": -0.3, "eq_E1_space_cover": 2.0})
    base = score(row, unit_reference(), p_loss=0.0)
    v_attack = (3.0 / 4 + 0.45 / 3 + (-0.3)) / 3  # A: mean 0.75; B (3 factors, B1 suspended): 0.15; C: -0.3 -> V_attack = 0.2
    assert v_attack == pytest.approx(0.2) and s_e_expected(2.0) != v_attack  # the two sides of the combination are distinct
    assert base.loc[0, "V_attack"] == pytest.approx(v_attack)
    assert base.loc[0, "VR"] == pytest.approx(v_attack)
    full = score(row, unit_reference(), p_loss=1.0)
    s_e = full.loc[0, "V_equilibrium"]
    assert s_e == pytest.approx((2.0 + 0.0 - 0.0) / 3)  # E1 = 2, E2 = 0, E3 = 0 (sign -1)
    assert full.loc[0, "VR"] == pytest.approx(s_e)
    half = score(row, unit_reference(), p_loss=0.25)
    assert half.loc[0, "VR"] == pytest.approx(0.75 * v_attack + 0.25 * s_e)
    add = score(row, unit_reference(), p_loss=0.25, additive=True)
    assert add.loc[0, "VR"] == pytest.approx(v_attack + 0.25 * s_e)


# TEST: coach-set family weights change the VR as expected, and p_loss can vary per row.
def test_family_weights_and_per_row_loss():
    row = raw_row("def_trans", **{"dtr_T1_contain": 1.0, "dtr_T3_vertical": 0.5})
    out = score(row, unit_reference(), family_weights={"def_trans": {"containment": 2.0}})
    assert out.loc[0, "VR"] == pytest.approx((2 * 1.0 + 0.0 + 0.5) / 3)
    two = pd.concat([raw_row("off_org", **{"atk_A1_option_value": 4.0}), raw_row("off_org", **{"atk_A1_option_value": 4.0, "eq_E1_space_cover": 3.0})], ignore_index=True)
    res = score(two, unit_reference(), p_loss=np.array([0.1, 0.5]))
    assert list(res["p_loss"]) == [0.1, 0.5]


# TEST: the decomposition returns all the factors of the moment, sorted by absolute contribution, and adds up to the families.
def test_factor_breakdown():
    row = raw_row("def_org", **{"def_A1_cover_shadow": 2.0, "def_C1_spacing": 1.0, "def_C3_sector_balance": -0.5})
    out = score(row, unit_reference()).iloc[0]
    b = factor_breakdown(out)
    assert len(b) == len(factors_for("def_org")) and b.iloc[0]["factor"] == "def_A1_cover_shadow"
    assert b.set_index("factor").loc["def_C1_spacing", "contribution"] == pytest.approx(-1.0)  # sign -1
    assert list(b["vr_share"].abs()) == sorted(b["vr_share"].abs(), reverse=True)
    assert set(b.columns) >= {"factor", "family", "sign", "raw", "w", "z", "contribution", "vr_share", "suspended"}


# --- targets ----------------------------------------------------------------------------------------------------------------


def frames_for_targets():
    n = 40
    df = pd.DataFrame({"match_id": 1, "player_id": 7, "period": 1, "frame": np.arange(100, 100 + n), "team": "home", "moment": "off_org", "position_group": "centre_back"})
    df["conf"] = 1.0
    df.loc[df["frame"] == 115, "conf"] = 0.2  # low-confidence frame inside the rest
    df["moment"] = df["moment"].astype(object)
    df.loc[df["frame"] >= 135, "moment"] = None
    df["on_ball"] = False
    return df


# TEST: the rest targets are the frames that are multiples of 5 within the period, with conf >= 0.5 AT THAT frame and a defined moment.
def test_rest_targets():
    frames = frames_for_targets()
    rest = pd.DataFrame({"player_id": [7], "period": [1], "start": [103], "end": [137]})
    t = rest_targets(frames, rest)
    assert t["frame"].tolist() == [105, 110, 120, 125, 130]  # without 115 (low conf) nor 135 (no moment)
    assert set(t.columns) == {"frame", "player_id", "team", "moment", "position_group"}
    assert rest_targets(frames, rest.iloc[0:0]).empty


# TEST: the reference uses all players (one frame every `step`), with enough confidence.
def test_reference_targets():
    frames = frames_for_targets()
    t = reference_targets(frames, 25)
    assert t["frame"].tolist() == [100, 125]


# --- end to end -----------------------------------------------------------------------------------------------------------


def full_frames():
    rng = np.random.default_rng(5)
    rows = []
    pid = 1
    for team in ("home", "away"):
        for k in range(11):
            role = "GK" if k == 0 else ("CB" if k < 5 else "CM")
            group = None if k == 0 else ("centre_back" if k < 5 else "central_midfielder")
            x = (-45.0 if k == 0 else rng.uniform(-35, 35)) * (1 if team == "home" else -1)
            y = rng.uniform(-28, 28)
            for frame in (10, 15):
                rows.append(dict(match_id=1, frame=frame, period=1, player_id=pid, team=team, role=role, position_group=group, x=x, y=y, vx=0.0, vy=0.0, conf=1.0,
                                 ball_x=2.0, ball_y=1.0, possession_team="home", moment="off_org" if team == "home" else "def_org"))  # fmt: skip
            pid += 1
    df = pd.DataFrame(rows)
    # player 2 (home) is the carrier: on the ball
    df.loc[df["player_id"] == 2, ["x", "y"]] = [1.5, 1.0]
    for col, cats in (("team", ["home", "away"]), ("possession_team", ["home", "away"]), ("position_group", ["centre_back", "central_midfielder"])):
        df[col] = pd.Categorical(df[col], categories=cats)
    return df


# TEST: `compute_raw` runs through the 22 synthetic players: it only returns the factors of each target's moment, with weights in [0, 1], without errors.
def test_compute_raw_end_to_end():
    b = FrameBuilder(full_frames(), None, 105.0, 68.0)
    targets = pd.DataFrame({
        "frame": [10, 10, 10], "player_id": [4, 15, 6], "team": ["home", "away", "home"],
        "moment": ["off_org", "def_org", "off_org"], "position_group": ["centre_back", "centre_back", "centre_back"],
    })  # fmt: skip
    ref = ReferencePositions({}, {}, {"CB": (-30.0, 0.0), "CM": (0.0, 0.0)})
    raw = compute_raw(b, targets, reference=ref)
    assert len(raw) == 3 and raw.attrs["errors"] == {}
    atk = raw.loc[raw["moment"] == "off_org"]
    assert atk[[f"raw__{f.name}" for f in factors_for("off_org")]].notna().all().all()
    assert raw.loc[raw["moment"] == "off_org", "raw__def_A1_cover_shadow"].isna().all() if "raw__def_A1_cover_shadow" in raw else True
    dfn = raw.loc[raw["moment"] == "def_org"]
    assert dfn[[f"raw__{f.name}" for f in factors_for("def_org")]].notna().all().all()
    ws = raw[[c for c in raw.columns if c.startswith("w__")]].to_numpy(float)
    assert np.nanmin(ws) >= 0 and np.nanmax(ws) <= 1
    long = to_long(raw)
    assert set(long.columns) == {"factor", "moment", "group", "value", "w"} and len(long) == 2 * len(factors_for("off_org")) + len(factors_for("def_org"))
    # the circle closes: reference fitted to these values -> score with finite VR
    res = score(raw, unit_reference(), p_loss=0.25)
    assert res["VR"].notna().all() and np.isfinite(res["VR"]).all()


# TEST: an error inside a factor does not bring down the calculation: it is counted in `attrs["errors"]` and the factor is worth 0 with weight 0.
def test_compute_raw_counts_factor_errors(monkeypatch):
    import football_active_rest.factors as fac

    def boom(ctx, i):
        raise ValueError("boom")

    broken = fac.Factor("atk_B3_superiority", "B", "off_org", +1, boom)
    monkeypatch.setattr(fac, "FACTORS", tuple(broken if f.name == broken.name else f for f in fac.FACTORS))
    import football_active_rest.rest_value as rv

    monkeypatch.setattr(rv, "factors_for", lambda m: tuple(f for f in fac.FACTORS if f.moment == m))
    b = FrameBuilder(full_frames(), None, 105.0, 68.0)
    targets = pd.DataFrame({"frame": [10], "player_id": [4], "team": ["home"], "moment": ["off_org"], "position_group": ["centre_back"]})
    raw = compute_raw(b, targets)
    assert raw.attrs["errors"] == {"atk_B3_superiority": 1}
    assert raw.loc[0, "raw__atk_B3_superiority"] == 0.0 and raw.loc[0, "w__atk_B3_superiority"] == 0.0

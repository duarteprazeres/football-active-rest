"""Tests of the Phase 2 factors in small scenes with a known answer, and general properties (pure, finite, continuous)."""
import numpy as np
import pytest

from football_active_rest.config import SPACING_REF_M
from football_active_rest.factors import (
    BY_NAME,
    FACTORS,
    FrameContext,
    a1_option_value,
    a2_line_importance,
    a3_interference,
    a4_redundancy,
    b1_open_support,
    b2_free_space,
    b3_superiority,
    b4_depth,
    c1_pinning,
    d_a1_cover_shadow,
    d_b2_cover_presser,
    d_c1_spacing,
    d_c2_offside_line,
    d_c3_sector_balance,
    d_d1_transition_threat,
    e1_space_cover,
    e3_cover_time,
    factors_for,
    o1_first_exit,
    o4_support,
    t1_contain,
    t2_balance,
)
from football_active_rest.reference import ReferencePositions
from tests.test_geometry import make_state

MOMENTS = ("off_org", "def_org", "off_trans", "def_trans")


# FACTORY: attack. Carrier (0) at (0, 0); teammates 1..3 and opponents. Attack perspective (attacks +x).
def attack_scene(own_extra=(), opp=(), ball=(0.5, 0.0), **kw):
    own = [(0, 0), *own_extra]
    s = make_state(own, list(opp), ball=ball, carrier=0, **kw)
    s.possession_own = True
    return s


def ctx_of(state, **kw):
    return FrameContext(state, **kw)


# FACTORY: defence. OPPOSING carrier (index = len(own)) at (carrier); our team defends the -x goal.
def defence_scene(own, opp, carrier_xy=(-10.0, 0.0), **kw):
    s = make_state(own, [carrier_xy, *opp], ball=(carrier_xy[0] + 0.5, carrier_xy[1]), carrier=len(own), **kw)
    s.possession_own = False
    return s


# --- registry ----------------------------------------------------------------------------------------------------------


# TEST: unique names, signs ±1, the four moments and the expected families; number of factors per moment.
def test_registry_is_consistent():
    names = [f.name for f in FACTORS]
    assert len(names) == len(set(names)) and set(f.sign for f in FACTORS) == {1, -1}
    assert {m: len(factors_for(m)) for m in MOMENTS} == {"off_org": 12, "def_org": 10, "off_trans": 4, "def_trans": 4}
    assert {f.family for f in factors_for("off_org")} == {"A", "B", "C", "E"}
    assert {f.family for f in factors_for("def_org")} == {"A", "B", "C", "D"}
    # sign convention: the "problem" factors are the documented ones
    assert {f.name for f in FACTORS if f.sign == -1} == {
        "atk_A3_interference", "atk_A4_redundancy", "eq_E3_cover_time", "def_C1_spacing", "def_C4_switch_cost", "otr_O4_support",
    }  # fmt: skip


# --- attack ---------------------------------------------------------------------------------------------------------


# TEST (A1): a free receiver is worth more than one with a defender on the lane; the carrier and whoever is not an option have no factor.
def test_a1_open_receiver_beats_covered_one():
    s = attack_scene([(20, -10), (20, 10)], opp=[(10, 5), (35, 25)])
    c = ctx_of(s)
    free, covered = a1_option_value(c, 1), a1_option_value(c, 2)
    assert free.w == 1 and covered.w == 1 and free.raw > covered.raw > 0
    assert a1_option_value(c, 0).w == 0  # the carrier
    s2 = s.flipped()  # without possession for us
    assert a1_option_value(ctx_of(s2), 1).w == 0


# TEST (gate): when offside the option value drops; well behind the line it stays the same; right on the line it is worth half.
def test_a1_offside_gate():
    base = [(35, 25), (30, -20)]  # opponents: the offside line (2nd deepest) is at x = 30
    onside = attack_scene([(20, 0)], opp=base)
    on_line = attack_scene([(30, 0)], opp=base, ball=(0.5, 0.0))
    beyond = attack_scene([(40, 0)], opp=base)
    g = lambda s: ctx_of(s).offside_gate(1)
    assert g(onside) > 0.99 and g(beyond) < 0.01 and g(on_line) == pytest.approx(0.5, abs=0.01)
    assert a1_option_value(ctx_of(beyond), 1).raw < 0.05 * a1_option_value(ctx_of(beyond), 1).comps["p"] * a1_option_value(ctx_of(beyond), 1).comps["xt"] + 1e-9


# TEST (A2): a single option is worth v_i - v_0; two equivalent options are worth ~0 each; the best, standing out, is worth the difference to the 2nd.
def test_a2_marginal_value():
    only = ctx_of(attack_scene([(30, 0)], opp=[(40, 20)]), p_loss=0.0)
    vi = only.opts_own.v[0]
    v0 = float(only.xt.value(*only.opts_own.src))
    assert a2_line_importance(only, 1).raw == pytest.approx(max(0.0, vi - v0))
    pair = ctx_of(attack_scene([(30, 12), (30, -12)], opp=[(60, 0)]), p_loss=0.0)  # symmetric defence: both options are worth the same
    assert a2_line_importance(pair, 1).raw == pytest.approx(0.0, abs=2e-3)
    assert a2_line_importance(pair, 2).raw == pytest.approx(0.0, abs=2e-3)
    best = ctx_of(attack_scene([(35, 0), (10, 25)], opp=[(40, 30)]), p_loss=0.0)
    assert a2_line_importance(best, 1).raw > 0
    assert a2_line_importance(best, 2).raw == pytest.approx(0.0, abs=1e-9)  # the worse one does not change the maximum


# TEST (A2): if the carrier's alternative (v_0) is worth more than the only option, the lane does not matter: marginal value = 0 (never negative).
def test_a2_alternative_dominates():
    s = make_state([(40, 0), (20, 0)], [(10, 5)], ball=(40.5, 0.0), carrier=0)  # carrier next to the goal (high xT), option behind
    s.possession_own = True
    c = ctx_of(s, p_loss=0.0)
    v0 = float(c.xt.value(*c.opts_own.src))
    assert v0 > float(c.opts_own.v[0])  # the alternative really is better
    assert a2_line_importance(c, 1).raw == 0.0


# TEST (A3): whoever is in the corridor between the carrier and another option interferes; whoever is outside it does not.
def test_a3_interference():
    s = attack_scene([(15, 0), (15, 25), (30, 0)], opp=[(45, 30)])
    c = ctx_of(s)
    assert a3_interference(c, 1).raw > 0.5 * c.opts_own.v[list(c.opts_own.idx).index(3)]  # blocks the lane to (30, 0)
    assert a3_interference(c, 2).raw < 0.05 * a3_interference(c, 1).raw  # (15, 25) is outside that lane


# TEST (A4): a single defender covering the two nearby lanes gives more redundancy than two defenders, one per lane.
def test_a4_redundancy():
    one = attack_scene([(25, 6), (25, -6)], opp=[(12, 0)])
    two = attack_scene([(25, 6), (25, -6)], opp=[(12, 6), (12, -6)])
    assert a4_redundancy(ctx_of(one), 1).raw > 0.2
    assert a4_redundancy(ctx_of(one), 1).raw >= a4_redundancy(ctx_of(two), 1).raw - 1e-9
    assert 0.0 <= a4_redundancy(ctx_of(one), 1).raw <= 1.0


# TEST (B1): facing the goal (the ball is in its direction) and free is positive; back turned and pressed is negative.
def test_b1_open_support():
    facing = attack_scene([(20, 0)], opp=[(40, 25)], ball=(40.0, 0.0))  # ball between him and the goal
    s_back = make_state([(0, 0), (20, 0)], [(21.5, 0)], ball=(-20.0, 0.0), carrier=0)  # ball behind, opponent right on him (1.5 m)
    s_back.possession_own = True
    f, b = b1_open_support(ctx_of(facing), 1), b1_open_support(ctx_of(s_back), 1)
    assert f.raw > 0.5 and f.comps["openness"] == pytest.approx(1.0, abs=1e-6)
    assert b.raw < -0.3 and b.comps["openness"] < 0.01


# TEST (B2): more free space ahead gives more area; with an opponent right in front the area is small.
def test_b2_free_space():
    open_ = attack_scene([(10, 0)], opp=[(45, 30)], ball=(0.0, 0.0))
    blocked = attack_scene([(10, 0)], opp=[(12, 0), (13, 4), (13, -4)], ball=(0.0, 0.0))
    assert b2_free_space(ctx_of(open_), 1).raw > 3 * b2_free_space(ctx_of(blocked), 1).raw
    assert b2_free_space(ctx_of(blocked), 1).raw >= 0


# TEST (B3): more teammates than opponents around is positive; the opposite, negative.
def test_b3_superiority():
    s = attack_scene([(10, 3), (12, -3)], opp=[(11, 2)])
    assert b3_superiority(ctx_of(s), 1).raw > 0
    s2 = attack_scene([(10, 3)], opp=[(11, 2), (12, -3), (9, 0)])
    assert b3_superiority(ctx_of(s2), 1).raw < 0


# TEST (B4): next to the offside line and with the passing lane open behind, it is worth more than far from the line.
def test_b4_depth():
    near = attack_scene([(28, 5)], opp=[(30, -20), (31, 20)])
    far = attack_scene([(0, 5)], opp=[(30, -20), (31, 20)], ball=(-5.0, 0.0))
    assert b4_depth(ctx_of(near), 1).raw > b4_depth(ctx_of(far), 1).raw


# TEST (C1): pinning an opponent who, if he leaves, opens valuable space for the teammates, is worth more than a far defender; without a marker, 0.
def test_c1_pinning():
    pinned = attack_scene([(30, 10), (30, -10)], opp=[(32, 11), (28, -30)])
    free = attack_scene([(30, 10), (30, -10)], opp=[(60, 11), (28, -30)])
    cp, cf = ctx_of(pinned), ctx_of(free)
    assert c1_pinning(cp, 1).comps["pin_weight"] > 0.9 and c1_pinning(cp, 1).raw > 0
    assert c1_pinning(cf, 1).comps["pin_weight"] == 0.0 and c1_pinning(cf, 1).raw == 0.0


# TEST (C1): only pins whoever marks him ON THE SIDE OF HIS GOAL: an opponent assigned but behind the attacker does not count.
def test_c1_requires_the_marker_to_be_goal_side():
    behind = attack_scene([(30, 10), (30, -10)], opp=[(25, 11), (28, -30)])  # marker behind the attacker (closer to our goal)
    goal_side = attack_scene([(30, 10), (30, -10)], opp=[(33, 11), (28, -30)])
    assert c1_pinning(ctx_of(behind), 1).comps["pin_weight"] < 0.05
    assert c1_pinning(ctx_of(goal_side), 1).comps["pin_weight"] > 0.9


# TEST (C1, continuity rule): the WEIGHT of the marker being pinned to the player decays continuously with distance (1 up to 8 m, 0 at
# 12 m), without a step; and the value is 0 beyond 12 m. (The raw value also depends on where the marker is, so what
# is proved continuous is the weight.)
def test_c1_pin_weight_decays_continuously_with_distance_to_the_marker():
    dists = np.arange(2.0, 15.0, 0.1)
    w, raw = [], []
    for dist in dists:
        s = attack_scene([(30, 10), (30, -10)], opp=[(30 + dist, 10), (28, -35)])  # the marker stays ahead of the attacker
        v = c1_pinning(ctx_of(s), 1)
        w.append(v.comps["pin_weight"])
        raw.append(v.raw)
    w, raw = np.array(w), np.array(raw)
    assert w[0] > 0.95 and w[-1] == 0.0
    assert np.all(np.diff(w[dists >= 8.0]) <= 1e-9)  # from 8 m on, the distance ramp only goes down (the goal-side sigmoid still rises slightly)
    assert np.abs(np.diff(w)).max() < 0.07  # no step: no 0.1 m step changes the weight by more than 0.07
    assert np.all(raw[dists > 12.0] == 0.0) and raw[dists < 8.0].min() > 0


# TEST (C1): the player's position counts: the same situation with the attacker further from the marker is worth less.
def test_c1_depends_on_the_players_position():
    near = attack_scene([(30, 10), (30, -10)], opp=[(35, 10), (28, -35)])
    far = attack_scene([(30, 10), (30, -10)], opp=[(35, 10), (28, -35)]).moved(1, 25.5, 10.0)  # the attacker moves away from the marker
    assert c1_pinning(ctx_of(far), 1).comps["pin_weight"] < c1_pinning(ctx_of(near), 1).comps["pin_weight"]


# TEST (D1, gradient in x): a forward dropping back into midfield never gains transition threat; staying high, next to the opposing
# last line, is worth more; and the opposing midfielders do not count.
def test_d1_does_not_increase_when_dropping_back():
    last_line = [(40, -10), (42, 0), (44, 10), (46, 20)]
    midfield = [(5, -15), (8, 0), (12, 12), (15, -5)]
    def d1(x_i):
        s = defence_scene([(x_i, 0.0)], opp=last_line + midfield, carrier_xy=(-10.0, 0.0))
        return d_d1_transition_threat(ctx_of(s), 0).raw
    xs = [34, 30, 26, 22, 18, 14, 10, 5, 0]  # the peak is right behind the last line; from there backwards it can only go down
    vals = [d1(x) for x in xs]
    assert all(a >= b - 1e-9 for a, b in zip(vals, vals[1:]))  # dropping back never increases it
    assert vals[0] > 3 * vals[-1] and d1(46) < 0.3 * d1(40)  # and ahead of the line it also goes down (he no longer pins them)
    no_mid = defence_scene([(0.0, 0.0)], opp=last_line, carrier_xy=(-10.0, 0.0))
    assert d_d1_transition_threat(ctx_of(no_mid), 0).raw == pytest.approx(d1(0))  # the midfielders do not count


# TEST (E3, continuity rule): the cover time uses the real velocity: at the end of a forward sprint (vx = +6), reaching a
# reference behind forces braking and takes longer than when standing still; with better braking (d_max) it takes less.
def test_e3_uses_velocity_and_braking():
    ref = ReferencePositions({}, {}, {"CB": (-30.0, 0.0)})
    s = attack_scene([(20, 0)], opp=[(30, 0)])
    still = e3_cover_time(ctx_of(s, reference=ref), 1)
    sprint = e3_cover_time(ctx_of(s.moved(1, 20.0, 0.0, 6.0, 0.0), reference=ref), 1)
    assert sprint.comps["t_cover"] > still.comps["t_cover"] + 0.5
    strong = s.moved(1, 20.0, 0.0, 6.0, 0.0)
    strong.d_max[:] = 8.0
    assert e3_cover_time(ctx_of(strong, reference=ref), 1).comps["t_cover"] < sprint.comps["t_cover"]


# TEST (B2, continuity rule): when running forward the free space ahead is larger (he is already launched) than when running backwards.
def test_b2_uses_initial_velocity():
    s = attack_scene([(10, 0)], opp=[(22, 0), (20, 6), (20, -6)], ball=(30.0, 0.0))  # ball ahead: the ray region points to +x
    fwd = b2_free_space(ctx_of(s.moved(1, 10.0, 0.0, 5.0, 0.0)), 1).raw
    back = b2_free_space(ctx_of(s.moved(1, 10.0, 0.0, -5.0, 0.0)), 1).raw
    assert fwd > back


# TEST (E1): removing the player never improves the control of the own half: the value is >= 0, and larger near opposing attackers.
def test_e1_space_cover():
    near_attackers = attack_scene([(-25, 0), (30, 0)], opp=[(-35, 5), (-33, -6), (40, 20)])
    far_from_play = attack_scene([(-25, 30), (30, 0)], opp=[(-35, 5), (-33, -6), (40, 20)])
    a, b = e1_space_cover(ctx_of(near_attackers), 1).raw, e1_space_cover(ctx_of(far_from_play), 1).raw
    assert a >= 0 and b >= 0 and a > b


# TEST (E3): without reference positions it does not apply; with a distant reference the remaining time is > 0; at the reference, 0.
def test_e3_cover_time_needs_reference_and_is_nonnegative():
    s = attack_scene([(10, 0)], opp=[(30, 0)])
    assert e3_cover_time(ctx_of(s), 1).w == 0
    ref = ReferencePositions({}, {}, {"CB": (-30.0, 0.0)})
    far = e3_cover_time(ctx_of(s, reference=ref), 1)
    at = e3_cover_time(ctx_of(s.moved(1, -30.0, 0.0), reference=ref), 1)
    assert far.w == 1 and far.raw > 0 and at.raw == 0.0


# --- defence ---------------------------------------------------------------------------------------------------------


# TEST (A1d, shadow): whoever is on the opposing carrier's passing lane to his teammate blocks it (value > 0); far away, ~0.
def test_defence_cover_shadow():
    own = [(-20, 2), (-20, 40)]  # 0: on the carrier's passing lane; 1: far away
    s = defence_scene(own, opp=[(-30, 0), (-5, 15), (10, -20)], carrier_xy=(-10.0, 0.0))
    c = ctx_of(s)
    assert d_a1_cover_shadow(c, 0).raw > 0
    assert d_a1_cover_shadow(c, 0).raw > 5 * abs(d_a1_cover_shadow(c, 1).raw)


# TEST (B2d, cover for the presser): the 2nd defender at ~7 m and further from the carrier than the presser scores; the presser
# himself does not apply; with the presser far from the carrier the weight drops to 0.
def test_defence_cover_presser():
    own = [(-14, 0), (-21, 3), (-60, 20)]  # 0 presses (4 m), 1 covers (7.6 m from the presser), 2 is far away
    s = defence_scene(own, opp=[(0, 15)], carrier_xy=(-10.0, 0.0))
    c = ctx_of(s)
    assert d_b2_cover_presser(c, 0).w == 0
    cover = d_b2_cover_presser(c, 1)
    assert cover.w == 1 and cover.raw > 0.7
    assert d_b2_cover_presser(c, 2).raw < 0.01
    far = defence_scene([(-40, 0), (-47, 3)], opp=[(0, 15)], carrier_xy=(-10.0, 0.0))
    assert d_b2_cover_presser(ctx_of(far), 1).w == 0.0


# TEST (C1d): raw >= 0: no excess below the reference; above it, it grows with isolation.
def test_defence_spacing_excess():
    packed = defence_scene([(-30, 0), (-30, 10)], opp=[(0, 0)])
    isolated = defence_scene([(-30, 0), (-30, 40)], opp=[(0, 0)])
    assert d_c1_spacing(ctx_of(packed), 0).raw == 0.0
    assert d_c1_spacing(ctx_of(isolated), 0).raw == pytest.approx(40 - SPACING_REF_M)


# TEST (C2d): only applies to the centre-backs/full-backs among the 4 deepest; the one lagging behind the line is penalised.
def test_defence_offside_line_scope_and_alignment():
    s = defence_scene([(-40, 0), (-35, 10), (-36, -10), (-35, 20), (-10, 0)], opp=[(0, 0)], carrier_xy=(10.0, 0.0))
    s.group[:] = "centre_back"
    s.group[4] = "defensive_midfielder"
    c = ctx_of(s)
    assert d_c2_offside_line(c, 4).w == 0  # not in the last line
    aligned = d_c2_offside_line(c, 1)
    late = d_c2_offside_line(c, 0)  # 5 m behind the others
    assert aligned.w == 1 and late.raw < aligned.raw


# TEST (C3d): more defenders than attackers in the sector is positive.
def test_defence_sector_balance_sign():
    outnumbered = defence_scene([(-20, 0)], opp=[(-18, 2), (-15, -3)], carrier_xy=(-10.0, 0.0))
    safe = defence_scene([(-20, 0), (-20, 4), (-18, -4)], opp=[(-15, 30)], carrier_xy=(-10.0, 30.0))
    assert d_c3_sector_balance(ctx_of(outnumbered), 0).raw < 0 < d_c3_sector_balance(ctx_of(safe), 0).raw


# --- transitions -----------------------------------------------------------------------------------------------------------


# TEST (T1): on the goal side and ~7 m from the carrier it scores; behind the carrier (wrong side) it scores less; far away, weight 0.
def test_t1_contain():
    good = defence_scene([(-17, 0)], opp=[(10, 20)], carrier_xy=(-10.0, 0.0))  # 7 m, between the carrier and our goal
    wrong_side = defence_scene([(-3, 0)], opp=[(10, 20)], carrier_xy=(-10.0, 0.0))  # 7 m but behind the carrier
    far = defence_scene([(-40, 0)], opp=[(10, 20)], carrier_xy=(-10.0, 0.0))
    g, w, f = t1_contain(ctx_of(good), 0), t1_contain(ctx_of(wrong_side), 0), t1_contain(ctx_of(far), 0)
    assert g.raw > 0.9 and w.raw < 0.1 and f.w == 0


# TEST (T2): on the ball's goal side it is worth more; without a reference, there is no time penalty.
def test_t2_balance_goal_side():
    behind_ball = defence_scene([(-30, 0)], opp=[(10, 20)], carrier_xy=(-10.0, 0.0))
    ahead_of_ball = defence_scene([(10, 0)], opp=[(10, 20)], carrier_xy=(-10.0, 0.0))
    assert t2_balance(ctx_of(behind_ball), 0).raw > t2_balance(ctx_of(ahead_of_ball), 0).raw


# TEST (O1/O4): close to the carrier without a passing lane, O4 is high and is lost on moving away; O1 drops with pressure.
def test_offensive_transition_support_and_exit():
    s = attack_scene([(6, 0), (6, 30)], opp=[(4, 1)])
    close = o4_support(ctx_of(s), 1)
    far = o4_support(ctx_of(s.moved(1, 30.0, 0.0)), 1)
    assert close.raw > 0 and far.raw == 0.0
    free = attack_scene([(25, 0)], opp=[(60, 30)])
    pressed = attack_scene([(25, 0)], opp=[(27, 1)])
    assert o1_first_exit(ctx_of(free), 1).raw > o1_first_exit(ctx_of(pressed), 1).raw


# --- general properties -----------------------------------------------------------------------------------------------------


def random_scene(rng, possession_own):
    own = [(rng.uniform(-45, 45), rng.uniform(-30, 30), rng.normal(0, 2), rng.normal(0, 2)) for _ in range(10)]
    opp = [(rng.uniform(-45, 45), rng.uniform(-30, 30), rng.normal(0, 2), rng.normal(0, 2)) for _ in range(10)]
    n_own = len(own)
    carrier = int(rng.integers(0, n_own)) if possession_own else n_own + int(rng.integers(0, 10))
    pts = own + opp
    s = make_state(own, opp, ball=(pts[carrier][0] + 0.3, pts[carrier][1]), carrier=carrier)
    s.possession_own = possession_own
    s.group[:] = "centre_back"
    return s


# TEST: in plausible random scenes, all the factors return finite values, weights in [0, 1] and raw >= 0 for the sign -1 ones.
@pytest.mark.parametrize("possession_own", [True, False])
def test_every_factor_is_finite_and_respects_the_sign_convention(possession_own):
    rng = np.random.default_rng(11 if possession_own else 12)
    ref = ReferencePositions({}, {}, {"CB": (-30.0, 0.0)})
    for _ in range(4):
        c = ctx_of(random_scene(rng, possession_own), reference=ref)
        i = int(rng.choice([k for k in c.st.outfield(True) if k != c.st.carrier]))
        for f in FACTORS:
            v = f.compute(c, i)
            assert np.isfinite(v.raw) and 0.0 <= v.w <= 1.0, f.name
            if f.sign == -1 and v.w > 0:
                assert v.raw >= -1e-12, f.name


# TEST (purity, for Phase 3): evaluating a destination with `moved` gives exactly the same as building that state from scratch,
# and does not change the original context.
def test_moved_context_matches_a_fresh_context():
    s = attack_scene([(20, 5), (20, -8), (30, 0)], opp=[(10, 4), (25, 15), (35, -10)])
    c = ctx_of(s)
    before = [f.compute(c, 1).raw for f in factors_for("off_org")]
    dest = c.moved(1, 28.0, 3.0, 4.0, 0.0)
    fresh = ctx_of(make_state([(0, 0), (28, 3, 4.0, 0.0), (20, -8), (30, 0)], [(10, 4), (25, 15), (35, -10)], ball=(0.5, 0.0), carrier=0))
    fresh.st.possession_own = True
    for f in factors_for("off_org"):
        assert f.compute(dest, 1).raw == pytest.approx(f.compute(fresh, 1).raw), f.name
    assert [f.compute(c, 1).raw for f in factors_for("off_org")] == before  # the original did not change


# TEST (continuity): the applicability weights by distance change continuously: a 5 cm step never
# makes the weight jump by more than 0.05.
def test_applicability_weights_are_continuous():
    for dist_start, make in ((10.0, lambda x: defence_scene([(-10 - x, 0)], opp=[(10, 20)], carrier_xy=(-10.0, 0.0))),):
        for x in np.arange(0.0, 14.0, 0.05):
            a = t1_contain(ctx_of(make(x)), 0).w
            b = t1_contain(ctx_of(make(x + 0.05)), 0).w
            assert abs(a - b) <= 0.05 + 1e-9
    for x in np.arange(5.0, 14.0, 0.05):
        a = defence_scene([(-10 - x, 0), (-10 - x - 7, 3)], opp=[(0, 15)], carrier_xy=(-10.0, 0.0))
        b = defence_scene([(-10 - x - 0.05, 0), (-10 - x - 7.05, 3)], opp=[(0, 15)], carrier_xy=(-10.0, 0.0))
        assert abs(d_b2_cover_presser(ctx_of(a), 1).w - d_b2_cover_presser(ctx_of(b), 1).w) <= 0.05 + 1e-9


# --- Phase 2b corrections -----------------------------------------------------------------------------------------------


# TEST (B4): when offside the depth is worth ~0 (before it peaked at 3 m and at 10 m beyond the line).
def test_b4_is_zero_when_offside():
    opp = [(30, -5), (30, 5), (30, 20), (50, 0)]  # offside line at x = 30 (second-to-last opponent)
    onside = b4_depth(ctx_of(attack_scene([(28, 10)], opp=opp, ball=(10.0, 0.0))), 1).raw
    for x in (33.0, 40.0):
        off = b4_depth(ctx_of(attack_scene([(x, 10)], opp=opp, ball=(10.0, 0.0))), 1)
        assert off.raw < 0.01 * onside and off.comps["gate"] < 0.01
    assert onside > 0.02  # onside, next to the line, with the passing lane open: clearly positive value


# TEST (B2): with alpha = 0 the free space does not depend on where the ball is (the "facing the ball" proxy does not enter);
#   with alpha = 1 it does (the half-plane rotates with the ball).
def test_b2_alpha0_ignores_ball_direction():
    opp = [(30, 6), (45, -10), (50, 0)]
    values = {a: [] for a in (0.0, 1.0)}
    for ball in ((-15.0, 0.0), (20.0, 12.0), (5.0, -20.0)):
        s = attack_scene([(10, 0)], opp=opp, ball=ball)
        s.x[0], s.y[0] = ball  # the carrier is on the ball, far from the evaluated player
        for a in values:
            values[a].append(b2_free_space(ctx_of(s), 1, alpha=a).raw)
    assert np.ptp(values[0.0]) < 1e-9 * max(values[0.0])
    assert np.ptp(values[1.0]) > 0.05 * max(values[1.0])


# TEST (B2d): the cover counts behind or beside the presser (goal side); ahead of the ball it is worth ~0.
def test_defence_cover_presser_requires_goal_side():
    behind = defence_scene([(-14, 0), (-21, 3)], opp=[(0, 15)], carrier_xy=(-10.0, 0.0))
    beside = defence_scene([(-14, 0), (-14, 8)], opp=[(0, 15)], carrier_xy=(-10.0, 0.0))
    ahead = defence_scene([(-14, 0), (-7, 6)], opp=[(0, 15)], carrier_xy=(-10.0, 0.0))  # at the same distance, but on the wrong side
    v = [d_b2_cover_presser(ctx_of(s), 1).raw for s in (behind, beside, ahead)]
    assert v[0] > 0.9 and v[1] > 0.6 and v[2] < 0.1

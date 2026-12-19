"""Phase 2: the rest-value factors, one per game moment, as PURE functions of a frame's state.

NOTE (the seven design rules): each factor is `f(state)`: it does not know whether the player is standing still, does not
use the future or event columns. Phase 3 evaluates a simulated destination by swapping the player's kinematics
(`FrameContext.moved`) and calling exactly these functions. The RAW value of a factor with sign -1 measures the amount of
problem (>= 0); the sign enters only once, in the combination (`rest_value.py`). `FactorValue.w` is the applicability weight
(0 to 1, continuous ramp for state conditions, 0 or 1 for role conditions): outside its scope the factor contributes 0.

NOTE (perspective): the state is from the perspective of the player's team (`own` attacks +x; its goal is at -x). To see the
team with the ball when it is the opponent, `state.flipped()` is used.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Callable

import numpy as np

from football_active_rest.config import (
    BALL_SPEED_MS,
    OFFSIDE_GATE_SIGMA_M,
    P_LOSS_DEFAULT,
    PASS_PREP_S,
    PIN_MAX_DIST_M,
    RAY_ALPHA,
    RAY_MAX_M,
    RAY_STEP_DEG,
    REACTION_TIME_S,
    SECTOR_LATERAL_SIGMA_M,
    SECTOR_LONGITUDINAL_SIGMA_M,
    SPACING_REF_M,
    SUPERIORITY_SIGMA_M,
    SWITCH_PROB_DEFAULT,
    T_AVAILABLE_S,
)
from football_active_rest.geometry import (
    FrameState,
    PitchControl,
    arrival_times,
    local_pressure,
    marking_assignment,
    offside_line,
    own_defensive_line,
    time_to_cover,
)
from football_active_rest.passing import Options, PassModel, XThreat, compute_options, lane_arrays, lane_block


@dataclass
class FactorValue:
    raw: float
    w: float = 1.0
    comps: dict = field(default_factory=dict)


NA = FactorValue(0.0, 0.0)  # not applicable: contributes 0 and leaves the normalisation


@dataclass(frozen=True)
class Factor:
    name: str
    family: str
    moment: str
    sign: int  # +1: more is better; -1: the raw value measures the problem (>= 0)
    fn: Callable[["FrameContext", int], FactorValue]

    def compute(self, ctx: "FrameContext", i: int) -> FactorValue:
        return self.fn(ctx, i)


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


# WHAT IT DOES: descending ramp: 1 up to `lo`, 0 from `hi`, linear in between (continuous applicability weight).
def _ramp_down(d: float, lo: float, hi: float) -> float:
    return float(np.clip((hi - d) / (hi - lo), 0.0, 1.0))


# WHAT IT DOES: utility with a peak: 0 up to `a`, rises to 1 at `b`, 1 up to `c`, falls to 0 at `d` (optimal distance in the middle).
def _trapezoid(x: float, a: float, b: float, c: float, d: float) -> float:
    return float(np.clip(min((x - a) / (b - a), (d - x) / (d - c)), 0.0, 1.0))


# --- context of a frame ---------------------------------------------------------------------------------------------


# WHAT IT DOES: holds, for ONE frame from a team's perspective, everything the factors share and that is only computed
#   once (pitch control, carrier options, offside line, marking assignments), lazily.
# WHY: the 29 factors use the same few pieces; without this cache each resting player would repeat the pitch control.
class FrameContext:
    def __init__(self, state: FrameState, xt: XThreat | None = None, pass_model: PassModel | None = None, reference=None, p_loss: float | None = None):
        self.st = state
        self.xt = xt if xt is not None else XThreat()
        self.model = pass_model if pass_model is not None else PassModel()
        self.reference = reference  # ReferencePositions or None
        self.p_loss = P_LOSS_DEFAULT if p_loss is None else float(p_loss)
        self._opp_without: dict[int, Options | None] = {}

    # WHAT IT DOES: the same frame with player `i` in another kinematic state (simulated destination of Phase 3), with the same models.
    def moved(self, i: int, x: float, y: float, vx: float = 0.0, vy: float = 0.0) -> FrameContext:
        return FrameContext(self.st.moved(i, x, y, vx, vy), self.xt, self.model, self.reference, self.p_loss)

    @cached_property
    def pc(self) -> PitchControl:
        return PitchControl(self.st)

    @cached_property
    def xt_cells(self) -> np.ndarray:  # xT of each cell (our attack, +x)
        return np.asarray(self.xt.value(self.pc.cx, self.pc.cy))

    @cached_property
    def danger_cells(self) -> np.ndarray:  # the opponent's xT in each cell (attacks -x): the danger for us
        return np.asarray(self.xt.value(-self.pc.cx, -self.pc.cy))

    @cached_property
    def flipped(self) -> FrameState:
        return self.st.flipped()

    @cached_property
    def opts_own(self) -> Options | None:
        return compute_options(self.st, self.xt, self.model) if self.st.possession_own else None

    @cached_property
    def opts_opp(self) -> Options | None:  # options of the OPPONENT carrier, from his perspective
        return compute_options(self.flipped, self.xt, self.model) if self.st.possession_own is False else None

    def opts_opp_without(self, i: int) -> Options | None:
        if i not in self._opp_without:
            self._opp_without[i] = compute_options(self.flipped, self.xt, self.model, drop_defender=i) if self.st.possession_own is False else None
        return self._opp_without[i]

    @cached_property
    def off_line(self) -> float:
        return offside_line(self.st)

    @cached_property
    def assign_att(self) -> np.ndarray:  # our attacker -> opponent who marks him
        return marking_assignment(self.st)

    @cached_property
    def assign_def(self) -> np.ndarray:  # our defender -> opposing attacker he marks
        m = marking_assignment(self.flipped)  # attackers = opponents, defenders = us
        out = np.full(self.st.n, -1, dtype=int)
        for att, d in enumerate(m):
            if d >= 0:
                out[d] = att
        return out

    @cached_property
    def has_ball(self) -> bool:
        return self.st.carrier >= 0 and np.isfinite(self.st.ball_x)

    def pos(self, i: int) -> np.ndarray:
        return np.array([self.st.x[i], self.st.y[i]])

    def pressure(self, i: int) -> float:
        return local_pressure(self.st, i)

    # WHAT IT DOES: time (s) for a player to reach a point, with his profile (reaction + running from rest).
    def t_to(self, i: int, x: float, y: float) -> float:
        return float(arrival_times(self.st, [x], [y])[i, 0])

    # WHAT IT DOES: soft offside gate of player `i` (1 = onside, 0 = offside); only in the opponent's half and ahead of the ball.
    def offside_gate(self, i: int) -> float:
        x = self.st.x[i]
        if x <= 0 or x <= self.st.ball_x:
            return 1.0
        return float(1.0 / (1.0 + np.exp(np.clip((x - self.off_line) / OFFSIDE_GATE_SIGMA_M, -50, 50))))


def _option_index(o: Options | None, i: int) -> int:
    if o is None:
        return -1
    hit = np.flatnonzero(o.idx == i)
    return int(hit[0]) if len(hit) else -1


# --- attack (offensive organisation) -------------------------------------------------------------------------------


# A1 Option value: v_i = P(successful pass) x xT, with the offside gate.
def a1_option_value(ctx: FrameContext, i: int) -> FactorValue:
    k = _option_index(ctx.opts_own, i)
    if k < 0:
        return NA
    o = ctx.opts_own
    g = ctx.offside_gate(i)
    return FactorValue(float(o.v[k] * g), 1.0, {"p": float(o.p[k]), "xt": float(o.xt[k]), "gate": g, "margin": float(o.margin[k])})


# A2 Importance of the passing lane: marginal value, with the alternative v_0 = (1 - p_loss) xT(carrier).
def a2_line_importance(ctx: FrameContext, i: int) -> FactorValue:
    k = _option_index(ctx.opts_own, i)
    if k < 0:
        return NA
    o = ctx.opts_own
    v0 = (1.0 - ctx.p_loss) * float(ctx.xt.value(o.src[0], o.src[1]))
    best = max(v0, float(o.v.max()))
    rest = np.delete(o.v, k)
    without = max(v0, float(rest.max())) if len(rest) else v0
    rank = int(1 + (o.v > o.v[k]).sum())
    return FactorValue(best - without, 1.0, {"n_options": len(o.v), "rank": rank, "v0": v0})


# A3 Interference with teammates: how much he blocks the passing lanes (value v_j) of the other receivers. Raw >= 0, sign -1.
def a3_interference(ctx: FrameContext, i: int) -> FactorValue:
    o = ctx.opts_own
    k = _option_index(o, i)
    if k < 0 or len(o.idx) < 2:
        return NA
    mask = np.arange(len(o.idx)) != k
    block = lane_block(ctx.st.x[i], ctx.st.y[i], o.src, o.dst[mask])
    return FactorValue(float((o.v[mask] * block).sum()))


# A4 Redundancy: a single opponent covers the lane of i and that of the nearest option. Raw >= 0 (probability), sign -1.
def a4_redundancy(ctx: FrameContext, i: int) -> FactorValue:
    o = ctx.opts_own
    k = _option_index(o, i)
    if k < 0 or len(o.idx) < 2 or o.q.shape[1] == 0:
        return NA
    others = np.flatnonzero(np.arange(len(o.idx)) != k)
    near = others[np.argmin(np.hypot(o.dst[others, 0] - o.dst[k, 0], o.dst[others, 1] - o.dst[k, 1]))]
    return FactorValue(float(np.minimum(o.q[k], o.q[near]).max()))


# B1 Orientation of the support: openness (proxy: facing the ball) minus the lack of openness under local pressure.
def b1_open_support(ctx: FrameContext, i: int) -> FactorValue:
    st = ctx.st
    if not ctx.has_ball or i == st.holder:
        return NA
    u = np.array([st.ball_x - st.x[i], st.ball_y - st.y[i]])
    g = np.array([st.length / 2 - st.x[i], -st.y[i]])
    nu, ng = np.linalg.norm(u), np.linalg.norm(g)
    if nu < 1e-6 or ng < 1e-6:
        return NA
    openness = float((1.0 + (u @ g) / (nu * ng)) / 2.0)
    p = ctx.pressure(i)
    return FactorValue(openness - (1.0 - openness) * p, 1.0, {"openness": openness, "pressure": p})


# B2 Free space ahead: weighted area of the rays up to where an opponent arrives before the player.
def b2_free_space(ctx: FrameContext, i: int, alpha: float = RAY_ALPHA) -> FactorValue:
    st = ctx.st
    if not ctx.has_ball or i == st.holder:
        return NA
    p = ctx.pos(i)
    theta_goal = np.arctan2(-p[1], st.length / 2 - p[0])
    if alpha == 0:
        # only the goal direction: rays all around (360°), centred on the goal. The "facing the ball" half-plane is the orientation
        # proxy, which is not validated; with alpha = 0 it cannot enter (it used to, and the factor dropped for whoever is ahead of the ball).
        theta_or = theta_goal
        delta = np.deg2rad(np.arange(-180.0, 180.0 - 1e-9, RAY_STEP_DEG))
    else:
        u = np.array([st.ball_x, st.ball_y]) - p
        theta_or = np.arctan2(u[1], u[0]) if np.linalg.norm(u) > 1e-6 else 0.0
        delta = np.deg2rad(np.arange(-90.0, 90.0 + 1e-9, RAY_STEP_DEG))
    theta = theta_or + delta
    dist = np.arange(1.0, RAY_MAX_M + 1e-9, 1.0)
    px = p[0] + np.cos(theta)[:, None] * dist[None, :]
    py = p[1] + np.sin(theta)[:, None] * dist[None, :]
    opp = st.team(own=False)
    t_all = arrival_times(st, px.ravel(), py.ravel())  # only once: with each player's initial velocity and braking
    t_opp = t_all[opp].min(axis=0).reshape(px.shape)
    t_me = t_all[i].reshape(px.shape)
    inside = (np.abs(px) <= st.length / 2) & (np.abs(py) <= st.width / 2) & (px <= max(ctx.off_line, p[0]))
    free = (t_opp > t_me) & inside
    r = np.cumprod(free, axis=1).sum(axis=1) * 1.0  # distance (m) to the first lost point
    w = alpha * np.cos(delta) + (1.0 - alpha) * (1.0 + np.cos(theta - theta_goal)) / 2.0
    area = 0.5 * float((w * r**2).sum() * np.deg2rad(RAY_STEP_DEG))
    return FactorValue(area, 1.0, {"alpha": alpha})


# B3 Local superiority: balance teammates - opponents, Gaussian kernel centred on the player (state, not marginal).
def b3_superiority(ctx: FrameContext, i: int, sigma: float = SUPERIORITY_SIGMA_M) -> FactorValue:
    st = ctx.st
    mates = st.outfield(True)
    mates = mates[mates != i]
    opps = st.outfield(False)
    k = lambda idx: np.exp(-0.5 * (np.hypot(st.x[idx] - st.x[i], st.y[idx] - st.y[i]) / sigma) ** 2).sum()
    return FactorValue(float(k(mates) - k(opps)))


# B4 Available depth: the carrier's pass reaches the space behind the line, near the line.
def b4_depth(ctx: FrameContext, i: int) -> FactorValue:
    st = ctx.st
    source = st.pass_source
    if not ctx.has_ball or source < 0 or i == source or i == st.holder or not st.own[source]:
        return NA
    gap = max(0.0, ctx.off_line - st.x[i])
    target = np.array([[min(ctx.off_line + 2.0, st.length / 2 - 1.0), float(np.clip(st.y[i], -st.width / 2 + 1, st.width / 2 - 1))]])
    src = (st.x[source], st.y[source])
    q, _, _ = lane_arrays(st, src, target, st.team(False))
    p_lane = float(np.prod(1.0 - q[0])) if q.shape[1] else 1.0
    gate = ctx.offside_gate(i)  # when offside, depth is worth nothing (it used to peak beyond the line)
    return FactorValue(gate * p_lane * float(np.exp(-gap / 5.0)), 1.0, {"gap": gap, "p_lane": p_lane, "gate": gate})


def _pinned_value(ctx: FrameContext, i: int, restrict) -> FactorValue:
    """Gain of the teammates if the marker were removed, x the WEIGHT of the marker being pinned to `i`: continuous in the distance (1 up to
    PIN_MAX_DIST_M - 4 m, 0 at PIN_MAX_DIST_M) and in the goal side (sigmoid). Without this weight the value depended only on who the
    marker is and not on where `i` is (a step at 12 m and invariance to x, y)."""
    st = ctx.st
    j = int(ctx.assign_att[i])
    if j < 0:
        return NA
    d = float(np.hypot(st.x[j] - st.x[i], st.y[j] - st.y[i]))
    weight = _ramp_down(d, PIN_MAX_DIST_M - 4.0, PIN_MAX_DIST_M) * float(_sig((st.x[j] - st.x[i] + 1.0) / 1.0)) * float(restrict(j))
    if weight <= 1e-9:
        return FactorValue(0.0, 1.0, {"pin_weight": 0.0})
    base = ctx.pc.control(drop=[i])
    freed = ctx.pc.control(drop=[i, j])
    gain = float((ctx.xt_cells * (freed - base)).sum() * ctx.pc.area)
    return FactorValue(weight * gain, 1.0, {"pin_weight": weight})


# C1 Value of pinning: what the teammates would gain in pitch control x xT if the opponent marking him were removed.
def c1_pinning(ctx: FrameContext, i: int) -> FactorValue:
    return _pinned_value(ctx, i, lambda j: 1.0)


# E1 Cover of dangerous space (if the ball is lost): how much the player reduces the opponent's control in the own half.
def e1_space_cover(ctx: FrameContext, i: int) -> FactorValue:
    own_half = ctx.pc.cx < 0
    gain = (ctx.pc.control() - ctx.pc.control(drop=[i]))[own_half]
    return FactorValue(float((ctx.danger_cells[own_half] * gain).sum() * ctx.pc.area))


# E2 Control of advanced attackers: opponents ahead of the ball (towards our goal) that he reaches first.
def e2_forward_control(ctx: FrameContext, i: int) -> FactorValue:
    st = ctx.st
    if not ctx.has_ball:
        return NA
    opps = st.outfield(False)
    ahead = opps[st.x[opps] < st.ball_x]
    mates = st.outfield(True)
    others = mates[mates != i]
    if len(ahead) == 0 or len(others) == 0:
        return FactorValue(0.0)
    t_all = arrival_times(st, st.x[ahead], st.y[ahead])  # (players, attackers)
    t_i, t_other = t_all[i], t_all[others].min(axis=0)
    t_pass = PASS_PREP_S + np.hypot(st.x[ahead] - st.ball_x, st.y[ahead] - st.ball_y) / BALL_SPEED_MS
    danger = np.asarray(ctx.xt.value(-st.x[ahead], -st.y[ahead]))
    first = _sig((t_pass - t_i) / 0.3) * _sig((t_other - t_i) / 0.3)
    return FactorValue(float((danger * first).sum()))


def _cover_time(ctx: FrameContext, i: int, ball_y: float | None = None):
    st = ctx.st
    if ctx.reference is None or not np.isfinite(st.ball_x):
        return None
    ref = ctx.reference.lookup(str(st.role[i]), st.ball_x, st.ball_y if ball_y is None else ball_y)
    if ref is None:
        return None
    return ctx.t_to(i, ref[0], ref[1])  # reaction + arrival with the initial velocity (running backwards he has to brake first)


# E3 Cover time: what is missing to reach the reference position before the first progression pass. Raw >= 0, sign -1.
def e3_cover_time(ctx: FrameContext, i: int) -> FactorValue:
    t = _cover_time(ctx, i)
    return NA if t is None else FactorValue(max(0.0, t - T_AVAILABLE_S), 1.0, {"t_cover": t})


# --- defence (defensive organisation) -------------------------------------------------------------------------------


def _shadow(ctx: FrameContext, i: int, vertical_only: bool) -> FactorValue:
    with_all, without = ctx.opts_opp, ctx.opts_opp_without(i)
    if with_all is None or without is None:
        return NA
    keep = np.ones(len(with_all.idx), dtype=bool)
    if vertical_only:
        keep = (with_all.dst[:, 0] - with_all.src[0]) >= 10.0  # vertical options (gain >= 10 m towards our goal)
    gain = with_all.xt * (without.p - with_all.p)
    return FactorValue(float(gain[keep].sum()), 1.0, {"n_options": int(keep.sum())})


# A1d Cover shadow: value of the opposing carrier's options that the player blocks by position alone (marginal).
def d_a1_cover_shadow(ctx: FrameContext, i: int) -> FactorValue:
    return _shadow(ctx, i, vertical_only=False)


# A2d Reach to the next receiver: probability of choosing each option x arriving in time to stop it.
def d_a2_reach_receiver(ctx: FrameContext, i: int) -> FactorValue:
    o = ctx.opts_opp
    if o is None or o.v.sum() <= 0:
        return NA
    st = ctx.st
    t_i = arrival_times(st, -o.dst[:, 0], -o.dst[:, 1])[i]  # destinations come from the opponent's perspective
    reach = _sig((o.flight + 0.5 - t_i) / 0.3)  # arrives before the receiver controls and orients the ball (0.5 s)
    p_choice = o.v / o.v.sum()
    return FactorValue(float((p_choice * reach).sum()))


# B1d Control of the direct opponent: goal side and time to intercept a pass to the attacker he marks (weight: danger).
def d_b1_direct_opponent(ctx: FrameContext, i: int) -> FactorValue:
    st = ctx.st
    k = int(ctx.assign_def[i])
    if k < 0 or not ctx.has_ball or st.possession_own:
        return NA
    danger = float(ctx.xt.value(-st.x[k], -st.y[k]))
    goal_side = float(_sig((st.x[k] - st.x[i]) / 1.5))  # our goal is at -x
    t_pass = PASS_PREP_S + np.hypot(st.x[k] - st.ball_x, st.y[k] - st.ball_y) / BALL_SPEED_MS
    intercept = float(_sig((t_pass - ctx.t_to(i, st.x[k], st.y[k])) / 0.3))
    return FactorValue(danger * (0.5 * goal_side + 0.5 * intercept), 1.0, {"goal_side": goal_side, "intercept": intercept, "danger": danger})


# B2d Cover for the pressing teammate: second defender, 5-10 m from the presser, BEHIND or beside him (on the side of our goal).
def d_b2_cover_presser(ctx: FrameContext, i: int) -> FactorValue:
    st = ctx.st
    if not ctx.has_ball or st.possession_own:
        return NA
    mates = st.outfield(True)
    c = st.carrier
    d_c = np.hypot(st.x[mates] - st.x[c], st.y[mates] - st.y[c])
    presser = int(mates[np.argmin(d_c)])
    if presser == i:
        return NA
    d_pc = float(d_c.min())
    w = _ramp_down(d_pc, 4.0, 7.0)
    d_ip = float(np.hypot(st.x[i] - st.x[presser], st.y[i] - st.y[presser]))
    # goal side: projection of presser -> player on the carrier -> our goal axis (at -x). Beside (0 m) still counts (~0.8);
    # ahead of the ball it does not. (It used to compare distances to the carrier, which is always true because the presser is the nearest.)
    gx, gy = -st.length / 2 - st.x[c], -st.y[c]
    gn = float(np.hypot(gx, gy))
    proj = ((st.x[i] - st.x[presser]) * gx + (st.y[i] - st.y[presser]) * gy) / gn if gn > 1e-9 else 0.0
    behind = float(_sig((proj + 2.0) / 1.5))
    return FactorValue(_trapezoid(d_ip, 2.0, 5.0, 10.0, 15.0) * behind, w)


# B3d Blocking the carrier's advance: what the player adds to the control of the cone ahead of the carrier, towards our goal.
def d_b3_block_advance(ctx: FrameContext, i: int) -> FactorValue:
    st = ctx.st
    if not ctx.has_ball or st.possession_own:
        return NA
    c = st.carrier
    w = _ramp_down(float(np.hypot(st.x[i] - st.x[c], st.y[i] - st.y[c])), 10.0, 15.0)
    if w <= 0:
        return NA
    to_goal = np.arctan2(-st.y[c], -st.length / 2 - st.x[c])
    ang = np.arctan2(ctx.pc.cy - st.y[c], ctx.pc.cx - st.x[c])
    dist = np.hypot(ctx.pc.cx - st.x[c], ctx.pc.cy - st.y[c])
    cone = (dist <= 15.0) & (dist > 0) & (np.abs(np.angle(np.exp(1j * (ang - to_goal)))) <= np.deg2rad(30.0))
    if not cone.any():
        return NA
    gain = (ctx.pc.control() - ctx.pc.control(drop=[i]))[cone].mean()
    return FactorValue(float(gain), w)


# C1d Spacing of the block: distance to the nearest teammate above the reference. Raw >= 0, sign -1.
def d_c1_spacing(ctx: FrameContext, i: int) -> FactorValue:
    st = ctx.st
    mates = st.outfield(True)
    mates = mates[mates != i]
    if len(mates) == 0:
        return NA
    d_nn = float(np.hypot(st.x[mates] - st.x[i], st.y[mates] - st.y[i]).min())
    return FactorValue(max(0.0, d_nn - SPACING_REF_M), 1.0, {"d_nn": d_nn})


# C2d Offside-line management (last line): alignment and space behind. Only for defenders among the 4 deepest.
def d_c2_offside_line(ctx: FrameContext, i: int) -> FactorValue:
    st = ctx.st
    mates = st.outfield(True)
    order = mates[np.argsort(st.x[mates])][:4]
    if st.group[i] not in ("centre_back", "full_back") or i not in order:
        return NA
    others = order[order != i]
    behind = max(0.0, float(st.x[others].mean() - st.x[i]) - 1.5)
    comps = {"align": -min(1.0, behind / 3.0)}
    if ctx.has_ball and not st.possession_own:
        space = np.array([own_defensive_line(st) - 5.0, st.y[i]])
        t_ball = PASS_PREP_S + np.hypot(space[0] - st.ball_x, space[1] - st.ball_y) / BALL_SPEED_MS
        opp = st.outfield(False)
        t_att = float(arrival_times(st, [space[0]], [space[1]])[opp, 0].min())
        t_me = ctx.t_to(i, space[0], space[1])
        comps["depth"] = -float(_sig((t_me - t_att) / 0.5) * _sig((t_ball - t_att) / 0.5))
    return FactorValue(float(np.mean(list(comps.values()))), 1.0, comps)


# C3d Numerical balance of the sector: balance defenders - attackers, with a lateral kernel and weighting by distance to the ball.
def d_c3_sector_balance(ctx: FrameContext, i: int) -> FactorValue:
    st = ctx.st
    if not np.isfinite(st.ball_x):
        return NA
    def mass(idx):
        kx = np.exp(-0.5 * ((st.x[idx] - st.ball_x) / SECTOR_LONGITUDINAL_SIGMA_M) ** 2)
        ky = np.exp(-0.5 * ((st.y[idx] - st.y[i]) / SECTOR_LATERAL_SIGMA_M) ** 2)
        return float((kx * ky).sum())
    return FactorValue(mass(st.outfield(True)) - mass(st.outfield(False)))


# C4d Cost of the shift: time to reach the reference position with the ball on the other side x P(the ball switches). Raw >= 0, sign -1.
def d_c4_switch_cost(ctx: FrameContext, i: int) -> FactorValue:
    t = _cover_time(ctx, i, ball_y=-ctx.st.ball_y)
    return NA if t is None else FactorValue(SWITCH_PROB_DEFAULT * t, 1.0, {"t_cover": t})


# D1 Threat to the offensive transition: the 4 deepest opponents (their last line) that are pinned on their goal side,
#   within ~20 m. Only the last line: counting all opponents behind the ball gave a HIGHER value to a forward who
#   drops back into midfield (inverted gradient in x).
def d_d1_transition_threat(ctx: FrameContext, i: int) -> FactorValue:
    st = ctx.st
    opps = st.outfield(False)
    if len(opps) == 0:
        return NA
    last = opps[np.argsort(-st.x[opps])[:4]]  # largest x = closest to the goal they defend
    goal_side = _sig((st.x[last] - st.x[i]) / 1.5)
    near = _sig((20.0 - np.hypot(st.x[last] - st.x[i], st.y[last] - st.y[i])) / 3.0)
    return FactorValue(float((goal_side * near).sum()))


# --- defensive transition -------------------------------------------------------------------------------------------


# T1 Containing the carrier: between the carrier and the goal, at 5-10 m (utility with a peak), with a continuous weight by distance.
def t1_contain(ctx: FrameContext, i: int) -> FactorValue:
    st = ctx.st
    if not ctx.has_ball or st.possession_own:
        return NA
    c = st.carrier
    d = float(np.hypot(st.x[i] - st.x[c], st.y[i] - st.y[c]))
    w = _ramp_down(d, 15.0, 20.0)
    if w <= 0:
        return NA
    goal_side = float(_sig((st.x[c] - st.x[i]) / 1.5))
    return FactorValue(goal_side * _trapezoid(d, 2.0, 5.0, 10.0, 20.0), w)


# T2 Balance position: on the ball's goal side, minus what is missing to reach the reference (normalised to 2 s).
def t2_balance(ctx: FrameContext, i: int) -> FactorValue:
    st = ctx.st
    if not np.isfinite(st.ball_x):
        return NA
    t = _cover_time(ctx, i)
    lack = 0.0 if t is None else min(1.0, max(0.0, t - T_AVAILABLE_S) / 2.0)
    return FactorValue(float(_sig((st.ball_x - st.x[i]) / 1.5)) - lack, 1.0, {"lack": lack})


# T3 Closing the vertical pass: cover shadow restricted to the options that gain >= 10 m towards our goal.
def t3_vertical(ctx: FrameContext, i: int) -> FactorValue:
    return _shadow(ctx, i, vertical_only=True)


# T4 Marginal zone cover: control that the player adds in the cells where he is the fastest defender to arrive.
def t4_zone_cover(ctx: FrameContext, i: int) -> FactorValue:
    st = ctx.st
    mates = st.outfield(True)
    t = arrival_times(st, ctx.pc.cx, ctx.pc.cy)[mates]
    zone = mates[np.argmin(t, axis=0)] == i
    if not zone.any():
        return FactorValue(0.0)
    gain = (ctx.pc.control() - ctx.pc.control(drop=[i]))[zone]
    return FactorValue(float((ctx.danger_cells[zone] * gain).sum() * ctx.pc.area))


# --- offensive transition -----------------------------------------------------------------------------------------------


# O1 First exit: value of the option outside the pressure zone.
def o1_first_exit(ctx: FrameContext, i: int) -> FactorValue:
    a1 = a1_option_value(ctx, i)
    if a1.w == 0:
        return NA
    p = ctx.pressure(i)
    return FactorValue(a1.raw * (1.0 - p), 1.0, {"pressure": p})


# O2 Stretching the opponent: what the player adds to control x xT ahead of the ball.
def o2_stretch(ctx: FrameContext, i: int) -> FactorValue:
    st = ctx.st
    if not np.isfinite(st.ball_x):
        return NA
    ahead = ctx.pc.cx > st.ball_x
    gain = (ctx.pc.control() - ctx.pc.control(drop=[i]))[ahead]
    return FactorValue(float((ctx.xt_cells[ahead] * gain).sum() * ctx.pc.area))


# O3 Pinning defenders: C1 restricted to opponents who are still behind the ball or retreating.
def o3_pinning(ctx: FrameContext, i: int) -> FactorValue:
    st = ctx.st
    return _pinned_value(ctx, i, lambda j: max(_sig((st.ball_x + 5.0 - st.x[j]) / 2.0), _sig((st.vx[j] - 1.0) / 0.5)))


# O4 Support for the carrier: close to the carrier without offering a passing lane. Raw >= 0, sign -1.
def o4_support(ctx: FrameContext, i: int) -> FactorValue:
    st = ctx.st
    if not ctx.has_ball or i == st.carrier or i == st.pass_source or not st.own[st.carrier] or ctx.opts_own is None:
        return NA  # without a pass origin there is no "offering a lane": the factor does not apply
    d = float(np.hypot(st.x[i] - st.x[st.carrier], st.y[i] - st.y[st.carrier]))
    k = _option_index(ctx.opts_own, i)
    p = float(ctx.opts_own.p[k]) if k >= 0 else 0.0
    return FactorValue(max(0.0, 1.0 - d / 10.0) * (1.0 - p), 1.0, {"p": p})


# --- registry ------------------------------------------------------------------------------------------------------

FACTORS: tuple[Factor, ...] = (
    Factor("atk_A1_option_value", "A", "off_org", +1, a1_option_value),
    Factor("atk_A2_line_importance", "A", "off_org", +1, a2_line_importance),
    Factor("atk_A3_interference", "A", "off_org", -1, a3_interference),
    Factor("atk_A4_redundancy", "A", "off_org", -1, a4_redundancy),
    Factor("atk_B1_open_support", "B", "off_org", +1, b1_open_support),
    Factor("atk_B2_free_space", "B", "off_org", +1, b2_free_space),
    Factor("atk_B3_superiority", "B", "off_org", +1, b3_superiority),
    Factor("atk_B4_depth", "B", "off_org", +1, b4_depth),
    Factor("atk_C1_pinning", "C", "off_org", +1, c1_pinning),
    Factor("eq_E1_space_cover", "E", "off_org", +1, e1_space_cover),
    Factor("eq_E2_forward_control", "E", "off_org", +1, e2_forward_control),
    Factor("eq_E3_cover_time", "E", "off_org", -1, e3_cover_time),
    Factor("def_A1_cover_shadow", "A", "def_org", +1, d_a1_cover_shadow),
    Factor("def_A2_reach_receiver", "A", "def_org", +1, d_a2_reach_receiver),
    Factor("def_B1_direct_opponent", "B", "def_org", +1, d_b1_direct_opponent),
    Factor("def_B2_cover_presser", "B", "def_org", +1, d_b2_cover_presser),
    Factor("def_B3_block_advance", "B", "def_org", +1, d_b3_block_advance),
    Factor("def_C1_spacing", "C", "def_org", -1, d_c1_spacing),
    Factor("def_C2_offside_line", "C", "def_org", +1, d_c2_offside_line),
    Factor("def_C3_sector_balance", "C", "def_org", +1, d_c3_sector_balance),
    Factor("def_C4_switch_cost", "C", "def_org", -1, d_c4_switch_cost),
    Factor("def_D1_transition_threat", "D", "def_org", +1, d_d1_transition_threat),
    Factor("dtr_T1_contain", "containment", "def_trans", +1, t1_contain),
    Factor("dtr_T2_balance", "balance", "def_trans", +1, t2_balance),
    Factor("dtr_T3_vertical", "closing", "def_trans", +1, t3_vertical),
    Factor("dtr_T4_zone_cover", "balance", "def_trans", +1, t4_zone_cover),
    Factor("otr_O1_first_exit", "exit", "off_trans", +1, o1_first_exit),
    Factor("otr_O2_stretch", "space", "off_trans", +1, o2_stretch),
    Factor("otr_O3_pinning", "space", "off_trans", +1, o3_pinning),
    Factor("otr_O4_support", "support", "off_trans", -1, o4_support),
)
BY_NAME = {f.name: f for f in FACTORS}


# WHAT IT DOES: the factors of a game moment, in registry order.
def factors_for(moment: str) -> tuple[Factor, ...]:
    return tuple(f for f in FACTORS if f.moment == moment)

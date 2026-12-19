"""Phase 3: the rest-value factors evaluated at MANY positions of the same player in the same frame, all at once.

NOTE (the contract): for each candidate the result must be the same as `FrameContext.moved(i, ...)` followed by the
functions of `factors.py` (the frozen definition of the VR); `tests/test_action_values.py` compares them factor by factor. Nothing
is redefined here: it only avoids recomputing what does not change when a single player moves:
  * pitch control: only that player's influence line; the team sums are reused;
  * options of the own team's carrier: only that player's option changes;
  * options of the opposing carrier: only the interception, margin and pressure that this defender adds;
  * arrival times: one matrix (candidates x points) instead of one call per candidate.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from football_active_rest.config import (
    BALL_SPEED_MS,
    LANE_BLOCK_WIDTH_M,
    LANE_SPACING_M,
    OFFSIDE_GATE_SIGMA_M,
    PC_CELL_M,
    PASS_MARGIN_SIGMA_S,
    PASS_PREP_S,
    PC_TAU_S,
    PIN_MAX_DIST_M,
    PRESSURE_TAU_S,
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
from football_active_rest.factors import FrameContext, factors_for
from football_active_rest.geometry import _TAU_GRID, _U_GRID, FrameState, PitchControl
from football_active_rest.passing import pass_features


# WHAT IT DOES: `geometry.time_to_reach` with the same result (up to rounding: differences <= 1e-14 s, from the compiled
#   `np.interp`) and fewer operations: a single table lookup per
#   element (the original interpolates the "tailwind" branch and the "headwind" branch and then chooses) and the table index is obtained
#   directly from sqrt(u), without binary search.
_BINS = 262_144
_S_SCALE = _BINS / np.sqrt(_U_GRID[-1])
_FIRST = np.clip(np.searchsorted(_U_GRID, (np.arange(_BINS + 1) / _S_SCALE) ** 2, side="right") - 1, 0, len(_U_GRID) - 2)
_SLOPE = np.diff(_TAU_GRID) / np.diff(_U_GRID)


def _tau_of(u: np.ndarray) -> np.ndarray:
    last = len(_U_GRID) - 2
    j = _FIRST.take(np.minimum((np.sqrt(u) * _S_SCALE).astype(np.intp), _BINS))
    j -= _U_GRID.take(j) > u  # sqrt may round into the upper bin
    j += (_U_GRID.take(j + 1) <= u) & (j < last)
    tau = _SLOPE.take(j) * (u - _U_GRID.take(j)) + _TAU_GRID.take(j)
    return np.where(u >= _U_GRID[-1], u + 1.0, tau)


def reach_time(distance, v_par, a0, v_max, d_max):
    d = np.maximum(np.asarray(distance, float), 0.0)
    v = np.asarray(v_par, float)
    a0, vm, dm = (np.asarray(x, float) for x in (a0, v_max, d_max))
    k = a0 / vm
    ahead = v >= 0
    forward = np.where(ahead, np.minimum(v, 0.999 * vm), 0.0)
    back = np.where(ahead, 0.0, -v)
    t0 = -np.log1p(-forward / vm) / k
    x0 = vm * (t0 - (1.0 - np.exp(-k * t0)) / k)
    total = np.where(ahead, d + x0, d + back**2 / (2.0 * dm))
    t = _tau_of(total * a0 / vm**2) * vm / a0 + np.where(ahead, -t0, back / dm)
    return np.where(d > 1e-9, t, 0.0)


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def _ramp_down(d, lo, hi):
    return np.clip((hi - d) / (hi - lo), 0.0, 1.0)


def _trapezoid(x, a, b, c, d):
    return np.clip(np.minimum((x - a) / (b - a), (d - x) / (d - c)), 0.0, 1.0)


# WHAT IT IS: the candidates of ONE player `i`: position and velocity ((K,) arrays) from his team's perspective.
class Candidates:
    def __init__(self, ctx: FrameContext, i: int, x, y, vx, vy):
        self.ctx, self.i = ctx, int(i)
        self.x, self.y, self.vx, self.vy = (np.asarray(a, float) for a in (x, y, vx, vy))
        self.k = len(self.x)
        self._cell_arrival = None

    # WHAT IT DOES: arrival time of each candidate at points: `px`, `py` with shape (M,) or (K, M) -> (K, M).
    #   `flip` evaluates from the opponent's perspective (position and velocity rotated 180°).
    def arrive(self, px, py, flip: bool = False) -> np.ndarray:
        st, i = self.ctx.st, self.i
        sign = -1.0 if flip else 1.0
        x, y, vx, vy = sign * self.x, sign * self.y, sign * self.vx, sign * self.vy
        px, py = np.atleast_1d(np.asarray(px, float)), np.atleast_1d(np.asarray(py, float))
        dx = px - (x + vx * REACTION_TIME_S)[:, None]
        dy = py - (y + vy * REACTION_TIME_S)[:, None]
        dist = np.hypot(dx, dy)
        v_par = (vx[:, None] * dx + vy[:, None] * dy) / np.where(dist > 1e-9, dist, 1.0)
        return REACTION_TIME_S + reach_time(dist, v_par, st.a0[i], st.v_max[i], st.d_max[i])

    @property
    def cell_arrival(self) -> np.ndarray:  # (K, cells)
        if self._cell_arrival is None:
            self._cell_arrival = self.arrive(self.ctx.pc.cx, self.ctx.pc.cy)
        return self._cell_arrival

    # WHAT IT DOES: control of the cells per candidate (with the player in it) and without the player.
    def control(self) -> tuple[np.ndarray, np.ndarray]:
        pc, i = self.ctx.pc, self.i
        own = np.clip(pc._own_sum - pc.influence[i] + np.exp(-self.cell_arrival / PC_TAU_S), 0.0, None)
        opp = np.clip(pc._opp_sum, 0.0, None)
        return own / (own + opp + 1e-30), pc.control(drop=[i])


# WHAT IT DOES: arrival time of players `idx` (with their current state) at points -> (len(idx), M). The same calculation as
#   `arrival_times`, only for the requested players.
def _others(ctx: FrameContext, idx, px, py) -> np.ndarray:
    return _arrival(ctx.st, idx, px, py)


def _arrival(st: FrameState, idx, px, py) -> np.ndarray:
    idx = np.asarray(idx, int)
    px, py = np.ravel(px), np.ravel(py)
    vx, vy = st.vx[idx][:, None], st.vy[idx][:, None]
    dx = px[None, :] - (st.x[idx][:, None] + vx * REACTION_TIME_S)
    dy = py[None, :] - (st.y[idx][:, None] + vy * REACTION_TIME_S)
    dist = np.hypot(dx, dy)
    v_par = (vx * dx + vy * dy) / np.where(dist > 1e-9, dist, 1.0)
    return REACTION_TIME_S + reach_time(dist, v_par, st.a0[idx][:, None], st.v_max[idx][:, None], st.d_max[idx][:, None])


# WHAT IT DOES: fills the context's pitch control with the fast version of the arrival times (the same `PitchControl`, up to
#   rounding). It is the most expensive piece of each frame.
def prime_context(ctx: FrameContext) -> FrameContext:
    if "pc" not in ctx.__dict__:
        st = ctx.st
        pc = PitchControl.__new__(PitchControl)
        half_l, half_w = st.length / 2, st.width / 2
        gx = np.arange(-half_l + PC_CELL_M / 2, half_l, PC_CELL_M)
        gy = np.arange(-half_w + PC_CELL_M / 2, half_w, PC_CELL_M)
        gxx, gyy = np.meshgrid(gx, gy, indexing="ij")
        pc.cell, pc.area, pc.cx, pc.cy, pc.grid_shape, pc.own = PC_CELL_M, PC_CELL_M**2, gxx.ravel(), gyy.ravel(), gxx.shape, st.own
        pc.influence = np.exp(-_arrival(st, np.arange(st.n), pc.cx, pc.cy) / PC_TAU_S)
        pc._own_sum, pc._opp_sum = pc.influence[st.own].sum(axis=0), pc.influence[~st.own].sum(axis=0)
        ctx.__dict__["pc"] = pc  # the context's cached property
    return ctx


# WHAT IT DOES: the pass lanes from `src` to several destinations against `defenders`: the same result as `lane_arrays`,
#   computing only the defenders' times (each at his closest point of each lane).
# INPUT -> OUTPUT: context, origin, destinations (R, 2), defender indices -> (q (R, D), margin (R, D)).
def _lanes(ctx: FrameContext, src, dst: np.ndarray, defenders: np.ndarray):
    st = ctx.st
    length = np.hypot(dst[:, 0] - src[0], dst[:, 1] - src[1])
    if len(defenders) == 0:
        return np.zeros((len(dst), 0)), np.zeros((len(dst), 0))
    s = max(4, int(np.ceil(length.max() / LANE_SPACING_M)))
    along = np.minimum(np.arange(1, s + 1)[None, :] * LANE_SPACING_M, length[:, None])
    frac = np.divide(along, length[:, None], out=np.ones_like(along), where=length[:, None] > 0)
    px = src[0] + frac * (dst[:, 0:1] - src[0])
    py = src[1] + frac * (dst[:, 1:2] - src[1])
    t_def = _others(ctx, defenders, px, py).reshape(len(defenders), len(dst), s)
    margin = (t_def - (PASS_PREP_S + along / BALL_SPEED_MS)[None, :, :]).min(axis=2).T
    seg = dst - np.asarray(src, float)
    l2 = (seg**2).sum(axis=1)
    rel = np.column_stack([st.x[defenders] - src[0], st.y[defenders] - src[1]])
    foot = np.clip((seg @ rel.T) / np.where(l2 > 0, l2, 1.0)[:, None], 0.0, 1.0)  # (R, D)
    fx, fy = src[0] + foot * seg[:, 0:1], src[1] + foot * seg[:, 1:2]
    vx, vy = st.vx[defenders], st.vy[defenders]
    dx, dy = fx - (st.x[defenders] + vx * REACTION_TIME_S), fy - (st.y[defenders] + vy * REACTION_TIME_S)
    dist = np.hypot(dx, dy)
    v_par = (vx * dx + vy * dy) / np.where(dist > 1e-9, dist, 1.0)
    t_foot = REACTION_TIME_S + reach_time(dist, v_par, st.a0[defenders], st.v_max[defenders], st.d_max[defenders])
    margin = np.minimum(margin, t_foot - (PASS_PREP_S + foot * length[:, None] / BALL_SPEED_MS))
    return 1.0 / (1.0 + np.exp(np.clip(margin / PASS_MARGIN_SIGMA_S, -50, 50))), margin


# WHAT IT DOES: at which points (only those in `ask`) any of the players `idx` arrives by the instant `deadline`. Exact: the time is only
#   computed for whoever can get there in time (lower bound: reaction + distance / v_max).
def _reached_by(ctx: FrameContext, idx, px: np.ndarray, py: np.ndarray, deadline: np.ndarray, ask: np.ndarray) -> np.ndarray:
    st, idx = ctx.st, np.asarray(idx, int)
    where = np.flatnonzero(ask.ravel())
    x, y, limit = px.ravel()[where], py.ravel()[where], deadline.ravel()[where]
    vx, vy = st.vx[idx][:, None], st.vy[idx][:, None]
    dx = x[None, :] - (st.x[idx][:, None] + vx * REACTION_TIME_S)
    dy = y[None, :] - (st.y[idx][:, None] + vy * REACTION_TIME_S)
    dist = np.hypot(dx, dy)
    who, point = np.nonzero(REACTION_TIME_S + dist / st.v_max[idx][:, None] <= limit[None, :] + 1e-9)
    d = dist[who, point]
    v_par = (st.vx[idx][who] * dx[who, point] + st.vy[idx][who] * dy[who, point]) / np.where(d > 1e-9, d, 1.0)
    j = idx[who]
    t = REACTION_TIME_S + reach_time(d, v_par, st.a0[j], st.v_max[j], st.d_max[j])
    hit = np.zeros(len(where), bool)
    hit[point[t <= limit[point]]] = True
    out = np.zeros(px.size, bool)
    out[where] = hit
    return out.reshape(px.shape)


# WHAT IT DOES: value `v = P(successful pass) x xT` of receiving at each point of `dst`, from the origin of the team's options.
def _option_at(ctx: FrameContext, dst: np.ndarray):
    st, o = ctx.st, ctx.opts_own
    q, margin = _lanes(ctx, o.src, dst, o.defenders)
    p_clean = np.prod(1.0 - q, axis=1) if q.shape[1] else np.ones(len(dst))
    margin_min = margin.min(axis=1) if margin.shape[1] else np.full(len(dst), 2.0)
    dist = np.hypot(dst[:, 0] - o.src[0], dst[:, 1] - o.src[1])
    pressure = np.exp(-_others(ctx, o.defenders, dst[:, 0], dst[:, 1]).min(axis=0) / PRESSURE_TAU_S) if len(o.defenders) else np.zeros(len(dst))
    cos = np.where(dist > 0, (dst[:, 0] - o.src[0]) / np.where(dist > 0, dist, 1.0), 0.0)
    p = ctx.model.predict(pass_features(dist, p_clean, margin_min, pressure, cos))
    return p, p * np.asarray(ctx.xt.value(dst[:, 0], dst[:, 1])), q


def _gate(ctx: FrameContext, x: np.ndarray) -> np.ndarray:
    st = ctx.st
    soft = 1.0 / (1.0 + np.exp(np.clip((x - ctx.off_line) / OFFSIDE_GATE_SIGMA_M, -50, 50)))
    return np.where((x <= 0) | (x <= st.ball_x), 1.0, soft)


# --- the player's own options -------------------------------------------------------------------------------------------


# WHAT IT DOES: for a player who is an option of his team's carrier, the quantities per candidate; None if he is not an option.
def _own_option(c: Candidates):
    ctx, i = c.ctx, c.i
    o = ctx.opts_own
    if o is None or i not in o.idx:
        return None
    dst = np.column_stack([c.x, c.y])
    p, v, q = _option_at(ctx, dst)
    keep = o.idx != i
    return {"o": o, "p": p, "v": v, "q": q, "keep": keep, "dst": dst, "gate": _gate(ctx, c.x)}


# WHAT IT DOES: with the player (a defender) at each candidate, the opposing carrier's options: probability (K, R) and the base
#   without him; None if the opponent has no options.
def _opponent_options(c: Candidates):
    ctx, i = c.ctx, c.i
    base = ctx.opts_opp_without(i)
    if base is None or ctx.opts_opp is None:
        return None
    src = np.asarray(base.src, float)
    dst = base.dst
    length = np.hypot(dst[:, 0] - src[0], dst[:, 1] - src[1])
    s = max(4, int(np.ceil(length.max() / LANE_SPACING_M)))
    along = np.minimum(np.arange(1, s + 1)[None, :] * LANE_SPACING_M, length[:, None])
    frac = np.divide(along, length[:, None], out=np.ones_like(along), where=length[:, None] > 0)
    px = src[0] + frac * (dst[:, 0:1] - src[0])
    py = src[1] + frac * (dst[:, 1:2] - src[1])
    t_ball = PASS_PREP_S + along / BALL_SPEED_MS
    t_def = c.arrive(px.ravel(), py.ravel(), flip=True).reshape(c.k, len(dst), s)
    margin = (t_def - t_ball[None, :, :]).min(axis=2)
    seg = dst - src
    l2 = (seg**2).sum(axis=1)
    rel = np.column_stack([-c.x - src[0], -c.y - src[1]])
    foot = np.clip((rel @ seg.T) / np.where(l2 > 0, l2, 1.0), 0.0, 1.0)
    t_foot = c.arrive(src[0] + foot * seg[:, 0], src[1] + foot * seg[:, 1], flip=True)
    margin = np.minimum(margin, t_foot - (PASS_PREP_S + foot * length / BALL_SPEED_MS))
    q = 1.0 / (1.0 + np.exp(np.clip(margin / PASS_MARGIN_SIGMA_S, -50, 50)))
    p_clean = base.p_clean[None, :] * (1.0 - q)
    margin = np.minimum(margin, base.margin[None, :]) if len(base.defenders) else margin
    pressure = np.maximum(np.exp(-c.arrive(dst[:, 0], dst[:, 1], flip=True) / PRESSURE_TAU_S), base.features[:, 5][None, :])
    n = c.k * len(dst)
    feats = pass_features(
        np.broadcast_to(base.features[:, 1] * 10.0, (c.k, len(dst))).reshape(n), p_clean.reshape(n), margin.reshape(n),
        pressure.reshape(n), np.broadcast_to(base.features[:, 6], (c.k, len(dst))).reshape(n),
    )  # fmt: skip
    feats[:, 1] = np.tile(base.features[:, 1], c.k)  # distance exactly equal to the base's
    feats[:, 2] = np.tile(base.features[:, 2], c.k)
    p = ctx.model.predict(feats).reshape(c.k, len(dst))
    return {"base": base, "p": p}


# WHAT IT DOES: for each candidate, the one-to-one assignment of defenders to attackers (as `marking_assignment`) when only the
#   player's row (or column) changes. OUTPUT: array (K,) with the player's partner (index in the state) or -1.
def _assignments(c: Candidates, defending: bool) -> np.ndarray:
    ctx, i = c.ctx, c.i
    state = ctx.flipped if defending else ctx.st
    att, dfd = state.outfield(True), state.outfield(False)
    out = np.full(c.k, -1, dtype=int)
    if len(att) == 0 or len(dfd) == 0:
        return out
    cost = _arrival(state, dfd, state.x[att], state.y[att])  # (defenders, attackers)
    if defending:  # the player is a defender: his row changes
        mine = int(np.flatnonzero(dfd == i)[0])
        moved = c.arrive(state.x[att], state.y[att], flip=True)  # (K, attackers)
    else:  # the player is an attacker: his column changes (the defenders run to him)
        mine = int(np.flatnonzero(att == i)[0])
        moved = _arrival(ctx.st, dfd, c.x, c.y)  # (defenders, K)
    for k in range(c.k):
        m = cost.copy()
        if defending:
            m[mine, :] = moved[k]
        else:
            m[:, mine] = moved[:, k]
        rows, cols = linear_sum_assignment(m.T)  # rows: attackers; columns: defenders
        hit = np.flatnonzero(cols == mine) if defending else np.flatnonzero(rows == mine)
        if len(hit):
            out[k] = int(att[rows[hit[0]]]) if defending else int(dfd[cols[hit[0]]])
    return out


# --- factors ------------------------------------------------------------------------------------------------------------


# WHAT IT DOES: raw values and applicability weights of a moment's factors for all candidates.
# INPUT -> OUTPUT: frame context (player's team perspective), index, candidates, moment ->
#   {factor name: (raw (K,), weight (K,))}; not applicable = (0, 0), as `factors.NA`.
def evaluate(c: Candidates, moment: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    ctx, i, st = c.ctx, c.i, c.ctx.st
    x, y, k = c.x, c.y, c.k
    zero = np.zeros(k)
    na = (zero, zero)
    one = np.ones(k)
    ball_ok = bool(np.isfinite(st.ball_x))
    has_ball = ctx.has_ball
    carrier, source = st.carrier, st.pass_source
    defending_ball = has_ball and not st.possession_own  # the team does not have the ball (as in factors.py)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cache: dict = {}

    def memo(key, build):
        if key not in cache:
            cache[key] = build()
        return cache[key]

    own = lambda: memo("own", lambda: _own_option(c))
    opp = lambda: memo("opp", lambda: _opponent_options(c) if st.possession_own is False else None)
    control = lambda: memo("control", c.control)
    mates = st.outfield(True)
    others = mates[mates != i]
    opps = st.outfield(False)
    all_opps = st.team(False)
    pressure = lambda: memo("pressure", lambda: np.exp(-_others(ctx, all_opps, x, y).min(axis=0) / PRESSURE_TAU_S))

    def cover(ball_y):
        if ctx.reference is None or not ball_ok:
            return None
        ref = ctx.reference.lookup(str(st.role[i]), st.ball_x, ball_y)
        return None if ref is None else c.arrive(ref[0], ref[1])[:, 0]

    def a1():
        d = own()
        return na if d is None else (d["v"] * d["gate"], one)

    def a2():
        d = own()
        if d is None:
            return na
        o = d["o"]
        v0 = (1.0 - ctx.p_loss) * float(ctx.xt.value(o.src[0], o.src[1]))
        rest = o.v[d["keep"]]
        without = max(v0, float(rest.max())) if len(rest) else v0
        return np.maximum(without, d["v"]) - without, one

    def a3():
        d = own()
        if d is None or len(d["o"].idx) < 2:
            return na
        o = d["o"]
        src = np.asarray(o.src, float)
        seg = o.dst[d["keep"]] - src
        l2 = (seg**2).sum(axis=1)
        rel = d["dst"] - src
        t = np.clip(np.where(l2 > 0, (rel @ seg.T) / np.where(l2 > 0, l2, 1.0), 0.0), 0.0, 1.0)
        gap = np.hypot(d["dst"][:, 0:1] - (src[0] + t * seg[:, 0]), d["dst"][:, 1:2] - (src[1] + t * seg[:, 1]))
        return (o.v[d["keep"]][None, :] * np.exp(-0.5 * (gap / LANE_BLOCK_WIDTH_M) ** 2)).sum(axis=1), one

    def a4():
        d = own()
        if d is None or len(d["o"].idx) < 2 or d["o"].q.shape[1] == 0:
            return na
        o = d["o"]
        dst, q = o.dst[d["keep"]], o.q[d["keep"]]
        near = np.argmin(np.hypot(dst[None, :, 0] - x[:, None], dst[None, :, 1] - y[:, None]), axis=1)
        return np.minimum(d["q"], q[near]).max(axis=1), one

    def b1():
        if not has_ball or i == st.holder:
            return na
        u = np.column_stack([st.ball_x - x, st.ball_y - y])
        g = np.column_stack([st.length / 2 - x, -y])
        nu, ng = np.linalg.norm(u, axis=1), np.linalg.norm(g, axis=1)
        ok = (nu >= 1e-6) & (ng >= 1e-6)
        openness = (1.0 + (u * g).sum(axis=1) / np.where(ok, nu * ng, 1.0)) / 2.0
        return np.where(ok, openness - (1.0 - openness) * pressure(), 0.0), ok.astype(float)

    def b2():
        if not has_ball or i == st.holder:
            return na
        goal = np.arctan2(-y, st.length / 2 - x)
        if RAY_ALPHA != 0:
            raise NotImplementedError("vectorised B2 covers the main version (alpha = 0) only")
        delta = np.deg2rad(np.arange(-180.0, 180.0 - 1e-9, RAY_STEP_DEG))
        theta = goal[:, None] + delta[None, :]
        dist = np.arange(1.0, RAY_MAX_M + 1e-9, 1.0)
        px = x[:, None, None] + np.cos(theta)[:, :, None] * dist[None, None, :]
        py = y[:, None, None] + np.sin(theta)[:, :, None] * dist[None, None, :]
        t_me = c.arrive(px.reshape(k, -1), py.reshape(k, -1)).reshape(px.shape)
        inside = (np.abs(px) <= st.length / 2) & (np.abs(py) <= st.width / 2) & (px <= np.maximum(ctx.off_line, x)[:, None, None])
        lost = _reached_by(ctx, all_opps, px, py, t_me, inside)  # an opponent arrives first (or at the same time)
        reach = np.cumprod(inside & ~lost, axis=2).sum(axis=2) * 1.0
        w = (1.0 + np.cos(theta - goal[:, None])) / 2.0
        return 0.5 * (w * reach**2).sum(axis=1) * np.deg2rad(RAY_STEP_DEG), one

    def b3():
        near = lambda idx: np.exp(-0.5 * (np.hypot(st.x[idx][None, :] - x[:, None], st.y[idx][None, :] - y[:, None]) / SUPERIORITY_SIGMA_M) ** 2).sum(axis=1)
        return near(others) - near(opps), one

    def b4():
        if not has_ball or source < 0 or i == source or i == st.holder or not st.own[source]:
            return na
        gap = np.maximum(0.0, ctx.off_line - x)
        target = np.column_stack([np.full(k, min(ctx.off_line + 2.0, st.length / 2 - 1.0)), np.clip(y, -st.width / 2 + 1, st.width / 2 - 1)])
        q, _ = _lanes(ctx, (st.x[source], st.y[source]), target, st.team(False))
        lane = np.prod(1.0 - q, axis=1) if q.shape[1] else np.ones(k)
        return _gate(ctx, x) * lane * np.exp(-gap / 5.0), one

    def pinned(restrict):
        pair = memo("pairs_att", lambda: _assignments(c, defending=False))
        raw, w = np.zeros(k), np.zeros(k)
        gains: dict[int, float] = {}
        for n in range(k):
            j = int(pair[n])
            if j < 0:
                continue
            d = float(np.hypot(st.x[j] - x[n], st.y[j] - y[n]))
            weight = float(_ramp_down(d, PIN_MAX_DIST_M - 4.0, PIN_MAX_DIST_M)) * float(_sig((st.x[j] - x[n] + 1.0) / 1.0)) * float(restrict(j))
            w[n] = 1.0
            if weight <= 1e-9:
                continue
            if j not in gains:
                gains[j] = float((ctx.xt_cells * (ctx.pc.control(drop=[i, j]) - ctx.pc.control(drop=[i]))).sum() * ctx.pc.area)
            raw[n] = weight * gains[j]
        return raw, w

    def e1():
        half = ctx.pc.cx < 0
        with_me, without = control()
        return ((with_me - without)[:, half] * ctx.danger_cells[half]).sum(axis=1) * ctx.pc.area, one

    def e2():
        if not has_ball:
            return na
        ahead = opps[st.x[opps] < st.ball_x]
        if len(ahead) == 0 or len(others) == 0:
            return zero, one
        t_me = c.arrive(st.x[ahead], st.y[ahead])
        t_other = _others(ctx, others, st.x[ahead], st.y[ahead]).min(axis=0)
        t_pass = PASS_PREP_S + np.hypot(st.x[ahead] - st.ball_x, st.y[ahead] - st.ball_y) / BALL_SPEED_MS
        danger = np.asarray(ctx.xt.value(-st.x[ahead], -st.y[ahead]))
        first = _sig((t_pass - t_me) / 0.3) * _sig((t_other - t_me) / 0.3)
        return (danger * first).sum(axis=1), one

    def e3():
        t = cover(st.ball_y)
        return na if t is None else (np.maximum(0.0, t - T_AVAILABLE_S), one)

    def shadow(vertical_only):
        d = memo("opp_options", lambda: opp())
        if d is None:
            return na
        base = d["base"]
        keep = (base.dst[:, 0] - base.src[0]) >= 10.0 if vertical_only else np.ones(len(base.idx), bool)
        return (base.xt[None, :] * (base.p[None, :] - d["p"]))[:, keep].sum(axis=1), one

    def a2d():
        d = memo("opp_options", lambda: opp())
        if d is None:
            return na
        base = d["base"]
        v = d["p"] * base.xt[None, :]
        total = v.sum(axis=1)
        ok = total > 0
        t_me = c.arrive(-base.dst[:, 0], -base.dst[:, 1])
        reach = _sig((base.flight[None, :] + 0.5 - t_me) / 0.3)
        return np.where(ok, (v / np.where(ok, total, 1.0)[:, None] * reach).sum(axis=1), 0.0), ok.astype(float)

    def b1d():
        if not has_ball or st.possession_own:
            return na
        pair = _assignments(c, defending=True)
        ok = pair >= 0
        j = np.where(ok, pair, 0)
        danger = np.asarray(ctx.xt.value(-st.x[j], -st.y[j]))
        side = _sig((st.x[j] - x) / 1.5)
        t_pass = PASS_PREP_S + np.hypot(st.x[j] - st.ball_x, st.y[j] - st.ball_y) / BALL_SPEED_MS
        t_me = c.arrive(st.x[j][:, None], st.y[j][:, None])[:, 0]
        raw = danger * (0.5 * side + 0.5 * _sig((t_pass - t_me) / 0.3))
        return np.where(ok, raw, 0.0), ok.astype(float)

    def b2d():
        if not has_ball or st.possession_own:
            return na
        raw, w = np.zeros(k), np.zeros(k)
        mine = int(np.flatnonzero(mates == i)[0])
        base = np.hypot(st.x[mates] - st.x[carrier], st.y[mates] - st.y[carrier])
        gx, gy = -st.length / 2 - st.x[carrier], -st.y[carrier]
        gn = float(np.hypot(gx, gy))
        for n in range(k):
            d = base.copy()
            d[mine] = np.hypot(x[n] - st.x[carrier], y[n] - st.y[carrier])
            first = int(np.argmin(d))
            if first == mine:
                continue
            presser = int(mates[first])
            gap = np.hypot(x[n] - st.x[presser], y[n] - st.y[presser])
            proj = ((x[n] - st.x[presser]) * gx + (y[n] - st.y[presser]) * gy) / gn if gn > 1e-9 else 0.0
            raw[n] = _trapezoid(gap, 2.0, 5.0, 10.0, 15.0) * _sig((proj + 2.0) / 1.5)
            w[n] = _ramp_down(float(d[first]), 4.0, 7.0)
        return raw, w

    def b3d():
        if not has_ball or st.possession_own:
            return na
        w = _ramp_down(np.hypot(x - st.x[carrier], y - st.y[carrier]), 10.0, 15.0)
        to_goal = np.arctan2(-st.y[carrier], -st.length / 2 - st.x[carrier])
        ang = np.arctan2(ctx.pc.cy - st.y[carrier], ctx.pc.cx - st.x[carrier])
        dist = np.hypot(ctx.pc.cx - st.x[carrier], ctx.pc.cy - st.y[carrier])
        cone = (dist <= 15.0) & (dist > 0) & (np.abs(np.angle(np.exp(1j * (ang - to_goal)))) <= np.deg2rad(30.0))
        if not cone.any() or not (w > 0).any():
            return na
        with_me, without = control()
        gain = (with_me - without)[:, cone].mean(axis=1)
        return np.where(w > 0, gain, 0.0), np.where(w > 0, w, 0.0)

    def c1d():
        if len(others) == 0:
            return na
        nearest = np.hypot(st.x[others][None, :] - x[:, None], st.y[others][None, :] - y[:, None]).min(axis=1)
        return np.maximum(0.0, nearest - SPACING_REF_M), one

    def c2d():
        if st.group[i] not in ("centre_back", "full_back"):
            return na
        raw, w = np.zeros(k), np.zeros(k)
        mine = int(np.flatnonzero(mates == i)[0])
        team = st.team(True)
        mine_team = int(np.flatnonzero(team == i)[0])
        last_line = []
        for n in range(k):
            xs = st.x[mates].copy()
            xs[mine] = x[n]
            order = np.argsort(xs)[:4]
            if mine not in order:
                continue
            rest = order[order != mine]
            behind = max(0.0, float(xs[rest].mean() - x[n]) - 1.5)
            last_line.append((n, -min(1.0, behind / 3.0)))
        if not last_line:
            return raw, w
        who = np.array([n for n, _ in last_line])
        align = np.array([a for _, a in last_line])
        w[who] = 1.0
        if not defending_ball:
            raw[who] = align
            return raw, w
        line = np.empty(len(who))
        for m, n in enumerate(who):
            xs = st.x[team].copy()
            xs[mine_team] = x[n]
            line[m] = np.sort(xs)[1] if len(xs) >= 2 else xs[0]
        space_x, space_y = line - 5.0, y[who]
        t_ball = PASS_PREP_S + np.hypot(space_x - st.ball_x, space_y - st.ball_y) / BALL_SPEED_MS
        t_att = _others(ctx, opps, space_x, space_y).min(axis=0)
        sub = Candidates(ctx, i, x[who], y[who], c.vx[who], c.vy[who])
        t_me = sub.arrive(space_x[:, None], space_y[:, None])[:, 0]
        depth = -(_sig((t_me - t_att) / 0.5) * _sig((t_ball - t_att) / 0.5))
        raw[who] = (align + depth) / 2.0
        return raw, w

    def c3d():
        if not ball_ok:
            return na

        def mass(idx):
            px = np.broadcast_to(st.x[idx], (k, len(idx))).copy()
            py = np.broadcast_to(st.y[idx], (k, len(idx))).copy()
            me = np.flatnonzero(idx == i)
            if len(me):
                px[:, me[0]], py[:, me[0]] = x, y
            kx = np.exp(-0.5 * ((px - st.ball_x) / SECTOR_LONGITUDINAL_SIGMA_M) ** 2)
            ky = np.exp(-0.5 * ((py - y[:, None]) / SECTOR_LATERAL_SIGMA_M) ** 2)
            return (kx * ky).sum(axis=1)

        return mass(mates) - mass(opps), one

    def c4d():
        t = cover(-st.ball_y)
        return na if t is None else (SWITCH_PROB_DEFAULT * t, one)

    def d1():
        if len(opps) == 0:
            return na
        last = opps[np.argsort(-st.x[opps])[:4]]
        side = _sig((st.x[last][None, :] - x[:, None]) / 1.5)
        near = _sig((20.0 - np.hypot(st.x[last][None, :] - x[:, None], st.y[last][None, :] - y[:, None])) / 3.0)
        return (side * near).sum(axis=1), one

    def t1():
        if not has_ball or st.possession_own:
            return na
        d = np.hypot(x - st.x[carrier], y - st.y[carrier])
        w = _ramp_down(d, 15.0, 20.0)
        on = w > 0
        raw = _sig((st.x[carrier] - x) / 1.5) * _trapezoid(d, 2.0, 5.0, 10.0, 20.0)
        return np.where(on, raw, 0.0), np.where(on, w, 0.0)

    def t2():
        if not ball_ok:
            return na
        t = cover(st.ball_y)
        lack = 0.0 if t is None else np.minimum(1.0, np.maximum(0.0, t - T_AVAILABLE_S) / 2.0)
        return _sig((st.ball_x - x) / 1.5) - lack, one

    def t4():
        mine = int(np.flatnonzero(mates == i)[0])
        t = _others(ctx, mates, ctx.pc.cx, ctx.pc.cy)
        low = t[:mine].min(axis=0) if mine > 0 else np.full(t.shape[1], np.inf)
        high = t[mine + 1 :].min(axis=0) if mine + 1 < len(mates) else np.full(t.shape[1], np.inf)
        me = c.cell_arrival
        zone = (me < low[None, :]) & (me <= high[None, :])
        with_me, without = control()
        return np.where(zone, (with_me - without) * ctx.danger_cells[None, :], 0.0).sum(axis=1) * ctx.pc.area, one

    def o1():
        raw, w = a1()
        return (raw * (1.0 - pressure()), w) if w.any() else na

    def o2():
        if not ball_ok:
            return na
        ahead = ctx.pc.cx > st.ball_x
        with_me, without = control()
        return ((with_me - without)[:, ahead] * ctx.xt_cells[ahead]).sum(axis=1) * ctx.pc.area, one

    def o3():
        return pinned(lambda j: max(_sig((st.ball_x + 5.0 - st.x[j]) / 2.0), _sig((st.vx[j] - 1.0) / 0.5)))

    def o4():
        if not has_ball or i == carrier or i == source or not st.own[carrier] or ctx.opts_own is None:
            return na
        d = np.hypot(x - st.x[carrier], y - st.y[carrier])
        mine = own()
        p = np.zeros(k) if mine is None else mine["p"]
        return np.maximum(0.0, 1.0 - d / 10.0) * (1.0 - p), one

    builders = {
        "atk_A1_option_value": a1, "atk_A2_line_importance": a2, "atk_A3_interference": a3, "atk_A4_redundancy": a4,
        "atk_B1_open_support": b1, "atk_B2_free_space": b2, "atk_B3_superiority": b3, "atk_B4_depth": b4,
        "atk_C1_pinning": lambda: pinned(lambda j: 1.0), "eq_E1_space_cover": e1, "eq_E2_forward_control": e2, "eq_E3_cover_time": e3,
        "def_A1_cover_shadow": lambda: shadow(False), "def_A2_reach_receiver": a2d, "def_B1_direct_opponent": b1d,
        "def_B2_cover_presser": b2d, "def_B3_block_advance": b3d, "def_C1_spacing": c1d, "def_C2_offside_line": c2d,
        "def_C3_sector_balance": c3d, "def_C4_switch_cost": c4d, "def_D1_transition_threat": d1,
        "dtr_T1_contain": t1, "dtr_T2_balance": t2, "dtr_T3_vertical": lambda: shadow(True), "dtr_T4_zone_cover": t4,
        "otr_O1_first_exit": o1, "otr_O2_stretch": o2, "otr_O3_pinning": o3, "otr_O4_support": o4,
    }  # fmt: skip
    for f in factors_for(moment):
        raw, w = builders[f.name]()
        out[f.name] = (np.asarray(raw, float) * np.ones(k), np.asarray(w, float) * np.ones(k))
    return out


# WHAT IT DOES: the pass window during the path: the player's largest `v_i x gate` at the intermediate positions of each
#   candidate. It only exists if the team has pass options and the player is one of them.
# INPUT -> OUTPUT: context, index, positions (K, P, 2) -> (value (K,), applicable (K,)).
def path_window(ctx: FrameContext, i: int, path: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k, p = path.shape[:2]
    o = ctx.opts_own
    if o is None or i not in o.idx:
        return np.zeros(k), np.zeros(k)
    points = path.reshape(k * p, 2)
    _, v, _ = _option_at(ctx, points)
    return (v * _gate(ctx, points[:, 0])).reshape(k, p).max(axis=1), np.ones(k)

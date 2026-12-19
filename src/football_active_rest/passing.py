"""Phase 2, shared pieces (2/2): xT surface, pass-lane interception, pass model and the carrier's options.

NOTE (why events are a target and not an input): SkillCorner's `xpass_completion` and `xthreat` only exist at event
instants and only for the players SkillCorner marked as an option. A destination simulated in Phase 3 has no event.
So a pass-probability model from tracking features and an xT(x, y) surface by position are trained (with the events as the
TARGET), and they are what is used to compute the value of receiving in any frame or destination.

NOTE (limit): only ground passes are modelled (ball at `BALL_SPEED_MS`, passer preparation time `PASS_PREP_S`).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates, uniform_filter

from football_active_rest.config import (
    BALL_CONTROL_MAX_DIST_M,
    BALL_SPEED_MS,
    LANE_BLOCK_WIDTH_M,
    LANE_SPACING_M,
    PASS_MARGIN_SIGMA_S,
    PASS_PREP_S,
    PRESSURE_TAU_S,
)
from football_active_rest.geometry import FrameState, arrival_times

# --- xT: value of receiving the ball at a position -----------------------------------------------------------------

XT_LENGTH_M = 106.0  # the grid covers pitches of 104 to 106 m
XT_WIDTH_M = 68.0
XT_CELL_M = 5.0


# WHAT IT DOES: "starting" xT, purely geometric: decays with the distance to the opponent's goal (at +x). It serves while there is no
#   fitted surface, and as a prior for cells with few events.
# INPUT -> OUTPUT: x, y from the attacker's perspective (+x) -> value (0 to ~0.6).
def xt_prior(x, y):
    d = np.hypot(XT_LENGTH_M / 2 - np.asarray(x, float), np.asarray(y, float))
    return 0.6 * np.exp(-d / 16.0) + 0.005


class XThreat:
    """xT(x, y) surface on a regular grid, evaluated by bilinear interpolation (a pure function of position)."""

    def __init__(self, grid: np.ndarray | None = None):
        self.nx, self.ny = int(XT_LENGTH_M / XT_CELL_M) + 1, int(XT_WIDTH_M / XT_CELL_M) + 1
        # REAL spacing of the nodes (the nodes cover the pitch end to end, so it is not exactly XT_CELL_M)
        self.dx, self.dy = XT_LENGTH_M / (self.nx - 1), XT_WIDTH_M / (self.ny - 1)
        if grid is None:
            gx = np.linspace(-XT_LENGTH_M / 2, XT_LENGTH_M / 2, self.nx)
            gy = np.linspace(-XT_WIDTH_M / 2, XT_WIDTH_M / 2, self.ny)
            grid = xt_prior(*np.meshgrid(gx, gy, indexing="ij"))
        if grid.shape != (self.nx, self.ny):
            raise ValueError(f"xT grid must be {(self.nx, self.ny)}, got {grid.shape}")
        self.grid = np.asarray(grid, float)

    # WHAT IT DOES: xT at the points (x, y); outside the pitch it uses the edge value.
    def value(self, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        ix = (x + XT_LENGTH_M / 2) / self.dx
        iy = (y + XT_WIDTH_M / 2) / self.dy
        out = map_coordinates(self.grid, [np.atleast_1d(ix).ravel(), np.atleast_1d(iy).ravel()], order=1, mode="nearest")
        return out.reshape(np.shape(x))[()] if np.ndim(x) else float(out[0])

    def save(self, path: Path) -> None:
        np.save(path, self.grid)

    @staticmethod
    def load(path: Path) -> XThreat:
        return XThreat(np.load(path))


# WHAT IT DOES: fits xT(x, y) to the positions of the pass-option receivers and to SkillCorner's `xthreat` on those lanes.
# HOW: mean per cell (~5 m), shrunk towards the geometric prior with weight n / (n + shrink) and smoothed (3x3 mean).
# NOTE: `x`, `y` must be from the perspective of the event's team (attacks +x), which is how they come in the events.
# INPUT -> OUTPUT: positions and xthreat values -> XThreat.
def fit_xthreat(x, y, xthreat, shrink: float = 20.0) -> XThreat:
    base = XThreat()
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(xthreat)
    ix = np.clip(np.rint((np.asarray(x)[ok] + XT_LENGTH_M / 2) / base.dx).astype(int), 0, base.nx - 1)
    iy = np.clip(np.rint((np.asarray(y)[ok] + XT_WIDTH_M / 2) / base.dy).astype(int), 0, base.ny - 1)
    total = np.zeros_like(base.grid)
    count = np.zeros_like(base.grid)
    np.add.at(total, (ix, iy), np.asarray(xthreat)[ok])
    np.add.at(count, (ix, iy), 1.0)
    w = count / (count + shrink)
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    grid = w * mean + (1 - w) * base.grid
    return XThreat(uniform_filter(grid, size=3, mode="nearest"))


# --- pass-lane interception ----------------------------------------------------------------------------------------


@dataclass
class LaneResult:
    q: np.ndarray  # (defenders,) probability that each defender intercepts
    margin: np.ndarray  # (defenders,) defender time - ball time, at the worst point of the lane (negative = intercepts)
    p_clean: float  # probability that no defender intercepts
    flight: float  # flight time of the pass (s), including the preparation


# WHAT IT DOES: interception of SEVERAL pass lanes at once (one per receiver), against a set of defenders.
# HOW: along each lane, every `spacing` metres (up to the receiver), compares the ball time (preparation +
#   distance / ball speed) with the time each defender needs to reach the point (the defender's own profile). A defender's margin is
#   the minimum (defender - ball) along the lane; q = sigmoid(-margin / sigma): 0.5 at margin 0. p_clean =
#   product of (1 - q) over the defenders.
# NOTE: the spacing is fixed (and not a fixed number of points) so that a long pass does not "miss" a defender between two points.
# INPUT -> OUTPUT: state, origin (x, y), destinations (R, 2), defender indices -> (q (R, D), margin (R, D), flight time (R,)).
def lane_arrays(state: FrameState, src, dst, defenders, ball_speed: float = BALL_SPEED_MS, prep: float = PASS_PREP_S, sigma: float = PASS_MARGIN_SIGMA_S, spacing: float = LANE_SPACING_M):
    dst = np.atleast_2d(np.asarray(dst, float))
    R = len(dst)
    length = np.hypot(dst[:, 0] - src[0], dst[:, 1] - src[1])  # (R,)
    K = max(4, int(np.ceil(length.max() / spacing)))
    along = np.minimum(np.arange(1, K + 1)[None, :] * spacing, length[:, None])  # (R, K) distance travelled by the ball
    frac = np.divide(along, length[:, None], out=np.ones_like(along), where=length[:, None] > 0)
    px = src[0] + frac * (dst[:, 0:1] - src[0])  # (R, K)
    py = src[1] + frac * (dst[:, 1:2] - src[1])
    t_ball = prep + along / ball_speed  # (R, K)
    defenders = np.asarray(defenders, dtype=int)
    if len(defenders) == 0:
        return np.zeros((R, 0)), np.zeros((R, 0)), prep + length / ball_speed
    t_def = arrival_times(state, px.ravel(), py.ravel())[defenders].reshape(len(defenders), R, K)  # (D, R, K)
    margin = (t_def - t_ball[None, :, :]).min(axis=2).T  # (R, D)
    # + the point of the lane CLOSEST to each defender (projection on the segment): the margin must not depend on the sampling having
    #   landed 1 m from him (a defender exactly on the lane, with a 1 s head start, would get half the margin).
    seg = dst - np.asarray(src, float)  # (R, 2)
    l2 = (seg**2).sum(axis=1)
    rel = np.column_stack([state.x[defenders] - src[0], state.y[defenders] - src[1]])  # (D, 2)
    s_foot = np.clip((seg @ rel.T) / np.where(l2 > 0, l2, 1.0)[:, None], 0.0, 1.0)  # (R, D)
    fx = src[0] + s_foot * seg[:, 0:1]
    fy = src[1] + s_foot * seg[:, 1:2]
    n_def = len(defenders)
    t_all = arrival_times(state, fx.ravel(), fy.ravel())  # (players, R*D)
    col = np.arange(R)[:, None] * n_def + np.arange(n_def)[None, :]
    t_foot = t_all[defenders[None, :], col]  # (R, D): each defender to HIS closest point
    margin = np.minimum(margin, t_foot - (prep + s_foot * length[:, None] / ball_speed))
    q = 1.0 / (1.0 + np.exp(np.clip(margin / sigma, -50, 50)))
    return q, margin, prep + length / ball_speed


# WHAT IT DOES: interception of ONE pass lane src -> dst (version with the aggregated result of `lane_arrays`).
# INPUT -> OUTPUT: state, origin, destination, defender indices -> LaneResult.
def lane_interception(state: FrameState, src, dst, defenders, **kw) -> LaneResult:
    q, margin, flight = lane_arrays(state, src, dst, defenders, **kw)
    return LaneResult(q=q[0], margin=margin[0], p_clean=float(np.prod(1.0 - q[0])), flight=float(flight[0]))


# WHAT IT DOES: how much the player at (px, py) covers the segment src -> dst: Gaussian of the distance to the segment (width `width`).
# WHY: a TEAMMATE standing in the passing corridor blocks it for the carrier (factor A3), without being able to intercept.
# INPUT -> OUTPUT: point, origin, destinations (R, 2) -> block (R,) in [0, 1].
def lane_block(px: float, py: float, src, dst, width: float = LANE_BLOCK_WIDTH_M) -> np.ndarray:
    dst = np.atleast_2d(np.asarray(dst, float))
    seg = dst - np.asarray(src, float)
    length2 = (seg**2).sum(axis=1)
    rel = np.array([px - src[0], py - src[1]])
    t = np.clip(np.where(length2 > 0, (seg @ rel) / np.where(length2 > 0, length2, 1.0), 0.0), 0.0, 1.0)
    closest = np.asarray(src, float) + t[:, None] * seg
    d = np.hypot(px - closest[:, 0], py - closest[:, 1])
    return np.exp(-0.5 * (d / width) ** 2)


# --- pass probability model --------------------------------------------------------------------------------------

PASS_FEATURES = ("const", "dist_10m", "dist_10m_sq", "logit_clean", "margin_s", "pressure_recv", "cos_forward")
# default coefficients (plausible): fit_pass_model replaces them with the ones fitted to the events.
DEFAULT_PASS_COEF = np.array([1.2, -0.45, -0.05, 0.6, 0.35, -0.9, 0.25])  # respects PASS_SIGNS


# WHAT IT DOES: feature matrix of the pass model, one row per receiver.
# INPUT -> OUTPUT: pass distance (m), p_clean, minimum margin (s), pressure on the receiver, cosine of the direction towards +x -> (R, 7).
def pass_features(dist, p_clean, margin_min, pressure_recv, cos_forward) -> np.ndarray:
    dist = np.asarray(dist, float)
    p = np.clip(np.asarray(p_clean, float), 0.01, 0.99)
    return np.column_stack(
        [np.ones_like(dist), dist / 10, (dist / 10) ** 2, np.log(p / (1 - p)), np.clip(margin_min, -2, 2), pressure_recv, cos_forward]
    )  # fmt: skip


class PassModel:
    """Probability that a pass reaches the receiver: sigmoid of a linear combination of the `pass_features` features."""

    def __init__(self, coef: np.ndarray | None = None):
        self.coef = np.asarray(DEFAULT_PASS_COEF if coef is None else coef, float)

    def predict(self, features: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(features @ self.coef, -30, 30)))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"features": PASS_FEATURES, "coef": self.coef.tolist()}))

    @staticmethod
    def load(path: Path) -> PassModel:
        return PassModel(np.array(json.loads(Path(path).read_text())["coef"]))


# Expected signs of each feature (0 = free): more distance and more pressure on the receiver can only worsen the pass; more margin and
# more clean-lane probability can only improve it. WITHOUT this constraint the fit to the events gave pressure_recv > 0 (more
# pressure, more probability): the events are only the options SkillCorner marked, and the distant ones are the open-lane ones.
# That would break the coverage shadow (P without the defender - P with him), which must be >= 0.
PASS_SIGNS = (0, -1, -1, +1, +1, -1, 0)


# WHAT IT DOES: logistic regression with a fractional target (SkillCorner's `xpass_completion`, in [0, 1]) by iteratively
#   reweighted least squares (IRLS), with a small ridge penalty, WITH sign constraints (`signs`) and FIXED
#   coefficients (`fixed`: feature index -> value), which enter the calculation as an offset and are not fitted.
# WHY (fixed): the events are only the options SkillCorner marked, and the distant ones are the open-lane ones; without fixing
#   the effect of distance the fit gave it 0 and an open lane was worth the same at 8 m and at 55 m. The effect comes from another source
#   (reception rate of the options the carrier CHOSE, failed ones included; scripts/fit_pass_model.py).
# HOW: fits the free coefficients; if one violates the expected sign, it is fixed at 0 (the worst violator at a time) and the
#   rest are refitted, until none violates.
# INPUT -> OUTPUT: features (N, 7) and target (N,) -> PassModel.
def fit_pass_model(features: np.ndarray, target: np.ndarray, ridge: float = 1e-3, iterations: int = 50, signs=PASS_SIGNS, fixed: dict | None = None) -> PassModel:
    X, y = np.asarray(features, float), np.clip(np.asarray(target, float), 1e-3, 1 - 1e-3)
    signs = np.asarray(signs if signs is not None else np.zeros(X.shape[1]), float)
    fixed = dict(fixed or {})
    fixed_idx = np.array(sorted(fixed), dtype=int)
    offset = X[:, fixed_idx] @ np.array([fixed[k] for k in fixed_idx]) if len(fixed_idx) else np.zeros(len(X))
    active = np.ones(X.shape[1], dtype=bool)
    active[fixed_idx] = False
    while True:
        Xa = X[:, active]
        ba = np.zeros(Xa.shape[1])
        for _ in range(iterations):
            p = 1.0 / (1.0 + np.exp(-np.clip(Xa @ ba + offset, -30, 30)))
            w = np.clip(p * (1 - p), 1e-6, None)
            grad = Xa.T @ (y - p) - ridge * ba
            hess = (Xa * w[:, None]).T @ Xa + ridge * np.eye(Xa.shape[1])
            step = np.linalg.solve(hess, grad)
            ba = ba + step
            if np.abs(step).max() < 1e-8:
                break
        b = np.zeros(X.shape[1])
        b[active] = ba
        for k in fixed_idx:
            b[k] = fixed[k]
        violation = -signs * b  # > 0 when the sign is flipped
        violation[fixed_idx] = 0.0  # fixed coefficients are not tested
        violation[~active] = 0.0
        worst = int(np.argmax(violation))
        if violation[worst] <= 1e-12:
            return PassModel(b)
        active[worst] = False


# --- pass options of the carrier -----------------------------------------------------------------------------------


@dataclass
class Options:
    idx: np.ndarray  # (R,) indices of the receivers in the state
    p: np.ndarray  # probability of a successful pass
    xt: np.ndarray  # xT of the receiver's position
    v: np.ndarray  # valor = p * xt
    p_clean: np.ndarray
    margin: np.ndarray  # minimum margin over the defenders
    q: np.ndarray  # (R, D) interception per defender
    defenders: np.ndarray  # (D,) indices of the defenders
    src: tuple[float, float]
    dst: np.ndarray  # (R, 2) positions of the receivers
    flight: np.ndarray  # (R,) flight time
    features: np.ndarray  # (R, 7) pass-model features (for training)


# WHAT IT DOES: pass options from the PASS ORIGIN (`state.pass_source`: the carrier, or the last to control it if the
#   ball is in flight): all outfield teammates except him, with the probability that the pass arrives (model) and the value of
#   receiving there (xT). The state must be from that team's perspective (`own`, attacks +x); for defence `flipped()` is used.
# PARAMETERS: `drop_defender` removes one defender from the calculation (the marginal coverage shadow compares with and without him).
# INPUT -> OUTPUT: state, xT, pass model -> Options, or None if this team has no carrier or no options.
def compute_options(state: FrameState, xt: XThreat, model: PassModel, drop_defender: int | None = None) -> Options | None:
    c = state.pass_source
    if c < 0 or not state.own[c] or not np.isfinite(state.ball_x):
        return None
    recv = state.outfield(True)
    recv = recv[recv != c]
    if len(recv) == 0:
        return None
    defenders = state.team(False)
    if drop_defender is not None:
        defenders = defenders[defenders != drop_defender]
    # in flight, passes are evaluated from whoever passed and not from the point where the ball is going
    near_ball = state.ball_state == "in_flight" or np.hypot(state.x[c] - state.ball_x, state.y[c] - state.ball_y) <= BALL_CONTROL_MAX_DIST_M
    src = (float(state.x[c]), float(state.y[c])) if near_ball else (state.ball_x, state.ball_y)
    dst = np.column_stack([state.x[recv], state.y[recv]])
    q, margin, flight = lane_arrays(state, src, dst, defenders)
    p_clean = np.prod(1.0 - q, axis=1) if q.shape[1] else np.ones(len(recv))
    margin_min = margin.min(axis=1) if margin.shape[1] else np.full(len(recv), 2.0)
    dist = np.hypot(dst[:, 0] - src[0], dst[:, 1] - src[1])
    if len(defenders):
        t_recv = arrival_times(state, dst[:, 0], dst[:, 1])[defenders].min(axis=0)
        pressure = np.exp(-t_recv / PRESSURE_TAU_S)
    else:
        pressure = np.zeros(len(recv))
    cos_fwd = np.where(dist > 0, (dst[:, 0] - src[0]) / np.where(dist > 0, dist, 1.0), 0.0)
    feats = pass_features(dist, p_clean, margin_min, pressure, cos_fwd)
    p = model.predict(feats)
    xv = np.asarray(xt.value(dst[:, 0], dst[:, 1]))
    return Options(idx=recv, p=p, xt=xv, v=p * xv, p_clean=p_clean, margin=margin_min, q=q, defenders=defenders, src=src, dst=dst, flight=flight, features=feats)

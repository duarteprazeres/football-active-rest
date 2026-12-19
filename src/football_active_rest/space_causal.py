"""Trial: the strictly causal world and the ball transition.

NOTE (why this module): the recorded velocities come from a CENTRED filter, which sees 0.5 s ahead, and the confidence
uses the total duration of each blackout. To decide step by step without seeing the future, both are recomputed from the past only.
Positions and the ball remain SkillCorner's (whose extrapolation we do not control).

NOTE (the ball transition): where the ball is L seconds from now, given the current position, in the frame of reference of the defending team
(its goal at -x), measured in other matches. It serves to weigh the threat by the place the ball may go to.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from football_active_rest.config import CONF_TAU_S, FRAME_RATE_HZ, MAX_SPEED_MS

_DT = 1.0 / FRAME_RATE_HZ
CAUSAL_WINDOWS = (3, 5, 7, 9, 11)
CAUSAL_ORDERS = (1, 2)
TRANSITION_NX, TRANSITION_NY, TRANSITION_SIGMAS = (1, 3, 5), (1, 2, 3), (1.0, 2.0, 3.0, 5.0, 8.0)
TRANSITION_FLOOR = 1e-3
_HALF_X, _HALF_Y = 110, 70  # range (m) of the displacement grid, in steps of 1 m


def causal_estimators() -> list[tuple[int, int]]:
    return [(w, o) for w in CAUSAL_WINDOWS for o in CAUSAL_ORDERS if o == 1 or w >= 5]


# WHAT IT DOES: the weights that give the derivative at the LAST of `n` equally spaced points, of a polynomial of degree `order`
#   fitted by least squares (degree reduced to n - 1 if there are few points).
def _weights(n: int, order: int) -> np.ndarray:
    t = (np.arange(n) - (n - 1)) * _DT
    design = np.vander(t, min(order, n - 1) + 1, increasing=True)
    return np.linalg.pinv(design)[1]


# WHAT IT IS: the rows of a player-frame table sorted by player, period and frame, and the contiguous runs.
def _sorted_runs(frames: pd.DataFrame):
    order = np.lexsort([frames["frame"].to_numpy(), frames["period"].to_numpy(), frames["player_id"].to_numpy()])
    key = frames["player_id"].to_numpy(np.int64)[order] * 10 + frames["period"].to_numpy(np.int64)[order]
    frame = frames["frame"].to_numpy(np.int64)[order]
    new_key = np.r_[True, np.diff(key) != 0]
    new_run = new_key | np.r_[True, np.diff(frame) != 1]
    index = np.arange(len(order))
    depth = index - np.maximum.accumulate(np.where(new_run, index, 0))  # position within the contiguous run
    return order, frame, new_key, depth


# WHAT IT DOES: velocity from the past only: derivative at frame t of a fit to the last `window` contiguous frames (fewer, if
#   the run is shorter; 0 with a single point).
# INPUT -> OUTPUT: table (player_id, period, frame, x, y) -> vx, vy in row order.
def causal_velocity(frames: pd.DataFrame, window: int, order: int) -> tuple[np.ndarray, np.ndarray]:
    rows, _, _, depth = _sorted_runs(frames)
    out = []
    for column in ("x", "y"):
        value = frames[column].to_numpy(float)[rows]
        v = np.zeros(len(rows))
        available = np.minimum(depth + 1, window)
        for n in range(2, window + 1):
            at = np.flatnonzero(available == n)
            if len(at):
                w = _weights(n, order)
                v[at] = sum(w[j] * value[at - (n - 1) + j] for j in range(n))
        back = np.empty(len(rows))
        back[rows] = v
        out.append(back)
    return out[0], out[1]


# WHAT IT DOES: confidence from the past only: exp(-s / tau), s = time since the player's last detection (if there has been
#   none in the period, since the first frame).
def causal_confidence(frames: pd.DataFrame, tau_s: float = CONF_TAU_S) -> np.ndarray:
    rows, frame, new_key, _ = _sorted_runs(frames)
    detected = frames["is_detected"].astype("boolean").fillna(True).to_numpy(bool)[rows]
    index = np.arange(len(rows))
    anchor = np.maximum.accumulate(np.where(detected | new_key, index, 0))
    seconds = np.where(detected, 0.0, (frame - frame[anchor] + np.where(detected[anchor], 0, 1)) * _DT)
    out = np.empty(len(rows))
    out[rows] = np.exp(-seconds / tau_s)
    return out


# WHAT IT DOES: copy of a match's table with vx, vy, speed, conf and valid computed from the past only.
def causal_frames(frames: pd.DataFrame, window: int, order: int) -> pd.DataFrame:
    vx, vy = causal_velocity(frames, window, order)
    speed = np.hypot(vx, vy)
    return frames.assign(vx=vx, vy=vy, speed=speed, conf=causal_confidence(frames), valid=speed <= MAX_SPEED_MS)


# WHAT IT DOES: the sums of ONE match to evaluate a velocity estimator on the projection p(t + h) = p + k v (outfield players,
#   one per second, detected at both ends, the same sample for all estimators).
# INPUT -> OUTPUT: table, (vx, vy), horizon in frames -> (sum dp.v, sum v.v, sum dp.dp, n).
def projection_sums(frames: pd.DataFrame, vx: np.ndarray, vy: np.ndarray, horizon_frames: int) -> np.ndarray:
    rows, frame, _, depth = _sorted_runs(frames)
    x, y = frames["x"].to_numpy(float)[rows], frames["y"].to_numpy(float)[rows]
    detected = frames["is_detected"].astype("boolean").fillna(True).to_numpy(bool)[rows]
    outfield = frames["role"].astype(str).to_numpy()[rows] != "GK"
    a = np.flatnonzero(outfield & detected & (frame % FRAME_RATE_HZ == 0) & (depth >= max(CAUSAL_WINDOWS)))
    a = a[a + horizon_frames < len(rows)]
    b = a + horizon_frames
    a, b = a[detected[b] & (depth[b] == depth[a] + horizon_frames)], b[detected[b] & (depth[b] == depth[a] + horizon_frames)]
    dx, dy = x[b] - x[a], y[b] - y[a]
    u, w = np.nan_to_num(vx[rows][a]), np.nan_to_num(vy[rows][a])
    return np.array([(dx * u + dy * w).sum(), (u * u + w * w).sum(), (dx * dx + dy * dy).sum(), len(a)])


def projection_error(sums: np.ndarray) -> float:
    cross, square, total, n = sums
    return float((total - cross**2 / square) / n)  # mean squared error with the best k


# --- ball transition ------------------------------------------------------------------------------------------------


# WHAT IT DOES: the pairs (ball now, ball `lag_frames` later) of the frames in which a team defends, in its frame of reference, with
#   the ball detected at both ends, one per second.
# INPUT -> OUTPUT: table of a match -> array (n, 4): bx, by, ex, ey.
def ball_pairs(frames: pd.DataFrame, lag_frames: int, step: int = FRAME_RATE_HZ) -> np.ndarray:
    ball = frames.drop_duplicates("frame").set_index("frame")[["period", "ball_x", "ball_y", "ball_is_detected"]].sort_index()
    out = []
    for team, sign in (("home", 1.0), ("away", -1.0)):
        mine = frames[(frames["team"].astype(str) == team) & frames["moment"].astype(str).str.startswith("def")].drop_duplicates("frame")
        start = mine["frame"].to_numpy(np.int64)
        start = start[start % step == 0]
        now, then = ball.reindex(start), ball.reindex(start + lag_frames)
        ok = (
            (now["period"].to_numpy() == then["period"].to_numpy())
            & now["ball_is_detected"].astype("boolean").fillna(False).to_numpy(bool)
            & then["ball_is_detected"].astype("boolean").fillna(False).to_numpy(bool)
        )
        pair = np.column_stack([now[["ball_x", "ball_y"]].to_numpy(float)[ok], then[["ball_x", "ball_y"]].to_numpy(float)[ok]])
        out.append(sign * pair[np.isfinite(pair).all(axis=1)])
    return np.concatenate(out)


def _mirror(by: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(by) < 0, -1.0, 1.0)


# WHAT IT IS: T(c | ball): a smoothed histogram of displacements per ball-position class (x and |y|).
@dataclass
class BallTransition:
    x_edges: np.ndarray  # interior limits of the x classes
    y_edges: np.ndarray  # interior limits of the |y| classes
    kernels: np.ndarray  # (nx * ny, 2 * _HALF_X + 1, 2 * _HALF_Y + 1)
    sigma: float
    pairs: int

    @staticmethod
    def edges(pairs: np.ndarray, nx: int, ny: int) -> tuple[np.ndarray, np.ndarray]:
        x = np.quantile(pairs[:, 0], np.arange(1, nx) / nx) if nx > 1 else np.zeros(0)
        y = np.quantile(np.abs(pairs[:, 1]), np.arange(1, ny) / ny) if ny > 1 else np.zeros(0)
        return x, y

    @classmethod
    def fit(cls, pairs: np.ndarray, nx: int, ny: int, sigma: float, edges=None) -> BallTransition:
        x_edges, y_edges = edges if edges is not None else cls.edges(pairs, nx, ny)
        s = _mirror(pairs[:, 1])
        dx, dy = pairs[:, 2] - pairs[:, 0], s * (pairs[:, 3] - pairs[:, 1])
        which = np.searchsorted(x_edges, pairs[:, 0]) * ny + np.searchsorted(y_edges, np.abs(pairs[:, 1]))
        ix = np.clip(np.rint(dx).astype(int) + _HALF_X, 0, 2 * _HALF_X)
        iy = np.clip(np.rint(dy).astype(int) + _HALF_Y, 0, 2 * _HALF_Y)
        kernels = np.zeros((nx * ny, 2 * _HALF_X + 1, 2 * _HALF_Y + 1))
        np.add.at(kernels, (which, ix, iy), 1.0)
        for k in range(len(kernels)):
            kernels[k] = gaussian_filter(kernels[k], sigma, mode="constant")
        return cls(np.asarray(x_edges, float), np.asarray(y_edges, float), kernels, float(sigma), len(pairs))

    def which(self, bx: float, by: float) -> int:
        return int(np.searchsorted(self.x_edges, bx) * (len(self.y_edges) + 1) + np.searchsorted(self.y_edges, abs(by)))

    # WHAT IT DOES: the probability that the ball is in each cell L seconds from now (sums to 1 over the given cells).
    def density(self, bx: float, by: float, cx: np.ndarray, cy: np.ndarray) -> np.ndarray:
        s = float(_mirror(by))
        ix = np.rint(cx - bx).astype(int) + _HALF_X
        iy = np.rint(s * cy - abs(by)).astype(int) + _HALF_Y
        inside = (ix >= 0) & (ix <= 2 * _HALF_X) & (iy >= 0) & (iy <= 2 * _HALF_Y)
        value = np.where(inside, self.kernels[self.which(bx, by)][np.clip(ix, 0, 2 * _HALF_X), np.clip(iy, 0, 2 * _HALF_Y)], 0.0)
        total = value.sum()
        uniform = np.full(len(value), 1.0 / len(value))
        return uniform if total <= 0 else (1.0 - TRANSITION_FLOOR) * value / total + TRANSITION_FLOOR * uniform


# WHAT IT DOES: the mean log-likelihood of the final positions (in the cell where they fall). The starting ball is rounded to 2 m to
#   reuse the normalisation.
def transition_loglik(model: BallTransition, pairs: np.ndarray, cx: np.ndarray, cy: np.ndarray) -> np.ndarray:
    gx, gy = np.unique(cx), np.unique(cy)
    cell = np.clip(np.searchsorted((gx[1:] + gx[:-1]) / 2, pairs[:, 2]), 0, len(gx) - 1) * len(gy) + np.clip(np.searchsorted((gy[1:] + gy[:-1]) / 2, pairs[:, 3]), 0, len(gy) - 1)
    keys = np.rint(pairs[:, :2] / 2.0).astype(np.int64)
    unique, back = np.unique(keys, axis=0, return_inverse=True)
    out = np.zeros(len(pairs))
    order = np.argsort(back, kind="stable")
    bounds = np.searchsorted(back[order], np.arange(len(unique) + 1))
    for u, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        density = model.density(unique[u, 0] * 2.0, unique[u, 1] * 2.0, cx, cy)
        out[order[a:b]] = np.log(density[cell[order[a:b]]])
    return out


# WHAT IT DOES: chooses (nx, ny, sigma) leaving one match out.
# INPUT -> OUTPUT: {match: pairs} (without the evaluated match), grid -> (best, table of mean log-likelihood).
def select_transition(pairs: dict, cx: np.ndarray, cy: np.ndarray) -> tuple[tuple[int, int, float], pd.DataFrame]:
    everything = np.concatenate(list(pairs.values()))
    rows = []
    for nx in TRANSITION_NX:
        for ny in TRANSITION_NY:
            edges = BallTransition.edges(everything, nx, ny)
            full = {sigma: None for sigma in TRANSITION_SIGMAS}
            for sigma in TRANSITION_SIGMAS:
                total, n = 0.0, 0
                for held, test in pairs.items():
                    train = np.concatenate([v for m, v in pairs.items() if m != held])
                    ll = transition_loglik(BallTransition.fit(train, nx, ny, sigma, edges), test, cx, cy)
                    total, n = total + ll.sum(), n + len(ll)
                full[sigma] = total / n
                rows.append({"nx": nx, "ny": ny, "sigma": sigma, "loglik": full[sigma]})
    table = pd.DataFrame(rows)
    best = table.loc[table["loglik"].idxmax()]
    return (int(best["nx"]), int(best["ny"]), float(best["sigma"])), table

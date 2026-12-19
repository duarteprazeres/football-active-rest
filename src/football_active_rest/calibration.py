"""Preprocessing, part 4: calibration of τ (the time scale of the confidence) and the error vs extrapolated-time curve.

METHOD: continuously detected players are chosen, a block of 1 to 10 s is hidden, it is filled
with linear interpolation between the last and the next detection ("guessing") and the speed obtained this way is compared with the
true one (that of the same filter over the detected positions).

WHAT WAS LEARNED (audit of the preprocessing): the error is measured as a function of the TOTAL DURATION of the hidden block and not of the time
since the last detection. Aggregating by "time since the last detection" mixes blocks of different durations (the short ones
drop out of the sample as time grows) and fabricates an artificial elbow. Within one block the error hardly
depends on the position. `compare_predictors` shows that the block duration is the best predictor of the error.

LIMITATION: linear interpolation is a proxy. SkillCorner's real extrapolation is smoother and
more informed than a straight line, so these curves are an upper bound of the error. They serve to RANK the confidence
(the further from the last detection, the worse), not to give absolute probabilities.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import rankdata

from football_active_rest.config import FRAME_RATE_HZ, REST_SPEED_KMH, SG_POLYORDER, SG_WINDOW_FRAMES
from football_active_rest.preprocessing import segment_bounds, smoothed_derivatives

DEFAULT_HIDE_S = (1, 2, 3, 4, 5, 6, 7, 8, 10)
_MARGIN = SG_WINDOW_FRAMES + 5  # detected frames on each side of the hidden block (the filter window fits inside)


def _speed(frames: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    vx, vy, _, _ = smoothed_derivatives(frames, x, y, SG_WINDOW_FRAMES, SG_POLYORDER)
    return np.hypot(vx, vy)


# WHAT IT DOES: runs the hide-and-interpolate experiment on the given matches and returns one row per hidden frame.
# COLUMNS: hidden_s (block duration), since_s (time since the last detection), until_s (time until the next),
#   pos_err (m), speed_err (m/s, estimated - true, signed), true_speed (m/s).
# `max_blocks` limits how many blocks are hidden per duration and match (the experiment is slow because it is a Python loop).
# INPUT -> OUTPUT: list of interim tables -> table of errors.
def hide_and_interpolate(
    matches: list[pd.DataFrame],
    hide_s: tuple[int, ...] = DEFAULT_HIDE_S,
    max_blocks: int = 300,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = []
    for df in matches:
        d = df.loc[df["role"] != "GK"].sort_values(["player_id", "period", "frame"])
        candidates: dict[int, list] = {s: [] for s in hide_s}
        for (_, _), g in d.groupby(["player_id", "period"], sort=False):
            frame, x, y = g["frame"].to_numpy(), g["x"].to_numpy(), g["y"].to_numpy()
            det = g["is_detected"].to_numpy(dtype=bool)
            for s0, s1 in segment_bounds(frame):
                dd = np.diff(np.r_[0, det[s0:s1].astype(int), 0])
                for a, b in zip(np.flatnonzero(dd == 1) + s0, np.flatnonzero(dd == -1) + s0):
                    for s in hide_s:
                        if b - a >= s * FRAME_RATE_HZ + 2 * _MARGIN + 2:
                            candidates[s].append((frame[a:b], x[a:b], y[a:b]))
        for s, runs in candidates.items():
            if not runs:
                continue
            L = s * FRAME_RATE_HZ
            for r in rng.permutation(len(runs))[:max_blocks]:
                frame, x, y = runs[r]
                h0 = int(rng.integers(_MARGIN, len(frame) - _MARGIN - L + 1))
                lo, hi = h0 - _MARGIN, h0 + L + _MARGIN
                f, xs, ys = frame[lo:hi], x[lo:hi].astype(float), y[lo:hi].astype(float)
                truth = _speed(f, xs, ys)
                i0, i1 = _MARGIN, _MARGIN + L
                xm, ym = xs.copy(), ys.copy()
                at = np.arange(i0, i1)
                xm[i0:i1] = np.interp(at, [i0 - 1, i1], [xs[i0 - 1], xs[i1]])
                ym[i0:i1] = np.interp(at, [i0 - 1, i1], [ys[i0 - 1], ys[i1]])
                est = _speed(f, xm, ym)
                out.append(
                    pd.DataFrame(
                        {
                            "hidden_s": float(s),
                            "since_s": (np.arange(1, L + 1)) / FRAME_RATE_HZ,
                            "until_s": (np.arange(L, 0, -1) + 1) / FRAME_RATE_HZ,
                            "pos_err": np.hypot(xm[i0:i1] - xs[i0:i1], ym[i0:i1] - ys[i0:i1]),
                            "speed_err": est[i0:i1] - truth[i0:i1],
                            "true_speed": truth[i0:i1],
                        }
                    )
                )
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["hidden_s", "since_s", "until_s", "pos_err", "speed_err", "true_speed"])


# WHAT IT DOES: summarises the errors by hidden-block duration: it is the "error vs extrapolated time curve".
# COLUMNS: hidden_s, n, pos_rmse (m), speed_rmse and speed_bias (m/s; negative bias = the extrapolation UNDERESTIMATES the
#   speed), rest_accuracy (fraction of frames in which rest/non-rest is correctly classified, limit 6 km/h) and
#   `skill` = 2·accuracy - 1 (0 = coin flip, 1 = always right).
# INPUT -> OUTPUT: table of errors -> summary table with one row per duration.
def error_curve(errors: pd.DataFrame, rest_kmh: float = REST_SPEED_KMH) -> pd.DataFrame:
    e = errors.copy()
    rest_ms = rest_kmh / 3.6
    e["rest_ok"] = (e["true_speed"] <= rest_ms) == ((e["true_speed"] + e["speed_err"]) <= rest_ms)
    e["pos_sq"] = e["pos_err"] ** 2
    e["spd_sq"] = e["speed_err"] ** 2
    g = e.groupby("hidden_s")
    out = pd.DataFrame(
        {
            "n": g.size(),
            "pos_rmse": np.sqrt(g["pos_sq"].mean()),
            "speed_rmse": np.sqrt(g["spd_sq"].mean()),
            "speed_bias": g["speed_err"].mean(),
            "rest_accuracy": g["rest_ok"].mean(),
        }
    ).reset_index()
    out["skill"] = 2 * out["rest_accuracy"] - 1
    return out


# WHAT IT DOES: fits τ of `conf = exp(-Δt/τ)` to the curve, by least squares weighted by n, where Δt is the duration of the
#            unseen period. The target is the `skill` (rest accuracy corrected for chance): it is 1 with no gap, and the
#            confidence becomes, on average, the chance-corrected probability that the rest/non-rest decision is right.
# NOTE: with the right predictor (block duration) the curve is smooth and decreasing, and the exponential fits well.
# INPUT -> OUTPUT: curve from `error_curve` -> τ in seconds.
def fit_tau(curve: pd.DataFrame) -> float:
    target = curve["skill"].clip(lower=0.0, upper=1.0).to_numpy()
    t, w = curve["hidden_s"].to_numpy(dtype=float), np.sqrt(curve["n"].to_numpy())
    fit = least_squares(lambda p: (np.exp(-t / p[0]) - target) * w, x0=[5.0], bounds=(0.1, 200.0))
    return float(fit.x[0])


# WHAT IT DOES: compares three definitions of Δt as predictors of the error, by the area under the ROC curve (AUC; 0.5 = chance,
#            1 = perfect): time since the last detection (the original choice), distance to the nearest detection and duration of the
#            block. Two targets: |speed error| < 1 m/s and rest correctly classified.
# WHY: justifies with data which Δt the confidence uses. The higher the AUC, the better the definition ranks the frames.
# INPUT -> OUTPUT: table of errors -> table (predictor, auc_speed_ok, auc_rest_ok).
def compare_predictors(errors: pd.DataFrame, rest_kmh: float = REST_SPEED_KMH) -> pd.DataFrame:
    rest_ms = rest_kmh / 3.6
    targets = {
        "auc_speed_ok": (errors["speed_err"].abs() < 1.0).to_numpy(),
        "auc_rest_ok": ((errors["true_speed"] <= rest_ms) == ((errors["true_speed"] + errors["speed_err"]) <= rest_ms)).to_numpy(),
    }
    predictors = {
        "since_last_detection": errors["since_s"].to_numpy(),
        "nearest_detection": np.minimum(errors["since_s"], errors["until_s"]).to_numpy(),
        "gap_duration": errors["hidden_s"].to_numpy(),
    }
    rows = []
    for name, values in predictors.items():
        rank = rankdata(-values)  # high confidence = small Δt
        row = {"predictor": name}
        for tname, good in targets.items():
            n1, n0 = good.sum(), (~good).sum()
            row[tname] = float((rank[good].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)

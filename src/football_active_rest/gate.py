"""Phase 2b: the validity gate. Does the VR of a rest order what happens next?

NOTE: a single test, defined in advance and operationalised BEFORE the corrected VR existed (pre-registered rule).
Nothing is adjusted here after seeing the result.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from football_active_rest.passing import XThreat

GATE_MOMENTS = ("def_org", "off_org")
EXPECTED_SIGN = {"def_org": -1, "off_org": +1}  # predicted sign of the high tercile - low tercile contrast
WINDOW_FRAMES = 100  # 10 s
MIN_WINDOW_FRAMES = 50
N_BOOT = 2000
SEED = 20261203
THIRD_EDGES_M = (-17.5, 17.5)
REST_KEYS = ["match_id", "player_id", "start"]


# WHAT IT DOES: the VR of each REST: the mean of its scored frames whose moment is the one at the start of the rest.
# WHY: the unit of analysis is the rest, not the frame (autocorrelation within a rest is high).
# INPUT -> OUTPUT: table of rests (one match or several) and VR per player-frame -> rests with `vr`, `n_scored`.
def rest_level_value(rest: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
    base = rest.loc[rest["moment_onset"].notna()].copy()
    base["moment_onset"] = base["moment_onset"].astype(str)
    left = scored.loc[scored["VR"].notna(), ["match_id", "player_id", "frame", "moment", "VR"]].astype({"match_id": "int64", "player_id": "int64", "frame": "int64"})
    left["moment"] = left["moment"].astype(str)
    right = base[["match_id", "player_id", "start", "end", "moment_onset"]].astype({"match_id": "int64", "player_id": "int64", "start": "int64", "end": "int64"})
    joined = pd.merge_asof(left.sort_values("frame"), right.sort_values("start"), left_on="frame", right_on="start", by=["match_id", "player_id"])
    joined = joined.loc[(joined["frame"] <= joined["end"]) & (joined["moment"] == joined["moment_onset"])]
    value = joined.groupby(["match_id", "player_id", "start"], as_index=False).agg(vr=("VR", "mean"), n_scored=("VR", "size"))
    value["start"] = value["start"].astype("int64")
    return base.astype({"match_id": "int64", "player_id": "int64", "start": "int64"}).merge(value, on=REST_KEYS, how="inner")


# WHAT IT DOES: outcome and covariates of each rest of ONE match, measured only on tracking and phases.
#   y = maximum ball xT in the 10 s after the last frame (opponent attacking when defending, own team attacking);
#   ball third and team sub-phase at the last frame of the rest. Windows with fewer than MIN_WINDOW_FRAMES are dropped.
# INPUT -> OUTPUT: rests with `vr` (from `rest_level_value`), match frames, xT surface -> rests with y, third, sub_phase.
def outcomes(rests: pd.DataFrame, frames: pd.DataFrame, xt: XThreat) -> pd.DataFrame:
    ball = frames.drop_duplicates("frame").sort_values("frame")
    frame = ball["frame"].to_numpy(np.int64)
    period = ball["period"].to_numpy()
    bx, by = ball["ball_x"].to_numpy(float), ball["ball_y"].to_numpy(float)
    value = {+1.0: np.asarray(xt.value(bx, by)), -1.0: np.asarray(xt.value(-bx, -by))}  # who attacks +x and who attacks -x
    for v in value.values():
        v[~(np.isfinite(bx) & np.isfinite(by))] = np.nan
    sub = frames[["frame", "team", "sub_phase"]].astype({"team": str}).drop_duplicates(["frame", "team"])
    sub = {(int(f), t): s for f, t, s in sub.itertuples(index=False)}
    rows = []
    for r in rests.itertuples(index=False):
        a = int(np.searchsorted(frame, r.end, side="right"))
        b = int(np.searchsorted(frame, r.end + WINDOW_FRAMES, side="right"))
        end = a - 1
        if end < 0 or frame[end] != r.end:
            continue
        window = np.arange(a, b)[period[a:b] == period[end]]
        own = 1.0 if str(r.team) == "home" else -1.0
        seen = own if r.moment_onset == "off_org" else -own  # when defending, the outcome is the opponent's attack
        y = value[seen][window]
        y = y[np.isfinite(y)]
        if len(y) < MIN_WINDOW_FRAMES:
            continue
        phase = sub.get((int(r.end), str(r.team)))
        third = int(np.digitize(own * bx[end], THIRD_EDGES_M)) if np.isfinite(bx[end]) else -1
        rows.append((r.match_id, r.player_id, r.start, float(y.max()), third, "none" if pd.isna(phase) else str(phase), len(y)))
    out = pd.DataFrame(rows, columns=[*REST_KEYS, "y", "third", "sub_phase", "window_frames"])
    return rests.merge(out, on=REST_KEYS, how="inner")


def _design(t: pd.DataFrame, tercile: np.ndarray) -> np.ndarray:
    parts = [np.ones((len(t), 1)), (tercile == 1)[:, None], (tercile == 2)[:, None]]
    for col in ("third", "sub_phase", "position_group"):
        dummies = pd.get_dummies(t[col].astype(str)).to_numpy(float)
        parts.append(dummies[:, 1:])
    return np.column_stack(parts).astype(float)


# WHAT IT DOES: the test for ONE moment: regression of the outcome on the VR tercile with fixed effects, and CI of the high - low
#   contrast by match bootstrap (whole matches are resampled).
# HOW: keeps X'X and X'y per match; each replicate adds them up with the drawn multiplicities (without going back to the rows).
# INPUT -> OUTPUT: table of rests of one moment (match_id, vr, y, third, sub_phase, position_group) -> dictionary.
def tercile_contrast(t: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    if len(t) < 30 or t["match_id"].nunique() < 2:
        raise ValueError("not enough rests or matches for the gate")
    cuts = np.quantile(t["vr"], [1 / 3, 2 / 3])
    tercile = np.digitize(t["vr"], cuts)
    X, y = _design(t, tercile), t["y"].to_numpy(float)
    games, index = np.unique(t["match_id"].to_numpy(), return_inverse=True)
    xx = np.stack([X[index == g].T @ X[index == g] for g in range(len(games))])
    xy = np.stack([X[index == g].T @ y[index == g] for g in range(len(games))])

    def solve(weights: np.ndarray) -> float:
        a, b = np.tensordot(weights, xx, axes=1), weights @ xy
        return float(np.linalg.lstsq(a, b, rcond=None)[0][2])

    rng = np.random.default_rng(seed)
    boot = np.array([solve(np.bincount(rng.integers(0, len(games), len(games)), minlength=len(games)).astype(float)) for _ in range(n_boot)])
    estimate = solve(np.ones(len(games)))
    low, high = np.quantile(boot, [0.025, 0.975])
    means = pd.Series(y).groupby(tercile).mean()
    return {
        "n": len(t), "games": len(games), "contrast": estimate, "ci_low": float(low), "ci_high": float(high),
        "cut_low": float(cuts[0]), "cut_high": float(cuts[1]),
        "n_by_tercile": [int((tercile == k).sum()) for k in range(3)],
        "y_by_tercile": [float(means.get(k, np.nan)) for k in range(3)],
        "mid_contrast": float(np.linalg.lstsq(X.T @ X, X.T @ y, rcond=None)[0][1]),
    }  # fmt: skip


# WHAT IT DOES: the moment passes if the contrast has the predicted sign and the 95% CI excludes 0.
def moment_passes(moment: str, result: dict) -> bool:
    low, high = result["ci_low"], result["ci_high"]
    return bool(high < 0) if EXPECTED_SIGN[moment] < 0 else bool(low > 0)

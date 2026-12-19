"""Shared piece of the passing and opportunity-cost models: physical profile of each player (top speed, acceleration and braking).

NOTE (the central idea): no arrival time, in the passing or the opportunity-cost model, uses global constants. Each player has
their own profile, estimated from their own frames, so that the same break can be possible for a fast winger and impossible for
a slow centre-back. The model is `a_max(v) = a0 * (1 - v / v_max)`: the available acceleration falls to zero when the player
reaches top speed.

Three precautions (all measured on the 20 matches):
  * only frames where the WHOLE smoothing window (11 frames) was detected enter: `unseen_s == 0` is not enough, because
    it is 0 whenever the current frame was detected, even with extrapolated neighbours, and at those boundaries the acceleration
    comes inflated by about 10%;
  * v_max is a very high percentile (P99.9): the P99.5 of all frames measures how long the player sprints;
  * the a(v) line is ANCHORED at (v_max, 0), with a single free parameter; the free line gives an a0 about a third too low.
Capacity is not habit: a centre-back who rarely sprints shows a low v_max, so the profile shrinks to the position median
and has a floor (the 25th percentile of the position).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from football_active_rest.preprocessing import detected_mask
from football_active_rest.config import (
    PROFILE_ACC_BANDS_MS,
    PROFILE_ACC_QUANTILE,
    PROFILE_FAST_MS,
    PROFILE_MIN_BAND_SAMPLES,
    PROFILE_MIN_FRAMES,
    PROFILE_SHRINK_K,
    PROFILE_VMAX_FLOOR_QUANTILE,
    PROFILE_VMAX_QUANTILE,
    SG_WINDOW_FRAMES,
)

PROFILE_COLUMNS = (
    "player_id", "position_group", "n_frames", "n_fast", "v_max", "a0", "d_max", "v_max_raw", "a0_raw", "weight", "shrunk",
)  # fmt: skip


# WHAT IT DOES: says which frames can enter the profile estimation: the whole smoothing window was detected, it is
#   continuous (no missing frames), and the speed of the frame itself is valid.
# WHY: extrapolated positions underestimate speed, and at the boundaries between extrapolated and detected the
#   Savitzky-Golay filter mixes the two trajectories and inflates the acceleration (+10% at P95, measured).
# HOW: per player and period, sorted by frame, frame i is eligible if frames i-5..i+5 exist, are contiguous
#   (frame[i+5] - frame[i-5] == 10) and are all detected; the cumulative sum gives the number of detected frames in the window.
# INPUT -> OUTPUT: player-frame table (match_id, player_id, period, frame, is_detected, valid) -> boolean mask
#   with the SAME index and row order.
def eligible_frames(frames: pd.DataFrame, window: int = SG_WINDOW_FRAMES) -> pd.Series:
    need = {"match_id", "player_id", "period", "frame", "is_detected", "valid"}
    missing = need - set(frames.columns)
    if missing:
        raise ValueError(f"frames lacks columns {sorted(missing)}")
    if window % 2 == 0:
        raise ValueError("window must be odd")
    half = window // 2
    n = len(frames)
    out = np.zeros(n, dtype=bool)
    if n > 2 * half:
        match = frames["match_id"].to_numpy().astype(np.int64)
        player = frames["player_id"].to_numpy().astype(np.int64)
        period = frames["period"].to_numpy().astype(np.int64)
        frame = frames["frame"].to_numpy().astype(np.int64)
        order = np.lexsort([frame, period, player, match])  # primary key: the last one
        keys = np.column_stack([match[order], player[order], period[order]])
        group = np.cumsum(np.r_[True, (np.diff(keys, axis=0) != 0).any(axis=1)])
        f = frame[order]
        det = detected_mask(frames["is_detected"])[order].astype(np.int64)
        val = frames["valid"].to_numpy(dtype=bool)[order]
        cs = np.r_[0, np.cumsum(det)]
        i = np.arange(half, n - half)
        lo, hi = i - half, i + half
        ok_sorted = np.zeros(n, dtype=bool)
        ok_sorted[i] = (group[lo] == group[hi]) & ((f[hi] - f[lo]) == window - 1) & ((cs[hi + 1] - cs[lo]) == window) & val[i]
        out[order] = ok_sorted  # returns each result to the original row
    return pd.Series(out, index=frames.index)


# WHAT IT DOES: fits a0 of `a_max(v) = a0 (1 - v / v_max)` with the line anchored at (v_ref, 0).
# HOW: in each 1 m/s band within `bands`, the `q` percentile of the positive acceleration is the point y_b of band b
#   (mid-band speed v_b). With w_b = 1 - v_b / v_ref, the least squares of y_b ~ a0 * w_b is a0 = sum(w*y)/sum(w^2).
#   Bands with few samples are left out.
# INPUT -> OUTPUT: tangential speeds and accelerations (m/s, m/s^2), v_ref -> a0 (m/s^2) or NaN if there are no bands.
def _anchored_a0(speed: np.ndarray, acc: np.ndarray, v_ref: float, q: float, bands: tuple[float, float], min_samples: int) -> float:
    if not np.isfinite(v_ref) or v_ref <= 0:
        return float("nan")
    num = den = 0.0
    for b in np.arange(bands[0], bands[1], 1.0):
        sel = (speed >= b) & (speed < b + 1.0) & (acc > 0)
        if int(sel.sum()) < min_samples:
            continue
        w = 1.0 - (b + 0.5) / v_ref
        if w <= 0:
            continue
        num += w * float(np.quantile(acc[sel], q))
        den += w * w
    return num / den if den > 0 else float("nan")


# WHAT IT DOES: braking capacity: the `q` percentile of the deceleration (magnitude) of the moving frames (>= 1 m/s).
# NOTE: unlike acceleration, braking does not fall to zero at top speed, so it is a constant per player.
# INPUT -> OUTPUT: tangential speeds and accelerations -> d_max (m/s^2) or NaN.
def _braking(speed: np.ndarray, acc: np.ndarray, q: float, min_samples: int) -> float:
    sel = (acc < 0) & (speed >= 1.0)
    return float(np.quantile(-acc[sel], q)) if int(sel.sum()) >= min_samples else float("nan")


# WHAT IT DOES: estimates the physical profile of each outfield player: v_max, a0 (acceleration from rest) and d_max.
# WHY: it is the input of all arrival times of the passing model (pitch control, interception, coverage time) and of the
#   movement simulator of the opportunity-cost model.
# HOW: per player, v_max = percentile `vmax_quantile` of the speed and a0 by the anchored fit. Then it shrinks to
#   the position median with weight n_fast / (n_fast + K) (a centre-back with few sprints does not end up with a
#   low profile just out of habit), and v_max is never below the `floor_quantile` percentile of the position. Players with fewer than
#   `min_frames` eligible frames use the position profile directly (`shrunk = True`).
# PARAMETERS: `eligible=True` says `frames` was already filtered with `eligible_frames` (it allows processing match by match
#   without holding the 19 million rows in memory); cross-validation leaves one match out by filtering it before calling.
# INPUT -> OUTPUT: player-frame table with speed, acc, position_group -> one row per player (PROFILE_COLUMNS).
def estimate_profiles(
    frames: pd.DataFrame,
    vmax_quantile: float = PROFILE_VMAX_QUANTILE,
    acc_quantile: float = PROFILE_ACC_QUANTILE,
    bands: tuple[float, float] = PROFILE_ACC_BANDS_MS,
    min_band_samples: int = PROFILE_MIN_BAND_SAMPLES,
    min_frames: int = PROFILE_MIN_FRAMES,
    fast_ms: float = PROFILE_FAST_MS,
    shrink_k: float = PROFILE_SHRINK_K,
    floor_quantile: float = PROFILE_VMAX_FLOOR_QUANTILE,
    eligible: bool = False,
) -> pd.DataFrame:
    need = {"player_id", "position_group", "speed", "acc"}
    missing = need - set(frames.columns)
    if missing:
        raise ValueError(f"frames lacks columns {sorted(missing)}")
    d = frames.loc[frames["position_group"].notna()]  # goalkeepers out
    if not eligible:
        d = d.loc[eligible_frames(d).to_numpy()]

    rows = []
    for pid, g in d.groupby("player_id", sort=True, observed=True):
        sp = g["speed"].to_numpy(dtype=float)
        ac = g["acc"].to_numpy(dtype=float)
        ok = np.isfinite(sp) & np.isfinite(ac)
        sp, ac = sp[ok], ac[ok]
        v_raw = float(np.quantile(sp, vmax_quantile)) if len(sp) else float("nan")
        rows.append(
            {
                "player_id": pid, "position_group": g["position_group"].iloc[0], "n_frames": len(sp),
                "n_fast": int((sp >= fast_ms).sum()), "v_max_raw": v_raw,
                "a0_raw": _anchored_a0(sp, ac, v_raw, acc_quantile, bands, min_band_samples),
                "d_max_raw": _braking(sp, ac, acc_quantile, min_band_samples),
            }
        )  # fmt: skip
    prof = pd.DataFrame(rows)
    if prof.empty:
        raise ValueError("no eligible frames to estimate profiles")

    # priors per position: only players with enough frames; a missing position uses the global median
    solid = prof[(prof["n_frames"] >= min_frames) & prof[["v_max_raw", "a0_raw", "d_max_raw"]].notna().all(axis=1)]
    if solid.empty:
        raise ValueError(f"no player has {min_frames} eligible frames with a fitted profile")
    pos = prof["position_group"].astype(object)
    by_pos = solid.assign(position_group=solid["position_group"].astype(object)).groupby("position_group")
    prior = {c: by_pos[f"{c}_raw"].median() for c in ("v_max", "a0", "d_max")}
    glob = {c: float(solid[f"{c}_raw"].median()) for c in ("v_max", "a0", "d_max")}
    floor = by_pos["v_max_raw"].quantile(floor_quantile)
    p = {c: pos.map(prior[c]).astype(float).fillna(glob[c]).to_numpy() for c in prior}
    floor_v = pos.map(floor).astype(float).fillna(float(solid["v_max_raw"].quantile(floor_quantile))).to_numpy()

    weight = np.where(prof["n_frames"] >= min_frames, prof["n_fast"] / (prof["n_fast"] + shrink_k), 0.0)
    out = pd.DataFrame({"player_id": prof["player_id"], "position_group": prof["position_group"]})
    out["n_frames"] = prof["n_frames"]
    out["n_fast"] = prof["n_fast"]
    for c, raw in (("v_max", "v_max_raw"), ("a0", "a0_raw"), ("d_max", "d_max_raw")):
        r = prof[raw].to_numpy(dtype=float)
        w = np.where(np.isfinite(r), weight, 0.0)  # with no reliable own value only the prior is used
        out[c] = w * np.nan_to_num(r) + (1.0 - w) * p[c]
    out["v_max"] = np.maximum(out["v_max"].to_numpy(), floor_v)
    out["v_max_raw"] = prof["v_max_raw"]
    out["a0_raw"] = prof["a0_raw"]
    out["weight"] = weight
    out["shrunk"] = prof["n_frames"].to_numpy() < min_frames
    return out[list(PROFILE_COLUMNS)].reset_index(drop=True)


# WHAT IT DOES: speed (m/s) t seconds after deciding to set off, in a straight line with maximum acceleration, from v0.
# HOW: during the reaction time the player keeps v0; then follows dv/dt = a0 (1 - v / v_max), whose solution is
#   v(t) = v_max - (v_max - v0) exp(-a0 t / v_max). If v0 >= v_max, it does not accelerate any more (keeps v0).
# NOTE: it is an upper bound of what the player reaches (it does not penalise changing direction). Accepts scalars or arrays.
# INPUT -> OUTPUT: t (s), v0 (m/s), a0 (m/s^2), v_max (m/s), reaction time (s) -> speed (m/s).
def speed_after(t, v0, a0, v_max, reaction_time=0.0):
    t, v0, a0, v_max = (np.asarray(x, dtype=float) for x in (t, v0, a0, v_max))
    te = np.clip(t - reaction_time, 0.0, None)
    v = np.where(v0 < v_max, v_max - (v_max - v0) * np.exp(-a0 / v_max * te), v0)
    return v[()]


# WHAT IT DOES: distance (m) covered in a straight line t seconds after deciding to set off; the integral of `speed_after`.
# HOW: x(t) = v0 * min(t, t_reaction) + v_max * te - (v_max - v0) (1 - exp(-k te)) / k, with te = t - t_reaction and k = a0 / v_max.
#   For k = 0 (no acceleration) or v0 >= v_max the distance is v0 * t.
# INPUT -> OUTPUT: as `speed_after` -> distance (m).
def distance_after(t, v0, a0, v_max, reaction_time=0.0):
    t, v0, a0, v_max = (np.asarray(x, dtype=float) for x in (t, v0, a0, v_max))
    t_wait = np.minimum(t, reaction_time)
    te = np.clip(t - reaction_time, 0.0, None)
    k = a0 / v_max
    safe_k = np.where(k > 0, k, 1.0)
    accelerating = (v0 < v_max) & (k > 0)
    run = np.where(accelerating, v_max * te - (v_max - v0) * (1.0 - np.exp(-safe_k * te)) / safe_k, v0 * te)
    return (v0 * t_wait + run)[()]

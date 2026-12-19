"""Preprocessing, part 1: speed, acceleration, validity, confidence and speed bands per player-frame.

NOTE (the central idea): the "extrapolated" SkillCorner tracking has ~39% of positions that the camera did not see.
Those positions are smooth and plausible, but they UNDERESTIMATE speed (bias of -0.4 to -0.9 m/s, see the
calibration) and therefore inflate the rests. None of that is discarded here: each frame carries a `conf`
that the later stages use as a weight/filter.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from football_active_rest.config import (
    FRAME_RATE_HZ,
    MAX_ACC_MS2,
    MAX_GAP_FRAMES,
    MAX_SPEED_MS,
    CONF_TAU_S,
    ROLE_TO_POSITION_GROUP,
    SG_POLYORDER,
    SG_WINDOW_FRAMES,
    SPEED_BAND_NAMES,
    SPEED_BANDS_KMH,
)

_DT = 1.0 / FRAME_RATE_HZ
# Below this speed (m/s) the direction of movement is not defined: the tangential acceleration is 0.
_MIN_DIRECTION_SPEED = 0.1
# Decimal places (in km/h) to which speed is rounded before classifying it. Without this, 25 km/h stored as float32
# (25.000000763) fell into "sprint" instead of "hsr", and the rest limit depended on the column type.
_KMH_DECIMALS = 5


# WHAT IT DOES: splits the trajectories of a player in a period into continuous blocks.
# WHY: the position is never differentiated across a tracking gap (that is what generated the pilot's "45%").
# HOW: there is a cut where the difference between consecutive frames is greater than `max_gap_frames + 1`
#       (that is, where more than `max_gap_frames` frames are missing, 0.3 s by default).
# INPUT -> OUTPUT: frames (integers, increasing) of ONE player/period -> list of (start, end) position pairs.
def segment_bounds(frames: np.ndarray, max_gap_frames: int = MAX_GAP_FRAMES) -> list[tuple[int, int]]:
    if len(frames) == 0:
        return []
    cuts = np.flatnonzero(np.diff(frames) > max_gap_frames + 1) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, len(frames)]
    return list(zip(starts.tolist(), ends.tolist()))


# WHAT IT DOES: duration (s) of the continuous period WITHOUT detection each frame belongs to, within ONE continuous segment.
# WHY: it is the Δt of `conf = exp(-Δt/τ)`. 0 if the frame was detected.
# NOTE (why the duration of the period and not the "time since the last detection", nor the distance to the nearest
#   detection): the calibration (calibration.py) shows that the error of the estimated speed depends on the LENGTH of the
#   hidden period and hardly at all on the position inside it. As a predictor of the error, the duration of the period has AUC 0.65, the time
#   since the last detection 0.58 and the distance to the nearest detection 0.54.
# INPUT -> OUTPUT: frames and detection flag of the segment -> seconds of the unseen period (0 where there is detection).
def unseen_run_seconds(frames: np.ndarray, detected: np.ndarray) -> np.ndarray:
    frames = np.asarray(frames, dtype=np.int64)
    detected = np.asarray(detected, dtype=bool)
    out = np.zeros(len(frames))
    edges = np.diff(np.r_[0, (~detected).astype(np.int8), 0])
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        out[a:b] = (frames[b - 1] - frames[a] + 1) * _DT  # first to last frame of the period, inclusive
    return out


# WHAT IT DOES: detection flag as a boolean array, treating "unknown" (<NA>) as detected.
# WHY: the kloppy adapter has no extrapolation flag (`is_detected` comes empty). Without this, the preprocessing broke on data
#   from other providers. Unknown = detected means `conf = 1`: there is no information to distrust the position.
# INPUT -> OUTPUT: bool or boolean series (with <NA>) -> bool array.
def detected_mask(is_detected: pd.Series) -> np.ndarray:
    return pd.Series(is_detected).astype("boolean").fillna(True).to_numpy(dtype=bool)


# WHAT IT DOES: converts "seconds without detection" into confidence 0..1.
# INPUT -> OUTPUT: seconds (>= 0) and τ in seconds -> `exp(-s/τ)` (1 if detected).
def confidence_from_seconds(unseen_s: np.ndarray, tau_s: float = CONF_TAU_S) -> np.ndarray:
    return np.exp(-np.asarray(unseen_s, dtype=float) / tau_s)


# WHAT IT DOES: smooths (Savitzky-Golay) and differentiates x and y of ONE continuous segment; returns velocity and acceleration.
# HOW: short gaps (1-3 frames) are filled by linear interpolation on a regular grid, the filter runs on the
#       grid and only the values of the rows that existed are returned. The derivatives come from the filter itself
#       (`deriv=1` and `deriv=2`), which is more exact than differentiating the already smoothed signal by hand.
#       Segments shorter than the window return NaN (there is no data to fit the polynomial).
# INPUT -> OUTPUT: frame, x, y of the segment -> vx, vy, ax, ay (m/s, m/s²) in the same order as the rows.
def smoothed_derivatives(frames: np.ndarray, x: np.ndarray, y: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    n_grid = int(frames[-1] - frames[0]) + 1
    out = np.full((4, len(frames)), np.nan)
    if n_grid < window:
        return out
    idx = (frames - frames[0]).astype(np.int64)
    grid = np.arange(n_grid)
    gx = np.interp(grid, idx, x.astype(np.float64))
    gy = np.interp(grid, idx, y.astype(np.float64))
    for row, (series, deriv) in enumerate(((gx, 1), (gy, 1), (gx, 2), (gy, 2))):
        out[row] = savgol_filter(series, window, polyorder, deriv=deriv, delta=_DT, mode="interp")[idx]
    return out


# WHAT IT DOES: adds `vx, vy, speed, acc, valid, unseen_s, conf` and `speed_band` to the player-frame table.
# WHY: it is the "segmentation + smoothing + derivative + artefact flagging + confidence" step of the preprocessing.
# DEFINITIONS:
#   speed = magnitude of the velocity (m/s); acc = signed TANGENTIAL acceleration (m/s², negative when braking), which is the
#     one that enters the metabolic power of the opportunity-cost model; below 0.1 m/s the direction is undefined and it is 0
#     (so there is no sign jump when a player brakes to a stop).
#   valid = the speed exists and speed <= 10.5 m/s and |a| <= 8 m/s² (|a| = magnitude of the acceleration vector, more
#     conservative than the tangential one because it also catches lateral jumps). Invalid values are NOT altered.
#   conf  = exp(-Δt/τ), Δt = duration (s) of the period without detection the frame belongs to, within the same segment
#     (`unseen_s`, 0 if detected). A period that touches the start or end of the segment (camera blackout) only counts what
#     is inside the segment: it is a known limitation, the confidence there is slightly optimistic.
# GUARANTEES: returns a copy with the SAME index and row order as `df`; handles `match_id` if present (a player
#   never mixes frames from different matches) and does not alter x or y.
# INPUT -> OUTPUT: interim table (player-frame) -> the same table with the new columns.
def add_kinematics(
    df: pd.DataFrame,
    window: int = SG_WINDOW_FRAMES,
    polyorder: int = SG_POLYORDER,
    max_gap_frames: int = MAX_GAP_FRAMES,
    tau_s: float = CONF_TAU_S,
    max_speed: float = MAX_SPEED_MS,
    max_acc: float = MAX_ACC_MS2,
) -> pd.DataFrame:
    if window % 2 == 0 or window <= polyorder:
        raise ValueError("window must be odd and larger than polyorder")
    group_cols = [c for c in ("match_id", "player_id", "period") if c in df.columns]
    order = np.lexsort([df["frame"].to_numpy(), *[df[c].to_numpy() for c in reversed(group_cols)]])
    frame = df["frame"].to_numpy()[order]
    x = df["x"].to_numpy()[order]
    y = df["y"].to_numpy()[order]
    det = detected_mask(df["is_detected"])[order]
    keys = np.column_stack([df[c].to_numpy()[order].astype(np.int64) for c in group_cols])
    new_group = np.r_[True, (np.diff(keys, axis=0) != 0).any(axis=1)] if len(keys) else np.array([], dtype=bool)
    group_starts = np.flatnonzero(new_group).tolist() + [len(order)]

    deriv = np.full((4, len(order)), np.nan)
    unseen = np.zeros(len(order))
    for g0, g1 in zip(group_starts[:-1], group_starts[1:]):
        for s0, s1 in segment_bounds(frame[g0:g1], max_gap_frames):
            a, b = g0 + s0, g0 + s1
            deriv[:, a:b] = smoothed_derivatives(frame[a:b], x[a:b], y[a:b], window, polyorder)
            unseen[a:b] = unseen_run_seconds(frame[a:b], det[a:b])

    vx, vy, ax, ay = deriv
    speed = np.hypot(vx, vy)
    amag = np.hypot(ax, ay)
    with np.errstate(invalid="ignore", divide="ignore"):
        along = (vx * ax + vy * ay) / speed
    acc = np.where(speed > _MIN_DIRECTION_SPEED, along, np.where(np.isnan(speed), np.nan, 0.0))
    with np.errstate(invalid="ignore"):  # NaN <= x is False: that is what we want (no speed -> invalid)
        valid = (speed <= max_speed) & (amag <= max_acc)
    conf = confidence_from_seconds(unseen, tau_s)

    out = df.copy()
    for name, values, dtype in (
        ("vx", vx, "float32"), ("vy", vy, "float32"), ("speed", speed, "float32"), ("acc", acc, "float32"),
        ("unseen_s", unseen, "float32"),
        ("conf", conf, "float32"),
    ):  # fmt: skip
        col = np.empty(len(order), dtype=np.float64)
        col[order] = values  # returns each value to its original row
        out[name] = col.astype(dtype)
    v = np.empty(len(order), dtype=bool)
    v[order] = valid
    out["valid"] = v
    out["speed_band"] = speed_band(pd.Series(speed, index=out.index))  # with speed in float64, before the float32
    return out


# WHAT IT DOES: speed in km/h, rounded for comparisons with limits (bands and rest limit).
# INPUT -> OUTPUT: speeds in m/s (any float type) -> series in km/h (float64) rounded to `_KMH_DECIMALS`.
def speed_kmh(speed_ms) -> pd.Series:
    return (pd.Series(speed_ms).astype("float64") * 3.6).round(_KMH_DECIMALS)


# WHAT IT DOES: classifies the speed (m/s) into the rest/jog/run/HSR/sprint bands.
# NOTE: rest = (-inf, 6 km/h] includes 6; the other bands are (a, b]. Empty speed gives an empty band.
#       Rounds (`speed_kmh`) before cutting: without it 15 km/h -> m/s -> km/h gave 15.000000000000002 and fell into the next band.
# INPUT -> OUTPUT: series of speeds in m/s -> categorical series with the 5 bands (always the same categories).
def speed_band(speed_ms: pd.Series) -> pd.Series:
    kmh = speed_kmh(speed_ms)
    return pd.cut(kmh, bins=list(SPEED_BANDS_KMH), labels=list(SPEED_BAND_NAMES), right=True)


# WHAT IT DOES: adds the position group (6 groups for the position analysis) from the role; goalkeeper stays empty.
# NOTE: the role is fixed per player (comes from the match.json); each player (including substitutes) has his own id,
#       so a substitution never changes the role of an id. Unknown role gives an error, not a silent NaN.
# INPUT -> OUTPUT: table with `role` -> copy with `position_group` (categorical; GK = empty).
def add_position_group(df: pd.DataFrame) -> pd.DataFrame:
    roles = df["role"].astype(str)
    unknown = sorted(set(roles.unique()) - set(ROLE_TO_POSITION_GROUP))
    if unknown:
        raise ValueError(f"roles without a position group: {unknown}")
    out = df.copy()
    groups = sorted({g for g in ROLE_TO_POSITION_GROUP.values() if g})
    out["position_group"] = pd.Categorical(roles.map(ROLE_TO_POSITION_GROUP), categories=groups)
    return out

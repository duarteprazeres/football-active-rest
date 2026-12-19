"""Diagnostic: what percentage of frames the camera really saw, by position and speed band.

NOTE (this is NOT the preprocessing): the conversion step must not compute speeds/derivatives, but
the detection table by speed band needs some
speed. It is solved with a central difference of the raw positions (no
smoothing, no validity rules), used only to group frames into bands and
compare matches. The real speed (smoothed, validated) belongs to the preprocessing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from football_active_rest.config import (
    FRAME_RATE_HZ,
    SPEED_BAND_EDGES_KMH,
    SPEED_BAND_LABELS,
    SPEED_HALF_WINDOW_FRAMES,
)

# NOTE: bands and window live in config.py (no magic numbers scattered around).
SPEED_BANDS = SPEED_BAND_EDGES_KMH
BAND_LABELS = SPEED_BAND_LABELS
_HALF_WINDOW = SPEED_HALF_WINDOW_FRAMES


# WHAT IT DOES: estimates the speed (km/h) of each player in each frame, from the distance covered
#            between 2 frames before and 2 frames after (0.4 s window).
# WHY: only to group frames by speed band in the detection table. It is NOT the final speed
#           (that one, smoothed and validated, belongs to the preprocessing).
# CAUTION (the error that generated the pilot's "45%"): ~25% of frames have no tracking. If the window crosses a
#   gap, the position jump would be divided by 0.4 s and give false "sprints", almost all extrapolated.
#   So it is only computed where `frame(t+2) - frame(t-2) == 4` exactly; without this check the detection
#   above 25 km/h drops from ~89% to ~44%.
# IMPLEMENTATION NOTE: works on positions 0..n-1 and returns a series with EXACTLY the index and
#   order of `df` (works with a shuffled or repeated index) and also groups by `match_id` if present
#   (a player cannot mix frames from different matches).
# INPUT -> OUTPUT: player-frame table -> one speed (km/h) per row, empty where the window is not contiguous.
def rough_speed_kmh(df: pd.DataFrame) -> pd.Series:
    group_cols = ["match_id", "player_id", "period"] if "match_id" in df.columns else ["player_id", "period"]
    sort_cols = [*group_cols, "frame"]
    order = np.lexsort([df[c].to_numpy() for c in reversed(sort_cols)])  # sorts by group_cols and then frame
    d = df.iloc[order]
    g = d.groupby(group_cols, sort=False)
    dx = g["x"].shift(-_HALF_WINDOW) - g["x"].shift(_HALF_WINDOW)
    dy = g["y"].shift(-_HALF_WINDOW) - g["y"].shift(_HALF_WINDOW)
    dframes = g["frame"].shift(-_HALF_WINDOW) - g["frame"].shift(_HALF_WINDOW)
    ok = dframes == 2 * _HALF_WINDOW
    speed = (np.hypot(dx, dy) / (2 * _HALF_WINDOW / FRAME_RATE_HZ) * 3.6).where(ok)  # m/s -> km/h
    out = np.empty(len(df), dtype=np.float64)
    out[order] = speed.to_numpy()  # returns each value to its original position
    return pd.Series(out, index=df.index, name="speed_kmh")


# WHAT IT DOES: counts how many frames there are per (match, position, speed band) and what % was really
#            detected by the camera (is_detected=True) instead of extrapolated.
# WHY: tells us where the data is reliable (e.g. midfielders) and where it is not (e.g. centre-backs).
# INPUT -> OUTPUT: player-frame table of a match -> long table (match_id, role, band, frames, pct_detected).
def detection_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Long table: match_id, role, band, frames, pct_detected (outfield players only; GKs left out)."""
    d = df[df["role"] != "GK"].copy()
    d["speed_kmh"] = rough_speed_kmh(d)
    d = d.dropna(subset=["speed_kmh"])
    d["band"] = pd.cut(d["speed_kmh"], bins=SPEED_BANDS, labels=BAND_LABELS, right=False)
    out = (
        d.groupby(["match_id", "role", "band"], observed=True)["is_detected"]
        .agg(frames="size", pct_detected="mean")  # mean of a boolean = fraction of True
        .reset_index()
    )
    out["pct_detected"] *= 100
    return out

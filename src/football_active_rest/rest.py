"""Preprocessing, part 3: rest periods (continuous sequences of low speed).

NOTE (definition): rest = absence of running, that is, speed <= 6 km/h (standing or walking) for at least
3 s in a row, with no flight phase. Two precisions apply:
  * rest is extracted WITHOUT looking at the moment: only player, period, camera blackouts and validity. Cutting at the
    moment boundary turned 61% of the rests in transition into mere fragments. Each rest keeps the moment of its
    first frame (`moment_onset`, empty if it starts in a set piece), the fraction of time in each moment and `crosses_moment`;
  * a frame with invalid or missing speed interrupts the rest (rest is not claimed without a reliable speed).
Low-confidence frames do NOT interrupt: they are kept in the rest and weigh less (`mean_conf`, `frac_detected`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from football_active_rest.config import FRAME_RATE_HZ, MIN_REST_S, MOMENT_VALUES, REST_SPEED_KMH
from football_active_rest.preprocessing import speed_kmh as _to_kmh

MOMENT_FRACTION_COLUMNS = (*(f"frac_{m}" for m in MOMENT_VALUES), "frac_no_moment")
REST_COLUMNS = (
    "match_id", "player_id", "team", "role", "position_group", "period", "moment_onset", "crosses_moment", "start", "end",
    "duration", "n_frames", "mean_conf", "min_conf", "frac_detected", "mean_speed", "frac_on_ball", *MOMENT_FRACTION_COLUMNS,
)  # fmt: skip


# WHAT IT DOES: extracts the rest periods from the player-frame table with kinematics and moment (see `pipeline`).
# PARAMETERS: `speed_kmh` speed limit and `min_s` minimum duration (the sensitivity analysis varies the limit between 5 and 7 km/h).
# OUTPUT (one row per rest): player, team, role, position group, period, `moment_onset` (moment of the first
#   frame), `crosses_moment` (the frames do not all have the same moment value, empty and `contested` included), `start`/`end`
#   (first and LAST frame), `duration` in seconds (= n_frames / 10), mean and minimum confidence, fraction of detected
#   frames, mean speed (m/s), fraction with the player having the ball (empty without the `on_ball` column) and fraction of time in
#   each moment value. Goalkeepers excluded (no position group).
# INPUT -> OUTPUT: player-frame table -> table of rests.
def extract_rest_periods(
    frames: pd.DataFrame,
    speed_kmh: float = REST_SPEED_KMH,
    min_s: float = MIN_REST_S,
) -> pd.DataFrame:
    need = {"match_id", "player_id", "period", "frame", "speed", "valid", "moment", "conf", "is_detected", "team", "role", "position_group"}
    missing = need - set(frames.columns)
    if missing:
        raise ValueError(f"frames lacks columns {sorted(missing)}")
    d = frames.loc[frames["position_group"].notna()].copy()
    d = d.sort_values(["match_id", "player_id", "period", "frame"], kind="stable").reset_index(drop=True)
    # same rounding as the speed bands, so the rest limit and the "rest" band never disagree
    slow = (_to_kmh(d["speed"]).to_numpy() <= speed_kmh) & d["valid"].to_numpy(dtype=bool)  # NaN <= x is False
    d = d.loc[slow].reset_index(drop=True)
    if d.empty:
        return pd.DataFrame(columns=list(REST_COLUMNS))

    # a new rest starts when the player/period changes or a frame is missing (the moment does not cut)
    keys = ["match_id", "player_id", "period"]
    new = np.zeros(len(d), dtype=bool)
    new[0] = True
    for k in keys:
        new[1:] |= d[k].to_numpy()[1:] != d[k].to_numpy()[:-1]
    new[1:] |= np.diff(d["frame"].to_numpy().astype(np.int64)) != 1
    d["_run"] = np.cumsum(new)
    label = d["moment"].astype(object).where(d["moment"].notna(), "no_moment").to_numpy(object)
    for name in (*MOMENT_VALUES, "no_moment"):
        d[f"frac_{name}"] = label == name
    d["_label"] = label
    d["_on_ball"] = d["on_ball"].astype(float) if "on_ball" in d.columns else np.nan

    g = d.groupby("_run", sort=True)
    out = g.agg(
        match_id=("match_id", "first"), player_id=("player_id", "first"), team=("team", "first"),
        role=("role", "first"), position_group=("position_group", "first"), period=("period", "first"),
        start=("frame", "first"), end=("frame", "last"), n_frames=("frame", "size"),
        mean_conf=("conf", "mean"), min_conf=("conf", "min"), frac_detected=("is_detected", "mean"),
        mean_speed=("speed", "mean"), frac_on_ball=("_on_ball", "mean"), _n_labels=("_label", "nunique"),
        **{c: (c, "mean") for c in MOMENT_FRACTION_COLUMNS},
    )  # fmt: skip
    onset = d.loc[new, "_label"].to_numpy(object)  # the 1st frame of each sequence, in the order of the groups
    out["moment_onset"] = pd.Categorical(np.where(onset == "no_moment", None, onset), categories=list(MOMENT_VALUES))
    out["crosses_moment"] = out["_n_labels"] > 1
    out["duration"] = out["n_frames"] / FRAME_RATE_HZ
    # >= with tolerance: 30 frames = 3.0 s counts; 29 = 2.9 s does not
    out = out[out["n_frames"] >= int(round(min_s * FRAME_RATE_HZ))]
    return out[list(REST_COLUMNS)].reset_index(drop=True)


# WHAT IT DOES: summary for the exit criterion: number of rests by position group × moment.
# INPUT -> OUTPUT: table of rests -> cross table (rows: position, columns: moment of onset, `contested` and no moment).
def rest_summary(rest: pd.DataFrame) -> pd.DataFrame:
    onset = rest["moment_onset"].astype(object).where(rest["moment_onset"].notna(), "no_moment")
    table = pd.crosstab(rest["position_group"], onset.rename("moment_onset"))
    return table.reindex(columns=[*MOMENT_VALUES, "no_moment"], fill_value=0).astype(int)

"""Who has the ball in each frame, consistent with the game moment, and what state the ball is in.

NOTE (why this module): the moment comes from the SkillCorner phases and the `possession_team` from the tracking; they disagreed in
34% of the transition player-frames. The MOMENT now rules: the team with the ball is the one in `off_org` or
`off_trans`. With no moment (set piece, chaotic phase, `contested` contest) nothing is asserted.

Two distinct concepts:
  * CARRIER (`carrier_id`): the player of the team with the ball closest to it. It is the reference point of the
    positional factors (containment, cover of the presser, support...), even with the ball travelling.
  * PASS ORIGIN (`passer_id`): where the passing lanes start. With the ball controlled it is the carrier; with the ball in flight
    it is the last one who controlled it, for at most `BALL_FLIGHT_MAX_S`; after that there is no origin and the pass factors
    do not apply.

STATES (`ball_state`):
  controlled  the carrier is <= 4 m from the ball and the ball <= 1.5 m high;
  in_flight   not controlled, but the same team controlled it <= 1.5 s ago (no blackout or change of team in between);
  loose       not controlled and there is no origin (more than 1.5 s have passed, or the team has not controlled it yet).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from football_active_rest.config import (
    BALL_CONTROL_MAX_DIST_M,
    BALL_CONTROL_MAX_Z_M,
    BALL_FLIGHT_MAX_S,
    BALL_STATES,
    CONTESTED,
    FRAME_RATE_HZ,
    MAX_GAP_FRAMES,
    ON_BALL_MOMENTS,
)

BALL_COLUMNS = ("ball_state", "carrier_id", "passer_id", "on_ball")


# WHAT IT DOES: for each frame of ONE match, the team with the ball according to the moment, the carrier, the pass origin and the state.
# WHY: a single definition, used by the preprocessing (columns of `frames.parquet`) and by the `FrameBuilder`.
# HOW: the carrier is the player (goalkeeper included) of the team with the ball at the smallest distance from it. The memory of the last
#   control is erased on a change of period, blackout (> MAX_GAP_FRAMES), `contested` contest or change of team.
# INPUT -> OUTPUT: player-frame table (frame, player_id, team, x, y, ball_x, ball_y, moment; period and ball_z optional) ->
#   one row per frame: frame, ball_team ('home'/'away'/None), carrier_id, passer_id (Int64), ball_state (or None).
def ball_states(frames: pd.DataFrame) -> pd.DataFrame:
    need = {"frame", "player_id", "team", "x", "y", "ball_x", "ball_y", "moment"}
    missing = need - set(frames.columns)
    if missing:
        raise ValueError(f"frames lacks columns {sorted(missing)}")
    if "match_id" in frames.columns and frames["match_id"].nunique() > 1:
        raise ValueError("ball_states takes frames of a single match")
    base = frames.drop_duplicates("frame").sort_values("frame")
    n = len(base)
    frame = base["frame"].to_numpy(np.int64)
    period = base["period"].to_numpy() if "period" in base.columns else np.zeros(n)
    z = base["ball_z"].to_numpy(float) if "ball_z" in base.columns else np.full(n, np.nan)
    moment = frames["moment"].astype(object)

    # carrier: the closest to the ball among the players whose moment is offensive (all from the same team)
    att = frames.loc[moment.isin(ON_BALL_MOMENTS), ["frame", "player_id", "team", "x", "y", "ball_x", "ball_y"]]
    dist = np.hypot(att["x"].to_numpy(float) - att["ball_x"].to_numpy(float), att["y"].to_numpy(float) - att["ball_y"].to_numpy(float))
    att = att.assign(dist=dist).loc[np.isfinite(dist)]
    nearest = att.sort_values(["frame", "dist", "player_id"], kind="stable").drop_duplicates("frame")
    pos = np.searchsorted(frame, nearest["frame"].to_numpy(np.int64))
    team = np.full(n, None, dtype=object)
    carrier = np.full(n, -1, dtype=np.int64)
    d = np.full(n, np.nan)
    team[pos] = nearest["team"].astype(str).to_numpy(object)
    carrier[pos] = nearest["player_id"].to_numpy(np.int64)
    d[pos] = nearest["dist"].to_numpy(float)

    contested_frames = frames.loc[moment == CONTESTED, "frame"].unique()
    contested = np.isin(frame, contested_frames)
    controlled = (carrier >= 0) & (d <= BALL_CONTROL_MAX_DIST_M) & ~(z > BALL_CONTROL_MAX_Z_M)  # unknown height does not count against
    flight_frames = int(round(BALL_FLIGHT_MAX_S * FRAME_RATE_HZ))

    state = np.full(n, None, dtype=object)
    passer = np.full(n, -1, dtype=np.int64)
    last = None  # (team, frame, player) of the last control
    for k in range(n):
        if k and (period[k] != period[k - 1] or frame[k] - frame[k - 1] > MAX_GAP_FRAMES):
            last = None
        if contested[k]:
            last = None
        if team[k] is None:
            continue
        if last is not None and last[0] != team[k]:
            last = None
        if controlled[k]:
            state[k], passer[k] = "controlled", carrier[k]
            last = (team[k], frame[k], carrier[k])
        elif last is not None and frame[k] - last[1] <= flight_frames:
            state[k], passer[k] = "in_flight", last[2]
        else:
            state[k] = "loose"

    def nullable(a: np.ndarray) -> pd.arrays.IntegerArray:
        return pd.arrays.IntegerArray(a.copy(), mask=a < 0)

    return pd.DataFrame(
        {"frame": frame, "ball_team": team, "carrier_id": nullable(carrier), "passer_id": nullable(passer),
         "ball_state": pd.Categorical(state, categories=list(BALL_STATES))}
    )  # fmt: skip


# WHAT IT DOES: adds `ball_state`, `carrier_id`, `passer_id` (per frame) and `on_ball` to each player-frame row.
# DEFINITION of `on_ball`: the player is the carrier AND the ball is controlled. With the ball in flight nobody has it: neither the passer
#   nor whoever is closest waiting for it.
# GUARANTEES: returns a copy with the same index and row order.
# INPUT -> OUTPUT: player-frame table of ONE match -> the same table with BALL_COLUMNS.
def attach_ball_state(frames: pd.DataFrame) -> pd.DataFrame:
    table = ball_states(frames)
    pos = np.searchsorted(table["frame"].to_numpy(), frames["frame"].to_numpy())
    out = frames.copy()
    for col in ("ball_state", "carrier_id", "passer_id"):
        out[col] = table[col].array.take(pos)
    carrier = out["carrier_id"].fillna(-1).to_numpy(np.int64)
    out["on_ball"] = (out["player_id"].to_numpy(np.int64) == carrier) & (out["ball_state"] == "controlled").to_numpy()
    return out

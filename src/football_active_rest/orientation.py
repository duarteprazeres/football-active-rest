"""Attack direction and coordinate system of the interim tables.

Coordinate system (all interim data):
    * origin at the centre spot of the pitch, units in metres;
    * x along the length (about -52..52 m), y along the width (-34..34 m);
    * **the home team always attacks towards +x, in both halves** (so the away team
      always attacks towards -x).

NOTE (the most important decision of the conversion step): "all teams attacking
towards +x" is not possible. Each frame has BOTH teams, and only one can attack +x
in a given reference frame. If each team were rotated on its own, they would end up in
different systems and the distances between opponents (free space, arrival time,
offside) would be wrong. If we rotated at every change of possession, a
player's trajectory would "jump" sideways, and the preprocessing (which computes
velocities) would see false jumps. Solution: a fixed, continuous reference frame
(home attacks +x), and the view "this team attacks +x" is obtained separately with
`team_perspective`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# NOTE: (x, y) pairs that have to rotate together: players and ball.
# NOTE: `ball_z` (ball height) is deliberately NOT here: rotating the pitch by 180° does not change the height.
_COORD_PAIRS = (("x", "y"), ("ball_x", "ball_y"))


# WHAT IT DOES: says which way the HOME team attacks in a given period, in the ORIGINAL coordinates.
# WHY: the teams swap sides at half-time; we need to know when the pitch has to be rotated.
# INPUT -> OUTPUT: `home_team_side` list of the match.json + period number -> +1 (attacks towards +x) or -1 (towards -x).
def home_attack_sign(home_team_side: list[str] | tuple[str, ...], period: int) -> int:
    """Direction (in RAW coordinates) the home team attacks in the period: +1 (towards +x) or -1.

    `home_team_side` is the `home_team_side` list of the SkillCorner match.json, one
    entry per period (`'left_to_right'` = towards +x).

    NOTE: we use the match.json (and not only the phases of play)
    because it is the direct source; the phases serve as an independent check.
    """
    if not 1 <= period <= len(home_team_side):
        raise ValueError(f"period {period} has no entry in home_team_side={home_team_side}")
    side = home_team_side[period - 1]
    if side not in ("left_to_right", "right_to_left"):
        raise ValueError(f"unexpected attacking side {side!r}")
    return 1 if side == "left_to_right" else -1


# WHAT IT DOES: rotates by 180° the periods in which the home team attacks towards -x, so that the home team ALWAYS attacks towards +x.
# WHY: it is the step that normalises the direction. After this the code only has
#           to think in one direction. It is a rotation (negates x and y), not a mirror, so the flanks are not swapped.
# INPUT -> OUTPUT: player-frame table in original coordinates -> normalised copy (players and ball).
def normalise_orientation(df: pd.DataFrame, home_team_side: list[str] | tuple[str, ...]) -> pd.DataFrame:
    """Rotates by 180 degrees the periods in which the home team attacks towards -x, so that it always attacks towards +x.

    NOTE (rotation and not mirror): rotating 180° around the centre negates x AND y.
    Mirroring only x would swap the left flank with the right (a left-back
    would start to look like a right-back). The rotation preserves laterality.
    Returns a copy; the ball rotates too.
    """
    out = df.copy()
    # +1 where the home team already attacks towards +x (untouched), -1 where it attacks towards -x (negates x and y)
    sign = out["period"].map(lambda p: home_attack_sign(home_team_side, int(p))).to_numpy(dtype=np.int8)
    for cols in _COORD_PAIRS:
        for col in cols:
            if col in out:
                # NOTE (bug fixed during audit): multiplying float32 by an int64 array promotes the
                # result to float64 and the Parquet files doubled in size. `.astype(dtype)`
                # returns the column to the type it had before rotating.
                out[col] = (out[col] * sign).astype(out[col].dtype)
    return out


# WHAT IT DOES: returns the table seen from the point of view of one team: in that view, it attacks towards +x.
# WHY: the stored table has the home team attacking +x (and the away team -x). When an analysis needs
#           "ahead"/"behind" for the away team, this function is used. It rotates both teams and the ball together.
# INPUT -> OUTPUT: normalised table + 'home'/'away' -> copy in the perspective of that team.
def team_perspective(df: pd.DataFrame, team: str) -> pd.DataFrame:
    """View of `df` in which `team` ('home' or 'away') attacks towards +x.

    NOTE: both teams and the ball are transformed TOGETHER, so the relations
    between players stay intact. For 'home' it is just a copy (already attacks +x);
    for 'away' it negates everything. It is the function used whenever
    "ahead" and "behind" are needed.
    """
    if team not in ("home", "away"):
        raise ValueError("team must be 'home' or 'away'")
    out = df.copy()
    if team == "away":
        for cols in _COORD_PAIRS:
            for col in cols:
                if col in out:
                    out[col] = -out[col]
    return out


# WHAT IT DOES: reads, from the phases-of-play file, which way each team attacks in each period.
# WHY: it is a second source, independent of the match.json. If the two agree, we gain confidence
#           that the direction is right (the tests compare them).
# INPUT -> OUTPUT: phases_of_play table + home team id -> {('home'|'away', period): +1 or -1}.
def attack_signs_from_phases(phases: pd.DataFrame, home_team_id: int) -> dict[tuple[str, int], int]:
    """Attack direction in raw coordinates by (`'home'|'away'`, period), read from phases_of_play.

    In the phases file, `attacking_side` is the direction of the team IN POSSESSION.
    NOTE: serves as an independent check of the match.json (the tests compare the two).
    """
    signs: dict[tuple[str, int], set[int]] = {}
    for period, team_id, side in phases[["period", "team_in_possession_id", "attacking_side"]].drop_duplicates().itertuples(index=False):
        key = ("home" if team_id == home_team_id else "away", int(period))
        signs.setdefault(key, set()).add(1 if side == "left_to_right" else -1)
    # if a team attacked towards two sides in the same period, the data would be inconsistent
    bad = {k: v for k, v in signs.items() if len(v) != 1}
    if bad:
        raise ValueError(f"inconsistent attacking_side within a period: {bad}")
    return {k: next(iter(v)) for k, v in signs.items()}


# WHAT IT DOES: for each frame, finds the row of the phases table (phases_of_play) it belongs to.
# WHY: the phases say who has the ball and which type of phase it is in (build_up, finish...). This is the ONLY
#           place that does the lookup, used by `label_possession_phase` and `label_possession_team`.
# HOW: the phases are intervals [frame_start, frame_end). Instead of going through 449 intervals for each of the
#       ~1 million rows, `searchsorted` finds at once the interval whose start is the closest
#       from below; then it is confirmed that the frame is still BEFORE the end and that the period matches. Without this
#       confirmation, frames outside any phase (~28% of the frames) would inherit the previous phase.
# INPUT -> OUTPUT: frames (+ optional periods) + phases table -> (sorted phases, position of each
#                   frame in that table, "has a phase" mask).
def _locate_phase(frames: pd.Series, phases: pd.DataFrame, periods: pd.Series | None = None):
    ph = phases.sort_values("frame_start").reset_index(drop=True)
    f = frames.to_numpy()
    if ph.empty:  # with no phases there is nothing to look up (searchsorted would raise IndexError below)
        return ph, np.zeros(len(f), dtype=int), np.zeros(len(f), dtype=bool)
    idx = np.searchsorted(ph["frame_start"].to_numpy(), f, side="right") - 1
    safe = np.clip(idx, 0, None)
    valid = (idx >= 0) & (f < ph["frame_end"].to_numpy()[safe])
    if periods is not None and "period" in ph:
        valid &= periods.to_numpy() == ph["period"].to_numpy()[safe]
    return ph, safe, valid


# WHAT IT DOES: for each frame, says which phase of play the team in possession is in (build_up, create, finish...).
# WHY: serves as a clean signal to check the orientation (see check_orientation).
# INPUT -> OUTPUT: series of frames + phases table (+ optional periods) -> series with the phase type
#                   (empty outside phases).
def label_possession_phase(frames: pd.Series, phases: pd.DataFrame, periods: pd.Series | None = None) -> pd.Series:
    """Phase type (build_up, create, finish...) of the team in possession at each frame; empty outside any phase."""
    ph, safe, valid = _locate_phase(frames, phases, periods)
    if ph.empty:
        return pd.Series([None] * len(frames), index=frames.index, dtype=object)
    types = ph["team_in_possession_phase_type"].to_numpy(dtype=object)
    return pd.Series(np.where(valid, types[safe], None), index=frames.index)


# WHAT IT DOES: for each frame, says which team has possession according to the phases ('home', 'away' or empty outside phases).
# WHY: alternative to the tracking possession flag (which only agrees ~75-85% with the phases).
# INPUT -> OUTPUT: frames + phases table + home id (+ periods) -> series 'home'/'away'/None.
def label_possession_team(frames: pd.Series, phases: pd.DataFrame, home_team_id: int, periods: pd.Series | None = None) -> pd.Series:
    ph, safe, valid = _locate_phase(frames, phases, periods)
    if ph.empty:
        return pd.Series([None] * len(frames), index=frames.index, dtype=object)
    team = np.where(ph["team_in_possession_id"].to_numpy()[safe] == home_team_id, "home", "away").astype(object)
    return pd.Series(np.where(valid, team, None), index=frames.index)


# WHAT IT DOES: control table by (team, period): mean x in build_up, mean x in finish and mean x of the GK.
# WHY: exit criterion "normalised direction". If well oriented, in each team: finish > build_up
#           and GK at negative x. If the table shows the opposite, there is a rotation error.
# NOTE: uses phases of play and not the tracking possession flag (which fails for teams that defend deep).
# INPUT -> OUTPUT: normalised table + phases + home id -> DataFrame of 4 rows (2 teams x 2 periods).
def check_orientation(df: pd.DataFrame, phases: pd.DataFrame, home_team_id: int) -> pd.DataFrame:
    """Check table by (team, period), from the perspective of each team.

    A well-oriented team (a) is further forward when its phase is `finish`
    than in `build_up`, and (b) has the goalkeeper at negative x (defends the
    goal at -x).

    NOTE (why we do not use the tracking possession flag):
    that flag only agrees ~75-85% with the phases of play, and a team that defends
    deep the whole match shows no possession effect on the mean x even when it is well
    oriented (it happened in one of the matches). The phase of play is a much
    cleaner signal: build_up ≈ x -18 m, finish ≈ x +20 m.
    """
    phase = label_possession_phase(df["frame"], phases, df["period"])
    # only counts the team that HAS possession in that frame (and only where a phase exists)
    in_possession = label_possession_team(df["frame"], phases, home_team_id, df["period"]) == df["team"].astype(str)
    rows = []
    for team in ("home", "away"):
        view = team_perspective(df, team)  # in this view, `team` attacks towards +x
        mine = (view["team"] == team) & (view["role"] != "GK")  # only outfield players of the team
        for period in sorted(view["period"].unique()):
            sel = mine & (view["period"] == period) & in_possession
            gk = view[(view["team"] == team) & (view["role"] == "GK") & (view["period"] == period)]
            rows.append(
                {
                    "team": team,
                    "period": int(period),
                    "mean_x_build_up": view.loc[sel & (phase == "build_up"), "x"].mean(),
                    "mean_x_finish": view.loc[sel & (phase == "finish"), "x"].mean(),
                    "gk_mean_x": gk["x"].mean() if len(gk) else np.nan,
                }
            )
    return pd.DataFrame(rows)

"""Preprocessing, part 2: the four moments of the game (organisation and transition, offensive and defensive) per team and frame.

NOTE (design choices and why):
  1. Reorganisation: "block length above the 25th percentile" would be satisfied by a
     STRETCHED block, so it would never detect anything. We use length <= 75th percentile (compact block) and number of players behind
     the ball >= 25th percentile.
  2. With the ball in the defensive third it is normal to have few players behind it, even with the team perfectly
     organised. The references (P25 and P75) are per team, per match AND per third where the ball is.
  3. A transition also ends when there is a new change of possession, a set piece or the ball goes out (end of the chain of
     contiguous phases), besides the reorganisation and the 12 s limit.
  4. The transition starts at the EFFECTIVE LOSS (first non-chaotic phase of the new team). The chaotic contest that
     precedes it is labelled `moment = contested` for both teams. It used to count as a transition from the start of the
     contest, when it was not yet known who had the ball.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from football_active_rest.config import (
    BLOCK_PHASES,
    CONTESTED,
    FRAME_RATE_HZ,
    MAX_PHASE_GAP_FRAMES,
    MAX_TRANSITION_S,
    MOMENT_VALUES,
    MOMENTS,
    REORG_HOLD_S,
    REORG_LENGTH_QUANTILE,
    REORG_MIN_REF_FRAMES,
    REORG_NBEHIND_QUANTILE,
    REORG_THIRD_EDGES_M,
    SUB_PHASES,
)

TEAMS = ("home", "away")
_NA = -1  # code "no moment" in the internal arrays
_MOMENT_CODE = {name: i for i, name in enumerate(MOMENT_VALUES)}
_SUB_CODE = {name: i for i, name in enumerate(SUB_PHASES)}


# WHAT IT IS: the result of computing the moments of ONE match.
#   frames:      one row per frame, with the moment and sub-phase of each team (home_moment, away_moment, ...)
#   intervals:   one row per continuous interval of a moment of a team (goes to moments.parquet)
#   transitions: one row per change of possession in play: `frame` = effective loss (start of the transition), `duel_frame` =
#                start of the previous chaotic contest (= `frame` if there was none), duration and reason the transition ended
#   reference:   reorganisation thresholds used (per team and ball third), to document and debug
@dataclass(frozen=True)
class MomentResult:
    frames: pd.DataFrame
    intervals: pd.DataFrame
    transitions: pd.DataFrame
    reference: pd.DataFrame


# WHAT IT DOES: finds the changes of possession IN PLAY and the end of the chain of phases of whoever won the ball.
# CRITERION: within a sequence of contiguous phases (difference <= `max_gap` frames, same period), there is a change when
#   the team of the next non-chaotic phase is different from the team of the previous non-chaotic phase, and the new one is not a
#   set piece (a foul gives a set_play phase afterwards, but that is not a recovery).
# NOTE (chaotic phases): SkillCorner always assigns a team to a chaotic phase, even if it is a 50-50 ball.
#   A sequence A -> chaotic(B) -> A is a contest that A kept (329 cases in the 20 matches), not two changes of possession.
#   So consecutive chaotic phases count as ONE contest: there is only a change if the teams before and after
#   the contest are different, and the transition starts at the start of the contest (including the chaotic phase).
# COLUMNS: `frame` = start of the contest (or of the new phase); `loss_frame` = effective loss, the start of the first non-
#   chaotic phase of the new team; `first_end` = where the last chaotic phase ends (= `frame` if there was none); `chain_end` = the latest the
#   transition can end (next change, set piece or end of the contiguous sequence); `after_set_play` = the previous
#   phase was a set piece (the team lost the ball right after a restart; it is flagged so that later analyses can
#   repeat the results without these cases).
# INPUT -> OUTPUT: phases + home id -> table of events (one row per change).
def possession_changes(phases: pd.DataFrame, home_team_id: int, max_gap: int = MAX_PHASE_GAP_FRAMES) -> pd.DataFrame:
    ph = phases.sort_values("frame_start").reset_index(drop=True)
    n = len(ph)
    columns = ["frame", "period", "winner", "loser", "new_phase_type", "first_end", "loss_frame", "chain_end", "after_set_play"]
    if n == 0:
        return pd.DataFrame(columns=columns)
    fs = ph["frame_start"].to_numpy()
    fe = ph["frame_end"].to_numpy()
    period = ph["period"].to_numpy()
    team = np.where(ph["team_in_possession_id"].to_numpy() == home_team_id, "home", "away")
    ptype = ph["team_in_possession_phase_type"].to_numpy(dtype=object)
    touches = np.zeros(n, dtype=bool)  # phase j touches phase j-1
    touches[1:] = (period[1:] == period[:-1]) & (fs[1:] - fe[:-1] >= 0) & (fs[1:] - fe[:-1] <= max_gap)
    run_starts = np.flatnonzero(~touches)
    run_ends = np.r_[run_starts[1:], n]

    rows = []
    for r0, r1 in zip(run_starts, run_ends):
        found = []  # (first phase of the contest or of the new phase, new non-chaotic phase, previous non-chaotic last phase)
        last = None
        for i in range(r0, r1):
            if ptype[i] == "chaotic":
                continue
            if last is not None and team[i] != team[last] and ptype[i] != "set_play":
                found.append((last + 1, i, last))
            last = i
        set_plays = [fs[i] for i in range(r0, r1) if ptype[i] == "set_play"]
        for k, (first, new, old) in enumerate(found):
            limits = [fe[r1 - 1]]
            if k + 1 < len(found):
                limits.append(fs[found[k + 1][0]])
            limits += [f for f in set_plays if f > fs[new]]
            rows.append(
                {
                    "frame": int(fs[first]), "period": int(period[first]), "winner": team[new], "loser": team[old],
                    "new_phase_type": ptype[first], "first_end": int(fe[new - 1]) if first < new else int(fs[first]),
                    "loss_frame": int(fs[new]),
                    "chain_end": int(min(limits)), "after_set_play": bool(ptype[old] == "set_play"),
                }
            )  # fmt: skip
    return pd.DataFrame(rows, columns=columns)


# WHAT IT DOES: for each frame and team, computes (team view, attacking towards +x) the number of outfield players behind the
#            ball, the block length (max x - min x of the outfield players) and the x of the ball.
# WHY: they are the two measures of the reorganisation criterion.
# INPUT -> OUTPUT: player-frame table (normalised orientation: home attacks +x) + sorted unique frames ->
#                   DataFrame indexed by frame with columns (n_behind|length|ball_x)_(home|away).
def team_shape(df: pd.DataFrame, frames: np.ndarray) -> pd.DataFrame:
    d = df.loc[df["role"] != "GK", ["frame", "team", "x", "ball_x"]].copy()
    d["team"] = d["team"].astype(str)
    sign = np.where(d["team"] == "home", 1.0, -1.0)
    d["px"] = d["x"].to_numpy(dtype=float) * sign
    d["pb"] = d["ball_x"].to_numpy(dtype=float) * sign
    d["behind"] = d["px"] < d["pb"]
    agg = d.groupby(["frame", "team"], sort=True).agg(
        n_behind=("behind", "sum"), xmax=("px", "max"), xmin=("px", "min"), ball_x=("pb", "first")
    )
    agg["length"] = agg["xmax"] - agg["xmin"]
    wide = agg[["n_behind", "length", "ball_x"]].unstack("team")
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    return wide.reindex(frames)


# WHAT IT DOES: third of the pitch where the ball is, seen from the defending team (0 = its own third, 2 = the opposing third).
def _third(ball_x: np.ndarray) -> np.ndarray:
    return np.digitize(ball_x, REORG_THIRD_EDGES_M)


# WHAT IT DOES: "reorganised" thresholds per team and third, measured in the frames in which that team is in a block
#            (high, medium or low) according to the SkillCorner phases.
# WHY: avoids absolute thresholds: each team is compared with its own block in the same match.
# NOTE: a third with few frames (< REORG_MIN_REF_FRAMES) uses the reference of all thirds.
# INPUT -> OUTPUT: team shape + "in block" masks per team -> table (team, third, nb_min, len_max, n_frames).
def reorganisation_reference(shape: pd.DataFrame, in_block: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for team in TEAMS:
        m = in_block[team] & shape[f"n_behind_{team}"].notna().to_numpy()
        nb = shape[f"n_behind_{team}"].to_numpy()[m]
        ln = shape[f"length_{team}"].to_numpy()[m]
        th = _third(shape[f"ball_x_{team}"].to_numpy()[m])
        pooled = (
            np.quantile(nb, REORG_NBEHIND_QUANTILE) if len(nb) else np.nan,
            np.quantile(ln, REORG_LENGTH_QUANTILE) if len(ln) else np.nan,
        )
        for third in range(len(REORG_THIRD_EDGES_M) + 1):
            sel = th == third
            if sel.sum() >= REORG_MIN_REF_FRAMES:
                nb_min = np.quantile(nb[sel], REORG_NBEHIND_QUANTILE)
                len_max = np.quantile(ln[sel], REORG_LENGTH_QUANTILE)
            else:
                nb_min, len_max = pooled
            rows.append({"team": team, "third": third, "nb_min": nb_min, "len_max": len_max, "n_frames": int(sel.sum())})
    return pd.DataFrame(rows)


# WHAT IT DOES: first index i where `ok[i : i+hold]` is all true and the frames are consecutive; -1 if there is none.
def _first_sustained(ok: np.ndarray, frames: np.ndarray, hold: int) -> int:
    if len(ok) < hold:
        return -1
    run = np.convolve(ok.astype(np.int32), np.ones(hold, dtype=np.int32), mode="valid") == hold
    contiguous = (frames[hold - 1 :] - frames[: len(frames) - hold + 1]) == hold - 1
    hits = np.flatnonzero(run & contiguous)
    return int(hits[0]) if len(hits) else -1


# WHAT IT DOES: computes the moments of ONE match.
# INPUT: player-frame table (oriented) + phases of play. `fixed_window_s`: if given, all transitions last that fixed
#          window (sensitivity analysis with 5, 8 and 10 s) instead of ending at the reorganisation.
# RULES:
#   - no phase (ball out of play) or set_play phase -> no moment;
#   - change of possession in play -> from the effective loss, the team that lost is in `def_trans` and the one that won in
#     `off_trans`, during the same window, which ends at the reorganisation of the team that lost (held for `REORG_HOLD_S`), at 12 s,
#     at the end of the chain or at a camera blackout (`end_reason`); the previous chaotic contest is `contested`;
#   - the rest of the time with the ball is `off_org` and without the ball `def_org`; the chaotic phase outside a transition has no moment.
# INPUT -> OUTPUT: (df, phases, fixed_window_s) -> MomentResult.
def compute_moments(df: pd.DataFrame, phases: pd.DataFrame, fixed_window_s: float | None = None) -> MomentResult:
    match_id = int(df["match_id"].iloc[0])
    home_team_id = int(df.loc[df["team"].astype(str) == "home", "team_id"].iloc[0])
    frames = np.sort(df["frame"].unique())
    period_of = df.drop_duplicates("frame").set_index("frame")["period"].reindex(frames).to_numpy()
    nf = len(frames)
    shape = team_shape(df, frames)

    # --- 1. phase of each frame: who has the ball and which sub-phase each team is playing
    code = {t: np.full(nf, _NA, dtype=np.int8) for t in TEAMS}  # moment
    sub = {t: np.full(nf, _NA, dtype=np.int8) for t in TEAMS}  # sub-phase
    in_block = {t: np.zeros(nf, dtype=bool) for t in TEAMS}
    ph = phases.sort_values("frame_start").reset_index(drop=True)
    for row in ph.itertuples(index=False):
        a = np.searchsorted(frames, row.frame_start, side="left")
        b = np.searchsorted(frames, row.frame_end, side="left")
        if b <= a:
            continue
        owner = "home" if row.team_in_possession_id == home_team_id else "away"
        other = "away" if owner == "home" else "home"
        t_in, t_out = row.team_in_possession_phase_type, row.team_out_of_possession_phase_type
        sub[owner][a:b] = _SUB_CODE.get(t_in, _NA)
        sub[other][a:b] = _SUB_CODE.get(t_out, _NA)
        in_block[other][a:b] = t_out in BLOCK_PHASES
        if t_in not in ("set_play", "chaotic"):
            code[owner][a:b] = _MOMENT_CODE["off_org"]
            code[other][a:b] = _MOMENT_CODE["def_org"]

    # --- 2. transitions
    ref = reorganisation_reference(shape, in_block)
    changes = possession_changes(phases, home_team_id)
    hold = max(int(round(REORG_HOLD_S * FRAME_RATE_HZ)), 1)
    cap_frames = int(round(MAX_TRANSITION_S * FRAME_RATE_HZ))
    blackouts = np.flatnonzero(np.diff(frames) != 1) + 1  # index of the 1st frame after each camera blackout
    events = []
    for ev in changes.itertuples(index=False):
        i_duel = int(np.searchsorted(frames, ev.frame, side="left"))
        i0 = int(np.searchsorted(frames, ev.loss_frame, side="left"))
        for t in TEAMS:  # the initial chaotic contest: nobody has the ball yet
            code[t][i_duel:i0] = _MOMENT_CODE[CONTESTED]
        in_blackout = i0 >= nf or frames[i0] - ev.loss_frame > MAX_PHASE_GAP_FRAMES  # the effective loss falls without tracking
        end, reason = i0, "blackout"
        if not in_blackout:
            b = int(np.searchsorted(blackouts, i0, side="right"))
            stops = {
                "chain_end": int(np.searchsorted(frames, ev.chain_end, side="left")),
                "blackout": int(blackouts[b]) if b < len(blackouts) else nf,  # the transition does not cross a blackout
            }
            if fixed_window_s is None:
                stops["cap"] = int(np.searchsorted(frames, ev.loss_frame + cap_frames, side="left"))
            stop = min(stops.values())
            reason = next(k for k, v in stops.items() if v == stop)
            if fixed_window_s is not None:
                end = min(int(np.searchsorted(frames, ev.loss_frame + round(fixed_window_s * FRAME_RATE_HZ), side="left")), stop)
                reason = "fixed" if end < stop else reason
            else:
                start = min(i0, stop)  # the contest is already behind: the reorganisation is searched from the effective loss
                limits = ref[ref["team"] == ev.loser].sort_values("third")
                third = _third(shape[f"ball_x_{ev.loser}"].to_numpy()[start:stop])
                ok = (shape[f"n_behind_{ev.loser}"].to_numpy()[start:stop] >= limits["nb_min"].to_numpy()[third]) & (
                    shape[f"length_{ev.loser}"].to_numpy()[start:stop] <= limits["len_max"].to_numpy()[third]
                )
                hit = _first_sustained(ok, frames[start:stop], hold)
                end, reason = (start + hit, "reorganised") if hit >= 0 else (stop, reason)
            if end > i0:
                code[ev.loser][i0:end] = _MOMENT_CODE["def_trans"]
                code[ev.winner][i0:end] = _MOMENT_CODE["off_trans"]
        events.append(
            {
                "match_id": match_id, "frame": ev.loss_frame, "duel_frame": ev.frame, "period": ev.period, "winner": ev.winner,
                "loser": ev.loser, "new_phase_type": ev.new_phase_type, "n_frames": max(end - i0, 0),
                "duration_s": max(end - i0, 0) / FRAME_RATE_HZ,
                "end_reason": reason, "after_set_play": ev.after_set_play,
            }
        )  # fmt: skip
    for t in TEAMS:  # frames without a phase (gaps of 1-5 frames inside a chain) have no moment
        code[t][sub[t] == _NA] = _NA

    # --- 3. output tables
    frame_table = pd.DataFrame({"frame": frames, "period": period_of})
    for t in TEAMS:
        frame_table[f"{t}_moment"] = _to_category(code[t], MOMENT_VALUES)
        frame_table[f"{t}_sub_phase"] = _to_category(sub[t], SUB_PHASES)
    transitions = pd.DataFrame(events, columns=[
        "match_id", "frame", "duel_frame", "period", "winner", "loser", "new_phase_type", "n_frames", "duration_s", "end_reason",
        "after_set_play",
    ])  # fmt: skip
    reference = ref.assign(match_id=match_id)
    return MomentResult(frame_table, _intervals(match_id, frames, period_of, code), transitions, reference)


def _to_category(codes: np.ndarray, names: tuple[str, ...]) -> pd.Categorical:
    return pd.Categorical.from_codes(codes, categories=list(names))


# WHAT IT DOES: turns the per-frame codes into continuous intervals (one per team and moment).
# NOTE: an interval breaks when the moment changes, the period changes or frames are missing (camera blackout).
# `end_frame` is the LAST frame of the interval (inclusive); `duration_s` = number of frames / 10.
def _intervals(match_id: int, frames: np.ndarray, period: np.ndarray, code: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for team in TEAMS:
        c = code[team]
        brk = np.r_[True, (c[1:] != c[:-1]) | (period[1:] != period[:-1]) | (np.diff(frames) != 1)]
        starts = np.flatnonzero(brk)
        ends = np.r_[starts[1:], len(c)] - 1
        for s, e in zip(starts, ends):
            if c[s] == _NA:
                continue
            rows.append(
                {
                    "match_id": match_id, "team": team, "moment": MOMENT_VALUES[c[s]], "period": int(period[s]),
                    "start_frame": int(frames[s]), "end_frame": int(frames[e]), "n_frames": int(e - s + 1),
                    "duration_s": (e - s + 1) / FRAME_RATE_HZ,
                }
            )  # fmt: skip
    out = pd.DataFrame(rows, columns=["match_id", "team", "moment", "period", "start_frame", "end_frame", "n_frames", "duration_s"])
    out["moment"] = pd.Categorical(out["moment"], categories=list(MOMENT_VALUES))
    out["team"] = pd.Categorical(out["team"], categories=list(TEAMS))
    return out.sort_values(["period", "start_frame", "team"], kind="stable").reset_index(drop=True)


# WHAT IT DOES: adds `moment` and `sub_phase` to each player-frame row, according to the player's team.
# INPUT -> OUTPUT: player-frame table + MomentResult -> copy with the two columns (categorical, empty without a moment).
def attach_moments(df: pd.DataFrame, result: MomentResult) -> pd.DataFrame:
    fr = result.frames
    pos = np.searchsorted(fr["frame"].to_numpy(), df["frame"].to_numpy())
    is_home = (df["team"].astype(str) == "home").to_numpy()
    out = df.copy()
    for name, cats in (("moment", MOMENT_VALUES), ("sub_phase", SUB_PHASES)):
        home = fr[f"home_{name}"].cat.codes.to_numpy()[pos]
        away = fr[f"away_{name}"].cat.codes.to_numpy()[pos]
        out[name] = _to_category(np.where(is_home, home, away).astype(np.int8), cats)
    return out

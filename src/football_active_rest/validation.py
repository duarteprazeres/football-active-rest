"""Phase 5, H1 and Block A: does the VR tell rests from movement? And does the outcome of the rests order by VR?

NOTE: everything here was written from the pre-registered rules, registered BEFORE there were any numbers. Nothing is
adjusted after seeing the result. The VR is the frozen one. Tracking convention: origin at the centre, metres,
the home team always attacks towards +x. «Team perspective» = multiply x and y by +1 (home) or -1 (away).

Blocks: (1) score state and ball third/corridor; (2) inference (Holm, bootstrap p-value); (3) H1; (4) rest outcomes;
(5) H3/H4 models with match bootstrap; (6) placebos; (7) T4 diagnostic.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SEED = 20261203
N_BOOT = 2000
N_BOOT_H1 = 10000
MOMENTS4 = ("off_org", "def_org", "off_trans", "def_trans")
ATTACKING = frozenset({"off_org", "off_trans"})
EXPECTED_SIGN = {"off_org": +1, "off_trans": +1, "def_org": -1, "def_trans": -1}  # high - low VR
POSITIONS = ("centre_back", "full_back", "defensive_midfielder", "central_midfielder", "winger", "centre_forward")
LINE_OF = {
    "centre_back": "defenders", "full_back": "defenders", "defensive_midfielder": "midfielders", "central_midfielder": "midfielders",
    "winger": "forwards", "centre_forward": "forwards",
}  # fmt: skip
THIRD_EDGES_M = (-17.5, 17.5)
CENTRAL_HALF_WIDTH_M = 34.0 / 3.0  # central corridor: |y| <= 11.33 m
WINDOW_FRAMES = 100  # 10 s
PLACEBO_GAP_FRAMES = 600  # 60 s
REST_MIN_FRAMES = 30  # 3 s at low speed
HOME, AWAY = 1, 2


# ---------------------------------------------------------------------------------------------------------------------
# 1. Score state, ball third and corridor
# ---------------------------------------------------------------------------------------------------------------------

# WHAT IT DOES: ball third (0 = defensive, 1 = middle, 2 = attacking) from the team perspective; -1 with no ball.
# INPUT -> OUTPUT: ball x and team sign (+1 home, -1 away) -> integers.
def ball_third(ball_x, own_sign) -> np.ndarray:
    bx = np.asarray(ball_x, float) * np.asarray(own_sign, float)
    return np.where(np.isfinite(bx), np.digitize(bx, THIRD_EDGES_M), -1).astype(int)


# WHAT IT DOES: ball corridor: 0 = central (|y| <= 11.33 m), 1 = wide; -1 with no ball. Symmetric in y, does not depend on the team.
def ball_corridor(ball_y) -> np.ndarray:
    by = np.asarray(ball_y, float)
    return np.where(np.isfinite(by), (np.abs(by) > CENTRAL_HALF_WIDTH_M).astype(int), -1)


# WHAT IT DOES: score state (-1 losing, 0 level, +1 winning) from the perspective of the player's team, at the given frame.
# HOW: last dynamic event with `frame_end` <= frame (never looks after); with equal `frame_end`, the one with the highest total goals
#   (and, if tied, the last in the given order). The event score is from the perspective of the
#   event team; it is inverted when that team is not the player's. Before the first event: 0-0 (level); after
#   half-time the last event of the 1st half naturally gives the score at the end of the previous half.
# INPUT -> OUTPUT: events (frame_end, team_id, team_score, opponent_team_score), player frames and team_id -> integers.
def result_state(events: pd.DataFrame, frame, team_id) -> np.ndarray:
    ev = events[["frame_end", "team_id", "team_score", "opponent_team_score"]].dropna()
    # deterministic tie-break with equal frame_end: the event with the most total goals wins and, after that, the last in the given order
    ev = ev.assign(_goals=ev["team_score"].astype(float) + ev["opponent_team_score"].astype(float)).sort_values(["frame_end", "_goals"], kind="stable")
    frame = np.asarray(frame, np.int64)
    team_id = np.asarray(team_id, np.int64)
    if ev.empty:
        return np.zeros(len(frame), dtype=int)
    fe = ev["frame_end"].to_numpy(np.int64)
    diff = np.sign(ev["team_score"].to_numpy(float) - ev["opponent_team_score"].to_numpy(float)).astype(int)
    ev_team = ev["team_id"].to_numpy(np.int64)
    idx = np.searchsorted(fe, frame, side="right") - 1
    safe = np.maximum(idx, 0)
    state = np.where(ev_team[safe] == team_id, diff[safe], -diff[safe])
    return np.where(idx >= 0, state, 0).astype(int)


# WHAT IT DOES: quarter-hour label (per half; stoppage time stays in the last quarter): «p1q0» ... «p2q3».
def quarter_label(period, frame, period_first: dict[int, int]) -> np.ndarray:
    period = np.asarray(period, int)
    first = np.array([period_first.get(int(p), 0) for p in period], float)
    minutes = (np.asarray(frame, float) - first) / 600.0
    q = np.clip(np.floor(minutes / 15.0), 0, 3).astype(int)
    return np.array([f"p{p}q{k}" for p, k in zip(period, q)], dtype=object)


# ---------------------------------------------------------------------------------------------------------------------
# 2. Inference
# ---------------------------------------------------------------------------------------------------------------------

# WHAT IT DOES: Holm adjustment (step-down): adjusted p-value, monotone and capped at 1. NaN counts as 1.
def holm(p) -> np.ndarray:
    p = np.where(np.isfinite(np.asarray(p, float)), np.asarray(p, float), 1.0)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


# WHAT IT DOES: two-sided bootstrap p-value: min(1, 2 (1 + #replicates on the other side of 0) / (B + 1)), with B = valid replicates.
#   Estimate exactly 0: there is no «other side», p = 1.
def boot_p(estimate: float, boot) -> float:
    boot = np.asarray(boot, float)
    boot = boot[np.isfinite(boot)]
    if len(boot) == 0 or not np.isfinite(estimate):
        return float("nan")
    if estimate == 0:
        return 1.0
    other = int((boot <= 0).sum()) if estimate > 0 else int((boot >= 0).sum())
    return float(min(1.0, 2.0 * (1 + other) / (len(boot) + 1)))


def _ci(boot) -> tuple[float, float]:
    boot = np.asarray(boot, float)
    boot = boot[np.isfinite(boot)]
    if len(boot) == 0:
        return float("nan"), float("nan")
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(lo), float(hi)


# WHAT IT DOES: resampling counts of whole matches (B x G), with the universe of matches fixed. All estimates that
#   share the same design use the same replicates (needed for the difference real - placebo).
def boot_counts(n_games: int, n_boot: int, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_games, (n_boot, n_games))
    counts = np.zeros((n_boot, n_games))
    np.add.at(counts, (np.repeat(np.arange(n_boot), n_games), draws.ravel()), 1.0)
    return counts


# ---------------------------------------------------------------------------------------------------------------------
# 3. H1: paired rest - movement contrast per position x moment cell
# ---------------------------------------------------------------------------------------------------------------------

STRATUM_KEYS = ["match_id", "player_id", "moment", "third", "position_group"]


# WHAT IT DOES: strata player x match x moment x ball third (x position, so each stratum has a single cell) with rest AND
#   movement: difference of the VR means and weight = harmonic mean of the counts.
# INPUT -> OUTPUT: rest and movement frames (match_id, player_id, moment, third, position_group, VR) -> strata.
def h1_strata(rest: pd.DataFrame, move: pd.DataFrame) -> pd.DataFrame:
    def summarise(d: pd.DataFrame, suffix: str) -> pd.DataFrame:
        d = d.loc[d["VR"].notna() & (d["third"] >= 0)].copy()
        for k in ("moment", "position_group"):
            d[k] = d[k].astype(str)
        g = d.groupby(STRATUM_KEYS, observed=True)["VR"].agg(["mean", "size"])
        return g.rename(columns={"mean": f"mean_{suffix}", "size": f"n_{suffix}"})

    both = summarise(rest, "rest").join(summarise(move, "move"), how="inner").reset_index()
    both["d"] = both["mean_rest"] - both["mean_move"]
    both["w"] = 2.0 * both["n_rest"] * both["n_move"] / (both["n_rest"] + both["n_move"])
    return both


# WHAT IT DOES: the 24 position x moment cells: estimate (weighted mean of the stratum differences), percentile CI and p-value
#   by whole-match bootstrap, Holm over the 24 and the criterion |difference| >= threshold.
# HOW: per-match sums of w d and w; each replicate adds them with the drawn multiplicities. Replicates with no strata in the cell
#   leave that cell and are counted; a cell with < `min_valid` valid replicates is not tested (counts as p = 1 in Holm).
# INPUT -> OUTPUT: strata from `h1_strata` and the matches of the universe -> table with one row per cell.
def h1_cells(strata: pd.DataFrame, matches, n_boot: int = N_BOOT_H1, seed: int = SEED, min_valid: float = 0.95, threshold: float = 0.1) -> pd.DataFrame:
    games = np.asarray(sorted(matches))
    cells = [(pos, mom) for pos in POSITIONS for mom in MOMENTS4]
    cell_of = {c: i for i, c in enumerate(cells)}
    num = np.zeros((len(cells), len(games)))
    den = np.zeros_like(num)
    n_str = np.zeros(len(cells), int)
    n_rest = np.zeros(len(cells), int)
    n_move = np.zeros(len(cells), int)
    gi = {int(g): i for i, g in enumerate(games)}
    for r in strata.itertuples(index=False):
        c = cell_of.get((str(r.position_group), str(r.moment)))
        if c is None:
            continue
        g = gi[int(r.match_id)]
        num[c, g] += r.w * r.d
        den[c, g] += r.w
        n_str[c] += 1
        n_rest[c] += int(r.n_rest)
        n_move[c] += int(r.n_move)
    total = den.sum(1)
    est = np.where(total > 0, num.sum(1) / np.where(total > 0, total, 1.0), np.nan)
    counts = boot_counts(len(games), n_boot, seed)
    bn, bd = counts @ num.T, counts @ den.T
    boot = np.where(bd > 0, bn / np.where(bd > 0, bd, 1.0), np.nan)
    valid = np.isfinite(boot).mean(0)
    rows = []
    for i, (pos, mom) in enumerate(cells):
        tested = bool(np.isfinite(est[i]) and valid[i] >= min_valid)
        lo, hi = _ci(boot[:, i]) if tested else (np.nan, np.nan)
        rows.append({
            "position_group": pos, "moment": mom, "estimate": est[i], "ci_low": lo, "ci_high": hi, "valid_replicas": valid[i],
            "n_strata": int(n_str[i]), "n_rest_frames": int(n_rest[i]), "n_move_frames": int(n_move[i]),
            "n_games": int((den[i] > 0).sum()), "tested": tested, "p_raw": boot_p(est[i], boot[:, i]) if tested else np.nan,
        })  # fmt: skip
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(np.where(out["tested"], out["p_raw"], 1.0))
    out["passes"] = out["tested"] & (out["p_holm"] < 0.05) & (out["estimate"].abs() >= threshold)
    return out


# WHAT IT DOES: H1 verdict: confirmed if any cell meets (Holm p < 0.05 and |difference| >= 0.1); otherwise refuted.
def h1_verdict(cells: pd.DataFrame) -> str:
    return "confirmed" if bool(cells["passes"].any()) else "refuted"


# ---------------------------------------------------------------------------------------------------------------------
# 4. Series of a match and rest outcomes
# ---------------------------------------------------------------------------------------------------------------------

@dataclass
class MatchSeries:
    """Per-frame series of a match: period, possession (1 home, 2 away, 0 nobody), ball and ball xT in each perspective."""

    period: np.ndarray
    poss: np.ndarray
    bx: np.ndarray
    by: np.ndarray
    xt: np.ndarray  # (2, n): ball xT from the home (0) and away (1) perspective, with no possession mask
    period_first: dict[int, int]


# INPUT -> OUTPUT: per-frame table (frame, period, ball_x, ball_y, possession_team) and the xT surface -> MatchSeries.
def match_series(ball: pd.DataFrame, xt) -> MatchSeries:
    b = ball.drop_duplicates("frame").sort_values("frame")
    n = int(b["frame"].max()) + 1
    idx = b["frame"].to_numpy(np.int64)
    period = np.full(n, -1, np.int8)
    poss = np.zeros(n, np.int8)
    bx, by = np.full(n, np.nan), np.full(n, np.nan)
    period[idx] = b["period"].to_numpy()
    code = b["possession_team"].astype(object).map({"home": HOME, "away": AWAY}).fillna(0).to_numpy(np.int8)
    poss[idx] = code
    bx[idx] = b["ball_x"].to_numpy(float)
    by[idx] = b["ball_y"].to_numpy(float)
    ok = np.isfinite(bx) & np.isfinite(by)
    surface = np.full((2, n), np.nan)
    surface[0, ok] = np.asarray(xt.value(bx[ok], by[ok]))
    surface[1, ok] = np.asarray(xt.value(-bx[ok], -by[ok]))
    first = {int(p): int(f) for p, f in b.groupby("period")["frame"].min().items()}
    return MatchSeries(period, poss, bx, by, surface, first)


# WHAT IT DOES: outcome in a window of frames [a, b) of the same period: maximum ball xT, only in the frames where the team
#   `seen` (1 home, 2 away) has the ball; outside those possessions the contribution is 0. Fixed window: never excluded for ending early.
# INPUT -> OUTPUT: series, team seen, limits and period -> (maximum xT, number of frames with the team in possession in the window).
def window_outcome(s: MatchSeries, seen: int, a: int, b: int, period: int) -> tuple[float, int]:
    a, b = max(int(a), 0), min(int(b), len(s.period))
    if b <= a:
        return 0.0, 0
    sl = slice(a, b)
    mask = (s.period[sl] == period) & (s.poss[sl] == seen)
    values = s.xt[seen - 1, sl][mask]
    values = values[np.isfinite(values)]
    return (max(0.0, float(values.max())) if len(values) else 0.0), int(mask.sum())


# WHAT IT DOES: secondary outcomes (descriptive) of window [a, b): entry into the last third of team `seen` with the ball and
#   turnover to the other side after team `seen` had the ball in the window.
def window_secondary(s: MatchSeries, seen: int, a: int, b: int, period: int) -> tuple[bool, bool]:
    a, b = max(int(a), 0), min(int(b), len(s.period))
    if b <= a:
        return False, False
    sl = slice(a, b)
    same = s.period[sl] == period
    poss = np.where(same, s.poss[sl], 0)
    sign = 1.0 if seen == HOME else -1.0
    in_third = (poss == seen) & (sign * s.bx[sl] > THIRD_EDGES_M[1])
    mine = np.flatnonzero(poss == seen)
    other = AWAY if seen == HOME else HOME
    loss = bool(len(mine) and (poss[mine[0] :] == other).any())
    return bool(in_third.any()), loss


# WHAT IT DOES: adds to each rest the outcomes and the covariates read at the start frame (I) and at the end (F).
#   y = outcome of the 10 s after the end; y_prior = that of the 10 s before the start (placebo 3), both for the attack of the player's
#   team (attacking moments) or of the opponent (defensive). xt_s/xt_e = ball xT at the start/end from the same perspective.
# INPUT -> OUTPUT: rests (match_id, team, period, start, end, moment_onset) and the match series -> rests with new columns.
def rest_outcomes(rests: pd.DataFrame, s: MatchSeries) -> pd.DataFrame:
    cols: dict[str, list] = {k: [] for k in ("seen", "y", "y_poss_frames", "y_prior", "final_third", "loss_in_play", "xt_s", "xt_e", "third_s", "third_e", "corr_s", "corr_e")}
    for r in rests.itertuples(index=False):
        own = HOME if str(r.team) == "home" else AWAY
        seen = own if r.moment_onset in ATTACKING else (AWAY if own == HOME else HOME)
        period = int(r.period)
        y, k = window_outcome(s, seen, r.end + 1, r.end + 1 + WINDOW_FRAMES, period)
        y_prior, _ = window_outcome(s, seen, r.start - WINDOW_FRAMES, r.start, period)
        third_entry, loss = window_secondary(s, seen, r.end + 1, r.end + 1 + WINDOW_FRAMES, period)
        sign = 1.0 if own == HOME else -1.0
        f0, f1 = int(r.start), int(r.end)
        in_range = (0 <= f0 < len(s.bx)) and (0 <= f1 < len(s.bx))
        bx0, by0 = (s.bx[f0], s.by[f0]) if in_range else (np.nan, np.nan)
        bx1, by1 = (s.bx[f1], s.by[f1]) if in_range else (np.nan, np.nan)
        for name, value in (
            ("seen", seen), ("y", y), ("y_poss_frames", k), ("y_prior", y_prior), ("final_third", third_entry), ("loss_in_play", loss),
            ("xt_s", s.xt[seen - 1, f0] if in_range else np.nan), ("xt_e", s.xt[seen - 1, f1] if in_range else np.nan),
            ("third_s", int(ball_third(bx0, sign))), ("third_e", int(ball_third(bx1, sign))),
            ("corr_s", int(ball_corridor(by0))), ("corr_e", int(ball_corridor(by1))),
        ):  # fmt: skip
            cols[name].append(value)
    return pd.concat([rests.reset_index(drop=True), pd.DataFrame(cols)], axis=1)


# ---------------------------------------------------------------------------------------------------------------------
# 5. Teammates at rest: causal covariate and choice of the «teammate» placebo
# ---------------------------------------------------------------------------------------------------------------------

# WHAT IT DOES: which rest each scored frame belongs to (last rest of the same player that started before and has not ended yet).
def _assign_rest(scored: pd.DataFrame, rests: pd.DataFrame) -> pd.DataFrame:
    left = scored[["match_id", "player_id", "frame", "VR"]].astype({"match_id": "int64", "player_id": "int64", "frame": "int64"}).sort_values("frame")
    right = rests[["match_id", "player_id", "start", "end"]].astype("int64").sort_values("start")
    joined = pd.merge_asof(left, right, left_on="frame", right_on="start", by=["match_id", "player_id"])
    return joined.loc[joined["frame"] <= joined["end"]].reset_index(drop=True)


# WHAT IT DOES: the first scored frame of each rest whose moment is that of the start, if it falls within the first `max_lag` frames
#   (the rest is scored at 2 fps; 4 frames = the first possible «slot»). Returns the requested columns at that frame.
# WHY: to read T4 «at the start frame» without looking at the rest of the rest.
# INPUT -> OUTPUT: rests (match_id, player_id, start, end, moment_onset), scored frames (match_id, player_id, frame,
#   moment, VR and `columns`) -> one row per rest with `onset_frame` and `columns` (rests with no eligible frame do not appear).
def first_scored_frame(rests: pd.DataFrame, scored: pd.DataFrame, columns: list[str], max_lag: int = 4) -> pd.DataFrame:
    base = rests[["match_id", "player_id", "start", "end", "moment_onset"]].astype({"match_id": "int64", "player_id": "int64", "start": "int64", "end": "int64"})
    left = scored[["match_id", "player_id", "frame", "moment", *columns]].astype({"match_id": "int64", "player_id": "int64", "frame": "int64"}).sort_values("frame")
    joined = pd.merge_asof(left, base.sort_values("start"), left_on="frame", right_on="start", by=["match_id", "player_id"])
    joined = joined.loc[(joined["frame"] <= joined["end"]) & (joined["moment"].astype(str) == joined["moment_onset"].astype(str)) & (joined["frame"] - joined["start"] <= max_lag)]
    first = joined.sort_values("frame").groupby(["match_id", "player_id", "start"], as_index=False).first()
    return first.rename(columns={"frame": "onset_frame"})[["match_id", "player_id", "start", "onset_frame", *columns]]


# WHAT IT DOES: who is «at rest» at frame `f` (>= 3 s at low speed ALREADY elapsed at `f`, and still at rest at `f`):
#   start <= f - 29 and end >= f. Only depends on data up to `f`.
def resting_at(start, end, f) -> np.ndarray:
    return (np.asarray(start) <= np.asarray(f) - (REST_MIN_FRAMES - 1)) & (np.asarray(end) >= np.asarray(f))


# WHAT IT DOES: mean VR of the teammates at rest at the reference frame (start or end of the rest), using only the scored frames
#   of each teammate up to that frame (causal). Mean, across teammates, of the VR mean of each one. No teammates: 0 and indicator 1.
# INPUT -> OUTPUT: all rests (match_id, team, player_id, start, end), scored frames and `ref` ("start"|"end") ->
#   (mate_vr, mate_none) aligned with `targets`.
def mate_vr(targets: pd.DataFrame, all_rests: pd.DataFrame, scored: pd.DataFrame, ref: str = "start") -> tuple[np.ndarray, np.ndarray]:
    assigned = _assign_rest(scored.loc[scored["VR"].notna()], all_rests)
    assigned = assigned.sort_values(["match_id", "player_id", "start", "frame"])
    keys = assigned[["match_id", "player_id", "start"]].to_numpy(np.int64)
    frames, values = assigned["frame"].to_numpy(np.int64), assigned["VR"].to_numpy(float)
    cut = np.flatnonzero(np.r_[True, (keys[1:] != keys[:-1]).any(axis=1), True]) if len(keys) else np.array([0])
    per_rest = {}
    for a, b in zip(cut[:-1], cut[1:]):
        per_rest[tuple(int(v) for v in keys[a])] = (frames[a:b], np.cumsum(values[a:b]))
    out = np.zeros(len(targets))
    none = np.ones(len(targets))
    pool = {k: g.reset_index(drop=True) for k, g in all_rests.groupby(["match_id", "team"], sort=False)}
    for i, r in enumerate(targets.itertuples(index=False)):
        f = int(r.start) if ref == "start" else int(r.end)
        cand = pool.get((r.match_id, r.team))
        if cand is None:
            continue
        sel = cand.loc[(cand["player_id"] != r.player_id) & resting_at(cand["start"], cand["end"], f)]
        means = []
        for c in sel.itertuples(index=False):
            frames_cum = per_rest.get((int(c.match_id), int(c.player_id), int(c.start)))
            if frames_cum is None:
                continue
            k = int(np.searchsorted(frames_cum[0], f, side="right"))
            if k > 0:
                means.append(frames_cum[1][k - 1] / k)
        if means:
            out[i], none[i] = float(np.mean(means)), 0.0
    return out, none


# WHAT IT DOES: picks, for each rest, a random teammate of the same line (defenders, midfielders, forwards) at rest at the start
#   frame and (by default) with the same start moment, so the teammate VR is on the same scale. Choice only with data of that frame: the candidate set uses `resting_at`
#   (without looking at VR or anything later); the seed is single and the draws are made in the order (match_id, player_id, start).
# OUTPUT: position, in `all_rests`, of the teammate rest (-1 if there is no candidate). If the teammate has no VR, the caller excludes and counts.
def pick_colleagues(targets: pd.DataFrame, all_rests: pd.DataFrame, seed: int = SEED, same_moment: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    order = targets.sort_values(["match_id", "player_id", "start"], kind="stable").index
    pool = {}
    for k, g in all_rests.assign(_pos=np.arange(len(all_rests))).groupby(["match_id", "team"], sort=False):
        pool[k] = (
            g["player_id"].to_numpy(np.int64), g["start"].to_numpy(np.int64), g["end"].to_numpy(np.int64),
            g["position_group"].astype(str).map(LINE_OF).to_numpy(object), g["moment_onset"].astype(str).to_numpy(object), g["_pos"].to_numpy(),
        )  # fmt: skip
    chosen = pd.Series(-1, index=targets.index)
    for ix in order:
        r = targets.loc[ix]
        u = rng.random()
        cand = pool.get((r["match_id"], r["team"]))
        if cand is None:
            continue
        player, start, end, line, moment, pos = cand
        ok = (player != r["player_id"]) & (line == LINE_OF.get(str(r["position_group"]))) & resting_at(start, end, int(r["start"]))
        if same_moment:
            ok &= moment == str(r["moment_onset"])
        if ok.any():
            idx = np.flatnonzero(ok)
            idx = idx[np.lexsort((start[idx], player[idx]))]
            chosen[ix] = int(pos[idx[min(int(u * len(idx)), len(idx) - 1)]])
    return chosen.to_numpy()


# WHAT IT DOES: temporal placebo: the VR of the same player, in the same start moment (by default), in the most recent rest whose start
#   is at least PLACEBO_GAP_FRAMES (60 s) BEFORE the start of this one. Only the past. NaN when there is none.
#   `same_moment=False` is the literal reading of the pre-registration (without requiring the same start moment; sensitivity).
# INPUT -> OUTPUT: rests with VR (match_id, player_id, moment_onset, start, vr) -> (placebo vr, start of the rest used).
def temporal_placebo(rests: pd.DataFrame, gap: int = PLACEBO_GAP_FRAMES, same_moment: bool = True) -> tuple[np.ndarray, np.ndarray]:
    vr = np.full(len(rests), np.nan)
    used = np.full(len(rests), np.nan)
    pos = pd.Series(np.arange(len(rests)), index=rests.index)
    keys = ["match_id", "player_id", "moment_onset"] if same_moment else ["match_id", "player_id"]
    for _, g in rests.assign(_pos=pos).groupby(keys, sort=False):
        g = g.sort_values("start")
        starts = g["start"].to_numpy(np.int64)
        values = g["vr"].to_numpy(float)
        k = np.searchsorted(starts, starts - gap, side="right") - 1  # last start <= start - gap
        ok = k >= 0
        p = g["_pos"].to_numpy()
        vr[p[ok]] = values[k[ok]]
        used[p[ok]] = starts[k[ok]]
    return vr, used


# ---------------------------------------------------------------------------------------------------------------------
# 6. H3/H4 models: least squares with fixed effects and match bootstrap
# ---------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Spec:
    """Which covariate columns the model reads (I = start of the rest, F = end) and which variants."""

    third: str = "third_s"
    corridor: str = "corr_s"
    xt: str | None = "xt_s"
    state: str = "state_s"
    mate: str = "mate_s"
    mate_none: str = "mate_none_s"
    subphase: str | None = None
    batch: bool = True


SPEC_I = Spec()
SPEC_I_NO_XT = Spec(xt=None)
SPEC_F = Spec(third="third_e", corridor="corr_e", xt="xt_e", state="state_e", mate="mate_e", mate_none="mate_none_e")
SPEC_I_SUBPHASE = Spec(subphase="subphase_s")


def _dummies(values) -> np.ndarray:
    d = pd.get_dummies(pd.Series(np.asarray(values)).astype(str), drop_first=True)
    return d.to_numpy(float)


# WHAT IT DOES: covariate block (fixed effects): ball third, corridor, xT (linear and quadratic), score state,
#   duration, quarter hour, position, batch, teammates VR (+ indicator). Numeric columns standardised; constants drop out.
def covariates(t: pd.DataFrame, spec: Spec) -> np.ndarray:
    parts = [_dummies(t[spec.third]), _dummies(t[spec.corridor]), _dummies(t[spec.state]), _dummies(t["quarter"]), _dummies(t["position_group"])]
    if spec.batch:
        parts.append(_dummies(t["batch"]))
    if spec.subphase:
        parts.append(_dummies(t[spec.subphase]))
    numeric = [t["duration"].to_numpy(float), t[spec.mate].to_numpy(float), t[spec.mate_none].to_numpy(float)]
    if spec.xt:
        x = t[spec.xt].to_numpy(float)
        numeric += [x, x**2]
    z = np.column_stack(numeric)
    sd = z.std(0)
    z = (z - z.mean(0)) / np.where(sd > 0, sd, 1.0)
    parts.append(z)
    x = np.column_stack([p for p in parts if p.shape[1]])
    return x[:, x.std(0) > 0]


# WHAT IT DOES: solves the least squares and the match-bootstrap replicates of L·beta.
# HOW: stores X'X and X'y per match; each replicate adds them with the drawn multiplicities. A small regularisation
#   (1e-9 times the mean trace) avoids failures when a category is missing in a replicate; the point estimate uses lstsq.
def _solve_boot(X: np.ndarray, y: np.ndarray, game_idx: np.ndarray, counts: np.ndarray, L: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    G, p = counts.shape[1], X.shape[1]
    xx, xy = np.zeros((G, p, p)), np.zeros((G, p))
    for g in np.unique(game_idx):
        m = game_idx == g
        xx[g], xy[g] = X[m].T @ X[m], X[m].T @ y[m]
    beta_hat = np.linalg.lstsq(X, y, rcond=None)[0]
    A = np.tensordot(counts, xx, axes=(1, 0))
    b = counts @ xy
    A = A + (1e-9 * np.trace(xx.sum(0)) / p) * np.eye(p)
    beta = np.linalg.solve(A, b[..., None])[..., 0]
    return L @ beta_hat, beta @ L.T


@dataclass
class Plan:
    """Universe of matches and the bootstrap replicates shared by all estimates of an analysis."""

    games: np.ndarray
    counts: np.ndarray

    @staticmethod
    def make(matches, n_boot: int = N_BOOT, seed: int = SEED) -> Plan:
        games = np.asarray(sorted(int(m) for m in matches))
        return Plan(games, boot_counts(len(games), n_boot, seed))

    def index(self, match_id) -> np.ndarray:
        return np.searchsorted(self.games, np.asarray(match_id, np.int64))


# WHAT IT DOES: fits the model of ONE subset of matches (batch A, batch B, leave one match out) with a Plan of its own for that subset,
#   so that each replicate resamples only the matches of the subset (with the 20-match Plan, outside matches would enter with weight and the
#   subset would no longer have a fixed number of matches per replicate).
def fit_moment_subset(t: pd.DataFrame, vr_col: str = "vr", y_col: str = "y", spec: Spec = SPEC_I, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    return fit_moment(t, Plan.make(t["match_id"].unique(), n_boot, seed), vr_col, y_col, spec)


# WHAT IT DOES: fits, in a moment, the contrast model (VR categories) and the trend model (VR percentile), each
#   with the covariates of the specification, and returns H3 (high - low), H4 (bottom decile - middle tercile) and the slope.
# HOW: VR cut points (10%, 33%, 67%) and percentiles computed ONCE on this sample and fixed across replicates. Reference = «rest of the
#   bottom tercile»; low = bottom decile and rest recombined by the count weights: H3 = b_high - w0 b_decile.
# INPUT -> OUTPUT: rests of ONE moment (vr_col, y_col, covariates, match_id) -> dictionary (+ replicates in `boot_*`).
def fit_moment(t: pd.DataFrame, plan: Plan, vr_col: str = "vr", y_col: str = "y", spec: Spec = SPEC_I) -> dict:
    vr = t[vr_col].to_numpy(float)
    cuts = np.quantile(vr, [0.1, 1 / 3, 2 / 3])
    cat = np.digitize(vr, cuts)
    pct = pd.Series(vr).rank(pct=True).to_numpy()
    y = t[y_col].to_numpy(float)
    cov = covariates(t, spec)
    n = len(t)
    game_idx = plan.index(t["match_id"])
    counts_cat = np.array([(cat == k).sum() for k in range(4)])
    w0 = counts_cat[0] / max(1, counts_cat[0] + counts_cat[1])
    Xc = np.column_stack([np.ones(n), cat == 0, cat == 2, cat == 3, cov]).astype(float)
    p = Xc.shape[1]
    L = np.zeros((2, p))
    L[0, 3], L[0, 1] = 1.0, -w0  # H3: high - low
    L[1, 1], L[1, 2] = 1.0, -1.0  # H4: bottom decile - middle
    est, boot = _solve_boot(Xc, y, game_idx, plan.counts, L)
    beta = np.linalg.lstsq(Xc, y, rcond=None)[0]
    e_low, e_mid, e_high = w0 * beta[1], beta[2], beta[3]
    Xt = np.column_stack([np.ones(n), pct, cov]).astype(float)
    Lt = np.zeros((1, Xt.shape[1]))
    Lt[0, 1] = 1.0
    est_t, boot_t = _solve_boot(Xt, y, game_idx, plan.counts, Lt)
    means = pd.Series(y).groupby(cat).mean()
    out = {"n": n, "games": int(len(np.unique(game_idx))), "cuts": cuts, "w0": float(w0), "n_by_category": counts_cat.tolist()}
    for key, i in (("h3", 0), ("h4", 1)):
        lo, hi = _ci(boot[:, i])
        out[key] = {"estimate": float(est[i]), "ci_low": lo, "ci_high": hi, "boot": boot[:, i]}
    lo, hi = _ci(boot_t[:, 0])
    out["slope"] = {"estimate": float(est_t[0]), "ci_low": lo, "ci_high": hi}
    out["monotone"] = bool(min(e_low, e_high) <= e_mid <= max(e_low, e_high))
    out["mean_y_by_category"] = [float(means.get(k, np.nan)) for k in range(4)]
    return out


def _side(lo: float, hi: float) -> int:
    """+1 if the CI lies entirely above 0, -1 if entirely below, 0 if it includes 0."""
    return 1 if lo > 0 else (-1 if hi < 0 else 0)


# WHAT IT DOES: per moment, what the pre-registered rule asks for: evaluable (null placebo 3), H3 (contrast + trend + monotonicity) and H4.
def moment_flags(moment: str, main: dict, placebo_prior: dict) -> dict:
    sign = EXPECTED_SIGN[moment]
    h3, h4, slope = main["h3"], main["h4"], main["slope"]
    evaluable = _side(placebo_prior["h3"]["ci_low"], placebo_prior["h3"]["ci_high"]) == 0
    side3 = _side(h3["ci_low"], h3["ci_high"])
    side_t = _side(slope["ci_low"], slope["ci_high"])
    side4 = _side(h4["ci_low"], h4["ci_high"])
    return {
        "moment": moment, "evaluable": bool(evaluable),
        "h3_expected": side3 == sign, "h3_opposite": side3 == -sign,
        "trend_expected": side_t == sign, "monotone": bool(main["monotone"]),
        "counts_h3": bool(evaluable and side3 == sign and side_t == sign and main["monotone"]),
        "h4_worse": side4 == -sign, "h4_opposite": side4 == sign, "h4_includes_zero": side4 == 0,
    }  # fmt: skip


# WHAT IT DOES: H3 verdict by the pre-registered rule. Inconclusive with < 2 evaluable moments; confirmed with >= 2 moments counting;
#   refuted if no evaluable moment has a significant contrast in the predicted sign or any has it in the opposite one; otherwise partial.
#   If confirmed and refuted held at the same time (conflict), returns «partial» and flags the conflict.
def verdict_h3(flags: list[dict]) -> tuple[str, bool]:
    ev = [f for f in flags if f["evaluable"]]
    if len(ev) < 2:
        return "inconclusive", False
    confirmed = sum(f["counts_h3"] for f in ev) >= 2
    refuted = (not any(f["h3_expected"] for f in ev)) or any(f["h3_opposite"] for f in ev)
    if confirmed and refuted:
        return "partial", True
    return ("confirmed" if confirmed else "refuted" if refuted else "partial"), False


# WHAT IT DOES: H4 verdict by the pre-registered rule: confirmed with >= 2 evaluable moments with the worse outcome and CI excluding 0; refuted
#   if the CI includes 0 in all evaluable ones or any is significant in the opposite sign; inconclusive with < 2 evaluable.
def verdict_h4(flags: list[dict]) -> tuple[str, bool]:
    ev = [f for f in flags if f["evaluable"]]
    if len(ev) < 2:
        return "inconclusive", False
    confirmed = sum(f["h4_worse"] for f in ev) >= 2
    refuted = all(f["h4_includes_zero"] for f in ev) or any(f["h4_opposite"] for f in ev)
    if confirmed and refuted:
        return "partial", True
    return ("confirmed" if confirmed else "refuted" if refuted else "partial"), False


# WHAT IT DOES: «teammate» placebo: the real one and the placebo on the SAME paired sample; returns the contrast of each and the difference
#   real - placebo with CI (same replicates). It passes if, in the predicted sign, the CI of the difference lies entirely on the predicted side.
def paired_placebo(t: pd.DataFrame, plan: Plan, moment: str, placebo_col: str = "vr_colleague", spec: Spec = SPEC_I) -> dict:
    real = fit_moment(t, plan, "vr", "y", spec)
    fake = fit_moment(t, plan, placebo_col, "y", spec)
    diff = real["h3"]["boot"] - fake["h3"]["boot"]
    est = real["h3"]["estimate"] - fake["h3"]["estimate"]
    lo, hi = _ci(diff)
    sign = EXPECTED_SIGN[moment]
    return {
        "n": real["n"], "real": real["h3"], "placebo": fake["h3"], "diff": {"estimate": float(est), "ci_low": lo, "ci_high": hi},
        "placebo_null": _side(fake["h3"]["ci_low"], fake["h3"]["ci_high"]) == 0, "passes": _side(lo, hi) == sign,
    }  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------------
# 7. T4 diagnostic: forced compensation
# ---------------------------------------------------------------------------------------------------------------------

class FrameIndex:
    """Player-frame rows sorted by frame, to fetch an interval of frames without scanning the table."""

    def __init__(self, df: pd.DataFrame):
        d = df.sort_values("frame", kind="stable")
        self.frame = d["frame"].to_numpy(np.int64)
        self.team = d["team"].astype(str).to_numpy()
        self.player = d["player_id"].to_numpy(np.int64)
        self.x = d["x"].to_numpy(float)
        self.y = d["y"].to_numpy(float)

    def rows(self, a: int, b: int) -> slice:
        return slice(int(np.searchsorted(self.frame, a, "left")), int(np.searchsorted(self.frame, b, "right")))


# WHAT IT DOES: counts the teammates who, sprinting in the `horizon` frames (5 s) after the start frame, enter a radius of
#   `radius` m of the position the player had at the start frame (they were more than `radius` m away at that frame).
# INPUT -> OUTPUT: index of all rows, index of the sprint rows, team, player and frame -> count (None with no position).
def sprint_entries(all_rows: FrameIndex, sprints: FrameIndex, team: str, player_id: int, f0: int, radius: float = 10.0, horizon: int = 50) -> int | None:
    s0 = all_rows.rows(f0, f0)
    same_team = all_rows.team[s0] == team
    me = same_team & (all_rows.player[s0] == player_id)
    if not me.any():
        return None
    px, py = all_rows.x[s0][me][0], all_rows.y[s0][me][0]
    if not (np.isfinite(px) and np.isfinite(py)):
        return None
    mates = same_team & (all_rows.player[s0] != player_id)
    dist0 = {int(p): float(np.hypot(x - px, y - py)) for p, x, y in zip(all_rows.player[s0][mates], all_rows.x[s0][mates], all_rows.y[s0][mates])}
    w = sprints.rows(f0 + 1, f0 + horizon)
    near = (sprints.team[w] == team) & (sprints.player[w] != player_id) & (np.hypot(sprints.x[w] - px, sprints.y[w] - py) <= radius)
    count = 0
    for p in np.unique(sprints.player[w][near]):
        if dist0.get(int(p), -1.0) > radius:
            count += 1
    return count


# WHAT IT DOES: permutation test of T4: contrast (mean count in the bottom tercile of T4) - (in the top), with the T4 values
#   permuted among the rests of the SAME play (so those who share the same sprints stay together). Plays with a single rest drop out.
# HOW: tercile cut points computed once (the permutation preserves the distribution). Two-sided and one-sided p-value (T > 0:
#   low T4 followed by more sprints) with (1 + #extreme) / (n_perm + 1).
# INPUT -> OUTPUT: T4, count and play id (`play`) per rest -> dictionary.
def t4_permutation(t4, count, play, n_perm: int = 2000, seed: int = SEED) -> dict:
    t4, count, play = np.asarray(t4, float), np.asarray(count, float), np.asarray(play)
    ok = np.isfinite(t4) & np.isfinite(count)
    t4, count, play = t4[ok], count[ok], play[ok]
    _, inverse, sizes = np.unique(play, return_inverse=True, return_counts=True)
    keep = sizes[inverse] >= 2
    n_dropped = int((~keep).sum())
    t4, count, inverse = t4[keep], count[keep], inverse[keep]
    order0 = np.argsort(inverse, kind="stable")
    t4, count, inverse = t4[order0], count[order0], inverse[order0]
    cuts = np.quantile(t4, [1 / 3, 2 / 3])

    def stat(values: np.ndarray) -> float:
        tercile = np.digitize(values, cuts)
        low, high = tercile == 0, tercile == 2
        if not low.any() or not high.any():
            return float("nan")
        return float(count[low].mean() - count[high].mean())

    observed = stat(t4)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        perm = np.lexsort((rng.random(len(t4)), inverse))  # shuffles within each play; the blocks keep their positions
        null[i] = stat(t4[perm])
    finite = null[np.isfinite(null)]
    p_two = (1 + int((np.abs(finite) >= abs(observed)).sum())) / (len(finite) + 1)
    p_one = (1 + int((finite >= observed).sum())) / (len(finite) + 1)
    return {
        "n": int(len(t4)), "n_plays": int(len(np.unique(inverse))), "n_dropped_single": n_dropped, "observed": observed,
        "p_two_sided": float(p_two), "p_one_sided": float(p_one), "null_mean": float(finite.mean()), "cuts": cuts.tolist(),
        "mean_low": float(count[np.digitize(t4, cuts) == 0].mean()), "mean_high": float(count[np.digitize(t4, cuts) == 2].mean()),
    }  # fmt: skip

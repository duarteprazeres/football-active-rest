"""Phase 4: «well positioned» rest by position x moment, individual profile and team style.

DESIGN NOTE: everything here is a pure function over small tables. Real data only enters in `scripts/run_phase4.py`.
The rules (weights, strata, collapse, permutation, power, stability) were pre-registered BEFORE any number was computed.
Where the pre-registration does not decide, the most conservative option was chosen and it is listed under "Implementation decisions" in the report.

Class convention: 1 = «well positioned», 0 = «reposition», NaN = no verdict.
Strata convention (all read at the start frame of the rest, no future): ball third from the player's team perspective
(0 = defensive, 1 = middle, 2 = attacking), ball corridor (0 central, 1 wide), score state (0 losing, 1 level, 2 winning).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from football_active_rest.config import CONTEXT_CONF_MIN, CONTEXT_RADIUS_M, FRAME_RATE_HZ, MOMENTS, REORG_THIRD_EDGES_M

SEED = 20261203
N_BOOT = 2000
N_PERM = 2000
POWER_SIMS = 300
POWER_PERMS = 200
CORRIDOR_HALF_M = 11.33  # central if |y| <= this
IPW_L2 = 1.0
IPW_CLIP_Q = 0.99
FRAMES_PER_30MIN = 30 * 60 * FRAME_RATE_HZ
MIN_PLAYERS_CELL = 8
MAX_PLAYER_SHARE = 0.30
POSITIONS: tuple[str, ...] = (
    "centre_back", "full_back", "defensive_midfielder", "central_midfielder", "winger", "centre_forward",
)  # fmt: skip
GROUPS3: dict[str, str] = {
    "centre_back": "defenders", "full_back": "defenders", "defensive_midfielder": "midfielders", "central_midfielder": "midfielders",
    "winger": "forwards", "centre_forward": "forwards",
}  # fmt: skip
GROUP3_NAMES: tuple[str, ...] = ("defenders", "midfielders", "forwards")
CLS_GOOD, CLS_REP = "well_positioned", "reposition"
ATTACK_MOMENTS = ("off_org", "off_trans")
DEFENCE_MOMENTS = ("def_org", "def_trans")
# Strata: from the finest to the coarsest. The collapse drops the corridor first, then the score state; the third never goes.
_KEEP = (("third", "corr", "res"), ("third", "res"), ("third",))
_KEEP_SUB = (("third", "corr", "res", "sub"), ("third", "res", "sub"), ("third", "sub"), ("third",))


# ----------------------------------------------------------------------------------------------------------------------
# Exposure and context, frame by frame (only the start frame and the past)
# ----------------------------------------------------------------------------------------------------------------------


# WHAT IT DOES: `context_conf` of ALL frames of a match, with the same causal definition as the instances (instants._context_conf):
#   fraction of the other players within CONTEXT_RADIUS_M that the camera saw in that frame (1 if there are none).
# HOW: arranges the rows by frame into a (frames x players) matrix and computes the pairwise distances in blocks of frames.
# INPUT -> OUTPUT: frame, x, y, is_detected (one value per row) -> `context_conf` per row, in the same order.
def context_conf_frames(frame, x, y, seen, radius: float = CONTEXT_RADIUS_M, block: int = 2048) -> np.ndarray:
    frame = np.asarray(frame, np.int64)
    x, y, seen = np.asarray(x, float), np.asarray(y, float), np.asarray(seen, bool)
    n = len(frame)
    if n == 0:
        return np.zeros(0)
    order = np.argsort(frame, kind="stable")
    sorted_frames = frame[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_frames)) + 1]
    counts = np.diff(np.r_[starts, n])
    width, n_frames = int(counts.max()), len(starts)
    which = np.repeat(np.arange(n_frames), counts)
    rank = np.arange(n) - np.repeat(starts, counts)
    px = np.full((n_frames, width), np.nan)
    py = np.full((n_frames, width), np.nan)
    ps = np.zeros((n_frames, width), bool)
    pv = np.zeros((n_frames, width), bool)
    px[which, rank], py[which, rank], ps[which, rank], pv[which, rank] = x[order], y[order], seen[order], True
    diag = np.eye(width, dtype=bool)
    conf = np.ones((n_frames, width))
    for a in range(0, n_frames, block):
        sl = slice(a, a + block)
        dist = np.hypot(px[sl, :, None] - px[sl, None, :], py[sl, :, None] - py[sl, None, :])
        near = (dist <= radius) & pv[sl, :, None] & pv[sl, None, :] & ~diag
        n_near = near.sum(axis=2)
        n_seen = (near & ps[sl, None, :]).sum(axis=2)
        conf[sl] = np.where(n_near > 0, n_seen / np.maximum(n_near, 1), 1.0)
    out = np.empty(n)
    out[order] = conf[which, rank]
    return out


# WHAT IT DOES: the scoreline of a match as a timeline: (sorted frame_end, home minus away difference) for each event.
# WHY: `game_state_at` only uses events with `frame_end` <= start. Ties in frame_end are ordered by total goals,
#   so the last of a tie is the most recent. The event score is from the perspective of the event team (`team_id`).
# INPUT -> OUTPUT: events (frame_end, team_id, team_score, opponent_team_score), home team id -> (frame_end, home_diff).
def score_timeline(events: pd.DataFrame, home_team_id: int) -> tuple[np.ndarray, np.ndarray]:
    e = events[["frame_end", "team_id", "team_score", "opponent_team_score"]].dropna()
    own = e["team_score"].to_numpy(float)
    other = e["opponent_team_score"].to_numpy(float)
    is_home = e["team_id"].to_numpy() == home_team_id
    diff = np.where(is_home, own - other, other - own)
    total = own + other
    order = np.lexsort((total, e["frame_end"].to_numpy(float)))
    return e["frame_end"].to_numpy(np.int64)[order], diff[order]


# WHAT IT DOES: score state (+1 winning, 0 level, -1 losing) from the player's team perspective, using only events
#   whose `frame_end` <= start frame. Before the first event it is 0-0. As the frame counts from the start of the match, before the
#   first event of the 2nd half it holds the score at the end of the 1st.
# INPUT -> OUTPUT: start frames, whether the player is home, timeline -> integers in {-1, 0, +1}.
def game_state_at(start_frame, is_home, timeline_frame, timeline_diff) -> np.ndarray:
    start = np.asarray(start_frame, np.int64)
    if len(timeline_frame) == 0:
        return np.zeros(len(start), int)
    pos = np.searchsorted(np.asarray(timeline_frame, np.int64), start, side="right") - 1
    diff = np.where(pos >= 0, np.asarray(timeline_diff, float)[np.maximum(pos, 0)], 0.0)
    return (np.sign(diff) * np.where(np.asarray(is_home, bool), 1.0, -1.0)).astype(int)


# WHAT IT DOES: ball third (0 defensive, 1 middle, 2 attacking) from the team perspective; home attacks +x, away -x.
def ball_third(ball_x, is_home) -> np.ndarray:
    own = np.where(np.asarray(is_home, bool), 1.0, -1.0)
    return np.digitize(own * np.asarray(ball_x, float), REORG_THIRD_EDGES_M)


def corridor(y) -> np.ndarray:
    return (np.abs(np.asarray(y, float)) > CORRIDOR_HALF_M).astype(int)


# WHAT IT DOES: the context variables of a start frame (and ONLY that frame), per player.
# INPUT -> OUTPUT: aligned arrays (frame, x, y, ball_x, ball_y, is_home) and the score timeline -> DataFrame.
def anchor_context(frame, x, y, ball_x, ball_y, is_home, timeline_frame, timeline_diff) -> pd.DataFrame:
    x, y, bx, by = (np.asarray(v, float) for v in (x, y, ball_x, ball_y))
    return pd.DataFrame({
        "third": ball_third(bx, is_home), "ball_corr": corridor(by), "player_corr": corridor(y),
        "ball_dist": np.hypot(bx - x, by - y), "res": game_state_at(frame, is_home, timeline_frame, timeline_diff) + 1,
    })  # fmt: skip


# WHAT IT DOES: frames that count as exposure (and as a valid start of a rest): outfield player WITH tracking (detected position,
#   not extrapolated), in one of the 4 moments, not on the ball and with `context_conf` >= CONTEXT_CONF_MIN.
def eligible_mask(moment, on_ball, context_conf, position_group, detected=None) -> np.ndarray:
    in_moment = pd.Series(moment).isin(MOMENTS).to_numpy()
    ok_pos = pd.Series(position_group).notna().to_numpy()
    seen = np.ones(len(in_moment), bool) if detected is None else np.asarray(detected, bool)
    return in_moment & ~np.asarray(on_ball, bool) & (np.asarray(context_conf, float) >= CONTEXT_CONF_MIN) & ok_pos & seen


# WHAT IT DOES: eligible time (frames and minutes) per player x match x position x moment.
# INPUT -> OUTPUT: frame table with `eligible` (or moment, on_ball, context_conf, position_group) -> exposure.
def exposure(frames: pd.DataFrame) -> pd.DataFrame:
    f = frames
    ok = f["eligible"].to_numpy(bool) if "eligible" in f else eligible_mask(f["moment"], f["on_ball"], f["context_conf"], f["position_group"], f["is_detected"] if "is_detected" in f else None)
    keys = ["match_id", "player_id", "team", "team_id", "position_group", "moment"]
    out = f.loc[ok, keys].astype({"team": str, "position_group": str, "moment": str}).groupby(keys, observed=True).size()
    out = out.rename("frames").reset_index()
    out["minutes"] = out["frames"] / (FRAME_RATE_HZ * 60.0)
    return out


# WHAT IT DOES: the modal position of each player-match, measured in eligible frames (tie: alphabetical order).
def modal_positions(expo: pd.DataFrame) -> pd.DataFrame:
    g = expo.groupby(["match_id", "player_id", "team", "team_id", "position_group"], observed=True)["frames"].sum().reset_index()
    g = g.sort_values(["match_id", "player_id", "frames", "position_group"], ascending=[True, True, False, True])
    out = g.drop_duplicates(["match_id", "player_id"])[["match_id", "player_id", "team", "team_id", "position_group"]]
    return out.rename(columns={"position_group": "modal_position"}).reset_index(drop=True)


# WHAT IT DOES: ONE modal position per player (player_id) over all matches: the position with the most eligible frames (tie: alphabetical
#   order), and the team where they had the most eligible frames. It serves the player-level permutation (pre-registered addendum) and the league.
# INPUT -> OUTPUT: exposure (player_id, team_id, position_group, frames) -> (player_id, team_id, modal_position), one per player.
def player_modal_positions(expo: pd.DataFrame) -> pd.DataFrame:
    by_pos = expo.groupby(["player_id", "position_group"], observed=True)["frames"].sum().reset_index()
    by_pos = by_pos.sort_values(["player_id", "frames", "position_group"], ascending=[True, False, True])
    pos = by_pos.drop_duplicates("player_id")[["player_id", "position_group"]].rename(columns={"position_group": "modal_position"})
    by_team = expo.groupby(["player_id", "team_id"], observed=True)["frames"].sum().reset_index()
    by_team = by_team.sort_values(["player_id", "frames", "team_id"], ascending=[True, False, True]).drop_duplicates("player_id")[["player_id", "team_id"]]
    return pos.merge(by_team, on="player_id").reset_index(drop=True)


# WHAT IT DOES: everything the pre-registration reads from ONE match: the exposure and, per rest, the start frame (and that of the first-in-moment variant, suffix `_d5`).
# HOW: sorts the frames by (player, period, frame); the start of the rest is the row of (player, period, start); the `_d5` frame is the
#   first row of the rest with one of the four moments (only for rests that start with no moment).
#   `detected_only=False` is the rule of the 1st run (it also counts extrapolated positions); it only serves the pre-registered comparison.
# INPUT -> OUTPUT: match frames, match rests (player_id, period, start, end), events, home id -> (exposure, rests).
def match_features(frames: pd.DataFrame, rests: pd.DataFrame, events: pd.DataFrame, home_team_id: int,
                   detected_only: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    f = frames.sort_values(["player_id", "period", "frame"], kind="stable").reset_index(drop=True)
    n = len(f)
    frame = f["frame"].to_numpy(np.int64)
    ctx = context_conf_frames(frame, f["x"], f["y"], f["is_detected"])
    moment = f["moment"].astype(object).to_numpy()
    in_moment = pd.Series(moment).isin(MOMENTS).to_numpy()
    elig = eligible_mask(moment, f["on_ball"].fillna(False).to_numpy(bool), ctx, f["position_group"].to_numpy(object),
                         f["is_detected"].to_numpy(bool) if detected_only else None)  # fmt: skip
    expo = exposure(f.assign(eligible=elig))

    key = pd.MultiIndex.from_arrays([f["player_id"], f["period"], f["frame"]])
    row0 = key.get_indexer(pd.MultiIndex.from_arrays([rests["player_id"], rests["period"], rests["start"]]))
    row1 = key.get_indexer(pd.MultiIndex.from_arrays([rests["player_id"], rests["period"], rests["end"]]))
    cs = np.r_[0, np.cumsum(elig)]
    found = (row0 >= 0) & (row1 >= row0)
    n_elig = np.where(found, cs[np.clip(row1, 0, n - 1) + 1] - cs[np.clip(row0, 0, n - 1)], 0)
    rows_idx = np.arange(n)
    nxt = np.minimum.accumulate(np.where(in_moment, rows_idx, n)[::-1])[::-1]
    r0 = np.clip(row0, 0, n - 1)
    first = nxt[r0]
    row_d5 = np.where(in_moment[r0], r0, np.where(first <= np.where(found, row1, -1), first, -1))
    row_d5 = np.where(found, row_d5, -1)

    is_home = (f["team"].astype(str) == "home").to_numpy()
    timeline = score_timeline(events, home_team_id)
    out = rests[["player_id", "period", "start"]].copy().reset_index(drop=True)
    for suffix, rows in (("", np.where(found, row0, -1)), ("_d5", row_d5)):
        ok = rows >= 0
        r = np.where(ok, rows, 0)
        ctxd = anchor_context(frame[r], f["x"].to_numpy(float)[r], f["y"].to_numpy(float)[r], f["ball_x"].to_numpy(float)[r],
                              f["ball_y"].to_numpy(float)[r], is_home[r], *timeline)  # fmt: skip
        block = ctxd.assign(
            moment=np.where(ok, moment[r], None), eligible=ok & elig[r], anchor_frame=np.where(ok, frame[r], -1),
            sub=np.where(ok, f["sub_phase"].astype(object).to_numpy()[r], None), team_id=f["team_id"].to_numpy()[r],
        )  # fmt: skip
        block.columns = [f"{c}{suffix}" for c in block.columns]
        out = pd.concat([out, block], axis=1)
    out["n_elig_frames"] = n_elig
    out["found"] = found
    return expo, out


# ----------------------------------------------------------------------------------------------------------------------
# Inverse-probability weights
# ----------------------------------------------------------------------------------------------------------------------


# WHAT IT DOES: logistic regression with L2 penalty (the intercept is not penalised), by Newton.
#   Objective: likelihood - 0.5 * l2 * |beta|^2. NOTE: `choice.fit_logit` is an unpenalised conditional logit.
# INPUT -> OUTPUT: matrix (n, p) with the intercept in column 0, 0/1 response -> coefficients (p,).
def fit_logistic_l2(x: np.ndarray, y: np.ndarray, l2: float = IPW_L2, iterations: int = 100, tol: float = 1e-10) -> np.ndarray:
    p = x.shape[1]
    pen = np.full(p, l2)
    pen[0] = 0.0
    beta = np.zeros(p)

    def objective(b):
        eta = x @ b
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)) - 0.5 * np.sum(pen * b * b))

    current = objective(beta)
    for _ in range(iterations):
        prob = special.expit(x @ beta)
        grad = x.T @ (y - prob) - pen * beta
        hess = (x * (prob * (1.0 - prob))[:, None]).T @ x + np.diag(pen) + 1e-10 * np.eye(p)
        step = np.linalg.solve(hess, grad)
        scale = 1.0
        while scale > 1e-6:
            new = objective(beta + scale * step)
            if new >= current - 1e-12:
                break
            scale /= 2.0
        beta = beta + scale * step
        done = abs(new - current) <= tol * (abs(current) + 1.0)
        current = new
        if done:
            break
    return beta


# WHAT IT DOES: design matrix of the coverage model, everything read at the start frame: position, moment, ball third and corridor,
#   player distance to the ball (in standard deviations), player corridor, home/away side.
def ipw_design(d: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    cols = [np.ones(len(d))]
    names = ["intercept"]
    for p in POSITIONS[1:]:
        cols.append((d["position_group"].astype(str) == p).to_numpy(float))
        names.append(f"position:{p}")
    for m in MOMENTS[1:]:
        cols.append((d["moment"].astype(str) == m).to_numpy(float))
        names.append(f"moment:{m}")
    for t in (1, 2):
        cols.append((d["third"].to_numpy() == t).astype(float))
        names.append(f"third:{t}")
    dist = d["ball_dist"].to_numpy(float)
    sd = dist.std()
    cols += [d["ball_corr"].to_numpy(float), (dist - dist.mean()) / (sd if sd > 0 else 1.0), d["player_corr"].to_numpy(float),
             (d["team"].astype(str) == "home").to_numpy(float)]  # fmt: skip
    names += ["ball_corridor", "ball_distance_z", "player_corridor", "home"]
    return np.column_stack(cols), names


# WHAT IT DOES: P(classified | start context) and weights w = 1/P capped at percentile `clip_q` of the weights of the classified.
#   It is estimated ONCE with the given sample (not per replicate nor per permutation).
# INPUT -> OUTPUT: eligible rests (with the columns of `ipw_design`) and the mask of the classified -> dict(p, w, cap, coef, names).
def ipw_weights(d: pd.DataFrame, classified, l2: float = IPW_L2, clip_q: float = IPW_CLIP_Q) -> dict:
    x, names = ipw_design(d)
    y = np.asarray(classified, float)
    beta = fit_logistic_l2(x, y, l2)
    prob = np.clip(special.expit(x @ beta), 1e-6, 1.0)
    w = 1.0 / prob
    cap = float(np.quantile(w[y > 0], clip_q)) if (y > 0).any() else float("nan")
    w = np.where(y > 0, np.minimum(w, cap), np.nan)
    return {"p": prob, "w": w, "cap": cap, "coef": dict(zip(names, beta.tolist())), "names": names}


# ----------------------------------------------------------------------------------------------------------------------
# Strata, collapse, standardisation
# ----------------------------------------------------------------------------------------------------------------------


# WHAT IT DOES: integer codes of the strata of a level (0 = the finest). `sub` only enters in the sub-phase sensitivity.
def strata(third, corr, res, sub=None, level: int = 0) -> np.ndarray:
    keep = (_KEEP_SUB if sub is not None else _KEEP)[level]
    cols = {"third": np.asarray(third), "corr": np.asarray(corr), "res": np.asarray(res)}
    if sub is not None:
        cols["sub"] = pd.factorize(pd.Series(sub).astype(str))[0]
    stack = np.column_stack([cols[k] for k in keep]).astype(np.int64)
    return np.unique(stack, axis=0, return_inverse=True)[1].reshape(-1).astype(int)


def n_levels(with_sub: bool = False) -> int:
    return len(_KEEP_SUB if with_sub else _KEEP)


# WHAT IT DOES: the collapse level common to all positions of a moment: the finest in which no present position has
#   an empty stratum (only strata that exist in the moment sample count). If none suffices, returns the coarsest.
# INPUT -> OUTPUT: position (0..P-1), stratum codes per level -> (level, [number of empty cells per level]).
def choose_level(pos: np.ndarray, codes_by_level: list[np.ndarray], n_pos: int) -> tuple[int, list[int]]:
    empties = []
    for codes in codes_by_level:
        s = int(codes.max()) + 1 if len(codes) else 1
        cnt = np.bincount(pos * s + codes, minlength=n_pos * s).reshape(n_pos, s)
        present = cnt.sum(axis=1) > 0
        empties.append(int((cnt[present] == 0).sum()))
    chosen = next((k for k, e in enumerate(empties) if e == 0), len(empties) - 1)
    return chosen, empties


# WHAT IT DOES: proportion per position from sums by (position, stratum): standardised (standard distribution = all positions
#   together, weighted by `den`) or raw. A position with an empty stratum stays raw (`raw` = True). Accepts a leading axis (replicates).
# INPUT -> OUTPUT: num, den, cnt with shape (..., P, S) -> (p (..., P), raw (..., P), p_pool (...), weight per position (..., P)).
def std_from_sums(num, den, cnt, standardise: bool = True):
    num, den, cnt = np.asarray(num, float), np.asarray(den, float), np.asarray(cnt, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = num.sum(axis=-1) / den.sum(axis=-1)
        total = den.sum(axis=-2)
        pool_raw = num.sum(axis=(-2, -1)) / total.sum(axis=-1)
        if not standardise:
            return raw, np.zeros(raw.shape, bool), pool_raw, den.sum(axis=-1)
        pi = total / total.sum(axis=-1, keepdims=True)
        cell = num / den
        needed = pi[..., None, :] > 0
        empty = ((cnt == 0) & needed).any(axis=-1)
        std = np.where(needed, pi[..., None, :] * np.nan_to_num(cell), 0.0).sum(axis=-1)
        pool = (np.where(pi > 0, pi * np.nan_to_num(num.sum(axis=-2) / total), 0.0)).sum(axis=-1)
    present = cnt.sum(axis=-1) > 0
    p = np.where(empty, raw, std)
    return np.where(present, p, np.nan), empty & present, pool, den.sum(axis=-1)


# WHAT IT DOES: sums by (match, position, stratum) of numerator (w*good), denominator (w) and count.
def cell_sums(game, pos, code, w, well, n_games: int, n_pos: int, n_strata: int):
    size = n_games * n_pos * n_strata
    idx = (np.asarray(game) * n_pos + np.asarray(pos)) * n_strata + np.asarray(code)
    num = np.bincount(idx, np.asarray(w) * np.asarray(well), size).reshape(n_games, n_pos, n_strata)
    den = np.bincount(idx, np.asarray(w, float), size).reshape(n_games, n_pos, n_strata)
    cnt = np.bincount(idx, minlength=size).reshape(n_games, n_pos, n_strata)
    return num, den, cnt


# WHAT IT DOES: multiplicities of a bootstrap of whole matches: matrix (B, G) with how many times each match appears in each replicate.
def boot_counts(n_games: int, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, n_games, (n_boot, n_games))
    return np.stack([np.bincount(row, minlength=n_games) for row in pick]).astype(float)


def _interval(boot: np.ndarray, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    tail = (1.0 - level) / 2.0 * 100.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanpercentile(boot, tail, axis=0), np.nanpercentile(boot, 100.0 - tail, axis=0)


# WHAT IT DOES: M3 (proportion of «well positioned») per position with a match-bootstrap CI; weighted (Hajek) or not,
#   standardised or raw. The collapse level is fixed (it comes from the observed sample); the standard distribution is recomputed per replicate.
# INPUT -> OUTPUT: arrays of the classified of ONE moment (match 0..G-1, position 0..P-1, stratum code, w, well) and the
#   bootstrap multiplicities -> dict(est, lo, hi, boot, raw, weight).
def m3_by_position(game, pos, code, w, well, n_games: int, n_pos: int, counts: np.ndarray, weighted: bool, standardise: bool) -> dict:
    s = int(np.max(code)) + 1 if len(code) else 1
    ww = np.asarray(w, float) if weighted else np.ones(len(code))
    num, den, cnt = cell_sums(game, pos, code, ww, well, n_games, n_pos, s)
    est, raw, pool, weight = std_from_sums(num.sum(0), den.sum(0), cnt.sum(0), standardise)
    def over_games(a):
        return (counts @ a.reshape(n_games, -1)).reshape(-1, n_pos, s)

    boot, _, _, _ = std_from_sums(over_games(num), over_games(den), over_games(cnt), standardise)
    lo, hi = _interval(boot)
    return {"est": est, "lo": lo, "hi": hi, "boot": boot, "raw": raw, "weight": weight, "pool": float(pool)}


# WHAT IT DOES: M1 and M2 per position: «well positioned» rests and minutes in those rests, per 30 min of exposure.
#   Weighted (sum of w, NOT normalised: it estimates the total among the eligible, including the part with no verdict) or raw.
# INPUT -> OUTPUT: well-positioned rests of ONE moment (match, position, w, eligible minutes) and exposure in frames (G, P).
def rates_per_30(game, pos, w, minutes, frames_gp: np.ndarray, counts: np.ndarray, weighted: bool) -> dict:
    g, p = frames_gp.shape
    ww = np.asarray(w, float) if weighted else np.ones(len(game))
    m1 = np.bincount(np.asarray(game) * p + np.asarray(pos), ww, g * p).reshape(g, p)
    m2 = np.bincount(np.asarray(game) * p + np.asarray(pos), ww * np.asarray(minutes, float), g * p).reshape(g, p)
    out = {}
    for name, num in (("m1", m1), ("m2", m2)):
        with np.errstate(divide="ignore", invalid="ignore"):
            est = num.sum(0) / (frames_gp.sum(0) / FRAMES_PER_30MIN)
            boot = (counts @ num) / ((counts @ frames_gp) / FRAMES_PER_30MIN)
        lo, hi = _interval(boot)
        out[name] = {"est": est, "lo": lo, "hi": hi}
    return out


# WHAT IT DOES: M4 = median excess of the «reposition», in units of delta, per position, with a match-bootstrap CI.
def m4_by_position(game, pos, ratio, n_games: int, n_pos: int, counts: np.ndarray) -> dict:
    game, pos, ratio = np.asarray(game), np.asarray(pos), np.asarray(ratio, float)
    est, lo, hi, n = np.full(n_pos, np.nan), np.full(n_pos, np.nan), np.full(n_pos, np.nan), np.zeros(n_pos, int)
    for p in range(n_pos):
        m = pos == p
        n[p] = int(m.sum())
        if not m.any():
            continue
        est[p] = float(np.median(ratio[m]))
        per_game = [ratio[m & (game == g)] for g in range(n_games)]
        boot = np.full(len(counts), np.nan)
        for b, row in enumerate(counts):
            parts = [per_game[g] for g in np.flatnonzero(row) for _ in range(int(row[g]))]
            joined = np.concatenate(parts) if parts else np.zeros(0)
            if len(joined):
                boot[b] = np.median(joined)
        lo[p], hi[p] = (v[0] for v in _interval(boot[:, None]))
    return {"est": est, "lo": lo, "hi": hi, "n": n}


def _no_verdict(d: pd.DataFrame) -> pd.Series:
    return d["no_verdict"].astype(bool) if "no_verdict" in d else d["cls"].isna()


# WHAT IT DOES: coverage of a cell (position x moment): rests, classified, players, teams, matches, % with no verdict,
#   and whether it is flagged (< 8 players, or a single player with > 30% of the classified). If `apply_policy` removed INCONCLUSIVE rests,
#   `no_verdict` keeps who was already without a verdict: the number of rests and the % with no verdict do not change with the policy.
def coverage(d: pd.DataFrame) -> dict:
    cls = d[d["cls"].notna()]
    top = cls["player_id"].value_counts(normalize=True).iloc[0] if len(cls) else float("nan")
    players = cls[["match_id", "player_id"]].drop_duplicates()["player_id"].nunique()
    marked = bool(players < MIN_PLAYERS_CELL or (top > MAX_PLAYER_SHARE))
    return {
        "n_rests": len(d), "n_classified": len(cls), "n_players": int(players), "n_teams": int(cls["team_id"].nunique()),
        "n_games": int(cls["match_id"].nunique()), "pct_no_verdict": float(_no_verdict(d).mean()) if len(d) else float("nan"),
        "top_player_share": float(top), "marked": marked,
    }  # fmt: skip


# ----------------------------------------------------------------------------------------------------------------------
# Global test per moment, contrasts, Holm
# ----------------------------------------------------------------------------------------------------------------------


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


# WHAT IT DOES: label permutations WITHIN each group (match x team): matrix (B, U) of permuted labels.
def permuted_labels(labels: np.ndarray, group: np.ndarray, n_perm: int, rng: np.random.Generator) -> np.ndarray:
    labels, group = np.asarray(labels), np.asarray(group)
    u = len(labels)
    base = np.lexsort((np.arange(u), group))
    out = np.empty((n_perm, u), labels.dtype)
    for b in range(n_perm):
        shuffled = np.lexsort((rng.random(u), group))
        row = np.empty(u, labels.dtype)
        row[base] = labels[shuffled]
        out[b] = row
    return out


def _label_sums(lab: np.ndarray, unit_num, unit_den, unit_cnt, n_pos: int):
    s = unit_num.shape[1]
    b = lab.shape[0]
    num, den, cnt = (np.zeros((b, n_pos, s)) for _ in range(3))
    for p in range(n_pos):
        mask = (lab == p).astype(float)
        num[:, p, :], den[:, p, :], cnt[:, p, :] = mask @ unit_num, mask @ unit_den, mask @ unit_cnt
    return num, den, cnt


def _statistic(p, weight, pool):
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.nansum(np.where(weight > 0, weight * (p - pool[..., None]) ** 2, 0.0), axis=-1) / (pool * (1.0 - pool))
    return np.where(np.isfinite(t), t, 0.0)


def _contrast(p, spec) -> np.ndarray:
    a, b = spec
    target = np.nanmean(p[..., list(a)], axis=-1)
    others = [k for k in range(p.shape[-1]) if k not in a] if b is None else list(b)
    return target - np.nanmean(p[..., others], axis=-1)


@dataclass
class PermutationResult:
    t_obs: float
    p_global: float
    d_obs: dict
    p_contrast: dict
    p_hat: np.ndarray
    raw_flag: np.ndarray
    n_perm: int


# WHAT IT DOES: permutation test of ONE moment. Statistic T_m = sum_p W_p (p_p - p_m)^2 / (p_m (1 - p_m)), with standardised and
#   weighted proportions; null = position labels permuted among player-matches within match x team; p = (1 + #{T* >= T}) / (B + 1).
#   The requested contrasts (difference of proportions, two-sided) use the SAME permutations.
# INPUT -> OUTPUT: sums per player-match (U, S) of num/den/cnt, label of each player-match (0..P-1), permutation group,
#   contrasts {name: (target set, reference set or None for «the others»)} -> PermutationResult.
def permutation_test(unit_num, unit_den, unit_cnt, labels, group, n_pos: int, contrasts: dict | None = None,
                     n_perm: int = N_PERM, seed: int = SEED, standardise: bool = True) -> PermutationResult:  # fmt: skip
    contrasts = contrasts or {}
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    obs = _label_sums(labels[None, :], unit_num, unit_den, unit_cnt, n_pos)
    p_obs, raw, pool, weight = (np.asarray(v)[0] for v in std_from_sums(*obs, standardise))
    t_obs = float(_statistic(p_obs, weight, np.asarray(pool)))
    d_obs = {k: float(_contrast(p_obs, spec)) for k, spec in contrasts.items()}
    perm = permuted_labels(labels, np.asarray(group), n_perm, rng)
    p_perm, _, pool_perm, weight_perm = std_from_sums(*_label_sums(perm, unit_num, unit_den, unit_cnt, n_pos), standardise)
    t_perm = _statistic(p_perm, weight_perm, pool_perm)
    tol = 1e-12
    p_global = (1.0 + float((t_perm >= t_obs - tol).sum())) / (n_perm + 1.0)
    p_contrast = {}
    for k, spec in contrasts.items():
        d_perm = _contrast(p_perm, spec)
        p_contrast[k] = (1.0 + float((np.abs(d_perm) >= abs(d_obs[k]) - tol).sum())) / (n_perm + 1.0)
    return PermutationResult(t_obs, p_global, d_obs, p_contrast, p_obs, raw, n_perm)


# WHAT IT DOES: applies the H2 decision rule of the pre-registration (to the letter).
#   Refuted: no moment (Holm) < 0.05 AND no contrast (Holm) < 0.05. Supported: at least one of each. Partial: the rest.
def h2_decision(p_global_holm, p_contrast_holm, alpha: float = 0.05) -> str:
    any_global = bool(np.any(np.asarray(p_global_holm) < alpha))
    any_contrast = bool(np.any(np.asarray(p_contrast_holm) < alpha))
    if not any_global and not any_contrast:
        return "refuted"
    return "supported" if any_global and any_contrast else "partial"


# ----------------------------------------------------------------------------------------------------------------------
# Power
# ----------------------------------------------------------------------------------------------------------------------


# WHAT IT DOES: intraclass correlation of a binary response by one-way ANOVA (classical estimator, truncated to [0, 0.99]).
def icc_anova(values, cluster) -> float:
    d = pd.DataFrame({"y": np.asarray(values, float), "c": np.asarray(cluster)}).dropna()
    g = d.groupby("c")["y"].agg(["sum", "size"])
    k, n = len(g), int(g["size"].sum())
    if k < 2 or n <= k:
        return 0.0
    grand = d["y"].mean()
    means = g["sum"] / g["size"]
    msb = float((g["size"] * (means - grand) ** 2).sum() / (k - 1))
    msw = float(((d["y"] - d["c"].map(means)) ** 2).sum() / (n - k))
    n0 = (n - float((g["size"] ** 2).sum()) / n) / (k - 1)
    denom = msb + (n0 - 1.0) * msw
    return float(np.clip((msb - msw) / denom, 0.0, 0.99)) if denom > 0 else 0.0


def _beta_draw(rng, mean: np.ndarray, rho: float) -> np.ndarray:
    mean = np.clip(mean, 1e-4, 1 - 1e-4)
    if rho <= 1e-6:
        return mean
    phi = (1.0 - rho) / rho
    return rng.beta(mean * phi, (1.0 - mean) * phi)


# WHAT IT DOES: power simulation of ONE contrast (target against reference) with the real structure of a moment.
#   Each player has a beta probability (correlation rho_player); each player-match, another beta around it (rho_unit); the
#   classes come out binomial with the real classified counts. Statistic: difference of raw proportions (no weights or strata),
#   label permutations within match x team (the same in all simulations). Returns the power at each delta.
# INPUT -> OUTPUT: n per player-match, label, player, group, base mean, rhos, target, reference (None = the others), deltas ->
#   matrix (len(deltas), len(alphas)) with the fraction of simulations with p < alpha.
def power_simulation(n_u, label, player, group, mu: float, rho_player: float, rho_unit: float, target, reference, deltas,
                     n_sims: int = POWER_SIMS, n_perm: int = POWER_PERMS, seed: int = SEED, alphas=(0.05, 0.0125)) -> np.ndarray:  # fmt: skip
    rng = np.random.default_rng(seed)
    n_u, label, group = np.asarray(n_u), np.asarray(label), np.asarray(group)
    n_lab = int(label.max()) + 1
    _, player_idx = np.unique(np.asarray(player), return_inverse=True)
    first = np.array([label[player_idx == i][0] for i in range(player_idx.max() + 1)])
    target = list(target)
    ref = [k for k in range(n_lab) if k not in target] if reference is None else list(reference)
    ref = [k for k in ref if (label == k).any()]
    perm = permuted_labels(label, group, n_perm, rng)
    masks_perm = {k: (perm == k).astype(float) for k in range(n_lab)}
    masks_obs = {k: (label == k).astype(float)[None, :] for k in range(n_lab)}
    nf = n_u.astype(float)
    sign = -1.0 if mu > 0.5 else 1.0

    def difference(k_u, masks):
        prop = {}
        for kk in set(target) | set(ref):
            with np.errstate(divide="ignore", invalid="ignore"):
                prop[kk] = (masks[kk] @ k_u) / (masks[kk] @ nf)
        a = np.nanmean(np.stack([prop[kk] for kk in target]), axis=0)
        b = np.nanmean(np.stack([prop[kk] for kk in ref]), axis=0)
        return a - b

    out = np.zeros((len(deltas), len(alphas)))
    for i, delta in enumerate(deltas):
        hits = np.zeros(len(alphas))
        for _ in range(n_sims):
            base = np.where(np.isin(first, target), mu + sign * delta, mu)
            p_player = _beta_draw(rng, base, rho_player)[player_idx]
            k_u = rng.binomial(n_u, np.clip(_beta_draw(rng, p_player, rho_unit), 0.0, 1.0)).astype(float)
            d_obs = float(difference(k_u, masks_obs)[0])
            d_perm = difference(k_u, masks_perm)
            p = (1.0 + float((np.abs(d_perm) >= abs(d_obs) - 1e-12).sum())) / (n_perm + 1.0)
            hits += np.array([p < a for a in alphas], float)
        out[i] = hits / n_sims
    return out


# WHAT IT DOES: the smallest difference with power >= 80% (linear interpolation on the grid); NaN if none on the grid reaches it.
def minimum_detectable(deltas, power, target: float = 0.8) -> float:
    deltas, power = np.asarray(deltas, float), np.asarray(power, float)
    hit = np.flatnonzero(power >= target)
    if not len(hit):
        return float("nan")
    k = int(hit[0])
    if k == 0:
        return float(deltas[0])
    x0, x1, y0, y1 = deltas[k - 1], deltas[k], power[k - 1], power[k]
    return float(x0 + (target - y0) * (x1 - x0) / (y1 - y0)) if y1 > y0 else float(x1)


# ----------------------------------------------------------------------------------------------------------------------
# Stability
# ----------------------------------------------------------------------------------------------------------------------


# WHAT IT DOES: rank of each position (1 = highest proportion; ties get the average rank). NaN stays unranked.
def rank_positions(est) -> np.ndarray:
    est = np.asarray(est, float)
    out = np.full(len(est), np.nan)
    ok = np.isfinite(est)
    out[ok] = stats.rankdata(-est[ok], method="average")
    return out


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return float("nan")
    return float(stats.spearmanr(a[ok], b[ok]).statistic)


# WHAT IT DOES: Spearman of the main ranking against each variant. `stable` = all >= 0.8 (variants with no Spearman count as a failure).
def stability(main_est, variants: dict, threshold: float = 0.8) -> dict:
    rho = {name: spearman(main_est, est) for name, est in variants.items()}
    return {"spearman": rho, "stable": bool(all(np.isfinite(v) and v >= threshold for v in rho.values()))}


# WHAT IT DOES: positions whose place changes by more than `max_move` between versions (inconclusive).
def inconclusive_positions(ranks: list[np.ndarray], max_move: float = 2.0) -> np.ndarray:
    r = np.vstack(ranks)
    return (np.nanmax(r, axis=0) - np.nanmin(r, axis=0)) > max_move


# WHAT IT DOES: bootstrap probability of each position finishing 1st and last.
def first_last_probability(boot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(boot).all(axis=1)
    b = boot[ok]
    if not len(b):
        return np.full(boot.shape[1], np.nan), np.full(boot.shape[1], np.nan)
    first = np.bincount(b.argmax(axis=1), minlength=b.shape[1]) / len(b)
    last = np.bincount(b.argmin(axis=1), minlength=b.shape[1]) / len(b)
    return first, last


# ----------------------------------------------------------------------------------------------------------------------
# Shrinkage (pillars 2 and 3)
# ----------------------------------------------------------------------------------------------------------------------

OVERDISPERSION_FLOOR = 1e-4  # below this the estimated overdispersion counts as <= 0


@dataclass
class BetaPrior:
    mean: float
    rho: float
    overdispersed: bool
    n_groups: int

    @property
    def phi(self) -> float:
        return (1.0 - self.rho) / self.rho if self.rho > 0 else float("inf")


# WHAT IT DOES: beta prior by beta-binomial marginal maximum likelihood (scipy, L-BFGS-B on logit of the mean and log of phi = a + b).
#   If the maximum is on the binomial boundary (rho < 1e-4), the overdispersion is <= 0: returns the pooled mean, `overdispersed` false.
# INPUT -> OUTPUT: counts k (correct) and n (classified) per player -> BetaPrior.
def fit_beta_binomial(k, n) -> BetaPrior:
    k, n = np.asarray(k, float), np.asarray(n, float)
    keep = n > 0
    k, n = k[keep], n[keep]
    if len(n) == 0:
        return BetaPrior(float("nan"), 0.0, False, 0)
    pooled = float(np.clip(k.sum() / n.sum(), 1e-6, 1 - 1e-6))
    if len(n) < 2:
        return BetaPrior(pooled, 0.0, False, len(n))

    def nll(theta):
        mu, phi = special.expit(theta[0]), np.exp(theta[1])
        a, b = mu * phi, (1.0 - mu) * phi
        return -float(np.sum(special.betaln(k + a, n - k + b) - special.betaln(a, b)))

    best = None
    for start in (0.0, 2.0, 4.0, 6.0):
        res = optimize.minimize(nll, [special.logit(pooled), start], method="L-BFGS-B", bounds=[(-12, 12), (np.log(0.05), np.log(1e8))])
        if best is None or res.fun < best.fun:
            best = res
    mu, phi = float(special.expit(best.x[0])), float(np.exp(best.x[1]))
    rho = 1.0 / (1.0 + phi)
    if rho < OVERDISPERSION_FLOOR:
        return BetaPrior(pooled, 0.0, False, len(n))
    return BetaPrior(mu, rho, True, len(n))


# WHAT IT DOES: posterior mean and 95% credible interval of a player. n = 0 gives the prior; without overdispersion it gives the mean
#   of the position (no interval); large n gives the raw proportion.
# INPUT -> OUTPUT: k, n of the player and the prior -> (mean, lower, upper).
def shrink_beta_binomial(k: float, n: float, prior: BetaPrior, level: float = 0.95) -> tuple[float, float, float]:
    if not prior.overdispersed:
        return prior.mean, float("nan"), float("nan")
    a, b = prior.mean * prior.phi, (1.0 - prior.mean) * prior.phi
    post_a, post_b = a + k, b + (n - k)
    tail = (1.0 - level) / 2.0
    lo, hi = stats.beta.ppf([tail, 1.0 - tail], post_a, post_b)
    return float(post_a / (post_a + post_b)), float(lo), float(hi)


@dataclass
class GammaPrior:
    shape: float
    rate: float
    overdispersed: bool

    @property
    def mean(self) -> float:
        return self.shape / self.rate if self.rate > 0 else float("nan")


# WHAT IT DOES: gamma prior of the players (count of rests with exposure E in units of 30 min) by marginal negative-binomial
#   maximum likelihood. If the shape is huge (overdispersion <= 0), returns the pooled rate as a prior without dispersion.
# INPUT -> OUTPUT: k and E per player; `mean_fixed` fixes the mean (to share the shape between moments) -> GammaPrior.
def fit_gamma_poisson(k, expo, mean_fixed: float | None = None, shape_fixed: float | None = None) -> GammaPrior:
    k, e = np.asarray(k, float), np.asarray(expo, float)
    keep = e > 0
    k, e = k[keep], e[keep]
    if len(e) == 0:
        return GammaPrior(float("nan"), float("nan"), False)
    pooled = float(max(k.sum() / e.sum(), 1e-9)) if mean_fixed is None else float(mean_fixed)
    if shape_fixed is not None:
        return GammaPrior(float(shape_fixed), float(shape_fixed) / pooled, True)
    if len(e) < 2:
        return GammaPrior(1e8, 1e8 / pooled, False)

    def nll(theta):
        a = np.exp(theta[0])
        mu = pooled if mean_fixed is not None else np.exp(theta[1])
        b = a / mu
        return -float(np.sum(special.gammaln(k + a) - special.gammaln(a) + a * np.log(b / (b + e)) + k * np.log(e / (b + e))))

    best = None
    for start in (0.0, 2.0, 4.0, 6.0):
        res = optimize.minimize(nll, [start, np.log(pooled)], method="L-BFGS-B", bounds=[(np.log(0.05), np.log(1e8)), (-20, 10)])
        if best is None or res.fun < best.fun:
            best = res
    shape = float(np.exp(best.x[0]))
    mu = pooled if mean_fixed is not None else float(np.exp(best.x[1]))
    if 1.0 / shape < OVERDISPERSION_FLOOR:
        return GammaPrior(1e8, 1e8 / mu, False)
    return GammaPrior(shape, shape / mu, True)


# WHAT IT DOES: posterior rate (per 30 min) and 95% credible interval, with the player exposure in units of 30 min.
#   Exposure 0 gives the prior; without overdispersion it gives the pooled rate (no interval).
def shrink_gamma_poisson(k: float, expo: float, prior: GammaPrior, level: float = 0.95) -> tuple[float, float, float]:
    if not prior.overdispersed:
        return prior.mean, float("nan"), float("nan")
    a, b = prior.shape + k, prior.rate + expo
    tail = (1.0 - level) / 2.0
    lo, hi = stats.gamma.ppf([tail, 1.0 - tail], a, scale=1.0 / b)
    return float(a / b), float(lo), float(hi)


# ----------------------------------------------------------------------------------------------------------------------
# Pillar 3 and coherence with the league
# ----------------------------------------------------------------------------------------------------------------------


# WHAT IT DOES: «well positioned» proportion standardised only by the position mix (standard distribution = the league mix in the moment).
#   If the team lacks a position present in the league, it collapses to the 3 groups; if still missing, it stays raw (`raw` = True).
# INPUT -> OUTPUT: positions (str) and well (0/1) of the team; positions and well of the league -> (proportion, raw?, level used: 6, 3 or 0).
def position_mix_standardise(team_pos, team_bem, league_pos, league_bem) -> tuple[float, bool, int]:
    team_pos, team_bem = np.asarray(team_pos, object), np.asarray(team_bem, float)
    league_pos = np.asarray(league_pos, object)
    if len(team_bem) == 0:
        return float("nan"), True, 0
    for level, mapper in ((6, lambda a: a), (3, lambda a: np.array([GROUPS3[p] for p in a], object))):
        tp, lp = mapper(team_pos), mapper(league_pos)
        share = pd.Series(lp).value_counts(normalize=True)
        rate = pd.Series(team_bem).groupby(tp).mean()
        if set(share.index) <= set(rate.index):
            return float(sum(share[g] * rate[g] for g in share.index)), False, level
    return float(team_bem.mean()), True, 0


# WHAT IT DOES: coherence with the league: joins the proportion per position to the HSR and sprints per 90 min of the season aggregates (rate of each
#   row = count / minutes x 90; average weighted by the total minutes of the row = minutes per match x `count_match`) of the players
#   of each modal position. ONE modal position per player (player_id): `modal` cannot repeat players. Table only (6 points), no p-value.
# INPUT -> OUTPUT: table per position (column `position_group`), physical aggregates, modal position per player -> table.
def league_coherence(by_position: pd.DataFrame, aggregates: pd.DataFrame, modal: pd.DataFrame) -> pd.DataFrame:
    if modal["player_id"].duplicated().any():
        raise ValueError("league_coherence: the modal position must be unique per player (player_id)")
    agg = aggregates.merge(modal[["player_id", "modal_position"]], on="player_id", how="inner")
    rows = []
    for pos, g in agg.groupby("modal_position"):
        row = {"position_group": pos, "n_players": int(g["player_id"].nunique())}
        games = g["count_match"].to_numpy(float)
        for state in ("all", "tip", "otip"):
            minutes = g[f"minutes_full_{state}"].to_numpy(float)
            for kind in ("hsr", "sprint"):
                count = g[f"{kind}_count_full_{state}"].to_numpy(float)
                ok = np.isfinite(minutes) & np.isfinite(count) & np.isfinite(games) & (minutes > 0) & (games > 0)
                row[f"{kind}_per90_{state}"] = float(np.average(count[ok] / minutes[ok] * 90.0, weights=(minutes * games)[ok])) if ok.any() else float("nan")
        rows.append(row)
    return by_position.merge(pd.DataFrame(rows), on="position_group", how="left")


# ----------------------------------------------------------------------------------------------------------------------
# Summary tables: position x moment, H2 test per moment, pillars 2 and 3
# ----------------------------------------------------------------------------------------------------------------------

M3_VERSIONS: dict[str, tuple[bool, bool]] = {  # name -> (weighted, standardised)
    "raw": (False, False), "weighted": (True, False), "standardised": (False, True), "main": (True, True),
}  # fmt: skip
SAMPLE_COLUMNS = (
    "match_id", "player_id", "team", "team_id", "position_group", "moment", "cls", "inconclusive", "w", "third", "ball_corr",
    "res", "sub", "minutes", "ratio", "frac_detected",
)  # fmt: skip


def policies(moment: str) -> tuple[str, ...]:
    return ("with INCONCLUSIVE", "without INCONCLUSIVE") if moment in DEFENCE_MOMENTS else ("all",)


# WHAT IT DOES: the INCONCLUSIVE policy to defend. «without INCONCLUSIVE» removes the INCONCLUSIVE ones ONLY from the classified (`cls` becomes
#   NaN); the rows stay, so `n_rests` and the % with no verdict (column `no_verdict`, what was already without a verdict) do not change.
def apply_policy(d: pd.DataFrame, policy: str) -> pd.DataFrame:
    if policy != "without INCONCLUSIVE":
        return d
    out = d.copy()
    out["no_verdict"] = out["cls"].isna() if "no_verdict" not in out else out["no_verdict"]
    out.loc[out["inconclusive"].fillna(False).astype(bool), "cls"] = np.nan
    return out


# WHAT IT DOES: stratum codes of all levels for a sample (with sub-phase only if `with_sub`).
def level_codes(d: pd.DataFrame, with_sub: bool = False) -> list[np.ndarray]:
    sub = d["sub"].to_numpy(object) if with_sub else None
    return [strata(d["third"], d["ball_corr"], d["res"], sub, level=k) for k in range(n_levels(with_sub))]


# WHAT IT DOES: the position x moment table (M1 to M4, M3 in several versions, coverage, collapse, inconclusive positions).
# INPUT -> OUTPUT: main sample (`SAMPLE_COLUMNS`), exposure (match_id, player_id, position_group, moment, frames), sorted matches,
#   bootstrap multiplicities -> (long table, info per moment and policy with levels, collapses and M3 replicates).
def rest_profile(sample: pd.DataFrame, expo: pd.DataFrame, matches, counts: np.ndarray, with_sub: bool = False) -> tuple[pd.DataFrame, dict]:
    matches = list(matches)
    gidx = {m: i for i, m in enumerate(matches)}
    n_games, n_pos = len(matches), len(POSITIONS)
    pidx = {p: i for i, p in enumerate(POSITIONS)}
    rows, info = [], {}
    for moment in MOMENTS:
        e = expo[expo["moment"] == moment]
        frames_gp = np.zeros((n_games, n_pos))
        np.add.at(frames_gp, (e["match_id"].map(gidx).to_numpy(), e["position_group"].map(pidx).to_numpy()), e["frames"].to_numpy(float))
        for policy in policies(moment):
            d = apply_policy(sample[sample["moment"] == moment], policy).reset_index(drop=True)
            cls = d[d["cls"].notna()].reset_index(drop=True)
            g, p = cls["match_id"].map(gidx).to_numpy(), cls["position_group"].map(pidx).to_numpy()
            codes = level_codes(cls, with_sub)
            level, empties = choose_level(p, codes, n_pos)
            code = codes[level]
            w, well = cls["w"].to_numpy(float), cls["cls"].to_numpy(float)
            versions = {name: m3_by_position(g, p, code, w, well, n_games, n_pos, counts, *flags) for name, flags in M3_VERSIONS.items()}
            keep80 = (cls["frac_detected"] >= 0.8).to_numpy()
            versions["frac80"] = m3_by_position(g[keep80], p[keep80], code[keep80], w[keep80], well[keep80], n_games, n_pos, counts, True, True)
            unweighted = versions["standardised"]
            ranks = [rank_positions(v["est"]) for v in (versions["main"], unweighted, versions["frac80"])]
            moved = inconclusive_positions(ranks)
            first, last = first_last_probability(versions["main"]["boot"])
            good = cls[cls["cls"] == 1.0].reset_index(drop=True)
            gg, gp = good["match_id"].map(gidx).to_numpy(), good["position_group"].map(pidx).to_numpy()
            rates = {
                ver: rates_per_30(gg, gp, good["w"].to_numpy(float), good["minutes"].to_numpy(float), frames_gp, counts, weighted)
                for ver, weighted in (("raw", False), ("weighted", True))
            }  # fmt: skip
            rep = cls[(cls["cls"] == 0.0) & cls["ratio"].notna()].reset_index(drop=True)
            m4 = m4_by_position(rep["match_id"].map(gidx).to_numpy(), rep["position_group"].map(pidx).to_numpy(), rep["ratio"].to_numpy(float), n_games, n_pos, counts)
            n_rep_total = int(((cls["cls"] == 0.0)).groupby(cls["position_group"]).sum().reindex(POSITIONS, fill_value=0).sum())
            info[(moment, policy)] = {
                "level": level, "empties": empties, "n_classified": len(cls), "n_rep_no_delta": n_rep_total - int(m4["n"].sum()),
                "boot": versions["main"]["boot"], "first": first, "last": last, "weights_pool": versions["main"]["pool"],
            }  # fmt: skip
            for pos_name, k in pidx.items():
                cell = coverage(d[d["position_group"] == pos_name])
                common = {"moment": moment, "policy": policy, "position_group": pos_name, "level": level, **cell,
                          "raw_cell": bool(versions["main"]["raw"][k]), "rank_unstable": bool(moved[k]),
                          "p_first": float(first[k]), "p_last": float(last[k])}  # fmt: skip
                for name, v in versions.items():
                    rows.append({**common, "measure": "M3", "version": name, "est": v["est"][k], "lo": v["lo"][k], "hi": v["hi"][k]})
                for ver, r in rates.items():
                    for m in ("m1", "m2"):
                        rows.append({**common, "measure": m.upper(), "version": ver, "est": r[m]["est"][k], "lo": r[m]["lo"][k], "hi": r[m]["hi"][k]})
                rows.append({**common, "measure": "M4", "version": "raw", "est": m4["est"][k], "lo": m4["lo"][k], "hi": m4["hi"][k], "n_m4": int(m4["n"][k])})
    return pd.DataFrame(rows), info


# WHAT IT DOES: the H2 test of ONE moment (global T_m and contrasts), with the MODAL position labels.
#   Main: units = player-matches; labels swapped within match x team.
#   `by_player` (pre-registered addendum): units = players (one modal position across all matches); labels swapped among players of the
#   same team. The statistic, contrasts and permutations are the same; only the unit that is permuted changes.
# INPUT -> OUTPUT: classified rests of the moment (SAMPLE_COLUMNS), units (modal_positions, or player_modal_positions if
#   `by_player`) and the position -> label map (6 positions or 3 groups), contrasts, collapse level (None = chosen)
#   -> dict(result, level, empties, units, ci).
def h2_moment(cls: pd.DataFrame, modal: pd.DataFrame, label_of: dict, contrasts: dict, matches, counts: np.ndarray | None = None,
              level: int | None = None, n_perm: int = N_PERM, seed: int = SEED, by_player: bool = False) -> dict:  # fmt: skip
    matches = list(matches)
    gidx = {m: i for i, m in enumerate(matches)}
    n_lab = max(label_of.values()) + 1
    units = modal.reset_index(drop=True).copy()
    units["label"] = units["modal_position"].map(label_of)
    c = cls[cls["cls"].notna()].copy()
    if by_player:
        units["group"] = pd.factorize(units["team_id"])[0]
        ukey = {p: i for i, p in enumerate(units["player_id"])}
        c["unit"] = [ukey.get(p, -1) for p in c["player_id"]]
    else:
        units["group"] = pd.factorize(units["match_id"].astype(str) + "|" + units["team_id"].astype(str))[0]
        ukey = {(m, p): i for i, (m, p) in enumerate(zip(units["match_id"], units["player_id"]))}
        c["unit"] = [ukey.get((m, p), -1) for m, p in zip(c["match_id"], c["player_id"])]
    c = c[c["unit"] >= 0].reset_index(drop=True)
    lab_rest = units["label"].to_numpy()[c["unit"].to_numpy()]
    codes = level_codes(c)
    chosen, empties = choose_level(lab_rest, codes, n_lab)
    level = chosen if level is None else level
    code = codes[level]
    s = int(code.max()) + 1
    w, well = c["w"].to_numpy(float), c["cls"].to_numpy(float)
    num, den, cnt = cell_sums(c["unit"].to_numpy(), np.zeros(len(c), int), code, w, well, len(units), 1, s)
    res = permutation_test(num[:, 0, :], den[:, 0, :], cnt[:, 0, :], units["label"].to_numpy(), units["group"].to_numpy(), n_lab, contrasts, n_perm, seed)
    out = {"result": res, "level": level, "chosen_level": chosen, "empties": empties, "n_units": int(len(set(c["unit"]))), "n_classified": len(c)}
    if counts is not None:
        gm = c["match_id"].map(gidx).to_numpy()
        nm, dn, ct = cell_sums(gm, lab_rest, code, w, well, len(matches), n_lab, s)

        def over(a):
            return (counts @ a.reshape(len(matches), -1)).reshape(-1, n_lab, s)

        boot_p, _, _, _ = std_from_sums(over(nm), over(dn), over(ct), True)
        out["ci"] = {k: tuple(float(v[0]) for v in _interval(_contrast(boot_p, spec)[:, None])) for k, spec in contrasts.items()}
    return out


# WHAT IT DOES: pillar 2, individual profile (descriptive). Players with >= 3 matches and >= 60 classified; «well positioned» proportion
#   shrunk (beta-binomial, raw counts, prior per position x moment) and rate per 30 min shrunk (gamma-Poisson).
# INPUT -> OUTPUT: main sample of ONE policy, exposure, modal position and team per player (player_profile_keys), eligible
#   (player_id) -> table per player x moment.
def player_profile_table(sample: pd.DataFrame, expo: pd.DataFrame, players: pd.DataFrame, eligible_players, policy: str = "all") -> pd.DataFrame:
    eligible_players = set(eligible_players)
    cls = sample[sample["cls"].notna() & sample["player_id"].isin(eligible_players)]
    k = cls.groupby(["player_id", "moment"]).agg(k=("cls", "sum"), n=("cls", "size")).reset_index()
    good = cls[cls["cls"] == 1.0].groupby(["player_id", "moment"]).size().rename("k_rate").reset_index()
    e = expo[expo["player_id"].isin(eligible_players)].groupby(["player_id", "moment"])["frames"].sum().rename("frames").reset_index()
    grid = pd.MultiIndex.from_product([sorted(eligible_players), MOMENTS], names=["player_id", "moment"]).to_frame(index=False)
    t = grid.merge(k, how="left").merge(good, how="left").merge(e, how="left").fillna({"k": 0, "n": 0, "k_rate": 0, "frames": 0})
    t = t.merge(players[["player_id", "modal_position", "team_id"]], on="player_id", how="left")
    t["expo30"] = t["frames"] / FRAMES_PER_30MIN
    out = []
    for pos, g in t.groupby("modal_position"):
        # fallback prior (few players in the moment): pools only moments of the SAME side (attack or defence), never both
        fam_moments = {m: ATTACK_MOMENTS if m in ATTACK_MOMENTS else DEFENCE_MOMENTS for m in MOMENTS}
        fam_label = {m: "attack" if m in ATTACK_MOMENTS else "defence" for m in MOMENTS}
        pooled_beta, pooled_shape = {}, {}
        for moment in MOMENTS:
            gm = g[g["moment"] == moment]
            enough = int((gm["n"] > 0).sum()) >= MIN_PLAYERS_CELL
            if not enough and moment not in pooled_beta:
                gf = g[g["moment"].isin(fam_moments[moment])]
                pooled_beta[moment] = fit_beta_binomial(gf["k"], gf["n"])
            prior = fit_beta_binomial(gm["k"], gm["n"]) if enough else pooled_beta[moment]
            gp_m = gm[gm["expo30"] > 0]
            rate_m = float(gp_m["k_rate"].sum() / gp_m["expo30"].sum()) if len(gp_m) and gp_m["expo30"].sum() > 0 else float("nan")
            if len(gp_m) >= MIN_PLAYERS_CELL:
                gprior = fit_gamma_poisson(gp_m["k_rate"], gp_m["expo30"])
            elif np.isfinite(rate_m) and rate_m > 0:
                side = fam_label[moment]
                if side not in pooled_shape:
                    scaled, ks = [], []
                    for mm in fam_moments[moment]:
                        sub = g[(g["moment"] == mm) & (g["expo30"] > 0)]
                        rm = sub["k_rate"].sum() / sub["expo30"].sum() if len(sub) else 0.0
                        if rm > 0:
                            scaled.append(sub["expo30"].to_numpy() * rm)
                            ks.append(sub["k_rate"].to_numpy())
                    pooled_shape[side] = fit_gamma_poisson(np.concatenate(ks), np.concatenate(scaled), mean_fixed=1.0) if ks else None
                shape = pooled_shape[side]
                gprior = (GammaPrior(shape.shape, shape.shape / rate_m, shape.overdispersed)
                          if shape is not None and shape.overdispersed else GammaPrior(1e8, 1e8 / rate_m, False))  # fmt: skip
            else:
                gprior = GammaPrior(float("nan"), float("nan"), False)
            for r in gm.itertuples(index=False):
                mean, lo, hi = shrink_beta_binomial(r.k, r.n, prior) if np.isfinite(prior.mean) else (float("nan"),) * 3
                rmean, rlo, rhi = shrink_gamma_poisson(r.k_rate, r.expo30, gprior) if np.isfinite(gprior.mean) else (float("nan"),) * 3
                out.append({
                    "player_id": r.player_id, "team_id": r.team_id, "position_group": pos, "moment": moment, "policy": policy, "k": r.k, "n": r.n,
                    "raw_prop": r.k / r.n if r.n > 0 else float("nan"), "shrunk": mean, "lo": lo, "hi": hi, "prior_mean": prior.mean,
                    "prior_rho": prior.rho, "prior_flat": not prior.overdispersed, "prior_scope": "moment" if enough else f"position ({fam_label[moment]} together)",
                    "k_rate": r.k_rate, "expo30": r.expo30, "raw_rate": r.k_rate / r.expo30 if r.expo30 > 0 else float("nan"),
                    "rate_shrunk": rmean, "rate_lo": rlo, "rate_hi": rhi, "rate_flat": not gprior.overdispersed,
                })  # fmt: skip
    return pd.DataFrame(out)


# WHAT IT DOES: pillar 3, team style (descriptive): raw proportion, shrunk to the league mean and standardised only by the position mix,
#   with a bootstrap CI over the team's own matches when it has >= 3 matches.
# INPUT -> OUTPUT: main sample of ONE policy (unweighted, as pre-registered), team names -> team x moment table.
def team_profile(sample: pd.DataFrame, names: dict, policy: str = "all", n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    out = []
    cls = sample[sample["cls"].notna()]
    for moment in MOMENTS:
        c = cls[cls["moment"] == moment]
        per = c.groupby("team_id").agg(k=("cls", "sum"), n=("cls", "size"), games=("match_id", "nunique")).reset_index()
        prior = fit_beta_binomial(per["k"], per["n"])
        league_pos, league_bem = c["position_group"].to_numpy(object), c["cls"].to_numpy(float)
        for r in per.itertuples(index=False):
            t = c[c["team_id"] == r.team_id]
            std, raw_flag, level = position_mix_standardise(t["position_group"].to_numpy(object), t["cls"].to_numpy(float), league_pos, league_bem)
            lo = hi = float("nan")
            if r.games >= 3:
                matches = np.array(sorted(t["match_id"].unique()))
                rng = np.random.default_rng(seed)
                boot = []
                by_game = {m: t[t["match_id"] == m] for m in matches}
                for _ in range(n_boot):
                    pick = rng.choice(matches, len(matches))
                    b = pd.concat([by_game[m] for m in pick])
                    boot.append(position_mix_standardise(b["position_group"].to_numpy(object), b["cls"].to_numpy(float), league_pos, league_bem)[0])
                lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            mean, slo, shi = shrink_beta_binomial(r.k, r.n, prior)
            out.append({
                "team_id": r.team_id, "team": names.get(r.team_id, str(r.team_id)), "moment": moment, "policy": policy, "n": r.n, "k": r.k,
                "games": r.games, "raw_prop": r.k / r.n, "shrunk": mean, "shrunk_lo": slo, "shrunk_hi": shi, "league_mean": prior.mean,
                "prior_flat": not prior.overdispersed, "std_prop": std, "std_lo": lo, "std_hi": hi, "std_raw": raw_flag, "std_level": level,
                "short_sample": bool(r.games < 3),
            })  # fmt: skip
    return pd.DataFrame(out)

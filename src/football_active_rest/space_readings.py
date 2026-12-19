"""Phase 3b: the two readings of a rest, with U = V (controlled space weighted by threat).

  1. REPOSITION (classifies): CO_walk = max V of staying or walking - V of what he did. Was there a better place to rest?
     The threshold δ is the P90 of CO_walk in the NON-rest decisions of the other matches, per moment and ball-xT tercile.
  2. RUN OPPORTUNITY (informs only): ΔV = best run or sprint - best stay or walk, with the price ΔE alongside.

NOTE (why separate): comparing ways of resting with each other does not need an exchange rate between value and energy
(the effort is similar); running does, and the players' choices do not fix it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from football_active_rest.config import LINE_DROP_MARGIN_M
from football_active_rest.opportunity import ANGLES, IS_REST_ACTION, KINDS, _pairs
from football_active_rest.space_choice import block
from football_active_rest.space_value import permitted_actions

PLAYER_KEYS = ["match_id", "player_id", "period"]
REST_KEYS = [*PLAYER_KEYS, "rest_start"]
CLASSES = ("well_positioned", "reposition")
REPOSITION_QUANTILE = 0.90
RATIO_MIN_ENERGY = 10.0  # J/kg: below this the gain / energy ratio is not reported
RATIO_PER = 100.0  # the ratio is per 100 J/kg
_REST_COLS = np.flatnonzero(IS_REST_ACTION)
_RUN_COLS = np.flatnonzero(~IS_REST_ACTION)


# WHAT IT DOES: the two quantities at each grid instant. `value` = "v" (world C) or "n" (world C0).
# NOTE: only alternatives allowed by the line rule are chosen, in both readings. `allowed` (rows of
#   `instants` x 25) imposes them; by default they come from the drop columns `d0..d24`, if they exist (when attacking they are zero).
# OUTPUT: identification columns plus co_walk (NaN without an eligible factual), best_walk, dv_run, de_run, best_run and running
#   (the observed action is run or sprint). With the drop columns, also: walk_drop, walk_drop_real, run_drop,
#   run_drop_real, fact_drop, fact_drop_real (m), walk_onside and fact_onside (opponents onside).
def readings(instants: pd.DataFrame, value: str = "v", allowed: np.ndarray | None = None) -> pd.DataFrame:
    grid = instants["grid"].astype(bool).to_numpy()
    t = instants.loc[grid].reset_index(drop=True)
    v, e = block(t, value), block(t, "e")
    rows = np.arange(len(t))
    has_line = "d0" in t.columns
    if allowed is not None:
        permitted = np.asarray(allowed, bool)[grid]
    elif has_line:
        permitted = permitted_actions(block(t, "d"))
    else:
        permitted = np.ones(v.shape, bool)
    if not (permitted[:, _REST_COLS].any(axis=1) & permitted[:, _RUN_COLS].any(axis=1)).all():
        raise ValueError("every instant needs at least one allowed action of each kind")
    masked = np.where(permitted, v, -np.inf)
    best_walk = _REST_COLS[masked[:, _REST_COLS].argmax(axis=1)]
    best_run = _RUN_COLS[masked[:, _RUN_COLS].argmax(axis=1)]
    vf = t[f"{value}f"].to_numpy(float)
    finite = np.isfinite(v).all(axis=1)
    ok = t["factual_eligible"].to_numpy(bool) & np.isfinite(vf) & finite
    keep = [c for c in ("match_id", "batch", "frame", "period", "player_id", "team", "moment", "position_group", "is_rest", "rest_start", "inside_rest", "in_choice", "context_conf", "observed", "ball_xt", "factual_eligible", "line_player", "opp_carrier_s") if c in t.columns]
    out = t[keep].copy()
    out["co_walk"] = np.where(ok, v[rows, best_walk] - vf, np.nan)
    out["best_walk"] = best_walk
    out["dv_run"] = np.where(finite, v[rows, best_run] - v[rows, best_walk], np.nan)
    out["de_run"] = e[rows, best_run] - e[rows, best_walk]
    out["best_run"] = best_run
    out["running"] = ~IS_REST_ACTION[t["observed"].to_numpy(int)]
    if has_line:
        drop, real, onside = block(t, "d"), block(t, "dr"), block(t, "o")
        out["walk_drop"], out["walk_drop_real"] = drop[rows, best_walk], real[rows, best_walk]
        out["run_drop"], out["run_drop_real"] = drop[rows, best_run], real[rows, best_run]
        out["fact_drop"], out["fact_drop_real"] = t["df"].to_numpy(float), t["drf"].to_numpy(float)
        out["walk_onside"], out["fact_onside"] = onside[rows, best_walk], t["of"].to_numpy(float)
    return out


# WHAT IT DOES: the sign of the real line of each rest, at the peak instant of each reading. It does not change classes.
# INPUT -> OUTPUT: rests (with peak_frame, peak_moment, run_frame) and the `readings` table -> the rests with
#   peak_walk_drop_real (m), walk_behind_real, peak_false_break (what he did drops the projected line and not the real one),
#   run_drop_real (m) and run_behind_real. When attacking they stay empty.
def line_flags(rests: pd.DataFrame, table: pd.DataFrame, margin: float = LINE_DROP_MARGIN_M) -> pd.DataFrame:
    keys = [*PLAYER_KEYS, "frame"]
    look = table[[*keys, "moment", "walk_drop_real", "run_drop_real", "fact_drop", "fact_drop_real"]].set_index(keys)
    out = rests.copy()
    for frame_column, prefix in (("peak_frame", "walk"), ("run_frame", "run")):
        frame = out[frame_column].fillna(-1).astype(np.int64)
        at = look.reindex(pd.MultiIndex.from_arrays([out[c] for c in PLAYER_KEYS] + [frame]))
        defending = at["moment"].astype(str).str.startswith("def").to_numpy()
        real = np.where(defending, at[f"{prefix}_drop_real"].to_numpy(float), np.nan)
        column = "peak_walk_drop_real" if prefix == "walk" else "run_drop_real"
        out[column] = real
        out[f"{prefix}_behind_real"] = pd.array(np.where(np.isfinite(real), real > margin, None), dtype="boolean")
        if prefix == "walk":
            false = (at["fact_drop"].to_numpy(float) > margin) & (at["fact_drop_real"].to_numpy(float) <= margin)
            out["peak_false_break"] = pd.array(np.where(np.isfinite(real), false, None), dtype="boolean")
    return out


# WHAT IT DOES: δ of repositioning for each left-out match, per moment and ball-xT tercile.
# PARAMETERS: `stratify` = False uses a single stratum per moment (sensitivity).
# OUTPUT: one row per (moment, match, tercile): edge1, edge2 (tercile limits in the other matches), delta, n.
def reposition_thresholds(table: pd.DataFrame, quantile: float = REPOSITION_QUANTILE, stratify: bool = True) -> pd.DataFrame:
    t = table.loc[table["in_choice"].astype(bool) & ~table["is_rest"].astype(bool) & table["co_walk"].notna() & table["ball_xt"].notna()]
    rows = []
    for moment, g in t.groupby(t["moment"].astype(str)):
        match, xt, co = g["match_id"].to_numpy(), g["ball_xt"].to_numpy(float), g["co_walk"].to_numpy(float)
        for held in np.unique(table["match_id"]):
            train = match != held
            if not train.any():
                continue
            edges = np.quantile(xt[train], [1 / 3, 2 / 3]) if stratify else np.array([np.inf, np.inf])
            stratum = (xt[train] > edges[0]).astype(int) + (xt[train] > edges[1])
            for k in range(3 if stratify else 1):
                values = co[train][stratum == k]
                if len(values):
                    rows.append({"moment": moment, "match_id": int(held), "tercile": k, "edge1": edges[0], "edge2": edges[1], "delta": float(np.quantile(values, quantile)), "n": len(values)})
    return pd.DataFrame(rows)


# WHAT IT DOES: the tercile and δ of each instant, with the limits and thresholds of the matches other than its own.
def with_thresholds(table: pd.DataFrame, thresholds: pd.DataFrame) -> pd.DataFrame:
    edges = thresholds.drop_duplicates(["moment", "match_id"]).set_index(["moment", "match_id"])[["edge1", "edge2"]]
    key = pd.MultiIndex.from_arrays([table["moment"].astype(str), table["match_id"]])
    own = edges.reindex(key)
    xt = table["ball_xt"].to_numpy(float)
    tercile = (xt > own["edge1"].to_numpy(float)).astype(int) + (xt > own["edge2"].to_numpy(float))
    delta = thresholds.set_index(["moment", "match_id", "tercile"])["delta"].reindex(pd.MultiIndex.from_arrays([table["moment"].astype(str), table["match_id"], tercile])).to_numpy(float)
    out = table.copy()
    out["tercile"] = tercile
    out["delta"] = np.where(np.isfinite(xt), delta, np.nan)  # without a ball there is no stratum
    return out


# WHAT IT DOES: for each group, the window of two consecutive instants (1 s) with the highest mean `score`.
# OUTPUT: DataFrame with the group columns and `a`, `b` (positions of the two rows in `t`, already sorted) and `high` (the larger).
def _peak_windows(t: pd.DataFrame, score: np.ndarray, group: list[str]) -> pd.DataFrame:
    a, b = _pairs(t, group)
    if len(a) == 0:
        return pd.DataFrame(columns=[*group, "a", "b", "high"])
    windows = t.iloc[a][group].reset_index(drop=True)
    windows["a"], windows["b"] = a, b
    windows["mean"] = 0.5 * (score[a] + score[b])
    windows["high"] = np.where(score[b] > score[a], b, a)
    return windows.loc[windows.groupby(group, sort=False)["mean"].idxmax()].reset_index(drop=True)


# WHAT IT DOES: reading 1 of each rest.
# OUTPUT: one rest per row: n_instants (valid), excess, co_walk_rep, delta_rep, class, peak_frame (the instant of greatest
#   excess in the window), peak_moment, peak_tercile, best_walk.
def classify_reposition(table: pd.DataFrame) -> pd.DataFrame:
    t = table.loc[table["is_rest"].astype(bool)].sort_values([*REST_KEYS, "frame"]).reset_index(drop=True)
    base = t.groupby(REST_KEYS, sort=False).size().rename("n_all").reset_index()
    valid = t.loc[t["co_walk"].notna() & t["delta"].notna()].reset_index(drop=True)
    counts = valid.groupby(REST_KEYS, sort=False).size().rename("n_instants").reset_index()
    excess = (valid["co_walk"] - valid["delta"]).to_numpy(float)
    w = _peak_windows(valid, excess, REST_KEYS)
    a, b, high = (w[c].to_numpy(int) for c in ("a", "b", "high"))
    co, delta = valid["co_walk"].to_numpy(float), valid["delta"].to_numpy(float)
    peak = w[REST_KEYS].copy()
    peak["excess"] = 0.5 * (excess[a] + excess[b])
    peak["co_walk_rep"], peak["delta_rep"] = 0.5 * (co[a] + co[b]), 0.5 * (delta[a] + delta[b])
    peak["peak_frame"] = valid["frame"].to_numpy()[high]
    peak["peak_moment"] = valid["moment"].astype(str).to_numpy()[a]
    peak["peak_tercile"] = valid["tercile"].to_numpy()[a]
    peak["best_walk"] = valid["best_walk"].to_numpy()[high]
    out = base.merge(counts, on=REST_KEYS, how="left")
    out = out.merge(peak, on=REST_KEYS, how="left") if len(peak) else out.reindex(columns=[*out.columns, "excess", "co_walk_rep", "delta_rep", "peak_frame", "peak_moment", "peak_tercile", "best_walk"])
    ex = out["excess"].to_numpy(float)
    label = np.full(len(out), None, dtype=object)
    label[ex <= 0] = CLASSES[0]
    label[ex > 0] = CLASSES[1]
    out["class"] = pd.Categorical(label, categories=list(CLASSES))
    return out


# WHAT IT DOES: the ratio of value gain per 100 J/kg, only with a positive gain and enough energy.
def gain_per_energy(dv, de):
    dv, de = np.asarray(dv, float), np.asarray(de, float)
    ok = (dv > 0) & (de >= RATIO_MIN_ENERGY)
    return np.where(ok, RATIO_PER * dv / np.where(ok, de, 1.0), np.nan)


# WHAT IT DOES: reading 2 of each rest: the window of two instants with the highest mean gain of a run.
# OUTPUT: one rest per row: run_dv, run_de, run_ratio, run_frame, run_action, run_kind, run_angle.
def run_opportunity(table: pd.DataFrame) -> pd.DataFrame:
    t = table.loc[table["is_rest"].astype(bool) & table["dv_run"].notna()].sort_values([*REST_KEYS, "frame"]).reset_index(drop=True)
    dv, de = t["dv_run"].to_numpy(float), t["de_run"].to_numpy(float)
    w = _peak_windows(t, dv, REST_KEYS)
    a, b, high = (w[c].to_numpy(int) for c in ("a", "b", "high"))
    out = w[REST_KEYS].copy()
    out["run_dv"], out["run_de"] = 0.5 * (dv[a] + dv[b]), 0.5 * (de[a] + de[b])
    out["run_ratio"] = gain_per_energy(out["run_dv"], out["run_de"])
    out["run_frame"] = t["frame"].to_numpy()[high]
    action = t["best_run"].to_numpy(int)[high]
    out["run_action"], out["run_kind"], out["run_angle"] = action, KINDS[action], ANGLES[action]
    return out


# WHAT IT DOES: EXPLORATORY, descriptive: observed runs outside rest (>= 2 instants at 1 s) in which, in a sustained second, the best
#   rest action had at least the value of what the player did (mean of co_walk >= 0).
def resting_was_as_good(table: pd.DataFrame) -> pd.DataFrame:
    t = table.loc[~table["is_rest"].astype(bool) & table["running"].astype(bool) & table["co_walk"].notna()]
    t = t.sort_values([*PLAYER_KEYS, "frame"]).reset_index(drop=True)
    columns = [*PLAYER_KEYS, "start", "moment", "n_instants", "as_good"]
    if len(t) < 2:
        return pd.DataFrame(columns=columns)
    a, b = _pairs(t, PLAYER_KEYS)
    new = np.ones(len(t), bool)
    new[b] = False
    t["_run"] = np.cumsum(new)
    co = t["co_walk"].to_numpy(float)
    best = pd.DataFrame({"_run": t["_run"].to_numpy()[a], "mean": 0.5 * (co[a] + co[b])}).groupby("_run")["mean"].max()
    runs = t.groupby("_run").agg(match_id=("match_id", "first"), player_id=("player_id", "first"), period=("period", "first"), start=("frame", "first"), moment=("moment", "first"), n_instants=("frame", "size"))
    runs = runs.join(best, how="inner")
    runs["as_good"] = runs["mean"] >= 0
    return runs[columns].reset_index(drop=True)


# WHAT IT DOES: the VR (Layer 1) of each rest, as in the gate: mean VR of the scored frames whose moment is that of the
#   start.
def rest_vr(rest: pd.DataFrame, value: pd.DataFrame) -> pd.DataFrame:
    ids = {"match_id": "int64", "player_id": "int64"}
    r = rest.rename(columns={"start": "rest_start"}).dropna(subset=["moment_onset"]).sort_values("rest_start")
    r = r[["match_id", "player_id", "period", "rest_start", "end", "moment_onset"]].astype({"rest_start": "int64", **ids})
    v = value[["match_id", "player_id", "frame", "moment", "VR"]].dropna().astype({"frame": "int64", "moment": str, **ids}).sort_values("frame")
    m = pd.merge_asof(v, r.drop(columns="period"), left_on="frame", right_on="rest_start", by=["match_id", "player_id"])
    m = m[(m["frame"] <= m["end"]) & (m["moment"] == m["moment_onset"].astype(str))]
    m = m.merge(r[["match_id", "player_id", "rest_start", "period"]], on=["match_id", "player_id", "rest_start"])
    return m.groupby(REST_KEYS, as_index=False)["VR"].mean()

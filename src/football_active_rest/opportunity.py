"""Phase 3: the opportunity cost of each instant and each rest, the class of the rest and the unnecessary runs.

DEFINITIONS, with U(a) = V(a) - lambda E(a):
  CO          = max_a U(a) - U(factual)             how much was left on the table;
  CO_walk     = max_{stay, walk} U - U(factual)     how much could be gained WITHOUT leaving rest;
  CO_run      = max_a U - max_{stay, walk} U        how much more could be gained by leaving rest;
  CO_walk + CO_run = CO.
FROM THE INSTANT TO THE REST (pre-registered rule): an opportunity is transient; the rest is classified by its worst
SUSTAINED instant: the maximum of the mean of two consecutive instants (1 s). Right if CO_rep <= 0; acceptable up to δ; expensive above,
"reposition" if it comes mostly from walking, "run" if it asks to leave rest.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from football_active_rest.choice import ChoiceModel, features
from football_active_rest.config import DECISION_STEP_FRAMES
from football_active_rest.simulate import RUN, WALK, action_set

KINDS, ANGLES = action_set()
IS_REST_ACTION = KINDS <= WALK
CLASSES = ("right", "acceptable", "costly_reposition", "costly_run")
KEYS = ["match_id", "player_id", "period"]


# WHAT IT DOES: CO of each instant with the lambda of the matches other than its own.
# OUTPUT: the identification columns plus lambda, delta (and variants), u_factual, co, co_walk, co_run, best (index of the
#   best action), gap_rest (max_{rest} U - U(factual), the same as co_walk). Instants without an eligible factual, without V or
#   without lambda get an empty `co`.
def opportunity_cost(instants: pd.DataFrame, model: ChoiceModel, walk_cost: float = 1.0, lam_override: float | None = None) -> pd.DataFrame:
    t = instants.reset_index(drop=True)
    columns = ("lambda", "delta", "delta_p50", "delta_p90", "delta_factual")
    look = model.params.set_index(["moment", "match_id"])[list(columns)]
    par = look.reindex(pd.MultiIndex.from_arrays([t["moment"], t["match_id"]])).reset_index(drop=True)
    lam = par["lambda"].to_numpy(float) if lam_override is None else np.full(len(t), lam_override)
    x = features(t, walk_cost)
    u = x["V"] - lam[:, None] * x["E"]
    ef = t["ef"].to_numpy(float) - (1.0 - walk_cost) * t["wf"].to_numpy(float)
    uf = t["vf"].to_numpy(float) - lam * ef
    ok = t["factual_eligible"].to_numpy(bool) & np.isfinite(uf) & np.isfinite(u).all(axis=1)
    safe = np.where(ok[:, None], u, 0.0)
    best = safe.max(axis=1)
    rest_best = safe[:, IS_REST_ACTION].max(axis=1)
    keep = [c for c in ("match_id", "batch", "frame", "period", "player_id", "team", "moment", "position_group", "is_rest", "rest_start", "context_conf", "observed", "ball_xt", "factual_eligible") if c in t.columns]
    out = t[keep].copy()
    for c in columns:
        out[c] = par[c].to_numpy(float)
    out["lambda"] = lam
    out["no_lambda"] = ~np.isfinite(lam)  # the moment has no model (beta <= 0): it is structural, not missing data
    out["u_factual"] = np.where(ok, uf, np.nan)
    out["co"] = np.where(ok, best - uf, np.nan)
    out["co_walk"] = np.where(ok, rest_best - uf, np.nan)
    out["co_run"] = np.where(ok, best - rest_best, np.nan)
    out["best"] = np.where(ok, safe.argmax(axis=1), -1)
    return out


# WHAT IT DOES: the windows of two consecutive instants (1 s) within each group: indices (first, second).
def _pairs(t: pd.DataFrame, group: list[str]) -> tuple[np.ndarray, np.ndarray]:
    same = np.ones(len(t) - 1, bool) if len(t) > 1 else np.zeros(0, bool)
    for c in group:
        same &= t[c].to_numpy()[1:] == t[c].to_numpy()[:-1]
    same &= np.diff(t["frame"].to_numpy(np.int64)) == DECISION_STEP_FRAMES
    first = np.flatnonzero(same)
    return first, first + 1


# WHAT IT DOES: the class of each rest.
# PARAMETERS: `delta_column` picks the δ ("delta" main; "delta_p50", "delta_p90", "delta_factual" in the sensitivity);
#   `min_context` drops the instants with little detected context (0 = all).
# OUTPUT: one rest per row: n_instants, co_rep, co_mean, co_walk, co_run (means over the peak window), delta, class,
#   fix ('none', 'reposition', 'run'), peak_frame (the instant of highest CO in the window), peak_moment, best_action, best_kind,
#   best_angle. Rests without two valid consecutive instants and those with any instant in a moment
#   without a model (`no_lambda`) get no class: classifying them only by the part that has one would judge the rest by half.
def classify_rest(co: pd.DataFrame, delta_column: str = "delta", min_context: float = 0.0) -> pd.DataFrame:
    group = [*KEYS, "rest_start"]
    t = co.loc[co["is_rest"].astype(bool)].sort_values([*group, "frame"]).reset_index(drop=True)
    valid = t.loc[t["co"].notna() & (t["context_conf"] >= min_context)].reset_index(drop=True)
    counts = valid.groupby(group, sort=False).agg(n_instants=("co", "size"), co_mean=("co", "mean")).reset_index()
    if "no_lambda" not in t.columns:
        t["no_lambda"] = False
    base = t.groupby(group, sort=False).agg(n_all=("frame", "size"), no_model=("no_lambda", "max")).reset_index().merge(counts, on=group, how="left")
    a, b = _pairs(valid, group)
    if len(a):
        mean = lambda c: 0.5 * (valid[c].to_numpy(float)[a] + valid[c].to_numpy(float)[b])
        windows = valid.iloc[a][group].reset_index(drop=True)
        windows["co_rep"], windows["co_walk"], windows["co_run"] = mean("co"), mean("co_walk"), mean("co_run")
        higher = np.where(valid["co"].to_numpy(float)[b] > valid["co"].to_numpy(float)[a], b, a)
        windows["peak_frame"] = valid["frame"].to_numpy()[higher]
        windows["best_action"] = valid["best"].to_numpy(int)[higher]
        windows["peak_moment"] = valid["moment"].to_numpy()[a]
        windows["delta"] = valid[delta_column].to_numpy(float)[a]
        peak = windows.loc[windows.groupby(group, sort=False)["co_rep"].idxmax()]
        out = base.merge(peak, on=group, how="left")
    else:
        out = base.assign(co_rep=np.nan, co_walk=np.nan, co_run=np.nan, peak_frame=np.nan, best_action=np.nan, peak_moment=None, delta=np.nan)
    rep, delta = out["co_rep"].to_numpy(float), out["delta"].to_numpy(float)
    expensive = rep > delta
    walk = out["co_walk"].to_numpy(float) >= out["co_run"].to_numpy(float)
    label = np.full(len(out), None, dtype=object)
    label[rep <= 0] = CLASSES[0]
    label[(rep > 0) & (rep <= delta)] = CLASSES[1]
    label[expensive & walk] = CLASSES[2]
    label[expensive & ~walk] = CLASSES[3]
    label[~np.isfinite(rep) | (~np.isfinite(delta) & (rep > 0)) | out["no_model"].to_numpy(bool)] = None
    out["class"] = pd.Categorical(label, categories=list(CLASSES))
    out["fix"] = np.where(out["class"] == CLASSES[2], "reposition", np.where(out["class"] == CLASSES[3], "run", "none"))
    best = out["best_action"].fillna(-1).to_numpy(int)
    out["best_kind"] = np.where(best >= 0, KINDS[best], -1)
    out["best_angle"] = np.where(best >= 0, ANGLES[best], np.nan)
    return out


# WHAT IT DOES: unnecessary runs: continuous sequences (instants at 1 s) outside rest in which the observed action is run
#   or sprint; by the same peak rule, the run is unnecessary if at some sustained second resting was worth the same:
#   mean of two instants of (max_{rest} U - U(factual) + δ) >= 0.
# OUTPUT: one run per row (with at least two instants): start, end, number of instants, margin at the peak, unnecessary.
def unnecessary_runs(co: pd.DataFrame, delta_column: str = "delta") -> pd.DataFrame:
    running = ~co["is_rest"].astype(bool) & (KINDS[co["observed"].to_numpy(int)] >= RUN) & co["co"].notna() & co[delta_column].notna()
    t = co.loc[running].sort_values([*KEYS, "frame"]).reset_index(drop=True)
    columns = [*KEYS, "start", "end", "n_instants", "moment", "position_group", "margin", "unnecessary"]
    if len(t) < 2:
        return pd.DataFrame(columns=columns)
    new = np.ones(len(t), bool)
    a, b = _pairs(t, KEYS)
    new[b] = False
    t["_run"] = np.cumsum(new)
    margin = t["co_walk"].to_numpy(float) + t[delta_column].to_numpy(float)
    pairs = pd.DataFrame({"_run": t["_run"].to_numpy()[a], "margin": 0.5 * (margin[a] + margin[b])})
    peak = pairs.groupby("_run")["margin"].max()
    runs = t.groupby("_run").agg(
        match_id=("match_id", "first"), player_id=("player_id", "first"), period=("period", "first"), start=("frame", "first"),
        end=("frame", "last"), n_instants=("frame", "size"), moment=("moment", "first"), position_group=("position_group", "first"),
    )  # fmt: skip
    runs = runs.join(peak, how="inner")
    runs["unnecessary"] = runs["margin"] >= 0
    return runs[columns].reset_index(drop=True)

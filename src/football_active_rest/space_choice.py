"""Phase 3b: the choice test, the utility with the cost of leaving the trajectory and the opportunity cost.

NOTE (choice test): conditional logit per moment, leaving one match out, ONLY on the matches nobody had seen beforehand. V has to
add over energy + inertia and over threat-at-destination + energy + inertia.

NOTE (the utility, option (a)): U = V + (kappa / beta) I - (gamma / beta) E, with I = minus the distance to the inertial destination and
gamma >= 0. kappa / beta is the total cost of abandoning the current trajectory, estimated from the choices. It is compared
with U = V - lambda E (logit without inertia) and with U = V.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from football_active_rest.choice import fit_logit, log_likelihood
from football_active_rest.config import DELTA_QUANTILE, H5B_SEEN_MATCHES, MOMENTS, SPACE_SEED
from football_active_rest.inference import bootstrap_mean_by_match
from football_active_rest.space_value import N_ACTIONS

MODELS: dict[str, tuple[str, ...]] = {
    "I only": ("I",), "E + I": ("E", "I"), "V + E": ("V", "E"), "V + E + I": ("V", "E", "I"), "X + E + I": ("X", "E", "I"),
    "V + X + E + I": ("V", "X", "E", "I"),
}  # fmt: skip
INCREMENTS = (("V over E + I", "V + E + I", "E + I"), ("V over X + E + I", "V + X + E + I", "X + E + I"), ("V + E over I only", "V + E", "I only"))
H5B_REQUIRED = ("V over E + I", "V over X + E + I")


def block(t: pd.DataFrame, prefix: str) -> np.ndarray:
    return t[[f"{prefix}{k}" for k in range(N_ACTIONS)]].to_numpy(float)


# WHAT IT DOES: the (instants x actions) matrices. `value` = "v" (world C) or "n" (world C0).
def features(t: pd.DataFrame, value: str = "v") -> dict[str, np.ndarray]:
    return {"V": block(t, value), "E": block(t, "e"), "I": -block(t, "i"), "X": block(t, "x")}


def choice_sample(instants: pd.DataFrame) -> pd.DataFrame:
    t = instants.loc[instants["in_choice"].astype(bool)]
    ok = np.isfinite(block(t, "v")).all(axis=1) & np.isfinite(block(t, "n")).all(axis=1) & np.isfinite(block(t, "x")).all(axis=1)
    return t.loc[ok].reset_index(drop=True)


def _stack(x: dict, attrs: tuple[str, ...]) -> np.ndarray:
    return np.stack([x[a] for a in attrs], axis=2)


# WHAT IT DOES: the models of ONE moment, leaving one match out: likelihood gains with CI by match bootstrap and the
#   coefficients with all matches.
# INPUT -> OUTPUT: choice instants of one moment -> (rows of gains, rows of coefficients).
def likelihood_moment(args) -> tuple[list, list]:
    t, moment, label, n_boot = args
    x = features(t)
    chosen = t["observed"].to_numpy(int)
    games, index = np.unique(t["match_id"].to_numpy(), return_inverse=True)
    ll, coefficients = {}, []
    for name, attrs in MODELS.items():
        m = _stack(x, attrs)
        full = fit_logit(m, chosen)
        ll[name] = np.zeros(len(t))
        for g in range(len(games)):
            test = index == g
            ll[name][test] = log_likelihood(m[test], chosen[test], fit_logit(m[~test], chosen[~test], start=full))
        coefficients.append({"sample": label, "moment": moment, "model": name, **{a: float(v) for a, v in zip(attrs, full)}, "out_of_sample_ll": float(ll[name].mean())})
    gains = []
    for gain, better, base in INCREMENTS:
        mean, low, high = bootstrap_mean_by_match(ll[better] - ll[base], t["match_id"].to_numpy(), n_boot=n_boot, seed=SPACE_SEED)
        gains.append({"sample": label, "moment": moment, "gain": gain, "n": len(t), "matches": len(games), "mean": mean, "ci_low": low, "ci_high": high})
        if "batch" in t.columns:
            for lot in ("A", "B"):
                rows = (t["batch"].astype(str) == lot).to_numpy()
                if rows.any():
                    mean, low, high = bootstrap_mean_by_match((ll[better] - ll[base])[rows], t["match_id"].to_numpy()[rows], n_boot=n_boot, seed=SPACE_SEED)
                    gains.append({"sample": f"{label}, batch {lot}", "moment": moment, "gain": gain, "n": int(rows.sum()), "matches": len(np.unique(t["match_id"].to_numpy()[rows])), "mean": mean, "ci_low": low, "ci_high": high})
    return gains, coefficients


# WHAT IT DOES: the choice test: it passes if, in the 4 moments, the two required gains have a CI whose lower limit excludes 0 and the beta of V in the
#   V + E + I model is positive.
# INPUT -> OUTPUT: tables of gains and coefficients of the confirmatory sample -> (passes, one row per moment).
def h5b_verdict(gains: pd.DataFrame, coefficients: pd.DataFrame, sample: str = "confirmatory") -> tuple[bool, pd.DataFrame]:
    rows = []
    for moment in MOMENTS:
        g = gains[(gains["sample"] == sample) & (gains["moment"] == moment)].set_index("gain")
        c = coefficients[(coefficients["sample"] == sample) & (coefficients["moment"] == moment) & (coefficients["model"] == "V + E + I")]
        if g.empty or c.empty:
            rows.append({"moment": moment, "passes": False})
            continue
        item = {"moment": moment, **{name: bool(g.loc[name, "ci_low"] > 0) for name in H5B_REQUIRED}, "β of V > 0": bool(c["V"].iloc[0] > 0)}
        item["passes"] = all(item[k] for k in (*H5B_REQUIRED, "β of V > 0"))
        rows.append(item)
    table = pd.DataFrame(rows)
    return bool(table["passes"].all()), table


def confirmatory(t: pd.DataFrame, seen: tuple[int, ...] = H5B_SEEN_MATCHES) -> pd.DataFrame:
    return t.loc[~t["match_id"].isin(seen)].reset_index(drop=True)


# --- utility ----------------------------------------------------------------------------------------------------------------

# The three utilities: (a) with inertia; value and energy; value only.
TRAJECTORY, ENERGY, TACTICAL = "trajectory", "energy", "tactical"


# WHAT IT DOES: the fit of one of the utilities, always with gamma >= 0. Since the likelihood is concave, if the free optimum has
#   gamma < 0 the constrained optimum has gamma = 0. `mode`: TRAJECTORY = logit V + E + I (option (a)); ENERGY = logit V + E, without
#   inertia; TACTICAL = U = V (there is nothing to estimate beyond beta).
# INPUT -> OUTPUT: matrices V, E, I and choices -> dict: beta, kappa, gamma, gamma_free, kappa_ratio, lambda, usable.
def fit_utility(x: dict, chosen: np.ndarray, start: np.ndarray | None = None, mode: str = TRAJECTORY) -> dict:
    if mode == TACTICAL:
        beta = float(fit_logit(_stack(x, ("V",)), chosen)[0])
        return {"beta": beta, "kappa": 0.0, "gamma": 0.0, "gamma_free": np.nan, "kappa_ratio": 0.0, "lambda": 0.0, "usable": True, "theta": None}
    attrs = ("V", "E", "I") if mode == TRAJECTORY else ("V", "E")
    theta = fit_logit(_stack(x, attrs), chosen, start=start)
    beta, gamma = float(theta[0]), float(-theta[1])
    kappa = float(theta[2]) if mode == TRAJECTORY else 0.0
    free = gamma
    if gamma < 0:
        constrained = fit_logit(_stack(x, tuple(a for a in attrs if a != "E")), chosen)
        beta, gamma = float(constrained[0]), 0.0
        kappa = float(constrained[1]) if mode == TRAJECTORY else 0.0
    usable = beta > 0 and kappa >= 0
    return {
        "beta": beta, "kappa": kappa, "gamma": gamma, "gamma_free": free, "kappa_ratio": kappa / beta if usable else np.nan,
        "lambda": gamma / beta if usable else np.nan, "usable": usable, "theta": theta,
    }  # fmt: skip


def utility(v, e, distance, kappa_ratio, lam):
    return v - kappa_ratio * distance - lam * e


# WHAT IT DOES: delta at the NON-rest choice instants: P75 (and P50, P90) of max U - U(factual); `delta_observed` is the
#   earlier version, with the observed action in place of the factual.
def regret_thresholds(t: pd.DataFrame, kappa_ratio: float, lam: float, value: str = "v", quantile: float = DELTA_QUANTILE) -> dict:
    t = t.loc[~t["is_rest"].astype(bool)]
    empty = {"delta": np.nan, "delta_p50": np.nan, "delta_p90": np.nan, "delta_observed": np.nan}
    if len(t) == 0 or not np.isfinite(kappa_ratio):
        return empty
    u = utility(block(t, value), block(t, "e"), block(t, "i"), kappa_ratio, lam)
    best = u.max(axis=1)
    observed = best - u[np.arange(len(t)), t["observed"].to_numpy(int)]
    uf = utility(t[f"{value}f"].to_numpy(float), t["ef"].to_numpy(float), t["if"].to_numpy(float), kappa_ratio, lam)
    ok = t["factual_eligible"].to_numpy(bool) & np.isfinite(uf)
    if not ok.any():
        return {**empty, "delta_observed": float(np.quantile(observed, quantile))}
    factual = best[ok] - uf[ok]
    return {
        "delta": float(np.quantile(factual, quantile)), "delta_p50": float(np.quantile(factual, 0.5)),
        "delta_p90": float(np.quantile(factual, 0.9)), "delta_observed": float(np.quantile(observed, quantile)),
    }  # fmt: skip


# WHAT IT DOES: the parameters of ONE moment for each match (fit and delta on the others) and with all (match_id = -1).
def params_moment(args) -> list:
    t, moment, value, mode = args
    x = features(t, value)
    chosen = t["observed"].to_numpy(int)
    match = t["match_id"].to_numpy()
    everyone = fit_utility(x, chosen, mode=mode)
    rows = []
    for held in (*np.unique(match), -1):
        train = match != held
        fit = everyone if held == -1 else fit_utility({k: v[train] for k, v in x.items()}, chosen[train], start=everyone["theta"], mode=mode)
        thresholds = regret_thresholds(t.loc[train], fit["kappa_ratio"], fit["lambda"], value)
        rows.append({"moment": moment, "match_id": int(held), **{k: v for k, v in fit.items() if k != "theta"}, **thresholds})
    return rows


# WHAT IT DOES: the same parameters with lambda multiplied by `factor` and delta recomputed in each training match (the
#   sensitivity curve).
def scale_lambda(instants: pd.DataFrame, params: pd.DataFrame, factor: float, value: str = "v") -> pd.DataFrame:
    t = choice_sample(instants)
    by_moment = {m: g for m, g in t.groupby(t["moment"].astype(str))}
    rows = []
    for r in params.to_dict("records"):
        g = by_moment[r["moment"]]
        lam = r["lambda"] * factor
        rows.append({**r, "lambda": lam, **regret_thresholds(g.loc[g["match_id"] != r["match_id"]], r["kappa_ratio"], lam, value)})
    return pd.DataFrame(rows)


# WHAT IT DOES: the opportunity cost of each grid instant, with the parameters of the matches other than its own. It has the
#   columns that `opportunity.classify_rest` and `opportunity.unnecessary_runs` expect.
def space_opportunity_cost(instants: pd.DataFrame, params: pd.DataFrame, value: str = "v") -> pd.DataFrame:
    from football_active_rest.opportunity import IS_REST_ACTION

    t = instants.loc[instants["grid"].astype(bool)].reset_index(drop=True)
    columns = ["beta", "kappa_ratio", "lambda", "delta", "delta_p50", "delta_p90", "delta_observed"]
    look = params.set_index(["moment", "match_id"])[columns]
    par = look.reindex(pd.MultiIndex.from_arrays([t["moment"].astype(str), t["match_id"]])).reset_index(drop=True)
    kr, lam = par["kappa_ratio"].to_numpy(float), par["lambda"].to_numpy(float)
    u = utility(block(t, value), block(t, "e"), block(t, "i"), kr[:, None], lam[:, None])
    uf = utility(t[f"{value}f"].to_numpy(float), t["ef"].to_numpy(float), t["if"].to_numpy(float), kr, lam)
    ok = t["factual_eligible"].to_numpy(bool) & np.isfinite(uf) & np.isfinite(u).all(axis=1)
    safe = np.where(ok[:, None], u, 0.0)
    best, rest_best = safe.max(axis=1), safe[:, IS_REST_ACTION].max(axis=1)
    keep = [c for c in ("match_id", "batch", "frame", "period", "player_id", "team", "moment", "position_group", "is_rest", "rest_start", "inside_rest", "context_conf", "observed", "ball_xt", "factual_eligible") if c in t.columns]
    out = t[keep].copy()
    for c in columns:
        out[c] = par[c].to_numpy(float)
    out["no_lambda"] = ~np.isfinite(kr)  # name that `classify_rest` expects: the moment has no model
    out["u_factual"] = np.where(ok, uf, np.nan)
    out["co"] = np.where(ok, best - uf, np.nan)
    out["co_walk"] = np.where(ok, rest_best - uf, np.nan)
    out["co_run"] = np.where(ok, best - rest_best, np.nan)
    out["best"] = np.where(ok, safe.argmax(axis=1), -1)
    # where the CO comes from: the best action against the factual, in value, inertia and energy (the three add up to the CO)
    rows, chosen = np.arange(len(t)), safe.argmax(axis=1)
    out["d_value"] = np.where(ok, block(t, value)[rows, chosen] - t[f"{value}f"].to_numpy(float), np.nan)
    out["d_inertia"] = np.where(ok, -kr * (block(t, "i")[rows, chosen] - t["if"].to_numpy(float)), np.nan)
    out["d_energy"] = np.where(ok, -lam * (block(t, "e")[rows, chosen] - t["ef"].to_numpy(float)), np.nan)
    return out


# WHAT IT DOES: for the peak instant of each classified rest, the components of the CO at that instant.
def peak_parts(rests: pd.DataFrame, co: pd.DataFrame) -> pd.DataFrame:
    keys = ["match_id", "player_id", "period"]
    peaks = rests.dropna(subset=["class"])[[*keys, "rest_start", "peak_frame"]].astype({"peak_frame": "int64"})
    parts = co[[*keys, "frame", "co", "d_value", "d_inertia", "d_energy"]].rename(columns={"frame": "peak_frame", "co": "co_peak"})
    return peaks.merge(parts, on=[*keys, "peak_frame"], how="left", validate="one_to_one").drop(columns="peak_frame")


# WHAT IT DOES: is the real direction of the off_ball_run runs among the 2 best of 8 sprints? For V, U, placebo, inertia and "towards
#   the ball" (chance 0.25).
def run_direction_hits(instants: pd.DataFrame, params: pd.DataFrame) -> pd.DataFrame:
    from football_active_rest.opportunity import KINDS
    from football_active_rest.simulate import SPRINT

    t = instants.loc[instants["is_obr"].astype(bool)].reset_index(drop=True)
    look = params.set_index(["moment", "match_id"])[["kappa_ratio", "lambda"]]
    par = look.reindex(pd.MultiIndex.from_arrays([t["moment"].astype(str), t["match_id"]])).reset_index(drop=True)
    u = utility(block(t, "v"), block(t, "e"), block(t, "i"), par["kappa_ratio"].to_numpy(float)[:, None], par["lambda"].to_numpy(float)[:, None])
    scores = {"V": block(t, "v"), "U": u, "threat at destination": block(t, "x"), "inertia": -block(t, "i"), "toward the ball": -block(t, "b")}
    sprints = np.flatnonzero(KINDS == SPRINT)
    chosen = t["real_dir"].to_numpy(int)
    out = t[["match_id", "moment"]].copy()
    for name, score in scores.items():
        mine = score[np.arange(len(t)), chosen]
        hit = ((score[:, sprints] > mine[:, None]).sum(axis=1) < 2).astype(float)
        out[name] = np.where(np.isfinite(score[:, sprints]).all(axis=1), hit, np.nan)
    return out

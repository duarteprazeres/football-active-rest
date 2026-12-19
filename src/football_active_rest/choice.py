"""Phase 3: the exchange rate between value and energy, estimated from real choices (conditional logit), and the threshold δ.

NOTE (the model): at each instant the player "chose" the candidate whose destination ended up closest to where he actually went.
P(a) = exp(beta V(a) - gamma E(a)) / sum. lambda = gamma / beta converts energy (J/kg) into units of V. (The energy
relative to the factual one, Delta E, differs from E by a constant at each instant, which cancels out.)

NOTE (out of sample): the lambda and δ used in a match come from the OTHER 19. Errors resample whole matches.

NOTE (what this fit tests, H5): beta > 0 with a CI excluding 0 means that players move to where the model
says there is more value. If beta is not positive, the opportunity cost of that moment has no basis.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from football_active_rest.config import DELTA_QUANTILE, MOMENTS
from football_active_rest.inference import bootstrap_mean_by_match

N_ACTIONS = 25
# Models compared out of sample: attributes of each ("V" value, "E" energy, "I" minus the distance to inertia).
MODELS: dict[str, tuple[str, ...]] = {
    "equiprobable": (), "energy_only": ("E",), "inertia_only": ("I",), "value_plus_energy": ("V", "E"),
    "value_plus_energy_inertia": ("V", "E", "I"),
}  # fmt: skip
MAIN = "value_plus_energy"


def _block(t: pd.DataFrame, prefix: str) -> np.ndarray:
    return t[[f"{prefix}{k}" for k in range(N_ACTIONS)]].to_numpy(float)


# WHAT IT DOES: the (instants x actions) matrices of the attributes. `walk_cost` multiplies the energy of the steps at
#   rest speed (1 = main version; 0.5 = walking sensitivity).
def features(t: pd.DataFrame, walk_cost: float = 1.0) -> dict[str, np.ndarray]:
    return {"V": _block(t, "v"), "E": _block(t, "e") - (1.0 - walk_cost) * _block(t, "w"), "I": -_block(t, "i")}


# WHAT IT DOES: conditional logit by Newton with a half step if the likelihood falls. With no attributes it returns an empty array.
# INPUT -> OUTPUT: X (N, A, p), choice (N,), weight per row, starting point -> coefficients (p,).
def fit_logit(x: np.ndarray, chosen: np.ndarray, weight: np.ndarray | None = None, start: np.ndarray | None = None, tol: float = 1e-8, iterations: int = 60) -> np.ndarray:
    n, _, p = x.shape
    if p == 0:
        return np.zeros(0)
    w = np.ones(n) if weight is None else np.asarray(weight, float)
    picked = x[np.arange(n), chosen]

    def evaluate(theta):
        u = x @ theta
        u -= u.max(axis=1, keepdims=True)
        prob = np.exp(u)
        total = prob.sum(axis=1)
        prob /= total[:, None]
        ll = float(w @ (u[np.arange(n), chosen] - np.log(total)))
        mean = np.einsum("na,nap->np", prob, x)
        grad = w @ (picked - mean)
        hess = np.einsum("n,na,nap,naq->pq", w, prob, x, x, optimize=True) - (w[:, None] * mean).T @ mean
        return ll, grad, hess

    theta = np.zeros(p) if start is None else np.array(start, float)
    ll, grad, hess = evaluate(theta)
    for _ in range(iterations):
        step = np.linalg.solve(hess + 1e-10 * np.eye(p), grad)
        scale = 1.0
        while True:
            new = evaluate(theta + scale * step)
            if new[0] >= ll - 1e-9 or scale < 1e-4:
                break
            scale /= 2.0
        theta = theta + scale * step
        done = abs(new[0] - ll) <= tol * (abs(ll) + 1.0)
        ll, grad, hess = new
        if done:
            break
    return theta


def log_likelihood(x: np.ndarray, chosen: np.ndarray, theta: np.ndarray) -> np.ndarray:
    n, a, p = x.shape
    u = x @ theta if p else np.zeros((n, a))
    top = u.max(axis=1, keepdims=True)
    return u[np.arange(n), chosen] - top[:, 0] - np.log(np.exp(u - top).sum(axis=1))


# WHAT IT DOES: the instants that enter the fit: choice instants with finite V in all actions.
def choice_sample(instants: pd.DataFrame) -> pd.DataFrame:
    t = instants.loc[instants["in_choice"].astype(bool)]
    return t.loc[np.isfinite(_block(t, "v")).all(axis=1)].reset_index(drop=True)


# WHAT IT IS: the result of the fit.
#   params:  per moment and left-out match (match_id) and fit with all (match_id = -1): beta, gamma, lambda, delta
#            (and delta_p50, delta_p90, delta_factual);
#   fit:     per moment: beta, gamma, lambda with all matches and 95% CI by match bootstrap;
#   likelihood: per moment and model, the mean out-of-sample log-likelihood and the difference to the main one, with CI.
@dataclass
class ChoiceModel:
    params: pd.DataFrame
    fit: pd.DataFrame
    likelihood: pd.DataFrame

    def lookup(self, moment: str, match_id: int) -> pd.Series:
        hit = self.params[(self.params["moment"] == moment) & (self.params["match_id"] == match_id)]
        if hit.empty:
            raise KeyError(f"no parameters for {moment} leaving match {match_id} out")
        return hit.iloc[0]

    def to_dict(self) -> dict:
        return {name: getattr(self, name).to_dict(orient="records") for name in ("params", "fit", "likelihood")}

    @staticmethod
    def from_dict(d: dict) -> ChoiceModel:
        return ChoiceModel(*(pd.DataFrame(d[name]) for name in ("params", "fit", "likelihood")))


def _economics(theta: np.ndarray) -> tuple[float, float, float]:
    beta, gamma = float(theta[0]), float(-theta[1])
    return beta, gamma, gamma / beta if beta > 0 else float("nan")


# WHAT IT DOES: δ of a moment: the percentile of the "regret" max_a U(a) - U(observed action) over the NON-rest choice instants of
#   the training matches. Also with the factual in place of the observed action.
def regret_thresholds(t: pd.DataFrame, lam: float, walk_cost: float = 1.0, quantile: float = DELTA_QUANTILE) -> dict:
    t = t.loc[~t["is_rest"].astype(bool)]
    if len(t) == 0 or not np.isfinite(lam):
        return {"delta": np.nan, "delta_p50": np.nan, "delta_p90": np.nan, "delta_factual": np.nan}
    x = features(t, walk_cost)
    u = x["V"] - lam * x["E"]
    regret = u.max(axis=1) - u[np.arange(len(t)), t["observed"].to_numpy(int)]
    ok = t["factual_eligible"].to_numpy(bool) & np.isfinite(t["vf"].to_numpy(float)) & np.isfinite(t["ef"].to_numpy(float))
    ef = t["ef"].to_numpy(float) - (1.0 - walk_cost) * t["wf"].to_numpy(float)
    factual = u.max(axis=1)[ok] - (t["vf"].to_numpy(float)[ok] - lam * ef[ok])
    return {
        "delta": float(np.quantile(regret, quantile)), "delta_p50": float(np.quantile(regret, 0.5)),
        "delta_p90": float(np.quantile(regret, 0.9)), "delta_factual": float(np.quantile(factual, quantile)) if ok.any() else np.nan,
    }  # fmt: skip


def _fit_moment(args) -> tuple[list, dict, list]:
    t, moment, n_boot, seed, walk_cost = args
    x = features(t, walk_cost)
    chosen = t["observed"].to_numpy(int)
    games, index = np.unique(t["match_id"].to_numpy(), return_inverse=True)
    stack = {name: np.stack([x[a] for a in attrs], axis=2) if attrs else np.zeros((len(t), N_ACTIONS, 0)) for name, attrs in MODELS.items()}
    full = {name: fit_logit(m, chosen) for name, m in stack.items()}
    ll = {name: np.full(len(t), np.nan) for name in MODELS}
    params = []
    for g, match_id in enumerate(games):
        train, test = index != g, index == g
        for name, m in stack.items():
            theta = fit_logit(m[train], chosen[train], start=full[name])
            ll[name][test] = log_likelihood(m[test], chosen[test], theta)
            if name == MAIN:
                beta, gamma, lam = _economics(theta)
                params.append({"moment": moment, "match_id": int(match_id), "beta": beta, "gamma": gamma, "lambda": lam, **regret_thresholds(t.loc[train], lam, walk_cost)})
    beta, gamma, lam = _economics(full[MAIN])
    params.append({"moment": moment, "match_id": -1, "beta": beta, "gamma": gamma, "lambda": lam, **regret_thresholds(t, lam, walk_cost)})

    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, 3))
    for b in range(n_boot):
        times = np.bincount(rng.integers(0, len(games), len(games)), minlength=len(games))
        weight = times[index].astype(float)
        keep = weight > 0
        boot[b] = _economics(fit_logit(stack[MAIN][keep], chosen[keep], weight[keep], start=full[MAIN], tol=1e-7))
    fit = {"moment": moment, "n": len(t), "games": len(games), "beta": beta, "gamma": gamma, "lambda": lam}
    for k, name in enumerate(("beta", "gamma", "lambda")):
        values = boot[:, k][np.isfinite(boot[:, k])]
        fit[f"{name}_low"], fit[f"{name}_high"] = (np.quantile(values, [0.025, 0.975]) if len(values) else (np.nan, np.nan))
        fit[f"{name}_se"] = float(values.std(ddof=1)) if len(values) > 1 else np.nan
    fit["gamma_inertia"] = float(full["value_plus_energy_inertia"][2])
    fit["beta_with_inertia"] = float(full["value_plus_energy_inertia"][0])

    rows = []
    match = t["match_id"].to_numpy()
    for name in MODELS:
        mean, low, high = bootstrap_mean_by_match(ll[name], match)
        diff, dlow, dhigh = bootstrap_mean_by_match(ll[MAIN] - ll[name], match)
        rows.append({"moment": moment, "model": name, "n": len(t), "ll": mean, "ll_low": low, "ll_high": high, "main_minus_model": diff, "diff_low": dlow, "diff_high": dhigh})
    return params, fit, rows


# WHAT IT DOES: fits the choice model per moment, leaving each match out, with the four comparison references, the
#   match bootstrap and the δ of each test match.
# PARAMETERS: `walk_cost` (walking sensitivity); `workers` > 1 fits the moments in separate processes.
# INPUT -> OUTPUT: instants (`compute_instants`) -> ChoiceModel.
def fit_choice_model(instants: pd.DataFrame, n_boot: int = 2000, seed: int = 20261203, walk_cost: float = 1.0, workers: int = 1) -> ChoiceModel:
    t = choice_sample(instants)
    jobs = [(t.loc[t["moment"] == m].reset_index(drop=True), m, n_boot, seed, walk_cost) for m in MOMENTS if (t["moment"] == m).any()]
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers) as ex:
            results = list(ex.map(_fit_moment, jobs))
    else:
        results = [_fit_moment(j) for j in jobs]
    return ChoiceModel(
        pd.DataFrame([r for p, _, _ in results for r in p]), pd.DataFrame([f for _, f, _ in results]),
        pd.DataFrame([r for _, _, rows in results for r in rows]),
    )  # fmt: skip

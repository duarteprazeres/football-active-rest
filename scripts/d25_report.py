"""TRIAL: the tables built from what `rehearsal_d25.py` saved -> a markdown report in docs/results/.

NOTE: everything comes from match 1874553 (and from the example plays, when their table exists); nothing is confirmatory.
"""
import json

import numpy as np
import pandas as pd

import rehearsal_d25 as r
from football_active_rest.choice import fit_logit, log_likelihood
from football_active_rest.config import FRAME_RATE_HZ, MATCH_IDS, Paths
from football_active_rest.provenance import result_header
from football_active_rest.simulate import RUN, SPRINT
from football_active_rest.space_choice import block
from football_active_rest.space_readings import CLASSES, REST_KEYS, classify_reposition, readings, reposition_thresholds, with_thresholds
from football_active_rest.space_value import N_ACTIONS

BEHIND_M, EMPTY_M, OVERLAP_M, AWAY_M = 0.5, 10.0, 2.0, 0.5
DEF = ("def_org", "def_trans")
H3 = ("line centred h=3", "line causal h=3", "ball h=3", "T only h=3", "n0 only h=3")
FOLDS, BLOCK_FRAMES = 5, 5 * 60 * FRAME_RATE_HZ
KEYS = r.KEYS


def md(t: pd.DataFrame, digits: int = 3) -> str:
    return t.to_markdown(index=False, floatfmt=f".{digits}f")


# WHAT IT DOES: the table of defending instants with the V (and the drop, and the energy) of a variant at h = 3 s.
def variant_table(saved: pd.DataFrame, values, name: str) -> pd.DataFrame:
    columns = {}
    for prefix in ("v", "e", "d"):
        array = values[f"{name}|{prefix}"]
        columns.update({f"{prefix}{a}": array[:, a] for a in range(N_ACTIONS)})
        if prefix != "e":
            columns[f"{prefix}f"] = array[:, N_ACTIONS]
    columns["observed"] = values[f"{name}|observed"]
    return saved.assign(**columns)


def calibrate(table: pd.DataFrame) -> pd.DataFrame:
    dummy = table.iloc[[0]].assign(match_id=0, in_choice=False)
    thresholds = reposition_thresholds(pd.concat([table, dummy], ignore_index=True))
    thresholds = thresholds[thresholds["match_id"] == 0]
    return with_thresholds(table, pd.concat([thresholds.assign(match_id=m) for m in table["match_id"].unique()], ignore_index=True))


# WHAT IT DOES: the fixed 3 s actions chosen by each version at the rest instants (read by the `fixed` stage).
def fixed_choices(paths: Paths) -> pd.DataFrame:
    everything = r.instants(paths)
    d22 = readings(everything)
    out = everything.assign(d22_walk=d22["best_walk"].to_numpy(), d22_run=d22["best_run"].to_numpy(), new_walk=-1, new_run=-1)
    saved = r.defending(paths)
    new = readings(variant_table(saved, np.load(r.folder(paths) / "values.npz"), "ball h=3"))
    choice = pd.DataFrame({"new_walk": new["best_walk"].to_numpy(), "new_run": new["best_run"].to_numpy()}, index=pd.MultiIndex.from_frame(saved[KEYS]))
    key = pd.MultiIndex.from_frame(out[KEYS])
    defence = out["moment"].str.startswith("def").to_numpy()
    for column in ("new_walk", "new_run"):
        out.loc[defence, column] = choice[column].reindex(key[defence]).to_numpy()
    keep = ["match_id", "frame", "period", "player_id", "team", "moment", "d22_walk", "d22_run", "new_walk", "new_run"]
    return out.loc[out["is_rest"].astype(bool), keep]


# --- causal H5b -----------------------------------------------------------------------------------------------------------


def block_ci(diff: np.ndarray, blocks: np.ndarray, n_boot: int = 2000, seed: int = 20261204):
    ids, index = np.unique(blocks, return_inverse=True)
    total, count = np.bincount(index, diff), np.bincount(index)
    pick = np.random.default_rng(seed).integers(0, len(ids), (n_boot, len(ids)))
    means = total[pick].sum(axis=1) / count[pick].sum(axis=1)
    return float(diff.mean()), *np.quantile(means, [0.025, 0.975])


def interval(x) -> str:
    return f"{x[0]:+.4f} [{x[1]:+.4f}; {x[2]:+.4f}]"


def likelihoods(saved: pd.DataFrame, values):
    gains, paired, direction = [], [], []
    names = [v[0] for v in r.VARIANTS]
    for moment in DEF:
        rows = np.flatnonzero(((saved["moment"] == moment) & saved["in_choice"].astype(bool)).to_numpy())
        base = saved.iloc[rows]
        blocks = base["period"].to_numpy(np.int64) * 1000 + base["frame"].to_numpy(np.int64) // BLOCK_FRAMES
        fold = np.unique(blocks, return_inverse=True)[1] % FOLDS
        ll = {}
        for name in names:
            get = lambda k: values[f"{name}|{k}"][rows][:, :N_ACTIONS].astype(float)
            chosen = values[f"{name}|observed"][rows].astype(int)

            def scaled(m):
                centred = m - m.mean(axis=1, keepdims=True)
                return centred / (float(centred.std()) or 1.0)

            x = {"V": scaled(get("v")), "E": get("e"), "I": -get("i"), "X": scaled(get("x"))}
            beta = None
            for attrs in (("E", "I"), ("V", "E", "I"), ("X", "E", "I"), ("V", "X", "E", "I")):
                m = np.stack([x[a] for a in attrs], axis=2)
                full = fit_logit(m, chosen)
                out = np.zeros(len(rows))
                for k in range(FOLDS):
                    out[fold == k] = log_likelihood(m[fold == k], chosen[fold == k], fit_logit(m[fold != k], chosen[fold != k], start=full))
                ll[(name, attrs)] = out
                if attrs == ("V", "E", "I"):
                    beta = float(full[0])
            gains.append({
                "moment": moment, "variant": name, "n": len(rows), "V over E + I": interval(block_ci(ll[(name, ("V", "E", "I"))] - ll[(name, ("E", "I"))], blocks)),
                "V over xT + E + I": interval(block_ci(ll[(name, ("V", "X", "E", "I"))] - ll[(name, ("X", "E", "I"))], blocks)), "β of V": beta,
            })  # fmt: skip
            score = values[f"{name}|v"][rows][:, :N_ACTIONS]
            for kind, label in ((RUN, "run"), (SPRINT, "sprint")):
                take = np.flatnonzero(r.KINDS[chosen] == kind)
                mine = score[take, chosen[take]][:, None]
                better = ((score[take] > mine) & (r.KINDS[None, :] == kind)).sum(axis=1)
                direction.append({"moment": moment, "variant": name, "observed": label, "n": len(take), "top-2": float((better < 2).mean()) if len(take) else np.nan})
        for h in (1, 3):
            for name in (f"ball h={h}", f"T only h={h}", f"n0 only h={h}"):
                ref = f"line causal h={h}"
                paired.append({
                    "moment": moment, "comparison": f"{name} − {ref}",
                    "difference in V + E + I": interval(block_ci(ll[(name, ("V", "E", "I"))] - ll[(ref, ("V", "E", "I"))], blocks)),
                    "difference in V + X + E + I": interval(block_ci(ll[(name, ("V", "X", "E", "I"))] - ll[(ref, ("V", "X", "E", "I"))], blocks)),
                })  # fmt: skip
    return pd.DataFrame(gains), pd.DataFrame(paired), pd.DataFrame(direction)


def fixed_readings(saved: pd.DataFrame, values, vr: pd.DataFrame):
    rows, tables = [], {}
    for name in H3:
        table = calibrate(readings(variant_table(saved, values, name)))
        tables[name] = table
        cls = classify_reposition(table).merge(vr, on=REST_KEYS, how="left")
        for moment in DEF:
            e = table[table["is_rest"].astype(bool) & table["co_walk"].notna() & table["delta"].notna() & (table["moment"].astype(str) == moment)]
            c = cls[(cls["peak_moment"] == moment) & cls["class"].notna()]
            onset = cls[(cls["onset"] == moment) & cls["VR"].notna()]
            rows.append({
                "moment": moment, "variant": name, "reposition": (c["class"].astype(str) == CLASSES[1]).mean(), "rests": len(c),
                "Spearman CO_walk × ball xT": e["co_walk"].rank().corr(e["ball_xt"].rank()),
                "Spearman CO_walk of the rest × VR": onset["VR"].rank().corr(onset["co_walk_rep"].rank()), "rests with VR": len(onset),
            })  # fmt: skip
    return pd.DataFrame(rows), tables


# --- in the real world ----------------------------------------------------------------------------------------------------------


# WHAT IT DOES: one row per (rest instant, version, mode) with the measures of the fixed trajectories, of the main MPC and of
#   what the player did.
def paths_table(paths: Paths):
    fixed = pd.read_parquet(r.folder(paths) / "fixed.parquet")
    mpc = pd.read_parquet(r.folder(paths) / "mpc.parquet")
    old = pd.read_parquet(r.folder(paths) / "mpc_d22.parquet")
    parts = [t[(t["config"] == "main") & t["is_rest"]].assign(version=name) for t, name in ((mpc, "static line + MPC"), (old, "static line (current) + MPC"))]
    both = pd.concat([fixed, *[p[[c for c in p.columns if c in fixed.columns or c in KEYS]] for p in parts]], ignore_index=True)
    fact = fixed[fixed["version"] == "what_it_did"].set_index(["frame", "player_id"])
    key = pd.MultiIndex.from_frame(both[["frame", "player_id"]])
    for column in ("corridor", "abs_y", "ball_dist", "ball_mean", "ball_end", "d22_mean", "d22_end", "off_mean", "off_end"):
        both[f"fact_{column}"] = fact[column].reindex(key).to_numpy()
    return both, mpc


# WHAT IT DOES: the gain relative to what the player did, in % of the danger conceded by what the player did, over the sum of the instants (the rulers have
#   very different scales; the "ball" ruler sums a probability, so its values are small).
def relative(e: pd.DataFrame, name: str) -> float:
    gain, base = (e[name] - e[f"fact_{name}"]).sum(), -e[f"fact_{name}"].sum()
    return float(100.0 * gain / base) if base else np.nan


def defence_table(t: pd.DataFrame, subset: dict | None = None) -> pd.DataFrame:
    rows = []
    d = t[t["moment"].astype(str).str.startswith("def")]
    for mode in ("walk", "run"):
        for version in ("what_it_did", "static line (current)", "static line (current) + MPC", "static line, causal speeds", "static line + MPC"):
            e = d[(d["version"] == version) & (d["mode"] == ("factual" if version == "what_it_did" else mode))]
            if subset is not None:
                if version == "what_it_did":
                    continue
                mark = subset[(version, mode)]
                e = e[pd.MultiIndex.from_frame(e[["frame", "player_id"]]).isin(mark)]
            rows.append({
                "mode": "rest" if mode == "walk" else "run", "version": version, "n": len(e),
                "behind the real line (t+3)": (e["behind_end"] > BEHIND_M).mean(), "time behind the real line": e["behind_share"].mean(),
                "empty space (> 10 m from any opponent)": (e["foe_end"] > EMPTY_M).mean(),
                "moves away from the ball–goal corridor relative to what the player did": (e["corridor"] > e["fact_corridor"] + AWAY_M).mean(),
                "Δ distance to the corridor (m)": (e["corridor"] - e["fact_corridor"]).mean(), "Δ |y| (m; negative = inside)": (e["abs_y"] - e["fact_abs_y"]).mean(),
                "Δ distance to the ball (m)": (e["ball_dist"] - e["fact_ball_dist"]).mean(), "within 2 m of a teammate (t+3)": (e["mate_end"] < OVERLAP_M).mean(),
                "less danger, \"ball\" ruler, window mean (%)": relative(e, "ball_mean"), "same at t+3 (%)": relative(e, "ball_end"),
                "less danger, reference ruler, mean (%)": relative(e, "d22_mean"), "same, reference ruler, at t+3 (%)": relative(e, "d22_end"),
                "energy (J/kg)": e["energy"].mean(),
            })  # fmt: skip
    return pd.DataFrame(rows)


def attack_table(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    d = t[t["moment"].astype(str).str.startswith("off")]
    for mode in ("walk", "run"):
        for version in ("what_it_did", "static line (current)", "static line, causal speeds", "static line + MPC"):
            e = d[(d["version"] == version) & (d["mode"] == ("factual" if version == "what_it_did" else mode))]
            rows.append({
                "mode": "rest" if mode == "walk" else "run", "version": version, "n": len(e), "offside relative to the real line (t+3)": (e["offside_end"] > BEHIND_M).mean(),
                "time offside": e["offside_share"].mean(), "within 2 m of a teammate at t+3": (e["mate_end"] < OVERLAP_M).mean(),
                "comes within 2 m of a teammate": (e["mate_min"] < OVERLAP_M).mean(), "real offensive V gain, window mean": (e["off_mean"] - e["fact_off_mean"]).mean(),
                "same at t+3": (e["off_end"] - e["fact_off_end"]).mean(), "energy (J/kg)": e["energy"].mean(),
            })  # fmt: skip
    return pd.DataFrame(rows)


# WHAT IT DOES: the opportunity cost of the MPC (window mean of the "ball" ruler, rest ghost − what the player did), with δ and persistence.
def mpc_readings(saved: pd.DataFrame, mpc: pd.DataFrame, vr: pd.DataFrame, ruler: str = "ball", label: str = "ball + MPC (real world)"):
    walk = mpc[(mpc["config"] == "main") & (mpc["mode"] == "walk") & mpc["moment"].str.startswith("def")]
    co = pd.Series((walk[f"{ruler}_mean"] - walk[f"fact_{ruler}_mean"]).to_numpy(), index=pd.MultiIndex.from_frame(walk[["frame", "player_id"]]))
    table = readings(saved)
    value = co.reindex(pd.MultiIndex.from_frame(table[["frame", "player_id"]])).to_numpy()
    table["co_walk"] = np.where(table["factual_eligible"].to_numpy(bool), value, np.nan)
    table = calibrate(table)
    cls = classify_reposition(table).merge(vr, on=REST_KEYS, how="left")
    rows = []
    for moment in DEF:
        e = table[table["is_rest"].astype(bool) & table["co_walk"].notna() & table["delta"].notna() & (table["moment"].astype(str) == moment)]
        c = cls[(cls["peak_moment"] == moment) & cls["class"].notna()]
        onset = cls[(cls["onset"] == moment) & cls["VR"].notna()]
        rows.append({
            "moment": moment, "variant": label, "reposition": (c["class"].astype(str) == CLASSES[1]).mean(), "rests": len(c),
            "Spearman CO_walk × ball xT": e["co_walk"].rank().corr(e["ball_xt"].rank()),
            "Spearman CO_walk of the rest × VR": onset["VR"].rank().corr(onset["co_walk_rep"].rank()), "rests with VR": len(onset),
        })  # fmt: skip
    return pd.DataFrame(rows), table


def above(table: pd.DataFrame) -> pd.MultiIndex:
    e = table[table["is_rest"].astype(bool) & table["moment"].astype(str).str.startswith("def") & (table["co_walk"] > table["delta"])]
    return pd.MultiIndex.from_frame(e[["frame", "player_id"]])


# WHAT IT DOES: what happens, with the MPC, to the false breaks and to the suggestions behind the real line of the reference value.
def false_breaks(d22: pd.DataFrame, mpc_table: pd.DataFrame, t: pd.DataFrame, version: str = "static line + MPC") -> pd.DataFrame:
    rest = d22[d22["is_rest"].astype(bool) & d22["moment"].astype(str).str.startswith("def") & d22["co_walk"].notna()]
    index = pd.MultiIndex.from_frame(rest[["frame", "player_id"]])
    new = mpc_table.set_index(["frame", "player_id"]).reindex(index)
    false = ((rest["fact_drop"] > BEHIND_M) & (rest["fact_drop_real"] <= BEHIND_M)).to_numpy()
    d22_above = (rest["co_walk"] > rest["delta"]).to_numpy()
    new_above = (new["co_walk"] > new["delta"]).to_numpy()
    walk = t[(t["version"] == version) & (t["mode"] == "walk")].set_index(["frame", "player_id"]).reindex(index)
    behind = d22_above & (rest["walk_drop_real"] > BEHIND_M).to_numpy()
    return pd.DataFrame([
        {"version": version, "group": "instants at a false break (reference value)", "n": int(false.sum()), "above δ in the reference": d22_above[false].mean(), "above δ in the MPC": new_above[false].mean()},
        {"version": version, "group": "remaining defending rest instants", "n": int((~false).sum()), "above δ in the reference": d22_above[~false].mean(), "above δ in the MPC": new_above[~false].mean()},
        {"version": version, "group": "reference suggestions behind the real line: MPC ghost behind the real one at t+3", "n": int(behind.sum()), "above δ in the reference": 1.0,
         "above δ in the MPC": new_above[behind].mean(), "MPC ghost behind the real line": float((walk["behind_end"].to_numpy()[behind] > BEHIND_M).mean())},
    ])  # fmt: skip


def configs_table(mpc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    d = mpc[mpc["is_rest"] & mpc["moment"].str.startswith("def")]
    for config in r.CONFIGS:
        for mode in ("walk", "run"):
            e = d[(d["config"] == config) & (d["mode"] == mode)]
            rows.append({
                "configuration": config, "mode": "rest" if mode == "walk" else "run", "n": len(e), "behind the real line (t+3)": (e["behind_end"] > BEHIND_M).mean(),
                "less danger, \"ball\" ruler, mean (%)": relative(e, "ball_mean"), "empty space": (e["foe_end"] > EMPTY_M).mean(),
                "action switches in 3 s": e["switches"].mean(), "energy (J/kg)": e["energy"].mean(), "planning (ms per path)": 1000 * e["plan_s"].mean(),
            })  # fmt: skip
    return pd.DataFrame(rows)


# WHAT IT DOES: the wall-clock estimate for the 20 matches, with 8 processes, from the time measured per path.
def cost(paths: Paths, mpc: pd.DataFrame) -> pd.DataFrame:
    t = pd.read_parquet(paths.processed / "decision_instants_3b.parquet", columns=["grid", "is_rest", "in_choice", "factual_eligible"])
    t = t[t["grid"].astype(bool)]
    rest, choice = int(t["is_rest"].sum()), int((t["in_choice"] & ~t["is_rest"] & t["factual_eligible"]).sum())
    run = json.loads((r.folder(paths) / "mpc_run.json").read_text())
    scale = run["wall_seconds"] * run["workers"] / float((mpc["plan_s"] + mpc["eval_s"]).sum())  # measured overhead
    rows = []
    for config in r.CONFIGS:
        e = mpc[mpc["config"] == config]
        per = e.groupby("mode")[["plan_s", "eval_s"]].mean()
        walk, ran = float(per.loc["walk"].sum()), float(per.loc["run"].sum())
        hours = (walk * (rest + choice) + ran * rest) * max(scale, 1.0) / 8 / 3600
        rows.append({"configuration": config, "ms per path (rest)": 1000 * walk, "ms per path (run)": 1000 * ran, "paths in the 20 matches": rest * 2 + choice, "wall-clock hours, 8 processes": hours})
    return pd.DataFrame(rows)


def sensitivity(saved: pd.DataFrame, values) -> pd.DataFrame:
    rest = saved["is_rest"].astype(bool).to_numpy()
    rows = []
    for name, *_ in r.VARIANTS:
        v = values[f"{name}|v"][rest][:, :N_ACTIONS].astype(float)
        mean = np.abs(v.mean(axis=1))
        rows.append({"variant": name, "all actions": 100 * np.median(np.ptp(v, axis=1) / mean), "stay and walk only": 100 * np.median(np.ptp(v[:, r.WALK_COLS], axis=1) / mean)})
    return pd.DataFrame(rows)


def prep_tables(paths: Paths) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    info = json.loads((r.folder(paths) / "prep.json").read_text())
    errors = pd.DataFrame([{"estimator (window_order)": n, "mean squared error of p(t+1.3 s) (m²)": v} for n, v in sorted(info["errors"].items(), key=lambda x: x[1])])
    rows = []
    for lag, (nx, ny, sigma) in info["transition"].items():
        table = pd.DataFrame(info["transition_tables"][lag])
        flat = table[(table["nx"] == 1) & (table["ny"] == 1)]["loglik"].max()
        rows.append({"L (s)": lag, "x classes": nx, "|y| classes": ny, "σ (m)": sigma, "pairs": info["pairs"][lag], "log-likelihood": table["loglik"].max(), "no classes": flat, "uniform": info["uniform_loglik"]})
    return errors, pd.DataFrame(rows), info


def rules(gains, paired, direction, fixed, attack, examples, hours=None) -> pd.DataFrame:
    low = lambda s: float(s.split("[")[1].split(";")[0])
    high = lambda s: float(s.split(";")[1].strip(" ]"))
    g = gains[(gains["moment"] == "def_org") & gains["variant"].isin(["ball h=1", "ball h=3"])]
    p = paired[(paired["moment"] == "def_org") & paired["comparison"].str.startswith("bola")]
    ok1 = all(low(x) > 0 for x in [*g["V over E + I"], *g["V over xT + E + I"]])
    worse = any(high(x) < 0 for x in [*p["difference in V + E + I"], *p["difference in V + X + E + I"]])
    f = fixed.set_index(["mode", "version"])
    ok2 = all(f.loc[(m, "static line, causal speeds"), c] < f.loc[(m, "static line (current)"), c] for m in ("rest", "run") for c in ("empty space (> 10 m from any opponent)", "moves away from the ball–goal corridor relative to what the player did"))
    d = direction[direction["observed"] == "sprint"].set_index(["moment", "variant"])["top-2"]
    drops = {h: d[("def_org", f"line causal h={h}")] - d[("def_org", f"ball h={h}")] for h in (1, 3)}
    ok5 = all(f.loc[(m, "static line + MPC"), "behind the real line (t+3)"] < min(f.loc[(m, v), "behind the real line (t+3)"] for v in ("static line (current)", "static line, causal speeds")) for m in ("rest", "run"))
    a = attack.set_index(["mode", "version"])["offside relative to the real line (t+3)"]
    ok6 = all(a[(m, "static line + MPC")] < a[(m, "static line (current)")] for m in ("rest", "run"))
    rows = [
        {"rule": "1. Causal H5b, defensive organisation: gains of the \"ball\" variant > 0 at h = 1 and 3 and not worse than the causal reference", "result": f"gains above zero: {'yes' if ok1 else 'no'}; significantly negative difference: {'yes' if worse else 'no'}", "passes": ok1 and not worse},
        {"rule": "2. Less \"empty space\" and less movement away from the corridor than the reference (rest and run)", "result": "see table 4", "passes": ok2},
        {"rule": "3. Top-2 in sprint does not drop more than 0.05 relative to the causal reference", "result": f"drop at h = 1: {drops[1]:+.3f}; at h = 3: {drops[3]:+.3f}", "passes": all(x <= 0.05 for x in drops.values())},
        {"rule": "5. MPC: fewer suggestions behind the real line than the reference and the fixed \"ball\" variant", "result": "see table 4", "passes": ok5},
        {"rule": "6. MPC in attack: less offside relative to the real line than the fixed trajectory (match 1874553)", "result": "see table 6", "passes": ok6},
    ]  # fmt: skip
    if examples is not None:
        e = examples.set_index(["example", "version", "mode"])
        ex3 = e.loc[("3", "static line + MPC", "walk")], e.loc[("3", "static line, causal speeds", "walk")]
        ex2 = e.loc[("2", "static line + MPC", "run")], e.loc[("2", "static line, causal speeds", "run")]
        ok = lambda pair: [bool(x["corridor"] <= x["fact_corridor"] + AWAY_M) for x in pair]
        rows.insert(3, {"rule": "4. Ex. 3 (rest) and Ex. 2 (run) do not move away from the corridor more than what the player did [MPC; fixed]", "result": f"Ex. 3: {ok(ex3)}; Ex. 2: {ok(ex2)}", "passes": all(ok(ex3) + ok(ex2))})
        one = e.loc[("1", "static line + MPC", "walk")]["offside_end"], e.loc[("1", "static line + MPC", "run")]["offside_end"]
        four = e.loc[("4", "static line + MPC", "run")]["mate_min"]
        rows.append({"rule": "6 (examples). Ex. 1 does not end offside; in Ex. 4 the run does not come within 2 m of a teammate", "result": f"Ex. 1 offside: rest {one[0]:.1f} m, run {one[1]:.1f} m; Ex. 4 minimum {four:.1f} m", "passes": bool(max(one) <= BEHIND_M and four >= OVERLAP_M)})
    if hours is not None:
        rows.append({"rule": "7. Cost: fits in 3 h of wall clock with 8 processes", "result": f"step 0.2 s: {hours['main']:.1f} h; step 0.3 s: {hours['step 0.3 s']:.1f} h", "passes": bool(hours["main"] <= 3.0)})
    t = pd.DataFrame(rows)
    t["passes"] = t["passes"].astype(bool)
    return t


def main() -> None:
    paths = Paths()
    saved = r.defending(paths)
    values = np.load(r.folder(paths) / "values.npz")
    vr = pd.read_parquet(paths.processed / "opportunity_cost_3b.parquet", columns=[*REST_KEYS, "VR", "onset"])
    vr = vr[vr["match_id"] == r.TARGET]
    gains, paired, direction = likelihoods(saved, values)
    classes, tables = fixed_readings(saved, values, vr)
    both, mpc = paths_table(paths)
    mpc_classes, mpc_table = mpc_readings(saved, mpc, vr)
    old = pd.read_parquet(r.folder(paths) / "mpc_d22.parquet")
    old_classes, old_table = mpc_readings(saved, old, vr, "d22", "reference value + MPC (real world)")
    marks = {"static line (current)": above(tables["line centred h=3"]), "static line (current) + MPC": above(old_table), "static line, causal speeds": above(tables["ball h=3"]), "static line + MPC": above(mpc_table)}
    fixed = defence_table(both)
    flagged = defence_table(both[both["mode"] != "run"], {(v, m): marks[v] for v in marks for m in ("walk", "run")})
    attack = attack_table(both)
    d22_saved = calibrate(readings(saved))
    store = r.folder(paths) / "examples.parquet"
    examples = pd.read_parquet(store) if store.exists() else None
    errors, transition, info = prep_tables(paths)
    estimate = cost(paths, mpc)
    verdict = rules(gains, paired, direction, fixed, attack, examples, estimate.set_index("configuration")["wall-clock hours, 8 processes"])
    run = json.loads((r.folder(paths) / "mpc_run.json").read_text())
    text = [
        "# Trial: ball transition and step-by-step causal replanning (generated by `scripts/d25_report.py`)\n",
        "**One match (1874553) and the plays of Examples 1 to 4; post-hoc; the 20 matches were not recomputed.**\n",
        result_header({"match": r.TARGET, "MPC_paths": run["paths"], "MPC_minutes": round(run["wall_seconds"] / 60, 1)}, paths.root),
        "## Reading rule\n", md(verdict),
        "\n## 1. Causal state and ball transition (on the other 19 matches)\n",
        f"Causal estimator chosen: window {info['window']} frames, order {info['order']}. The \"centred\" one is the reference estimator and sees the future; it serves as a reference.\n", md(errors), "\n", md(transition),
        f"\n## 2. Causal H5b on match 1874553 (defending choice instants)\n\nRegression: the \"centred\" reference variant reproduces the stored V (maximum difference {float(values['regression']):.1e}).\n",
        md(gains, 3), "\n### Paired difference relative to the causal reference\n", md(paired), "\n### Top-2 hit rate on direction (chance 0.25)\n",
        "The number of cases changes with the horizon (the observed action differs); it is given per variant in parentheses.\n",
        md(direction.assign(t=[f"{a:.3f} ({n})" for a, n in zip(direction["top-2"], direction["n"])]).pivot(index=["moment", "observed"], columns="variant", values="t")[[v[0] for v in r.VARIANTS]].reset_index()),
        "\n## 3. Reading 1 and correlations\n\nFixed 3 s trajectories (projected world) and MPC (real world); each with its own δ calibrated on the match itself.\n",
        md(pd.concat([classes, old_classes, mpc_classes], ignore_index=True).sort_values("moment", kind="stable")),
        "\n### Value sensitivity: how much V changes across the 25 actions (median, in % of the mean V; defending rest instants)\n",
        md(sensitivity(saved, values), 2),
        "\n## 4. Defending, in the real world: all rest instants\n",
        "The same sample for all versions. \"Corridor\": distance to the segment ball → our goal at t + 3 s. The rulers are the danger in the real world (negative = conceded); a positive gain = concedes less than what the player did.\n", md(fixed),
        "\n### Only the suggestions above the δ of each version (rest; different sets)\n", md(flagged[flagged["mode"] == "rest"]),
        "\n## 5. False breaks and suggestions behind the real line\n", md(pd.concat([false_breaks(d22_saved, old_table, both, "static line (current) + MPC"), false_breaks(d22_saved, mpc_table, both)], ignore_index=True)),
        "\n## 6. Attacking (match 1874553, rest instants)\n", md(attack),
        "\n## 7. Replanning step and lag (defending rest instants)\n", md(configs_table(mpc)),
        "\n## 8. Estimated cost for the 20 matches (MPC only; planning and evaluation)\n", md(estimate, 2),
    ]  # fmt: skip
    if examples is not None:
        show = ["example", "version", "mode", "behind_end", "offside_end", "foe_end", "corridor", "fact_corridor", "abs_y", "ball_dist", "mate_end", "mate_min", "gain_mean"]
        text += ["\n## 9. The four plays\n", "Distances in metres, at t + 3 s, in the real world. `gain_mean`: gain on the \"ball\" ruler (defending) or on the offensive V (attacking), window mean.\n", md(examples.reindex(columns=show), 2)]
    (paths.root / "docs" / "results" / "phase3b_d25_rehearsal.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(verdict.to_string(index=False))


if __name__ == "__main__":
    main()

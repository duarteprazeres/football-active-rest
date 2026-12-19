"""Opportunity cost with causal replanning: the two readings of each rest and, in attack, whether there is a pass to the suggested run ->
data/processed/{opportunity_cost_3b,unnecessary_runs_3b}.parquet and a markdown summary in docs/results/. The files of the
earlier opportunity-cost phase do not change.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from compute_space_instants import load_frames  # noqa: E402
from football_active_rest.config import CONTEXT_CONF_MIN, H5B_SEEN_MATCHES, MOMENTS, Paths  # noqa: E402
from football_active_rest.geometry import FrameBuilder  # noqa: E402
from football_active_rest.passing import PassModel, XThreat  # noqa: E402
from football_active_rest.provenance import add_batch, result_header  # noqa: E402
from football_active_rest.simulate import KIND_NAMES  # noqa: E402
from football_active_rest.space_choice import run_direction_hits  # noqa: E402
from football_active_rest.space_pass import LABELS, PRESSED_S, beyond_line, grid_run_context  # noqa: E402
from football_active_rest.space_value import SpaceWorld, ThreatGrid, candidate_paths  # noqa: E402
from football_active_rest.space_readings import (  # noqa: E402
    CLASSES,
    REST_KEYS,
    classify_reposition,
    line_flags,
    readings,
    reposition_thresholds,
    rest_vr,
    resting_was_as_good,
    run_opportunity,
    with_thresholds,
)


def shares(rests: pd.DataFrame, by) -> pd.DataFrame:
    t = rests.dropna(subset=["class"])
    out = pd.crosstab([t[c] for c in by] if isinstance(by, list) else t[by], t["class"], normalize="index").reindex(columns=list(CLASSES), fill_value=0.0)
    out.insert(0, "rests", t.groupby(by, observed=True).size())
    out["of the well positioned, CO_rep <= 0"] = t[t["class"] == CLASSES[0]].assign(z=lambda x: x["co_walk_rep"] <= 0).groupby(by, observed=True)["z"].mean()
    return out.round(3)


def run_table(rests: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = []
    for value, g in rests.dropna(subset=["run_dv"]).groupby(by, observed=True):
        kinds = g["run_kind"].astype(int).map(lambda k: KIND_NAMES[k]).value_counts(normalize=True)
        rows.append({
            by: str(value), "rests": len(g), "ΔV P25": g["run_dv"].quantile(0.25), "ΔV median": g["run_dv"].median(), "ΔV P75": g["run_dv"].quantile(0.75),
            "ΔV <= 0": (g["run_dv"] <= 0).mean(), "ΔE median (J/kg)": g["run_de"].median(), "gain per 100 J/kg, median": g["run_ratio"].median(),
            "no ratio": g["run_ratio"].isna().mean(), "best is a sprint": kinds.get("sprint", 0.0),
        })  # fmt: skip
    return pd.DataFrame(rows)


# WHAT IT DOES: for ONE match, the pass of the best run of each rest in attack and how far the suggested way of resting
#   in the "reposition" rests goes beyond the offside line.
def pass_worker(args):
    root, mid, runs, walks, damping = args
    paths = Paths(Path(root))
    frames = load_frames(paths, mid)
    meta = json.load(open(paths.raw_match(mid) / f"{mid}_match.json"))
    builder = FrameBuilder(frames, pd.read_parquet(paths.processed / "player_profile.parquet"), float(meta["pitch_length"]), float(meta["pitch_width"]))
    xt, model = XThreat.load(paths.processed / "xt_surface.npy"), PassModel.load(paths.processed / "pass_model.json")
    grid = ThreatGrid(builder.length, builder.width, xt)
    out_runs, out_walks = [], []
    for r in runs.itertuples(index=False):
        st = builder.state(int(r.frame), r.team)
        i = st.index_of(int(r.player_id))
        c = grid_run_context(SpaceWorld(st, grid, *damping), i, int(r.run_action), int(r.walk_action), xt, model)
        out_runs.append({**{k: getattr(r, k) for k in REST_KEYS}, "run_pass_p": c["p"], "run_carrier_s": c["carrier_s"], "run_drag": c["drag"], "run_beyond_m": c["beyond"], "run_label": c["label"]})
    for r in walks.itertuples(index=False):
        st = builder.state(int(r.frame), r.team)
        i = st.index_of(int(r.player_id))
        _, pos, _ = candidate_paths(st, i)
        out_walks.append({**{k: getattr(r, k) for k in REST_KEYS}, "walk_beyond_m": beyond_line(SpaceWorld(st, grid, *damping), float(pos[int(r.best_walk), -1, 0]))})
    return out_runs, out_walks


def attack_passes(paths: Paths, rests: pd.DataFrame, table: pd.DataFrame, damping: dict) -> pd.DataFrame:
    meta = table[["match_id", "player_id", "period", "frame", "team", "moment", "best_walk"]]
    runs = rests.dropna(subset=["run_dv"])[[*REST_KEYS, "run_frame", "run_action"]].rename(columns={"run_frame": "frame"}).astype({"frame": "int64"})
    runs = runs.merge(meta, on=["match_id", "player_id", "period", "frame"]).rename(columns={"best_walk": "walk_action"})
    runs = runs[runs["moment"].astype(str).str.startswith("off")]
    walks = rests[rests["class"] == CLASSES[1]][[*REST_KEYS, "peak_frame", "best_walk"]].rename(columns={"peak_frame": "frame"}).astype({"frame": "int64", "best_walk": "int64"})
    walks = walks.merge(meta.drop(columns="best_walk"), on=["match_id", "player_id", "period", "frame"])
    walks = walks[walks["moment"].astype(str).str.startswith("off")]
    jobs = [(str(paths.root), int(m), runs[runs["match_id"] == m], walks[walks["match_id"] == m], tuple(damping[str(m)])) for m in sorted(runs["match_id"].unique())]
    with ProcessPoolExecutor(8) as ex:
        parts = list(ex.map(pass_worker, jobs))
    passes = pd.DataFrame([r for a, _ in parts for r in a])
    beyond = pd.DataFrame([r for _, b in parts for r in b])
    return rests.merge(passes, on=REST_KEYS, how="left").merge(beyond, on=REST_KEYS, how="left")


def pass_tables(rests: pd.DataFrame) -> list:
    t = rests.dropna(subset=["run_label"])
    rows = []
    for value, g in [("all", t), *[(str(m), x) for m, x in t.groupby("onset", observed=True)]]:
        share = g["run_label"].value_counts(normalize=True)
        rows.append({"moment at onset": value, "rests": len(g), **{k: float(share.get(k, 0.0)) for k in LABELS},
                     "P(pass) median": g["run_pass_p"].median(), "carrier under pressure": (g["run_carrier_s"] < PRESSED_S).where(g["run_carrier_s"].notna()).mean()})  # fmt: skip
    by_label = t.groupby("run_label").agg(rests=("run_dv", "size"), dv=("run_dv", "median"), de=("run_de", "median"), p=("run_pass_p", "median"), drag=("run_drag", "median"), beyond=("run_beyond_m", "median")).reset_index()
    by_label.columns = ["label", "rests", "ΔV median", "ΔE median (J/kg)", "P(pass) median", "median drag", "m beyond the line (median)"]
    walks = rests[(rests["class"] == CLASSES[1]) & rests["walk_beyond_m"].notna()]
    return [
        "### In attack: is there a pass to the suggested run? (informative)\n",
        f"Best run on the grid at the peak of each rest in an offensive moment. \"Under pressure\": an opponent reaches the carrier in less than {PRESSED_S} s. "
        "The moments in the moment column are those at the onset of the rest.\n",
        pd.DataFrame(rows).round(3).to_markdown(index=False), "", by_label.round(3).to_markdown(index=False),
        f"\nIn reading 1, in attack: {(walks['walk_beyond_m'] > 0).mean() * 100:.1f}% of the {len(walks):,} suggested ways of resting end in an offside position "
        "(they only count for the space they open for teammates).\n",
    ]  # fmt: skip


# WHAT IT DOES: the section on the real-line signal, for the rests whose peak is in a defensive moment.
def real_line_tables(rests: pd.DataFrame) -> list:
    rows = []
    for moment in ("def_org", "def_trans"):
        dear = rests[(rests["class"] == CLASSES[1]) & (rests["peak_moment"] == moment)]
        runs = rests[rests["walk_behind_real"].notna() | rests["run_behind_real"].notna()]
        runs = runs[runs["moment_run"] == moment]
        rows.append({
            "moment of the peak": moment, "rests to reposition": len(dear), "suggestion behind the real line": dear["walk_behind_real"].mean(),
            "peak at a false break": dear["peak_false_break"].mean(), "suggested runs (reading 2)": len(runs), "run behind the real line": runs["run_behind_real"].mean(),
        })  # fmt: skip
    return [
        "## Defending: the suggestion against the real line (a signal; it changes neither V nor the classes)\n",
        "\"Behind the real line\": more than 0.5 m beyond the offside line formed by the teammates observed at t + 3 s (ball at t). \"False break\": at the instant of the peak "
        "what the player did drops the projected line but not the real one. Columns `walk_behind_real`, `run_behind_real` and `peak_false_break` of `opportunity_cost_3b`.\n",
        pd.DataFrame(rows).round(3).to_markdown(index=False), "",
    ]  # fmt: skip


def main() -> None:
    paths = Paths()
    instants = pd.read_parquet(paths.processed / "decision_instants_3b.parquet")
    saved = json.loads((paths.processed / "space_choice.json").read_text())
    run = json.loads((paths.processed / "decision_instants_3b_run.json").read_text())
    gains, coefficients = pd.DataFrame(saved["gains"]), pd.DataFrame(saved["coefficients"])
    rest = pd.read_parquet(paths.processed / "rest_periods.parquet")
    info = rest.rename(columns={"start": "rest_start"})[[*REST_KEYS, "position_group", "team", "moment_onset", "crosses_moment", "duration", "frac_detected", "mean_conf", "batch"]]
    info = info.assign(onset=info["moment_onset"].astype(object).where(info["moment_onset"].notna(), "no moment"))

    base = readings(instants)
    thresholds = reposition_thresholds(base)
    table = with_thresholds(base, thresholds)
    classified = classify_reposition(table)
    rests = classified.merge(run_opportunity(table), on=REST_KEYS, how="left").merge(info, on=REST_KEYS, how="left")
    vr = rest_vr(rest, pd.read_parquet(paths.processed / "rest_value.parquet", columns=["match_id", "player_id", "frame", "moment", "VR"]))
    rests = rests.merge(vr, on=REST_KEYS, how="left")
    rests = line_flags(rests, table)
    run_at = table[["match_id", "player_id", "period", "frame", "moment"]].rename(columns={"frame": "run_frame", "moment": "moment_run"})
    rests = rests.merge(run_at.astype({"moment_run": str, "run_frame": "float64"}), on=["match_id", "player_id", "period", "run_frame"], how="left")
    rests = attack_passes(paths, rests.assign(**{"class": rests["class"].astype(object)}), table, run["damping"])
    rests["class"] = pd.Categorical(rests["class"], categories=list(CLASSES))
    runs = add_batch(resting_was_as_good(table))
    rests.to_parquet(paths.processed / "opportunity_cost_3b.parquet", index=False)
    runs.to_parquet(paths.processed / "unnecessary_runs_3b.parquet", index=False)

    # --- sensitivities of reading 1
    other = readings(instants, "n")
    free = readings(instants, allowed=np.ones((len(instants), 25), bool))  # without the line rule
    flat = with_thresholds(base, reposition_thresholds(base, stratify=False))
    variants = {
        "main (P90, moment x tercile)": classified,
        "δ at P75": classify_reposition(with_thresholds(base, reposition_thresholds(base, quantile=0.75))),
        "only windows inside the rest": classify_reposition(table[~table["is_rest"].astype(bool) | table["inside_rest"].astype(bool)]),
        "δ without terciles (moment only)": classify_reposition(flat),
        "world C0 (no marker)": classify_reposition(with_thresholds(other, reposition_thresholds(other))),
        "defending without the line rule": classify_reposition(with_thresholds(free, reposition_thresholds(free))),
        "only instants with context >= 0.7": classify_reposition(table[~table["is_rest"].astype(bool) | (table["context_conf"] >= CONTEXT_CONF_MIN)]),
    }  # fmt: skip
    main_class = classified.set_index(REST_KEYS)["class"].astype(object)
    sens = []
    for name, t in variants.items():
        x = t.set_index(REST_KEYS)["class"].astype(object).reindex(main_class.index)
        both = main_class.notna() & x.notna()
        n = int(t["class"].notna().sum())
        sens.append({"variant": name, "classified": n, "reposition": (t["class"] == CLASSES[1]).sum() / max(n, 1), "change class vs the main one": float((main_class[both] != x[both]).mean())})

    md = [
        "# Opportunity cost: rest read as two questions (generated by `scripts/classify_space_rests.py`)\n",
        result_header({"actions": 25, "horizon_s": 3, "world": "C", "bootstrap": saved["n_boot"], "seed": saved["seed"]}, paths.root),
        "Definitions: world, value and H5b; U = V and the two readings; offside line in attack and pass; in defence, the opponent in an offside position does not count "
        "and only what does not drop the teammates' line is suggested. "
        "**The two readings were decided after seeing the tables of an earlier checkpoint: they are post-hoc.** H5 remains refuted; "
        "the VR and the files of the earlier phase did not change. V is threat-weighted controlled space, "
        "**not** a goal probability.\n",
        "## H5b, recomputed after the attack and defence line rules: post-hoc, exploratory\n",
        f"**H5b {'passes' if saved['h5b_passed'] else 'does not pass'}** on the 18 matches (left out: {', '.join(map(str, H5B_SEEN_MATCHES))}). "
        "**It is not confirmatory:** the value changed twice after seeing clips, and the 18 matches had already been seen. The line rule does not enter this test "
        "(it is about what is suggested, not about the choice).\n",
        pd.DataFrame(saved["verdict"]).to_markdown(index=False),
        "\n### Out-of-sample log-likelihood gains (nats per instant; leave-one-match-out)\n",
    ]  # fmt: skip
    g = gains.copy()
    g["gain [95% CI]"] = [f"{a:+.4f} [{b:+.4f}; {c:+.4f}]" for a, b, c in zip(g["mean"], g["ci_low"], g["ci_high"])]
    for sample in ("confirmatory", "confirmatory, batch A", "confirmatory, batch B", "20 matches", "20 matches, batch A", "20 matches, batch B"):
        part = g[g["sample"] == sample]
        if len(part):
            first = part.drop_duplicates("moment").set_index("moment")
            present = [m for m in MOMENTS if m in first.index]
            md += [f"**{sample}** (" + "; ".join(f"{m}: n = {int(first.loc[m, 'n']):,}" for m in present) + ")\n",
                   part.pivot(index="gain", columns="moment", values="gain [95% CI]")[present].to_markdown(), ""]  # fmt: skip
    only = coefficients[(coefficients["sample"] == "confirmatory") & (coefficients["model"] == "V + E + I")]
    md += ["The gains are small, and V + E stays far below \"inertia only\". Coefficient of V in V + E + I: " + ", ".join(f"{r.moment} {r.V:.3f}" for r in only.itertuples()) + ".\n"]

    rest_rows = table[table["is_rest"].astype(bool)]
    md += ["## Computation\n",
           f"- `compute_space_instants.py`: {run['wall_seconds'] / 60:.1f} min wall clock, {run['cpu_seconds'] / 60:.1f} min CPU ({run['workers']} processes).",
           f"- {len(instants):,} instants: {int(instants['is_rest'].sum()):,} rest, {int(instants['in_choice'].sum()):,} choice, {int(instants['is_obr'].sum()):,} off_ball_run onsets.",
           f"- Factual with the whole window detected: {rest_rows['factual_eligible'].mean() * 100:.1f}% of the rest instants; without it there is no reading 1.\n"]

    cut = thresholds.groupby(["moment", "tercile"]).agg(delta=("delta", "median"), min=("delta", "min"), max=("delta", "max"), xt1=("edge1", "median"), xt2=("edge2", "median"), n=("n", "median")).reset_index()
    ok = rests["class"].notna()
    md += ["## Reading 1: reposition\n",
           "CO_walk = best V of staying or walking − V of what the player did. δ = P90 of CO_walk in the non-rest decisions of the other 19 matches.\n",
           "### δ by moment and ball-xT tercile (median, minimum and maximum across the left-out matches)\n",
           cut.rename(columns={"moment": "moment", "tercile": "tercile", "xt1": "xT limit 1", "xt2": "xT limit 2", "n": "training instants"}).round(4).to_markdown(index=False),
           f"\n**{int(ok.sum()):,} rests classified** out of {len(rests):,} with at least one instant ({len(rest):,} in total); "
           f"{int((~ok).sum()):,} without two consecutive valid instants. **Reposition: {(rests.loc[ok, 'class'] == CLASSES[1]).mean() * 100:.1f}%.**\n",
           "### By moment at onset\n", shares(rests, "onset").to_markdown(),
           "\n### By batch and moment\n", shares(rests, ["batch", "onset"]).to_markdown(),
           "\n### By position (raw, without the position x moment corrections; do not compare positions)\n", shares(rests, "position_group").to_markdown(),
           "\n### CO_walk at the peak (units of V)\n",
           rests.loc[ok].groupby("class", observed=True)["co_walk_rep"].describe(percentiles=[0.25, 0.5, 0.75, 0.9]).round(3).to_markdown()]  # fmt: skip
    dear = rests[rests["class"] == CLASSES[1]]
    kinds = dear["best_walk"].astype(int).map(lambda a: "stay" if a == 0 else "walk").value_counts(normalize=True)
    md += ["\nIn the rests to reposition, the best alternative at the peak is " + ", ".join(f"{k} in {v * 100:.1f}%" for k, v in kinds.items()) + ".\n"]

    seen = rest_rows[rest_rows["co_walk"].notna() & rest_rows["delta"].notna()]
    instant = [{"rest instants": label, "n": len(x), "above δ": (x["co_walk"] > x["delta"]).mean(), "CO_walk <= 0": (x["co_walk"] <= 0).mean(), "CO_walk P90": x["co_walk"].quantile(0.9)}
               for label, x in (("all", seen), ("window inside the rest", seen[seen["inside_rest"].astype(bool)]), ("window goes past the end", seen[~seen["inside_rest"].astype(bool)]))]  # fmt: skip
    md += ["### At the instant level: does it depend on the window fitting inside the rest?\n", pd.DataFrame(instant).round(3).to_markdown(index=False)]

    xt_rows = []
    for moment in MOMENTS:
        for label, source in (("δ by tercile", table), ("δ without terciles", flat)):
            x = source[source["is_rest"].astype(bool) & source["co_walk"].notna() & source["delta"].notna() & (source["moment"].astype(str) == moment)]
            if len(x) < 30:
                continue
            strata = pd.qcut(x["ball_xt"], 3, labels=["low xT", "medium xT", "high xT"])
            xt_rows.append({"moment": moment, "threshold": label, **(x["co_walk"] > x["delta"]).groupby(strata, observed=True).mean().to_dict(), "Spearman(CO_walk, ball xT)": x["co_walk"].rank().corr(x["ball_xt"].rank())})
    md += ["\n### Does the ball in a dangerous zone still weigh? (fraction of rest instants above δ)\n", pd.DataFrame(xt_rows).round(3).to_markdown(index=False),
           "\n### Sensitivity\n", pd.DataFrame(sens).round(3).to_markdown(index=False), ""]

    md += ["## Reading 2: running opportunity (informative; it does not classify)\n",
           "In each rest, the sustained second in which running or sprinting would add the most over staying or walking. ΔE is the extra cost "
           "relative to the best way of resting (energy from the metabolic-power model, which does not charge direction changes).\n",
           "### By moment at onset\n", run_table(rests, "onset").round(3).to_markdown(index=False),
           "\n### By batch\n", run_table(rests.assign(batch_label=rests["batch"].astype(str)), "batch_label").round(3).to_markdown(index=False),
           "\n### By reading 1\n", run_table(rests[ok].assign(class_label=rests.loc[ok, "class"].astype(str)), "class_label").round(3).to_markdown(index=False), ""]  # fmt: skip

    per_moment = runs.groupby("moment", observed=True)["as_good"].agg(["size", "mean"]).rename(columns={"size": "runs (>= 2 instants)", "mean": "resting was worth at least as much"})
    md += pass_tables(rests)
    md += real_line_tables(rests)
    md += ["## Runs outside rest (EXPLORATORY, descriptive; the earlier rule was dropped)\n",
           "Fraction of runs in which, in a sustained second, staying or walking had at least the V of what the player did. No threshold and no energy price: **it is not a verdict of \"unnecessary run\"**.\n",
           per_moment.round(3).to_markdown(), ""]  # fmt: skip

    hits = run_direction_hits(instants, pd.DataFrame(saved["params"]["tactical only"]))
    columns = ["V", "threat at destination", "inertia", "toward the ball"]
    rows = []
    for label, part in (("confirmatory (18)", hits[~hits["match_id"].isin(H5B_SEEN_MATCHES)]), ("20 matches", hits)):
        for moment in ("off_org", "off_trans"):
            h = part[part["moment"].astype(str) == moment]
            rows.append({"sample": label, "moment": moment, "runs": len(h), **{k: h[k].mean() for k in columns}})
    md += ["## Validation on off_ball_run: is the real direction among the 2 best of 8 sprints? (chance 0.25)\n", pd.DataFrame(rows).round(3).to_markdown(index=False),
           "\nAt the start of the run the player has already set off: inertia starts with an advantage.\n"]

    cross, assoc = [], []
    for moment in MOMENTS:
        t = rests[ok & (rests["onset"] == moment) & rests["VR"].notna()]
        if len(t) < 30:
            continue
        terc = pd.qcut(t["VR"], 3, labels=["low VR", "medium VR", "high VR"])
        for name, part in t.groupby(terc, observed=True):
            cross.append({"moment": moment, "VR tercile": name, "rests": len(part), "reposition": (part["class"] == CLASSES[1]).mean(), "median CO_walk": part["co_walk_rep"].median(), "median ΔV of running": part["run_dv"].median()})
        assoc.append({"moment": moment, "rests": len(t), "Spearman(VR, CO_walk)": t["VR"].rank().corr(t["co_walk_rep"].rank()), "Spearman(VR, ΔV of running)": t["VR"].rank().corr(t["run_dv"].rank())})
    md += ["## Layer 1 (VR) x Layer 2, descriptive\n", pd.DataFrame(cross).round(3).to_markdown(index=False), "", pd.DataFrame(assoc).round(3).to_markdown(index=False), "",
           "## Limitations to declare\n",
           "- The two readings and δ are post-hoc.",
           "- The speed at t and at t + 3 s comes from a centred filter (±0.5 s).",
           "- In world C the ball and the teammates do not react to the alternative; only the marker does, and only when attacking. The offside line does not follow the marker.",
           "- When defending, the teammates' line is the one projected at 3 s and it errs; the line rule prevents suggesting a drop that the projection does not see, even with the ball uncovered.",
           "- V gives no value to pressing the carrier.",
           "- P(pass) uses the pass model fitted to options marked by SkillCorner, in a projected world.",
           "- CO_walk is the maximum of 9 alternatives against a single real path: it is almost always positive, and only the threshold makes it readable.",
           "- The energy model does not charge direction changes.", ""]  # fmt: skip
    (paths.root / "docs" / "results" / "phase3b_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()

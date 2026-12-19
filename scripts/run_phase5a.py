"""Phase 5, H1 and Block A: prepares the tables, runs the analyses and writes docs/results/phase5_h1_blockA.md.

`--model d34` only changes where it writes (data/processed/phase5_d34/ and docs/results/phase5_h1_blockA_d34.md): Block A uses the frozen VR, frames, rests and moments, and
does NOT read anything from data/processed/d27/ or d34/; so the numbers are the same with any model.

Usage (PYTHONPATH=src:scripts .venv/bin/python scripts/run_phase5a.py):
  --stage prep      reads frames/rests/frozen VR and writes the tables to data/processed/phase5/ (one match at a time)
  --stage analyse   reads those tables and runs H1, H3, H4, placebos, T4 and sensitivities; writes the report
  --stage all       both
  --matches ...     only these matches (the analysis needs >= 2 matches); --estimate measures the time per stage and stops

NOTE: nothing here changes the frozen VR. The VR of the moving frames is obtained by scoring with the frozen ruler
(`factor_reference.parquet`) the factors already stored in `factor_sample.parquet`: it is the same code (`score`) and without
recomputing factors; it is checked that it exactly reproduces the VR of the rests stored in `rest_value.parquet`.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import model_paths as mp
from football_active_rest import validation as v
from football_active_rest.config import MATCH_IDS, Paths
from football_active_rest.gate import rest_level_value
from football_active_rest.io import load_dynamic_events
from football_active_rest.passing import XThreat
from football_active_rest.provenance import batch_of, result_header
from football_active_rest.reference import FactorReference
from football_active_rest.rest_value import score

FRAME_COLS = ["frame", "period", "player_id", "team_id", "team", "x", "y", "ball_x", "ball_y", "possession_team", "speed_band", "sub_phase", "position_group"]
T4_COLUMN = "raw__dtr_T4_zone_cover"
SLIM = ["match_id", "frame", "player_id", "team", "moment", "position_group", "VR"]


MODEL = mp.DEFAULT_MODEL  # `--model`: d27 (default) or d34 (only changes where it writes: the Block A inputs do not depend on the space model)


def out_dir(paths: Paths) -> Path:
    d = mp.output_dir(paths.processed, "phase5", MODEL)
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------------------------------------------------

# WHAT IT DOES: VR of the moving frames (frozen reference) with the frozen ruler; checks that `score` reproduces the VR of the rests.
def movement_vr(paths: Paths, rest_value: pd.DataFrame) -> pd.DataFrame:
    reference = FactorReference.load(paths.processed / "factor_reference.parquet")
    sub = rest_value.sample(min(20000, len(rest_value)), random_state=1)
    keep = [c for c in sub.columns if c.startswith(("raw__", "w__"))] + ["match_id", "frame", "player_id", "team", "moment", "position_group", "p_loss", "p_loss_default", "ball_state", "carrier_id", "passer_id"]
    check = score(sub[keep], reference)
    gap = float(np.nanmax(np.abs(check["VR"].to_numpy() - sub["VR"].to_numpy())))
    if gap > 1e-9:
        raise RuntimeError(f"rescoring the frozen reference does not reproduce rest_value.parquet (max gap {gap})")
    sample = pd.read_parquet(paths.processed / "factor_sample.parquet")
    scored = score(sample, reference)
    out = scored[SLIM].copy()
    out.attrs["check_gap"] = gap
    return out


def prepare_match(mid: int, frames: pd.DataFrame, rests_all: pd.DataFrame, rv: pd.DataFrame, mv: pd.DataFrame, segments: pd.DataFrame, xt: XThreat, timer: dict) -> dict:
    t = time.time()
    frames["team"] = frames["team"].astype(str)
    series = v.match_series(frames[["frame", "period", "ball_x", "ball_y", "possession_team"]], xt)
    team_id = frames.drop_duplicates("team").set_index("team")["team_id"].to_dict()
    events = load_dynamic_events(mid)
    for c in ("team", "position_group", "moment_onset"):
        rests_all[c] = rests_all[c].astype(str)
    rv = rv.assign(team=rv["team"].astype(str), moment=rv["moment"].astype(str), position_group=rv["position_group"].astype(str))
    timer["series"] = timer.get("series", 0) + time.time() - t

    # H1: ball third of the frame itself and whether the movement frame falls inside a rest
    t = time.time()

    def with_third(d: pd.DataFrame) -> pd.DataFrame:
        d = d.assign(team=d["team"].astype(str), moment=d["moment"].astype(str), position_group=d["position_group"].astype(str))
        inside = d["frame"].to_numpy() < len(series.bx)
        bx = np.where(inside, series.bx[np.minimum(d["frame"].to_numpy(), len(series.bx) - 1)], np.nan)
        return d.assign(third=v.ball_third(bx, np.where(d["team"] == "home", 1.0, -1.0)))

    h1_rest = with_third(rv[SLIM])
    h1_move = with_third(mv)
    in_rest = v._assign_rest(h1_move[["match_id", "player_id", "frame", "VR"]].assign(VR=1.0), rests_all)[["player_id", "frame"]].assign(in_rest=True)
    h1_move = h1_move.merge(in_rest.drop_duplicates(), on=["player_id", "frame"], how="left")
    h1_move["in_rest"] = h1_move["in_rest"].fillna(False).astype(bool)
    timer["h1"] = timer.get("h1", 0) + time.time() - t

    # Block A: rest with mean VR, outcomes and covariates at the start (I) and at the end (F)
    t = time.time()
    four = rests_all.loc[rests_all["moment_onset"].isin(v.MOMENTS4)]
    rests = rest_level_value(four, rv.assign(moment=rv["moment"]))
    rests = rests.assign(team=rests["team"].astype(str), moment_onset=rests["moment_onset"].astype(str), position_group=rests["position_group"].astype(str))
    out = v.rest_outcomes(rests, series)
    out["team_id"] = out["team"].map(team_id)
    out["state_s"] = v.result_state(events, out["start"], out["team_id"])
    out["state_e"] = v.result_state(events, out["end"], out["team_id"])
    out["quarter"] = v.quarter_label(out["period"], out["start"], series.period_first)
    out["batch"] = batch_of(mid)
    sub = frames[["frame", "team", "sub_phase"]].drop_duplicates(["frame", "team"]).rename(columns={"frame": "start", "sub_phase": "subphase_s"})
    sub["subphase_s"] = sub["subphase_s"].astype(object).where(sub["subphase_s"].notna(), "none").astype(str)
    out = out.merge(sub, on=["start", "team"], how="left")
    out["subphase_s"] = out["subphase_s"].fillna("none")
    timer["outcomes"] = timer.get("outcomes", 0) + time.time() - t

    t = time.time()
    scored = rv[["match_id", "player_id", "frame", "VR"]]
    out["mate_s"], out["mate_none_s"] = v.mate_vr(out, rests_all, scored, "start")
    out["mate_e"], out["mate_none_e"] = v.mate_vr(out, rests_all, scored, "end")
    timer["mates"] = timer.get("mates", 0) + time.time() - t

    # VR placebos (temporal, teammate)
    t = time.time()
    out["vr_temporal"], out["vr_temporal_start"] = v.temporal_placebo(out)
    out["vr_temporal_any"], out["vr_temporal_any_start"] = v.temporal_placebo(out, same_moment=False)  # literal reading of the pre-registration (sensitivity)
    pool = rests_all.reset_index(drop=True)
    key = out.set_index(["player_id", "start"])["vr"]
    for name, same in (("vr_colleague", True), ("vr_colleague_any", False)):  # the variant without the moment restriction is a sensitivity
        pick = v.pick_colleagues(out, pool, same_moment=same)
        mate_keys = pool.loc[np.maximum(pick, 0), ["player_id", "start"]]
        out[name] = np.where(pick >= 0, key.reindex(pd.MultiIndex.from_frame(mate_keys)).to_numpy(), np.nan)
        out[f"{name}_found"] = pick >= 0
    timer["placebos"] = timer.get("placebos", 0) + time.time() - t

    # T4 (defensive transition): zone coverage at the start frame, count of teammates' sprints and play
    t = time.time()
    out["t4"], out["t4_frame"], out["sprints_in"], out["play"] = np.nan, np.nan, np.nan, None
    dt = out["moment_onset"] == "def_trans"
    if dt.any():
        first = v.first_scored_frame(out.loc[dt], rv.assign(moment=rv["moment"]), [T4_COLUMN])
        first = first.rename(columns={T4_COLUMN: "t4", "onset_frame": "t4_frame"})
        keys = ["match_id", "player_id", "start"]
        out = out.drop(columns=["t4", "t4_frame"]).merge(first, on=keys, how="left")
        all_idx = v.FrameIndex(frames[["frame", "team", "player_id", "x", "y"]])
        sprint_rows = frames.loc[(frames["speed_band"].astype(str) == "sprint") & frames["position_group"].notna(), ["frame", "team", "player_id", "x", "y"]]
        sprint_idx = v.FrameIndex(sprint_rows)
        seg = segments.loc[(segments["moment"].astype(str) == "def_trans")].sort_values("start_frame")
        for i in np.flatnonzero(dt.to_numpy() & out["t4"].notna().to_numpy()):
            r = out.iloc[i]
            count = v.sprint_entries(all_idx, sprint_idx, str(r["team"]), int(r["player_id"]), int(r["start"]))
            if count is not None:
                out.at[out.index[i], "sprints_in"] = count
            s = seg.loc[(seg["team"].astype(str) == r["team"]) & (seg["start_frame"] <= r["start"]) & (seg["end_frame"] >= r["start"])]
            if len(s):
                out.at[out.index[i], "play"] = f"{mid}_{r['team']}_{int(s['start_frame'].iloc[0])}"
        # without the player position at the start frame: the count stays empty and the rest drops out of T4 (it is counted)
    timer["t4"] = timer.get("t4", 0) + time.time() - t
    return {"h1_rest": h1_rest, "h1_move": h1_move, "rests": out, "n_rests_all": len(rests_all)}


def prepare(paths: Paths, matches, estimate: bool) -> None:
    t0 = time.time()
    xt = XThreat.load(paths.processed / "xt_surface.npy")
    full = pd.read_parquet(paths.processed / "rest_value.parquet")
    move_all = movement_vr(paths, full)
    rest_value = full[[*SLIM, T4_COLUMN]].copy()
    del full
    print(f"[prep] VR of the moving frames: {len(move_all)} rows; reproduces the stored VR of the rests ({time.time() - t0:.0f}s)", flush=True)
    rest_periods = pd.read_parquet(paths.processed / "rest_periods.parquet")
    segments = pd.read_parquet(paths.processed / "moments.parquet")
    pf = pq.ParquetFile(paths.processed / "frames.parquet")
    groups = {int(pf.read_row_group(i, columns=["match_id"]).column(0)[0].as_py()): i for i in range(pf.num_row_groups)}
    parts = {"h1_rest": [], "h1_move": [], "rests": []}
    timer: dict = {}
    n_all = 0
    for mid in matches:
        t = time.time()
        frames = pf.read_row_group(groups[mid], columns=FRAME_COLS).to_pandas()
        frames["match_id"] = mid
        timer["read"] = timer.get("read", 0) + time.time() - t
        res = prepare_match(
            mid, frames, rest_periods[rest_periods["match_id"] == mid].copy(),
            rest_value[rest_value["match_id"] == mid], move_all[move_all["match_id"] == mid],
            segments[segments["match_id"] == mid], xt, timer,
        )  # fmt: skip
        for k in parts:
            parts[k].append(res[k])
        n_all += res["n_rests_all"]
        print(f"[prep] {mid}: {len(res['rests'])} rests with VR, {len(res['h1_rest'])} rest frames, {len(res['h1_move'])} movement frames ({time.time() - t:.1f}s)", flush=True)
        if estimate:
            break
    print("[prep] time per stage (s):", {k: round(x, 1) for k, x in timer.items()}, flush=True)
    if estimate:
        n = len(MATCH_IDS)
        print(f"[estimate] 1 match = {sum(timer.values()):.0f}s of preparation; {n} matches ~ {sum(timer.values()) * n / 60:.1f} min (single series)")
        return
    out = out_dir(paths)
    pd.concat(parts["h1_rest"], ignore_index=True).to_parquet(out / "h1_rest_frames.parquet", index=False)
    pd.concat(parts["h1_move"], ignore_index=True).to_parquet(out / "h1_move_frames.parquet", index=False)
    pd.concat(parts["rests"], ignore_index=True).to_parquet(out / "blockA_rests.parquet", index=False)
    move_all.to_parquet(out / "h1_movement_vr.parquet", index=False)
    pd.Series({"movement_check_gap": move_all.attrs.get("check_gap", 0.0), "n_rest_periods_all_moments": n_all}).to_json(out / "prep_meta.json")
    print(f"[prep] done in {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------------------------------------------------

MOMENT_NAME = {"off_org": "offensive organisation", "def_org": "defensive organisation", "off_trans": "offensive transition", "def_trans": "defensive transition"}
POS_NAME = {
    "centre_back": "centre-back", "full_back": "full-back", "defensive_midfielder": "defensive midfielder", "central_midfielder": "interior/attacking midfielder",
    "winger": "winger", "centre_forward": "striker",
}  # fmt: skip
# the keys are the names stored in the tables (`blockA_models.csv`); in the report they are shown with these English names
SENSITIVITIES = ("F", "sub-phase", "batch A", "batch B", "without 1874553")
VARIANT_NAME = {"main": "I (main)", "F": "F", "sub-phase": "sub-phase", "batch A": "batch A", "batch B": "batch B", "without 1874553": "without 1874553"}


def num(x, nd: int = 4, sign: bool = True) -> str:
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def ci(d: dict, nd: int = 4) -> str:
    return f"{num(d['estimate'], nd)} [{num(d['ci_low'], nd)}; {num(d['ci_high'], nd)}]"


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def complete(t: pd.DataFrame, spec: v.Spec) -> pd.Series:
    ok = (t[spec.third] >= 0) & (t[spec.corridor] >= 0)
    if spec.xt:
        ok &= np.isfinite(t[spec.xt])
    return ok


def analyse(paths: Paths) -> None:
    t0 = time.time()
    d = out_dir(paths)
    rest = pd.read_parquet(d / "h1_rest_frames.parquet")
    move = pd.read_parquet(d / "h1_move_frames.parquet")
    blockA = pd.read_parquet(d / "blockA_rests.parquet")
    meta = pd.read_json(d / "prep_meta.json", typ="series")
    matches = sorted(int(m) for m in blockA["match_id"].unique())
    # ---- H1
    strata = v.h1_strata(rest, move)
    cells = v.h1_cells(strata, matches)
    verdict1 = v.h1_verdict(cells)
    pure = v.h1_cells(v.h1_strata(rest, move.loc[~move["in_rest"]]), matches)
    cells.to_csv(d / "h1_cells.csv", index=False)
    pure.to_csv(d / "h1_cells_pure_movement.csv", index=False)
    strata.to_parquet(d / "h1_strata.parquet", index=False)
    print(f"[analyse] H1: {verdict1}, {int(cells['passes'].sum())} cells meet the rule ({time.time() - t0:.0f}s)", flush=True)

    # ---- Block A: one moment at a time
    plan = v.Plan.make(matches)
    results: dict = {}
    summary_rows = []
    for m in v.MOMENTS4:
        t = blockA.loc[blockA["moment_onset"] == m].reset_index(drop=True)
        ti = t.loc[complete(t, v.SPEC_I)]
        tf = t.loc[complete(t, v.SPEC_F)]
        r = {"n_all": len(t), "n_I": len(ti), "n_F": len(tf)}
        r["main"] = v.fit_moment(ti, plan, "vr", "y", v.SPEC_I)
        r["prior"] = v.fit_moment(ti, plan, "vr", "y_prior", v.SPEC_I_NO_XT)
        temporal = ti.loc[ti["vr_temporal"].notna()]
        tany = ti.loc[ti["vr_temporal_any"].notna()]
        r["temporal"] = {"n_dropped": len(ti) - len(temporal), **v.fit_moment(temporal, plan, "vr_temporal", "y", v.SPEC_I)}
        r["temporal_real"] = v.fit_moment(temporal, plan, "vr", "y", v.SPEC_I)
        for name, col in (("colleague", "vr_colleague"), ("colleague_any", "vr_colleague_any")):
            paired = ti.loc[ti[col].notna()]
            r[name] = {"n_dropped": len(ti) - len(paired), **v.paired_placebo(paired, plan, m, col, v.SPEC_I)}
        r["F"] = v.fit_moment(tf, plan, "vr", "y", v.SPEC_F)
        r["sub-phase"] = v.fit_moment(ti, plan, "vr", "y", v.SPEC_I_SUBPHASE)
        # subsets of matches: own Plan (only the matches of the subset in each replicate), not that of the 20
        r["batch A"] = v.fit_moment_subset(ti.loc[ti["batch"] == "A"], "vr", "y", v.Spec(batch=False))
        r["batch B"] = v.fit_moment_subset(ti.loc[ti["batch"] == "B"], "vr", "y", v.Spec(batch=False))
        r["without 1874553"] = v.fit_moment_subset(ti.loc[ti["match_id"] != 1874553], "vr", "y", v.SPEC_I)
        r["temporal_any"] = v.fit_moment(tany, plan, "vr_temporal_any", "y", v.SPEC_I)
        r["temporal_any"]["n_dropped"] = len(ti) - len(tany)
        r["flags"] = v.moment_flags(m, r["main"], r["prior"])
        # descriptive: outcomes by VR tercile (cut points of the sample)
        cat = np.digitize(ti["vr"], np.quantile(ti["vr"], [1 / 3, 2 / 3]))
        desc = ti.assign(tercile=cat).groupby("tercile").agg(
            n=("y", "size"), y=("y", "mean"), poss_s=("y_poss_frames", lambda x: x.mean() / 10), final_third=("final_third", "mean"), loss=("loss_in_play", "mean"),
        )  # fmt: skip
        r["desc"] = desc
        results[m] = r
        print(f"[analyse] {m}: n={len(ti)} ({time.time() - t0:.0f}s)", flush=True)
    flags = [results[m]["flags"] for m in v.MOMENTS4]
    verdict3, conflict3 = v.verdict_h3(flags)
    verdict4, conflict4 = v.verdict_h4(flags)

    # ---- T4
    dt = blockA.loc[blockA["moment_onset"] == "def_trans"]
    t4_total = len(dt)
    t4_ok = dt.loc[dt["t4"].notna() & dt["sprints_in"].notna() & dt["play"].notna()]
    t4 = v.t4_permutation(t4_ok["t4"], t4_ok["sprints_in"], t4_ok["play"].astype(str))
    t4.update({"rests": t4_total, "with_t4": int(dt["t4"].notna().sum()), "with_play": int(dt["play"].notna().sum()), "mean_sprints": float(t4_ok["sprints_in"].mean()), "share_zero": float((t4_ok["sprints_in"] == 0).mean())})

    # ---- tables on disk
    rows = []
    for m, r in results.items():
        for key in ("main", "prior", "temporal", "temporal_real", "temporal_any", "F", "sub-phase", "batch A", "batch B", "without 1874553"):
            f = r[key]
            rows.append({"moment": m, "model": key, "n": f["n"], "games": f["games"], "h3": f["h3"]["estimate"], "h3_low": f["h3"]["ci_low"], "h3_high": f["h3"]["ci_high"],
                         "h4": f["h4"]["estimate"], "h4_low": f["h4"]["ci_low"], "h4_high": f["h4"]["ci_high"], "slope": f["slope"]["estimate"], "slope_low": f["slope"]["ci_low"], "slope_high": f["slope"]["ci_high"], "monotone": f["monotone"]})  # fmt: skip
        for key in ("colleague", "colleague_any"):
            f = r[key]
            rows.append({"moment": m, "model": key + "_real", "n": f["n"], "h3": f["real"]["estimate"], "h3_low": f["real"]["ci_low"], "h3_high": f["real"]["ci_high"]})
            rows.append({"moment": m, "model": key + "_placebo", "n": f["n"], "h3": f["placebo"]["estimate"], "h3_low": f["placebo"]["ci_low"], "h3_high": f["placebo"]["ci_high"]})
            rows.append({"moment": m, "model": key + "_diff", "n": f["n"], "h3": f["diff"]["estimate"], "h3_low": f["diff"]["ci_low"], "h3_high": f["diff"]["ci_high"]})
    pd.DataFrame(rows).to_csv(d / "blockA_models.csv", index=False)
    pd.DataFrame([{"moment": m, **r["flags"]} for m, r in results.items()]).to_csv(d / "blockA_flags.csv", index=False)
    pd.Series(t4).to_json(d / "t4_diagnostic.json")

    write_report(paths, cells, pure, verdict1, strata, rest, move, results, (verdict3, conflict3), (verdict4, conflict4), t4, meta, blockA, matches)
    print(f"[analyse] report written ({time.time() - t0:.0f}s)", flush=True)


def placebo_summary(results: dict) -> str:
    def names(pick) -> str:
        return ", ".join(MOMENT_NAME[m] for m in v.MOMENTS4 if pick(results[m])) or "none"

    null1 = names(lambda r: r["temporal"]["h3"]["ci_low"] <= 0 <= r["temporal"]["h3"]["ci_high"])
    return f"1 temporal null in: {null1}; 2 teammate passes in: {names(lambda r: r['colleague']['passes'])}; 3 previous outcome null in: {names(lambda r: r['flags']['evaluable'])}"


def write_report(paths, cells, pure, verdict1, strata, rest, move, results, v3, v4, t4, meta, blockA, matches) -> None:
    import platform

    phase5_dir = out_dir(paths).name
    md = ["# Phase 5: H1 and Block A\n"]
    if MODEL != mp.DEFAULT_MODEL:
        md.append(f"Run with `--model {MODEL}`: Block A does not depend on the space model (frozen VR), so the numbers should coincide with those of `phase5_h1_blockA.md`; only the output paths change.\n")
    md.append(result_header({"seed": v.SEED, "bootstrap_H1": v.N_BOOT_H1, "bootstrap_blockA": v.N_BOOT, "permutations_T4": 2000, "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}, paths.root))
    md.append(f"Generated by `scripts/run_phase5a.py` (module `src/football_active_rest/validation.py`); pre-registered rules. Full tables in `data/processed/{phase5_dir}/`. The VR is the frozen one: nothing in it changes. **Do not edit by hand: it is regenerated.**\n")

    # summary
    flags = {m: r["flags"] for m, r in results.items()}
    evaluable = [MOMENT_NAME[m] for m in v.MOMENTS4 if flags[m]["evaluable"]]
    md.append("## Summary\n")
    rows = [
        ["H1 (VR tells rest from movement)", verdict1.upper(), f"{int(cells['passes'].sum())} of 24 cells meet the rule (Holm p < 0.05 and |difference| >= 0.1); {int(cells['tested'].sum())} tested"],
        ["H3 (high against low VR)", v3[0].upper() + (" (conflict between clauses, see Decisions)" if v3[1] else ""), f"evaluable moments (null previous-outcome placebo): {', '.join(evaluable) or 'none'}; counting: {', '.join(MOMENT_NAME[m] for m in v.MOMENTS4 if flags[m]['counts_h3']) or 'none'}"],
        ["H4 (bottom decile against middle tercile)", v4[0].upper() + (" (conflict between clauses, see Decisions)" if v4[1] else ""), f"worse outcome with the CI excluding 0 in: {', '.join(MOMENT_NAME[m] for m in v.MOMENTS4 if flags[m]['evaluable'] and flags[m]['h4_worse']) or 'no evaluable moment'}"],
        ["Placebos (per moment)", "informative", placebo_summary(results)],
        ["T4 diagnostic (no hypothesis status)", f"T = {num(t4['observed'], 3)}", f"two-sided p {num(t4['p_two_sided'], 3, False)}; one-sided {num(t4['p_one_sided'], 3, False)}; {t4['n']} rests in {t4['n_plays']} plays"],
    ]  # fmt: skip
    md.append(table(["Question", "Verdict (pre-registered rule, to the letter)", "In a few words"], rows))

    # H1
    md.append("## H1: the VR tells rests from movement\n")
    md.append(f"Rest frames: {len(rest)} (those scored by the frozen VR, `rest_targets`); movement frames: {len(move)} (the reference sample `reference_targets`, scored with the same frozen ruler; it exactly reproduces the stored VR of the rests, maximum difference {meta['movement_check_gap']:.1e}). Strata player x match x moment x ball third (x position) with rest and movement: {len(strata)}. Bootstrap of whole matches, {v.N_BOOT_H1} replicates, seed {v.SEED}; Holm over the 24 cells.\n")
    def h1_rows(c: pd.DataFrame) -> list[list]:
        out = []
        for r in c.itertuples(index=False):
            ic = f"[{num(r.ci_low, 3)}; {num(r.ci_high, 3)}]" if r.tested else "not tested"
            out.append([POS_NAME[r.position_group], MOMENT_NAME[r.moment], num(r.estimate, 3), ic, num(r.p_holm, 4, False) if r.tested else "1 (fixed)", f"{r.valid_replicas:.3f}", r.n_strata, "**yes**" if r.passes else "no"])
        return out
    header = ["Position", "Moment", "Difference (rest - movement)", "95% CI", "p (Holm)", "Valid replicates", "Strata", "Meets the rule"]
    md.append(table(header, h1_rows(cells)))
    md.append(f"**H1 verdict: {verdict1.upper()}.** Rule: confirmed if any cell has Holm p < 0.05 and |difference| >= 0.1; refuted if none. Cells without enough strata are not tested and enter Holm with p = 1.\n")
    md.append(f"Descriptive sensitivity (decides nothing): the movement frames of the reference include frames that fall inside rests ({int(move['in_rest'].sum())} of {len(move)}, {num(100 * move['in_rest'].mean(), 1, False)}%). Removing them, {int(pure['passes'].sum())} of 24 cells meet the rule; per-cell differences in `data/processed/{phase5_dir}/h1_cells_pure_movement.csv`.\n")

    # Block A
    md.append("## Block A: outcome of the rests (H3, H4)\n")
    md.append("Unit: rest with mean VR (`gate.rest_level_value`), without the ball, in one of the four start moments; batches A and B together (the batch is a covariate). Outcome in the 10 s after the end of the rest: when attacking, the maximum ball xT while the own team has possession; when defending, the same for the opponent; fixed window, no exclusions. Specification I (covariates at the start frame): ball third and corridor, ball xT (linear and quadratic), score state, rest duration, quarter hour, position, batch, mean VR of the teammates at rest (and indicator).\n")
    rows = []
    for m in v.MOMENTS4:
        r = results[m]
        f = r["main"]
        sec = r["desc"]
        rows.append([MOMENT_NAME[m], r["n_all"], r["n_I"], f["games"], f"{num(f['cuts'][0], 2)}; {num(f['cuts'][1], 2)}; {num(f['cuts'][2], 2)}", "/".join(str(x) for x in f["n_by_category"]), num(float(sec['poss_s'].mean()), 1, False) + " s"])
    md.append(table(["Moment", "Rests with VR", "Sample of specification I", "Matches", "VR cut points (10%; 33%; 67%)", "N per category (bottom decile/rest of low/middle/high)", "Mean possession in the window"], rows))
    md.append("### H3 and H4 per moment\n")
    rows = []
    for m in v.MOMENTS4:
        r = results[m]
        f, p, fl = r["main"], r["prior"], r["flags"]
        sign = "+" if v.EXPECTED_SIGN[m] > 0 else "-"
        rows.append([MOMENT_NAME[m], sign, ci(f["h3"]), ci(f["slope"]), "yes" if f["monotone"] else "no", ci(p["h3"]), "yes" if fl["evaluable"] else "**no**", "**yes**" if fl["counts_h3"] else "no", ci(f["h4"]), "worse" if fl["h4_worse"] else ("opposite" if fl["h4_opposite"] else "includes 0")])
    md.append(table(["Moment", "Predicted sign", "H3: high - low [95% CI]", "Trend (slope per percentile) [CI]", "Monotone", "Placebo 3 (previous outcome) [CI]", "Evaluable", "Counts (H3)", "H4: bottom decile - middle [CI]", "H4"], rows))
    md.append(f"**H3 verdict: {v3[0].upper()}.** A moment counts if it is evaluable (null previous-outcome placebo), has the contrast in the predicted sign with the CI excluding 0, and the trend with the CI excluding 0 in the predicted sign and monotonicity. Confirmed: >= 2 moments count; refuted: no significant contrast in the predicted sign among the evaluable ones, or any significant in the opposite; inconclusive: < 2 evaluable.\n")
    md.append(f"**H4 verdict: {v4[0].upper()}.** Confirmed: worse outcome (lower when attacking, higher when defending) with the CI excluding 0 in >= 2 evaluable moments; refuted: CI including 0 in all evaluable ones or any significant in the opposite.\n")
    nonev = [MOMENT_NAME[m] for m in v.MOMENTS4 if not flags[m]["evaluable"]]
    if nonev:
        md.append(f"**Non-evaluable** moments (previous-outcome placebo not null; they count neither to confirm nor to refute, only what came out is reported): {', '.join(nonev)}.\n")

    md.append("### Three placebos\n")
    rows = []
    for m in v.MOMENTS4:
        r = results[m]
        sign = v.EXPECTED_SIGN[m]
        tmp, col, anyc = r["temporal"], r["colleague"], r["colleague_any"]
        rows.append([
            MOMENT_NAME[m], f"{ci(tmp['h3'])} (n {tmp['n']}, no past {tmp['n_dropped']})", "null" if tmp["h3"]["ci_low"] <= 0 <= tmp["h3"]["ci_high"] else "**not null**",
            f"real {ci(col['real'])}; placebo {ci(col['placebo'])}; difference {ci(col['diff'])} (n {col['n']}, no teammate {col['n_dropped']})", "**passes**" if col["passes"] else "does not pass",
            ci(r["prior"]["h3"]), "null" if r["flags"]["evaluable"] else "**not null**",
        ])  # fmt: skip
    md.append(table(["Moment", "1. Temporal: contrast of the VR from >= 60 s ago [CI]", "Null?", "2. Teammate: real; placebo; real - placebo (same sample)", "Passes?", "3. Previous outcome [CI]", "Null?"], rows))
    md.append("Placebo 1 is null if the CI includes 0; 2 passes if the difference real - placebo, in the predicted sign, has the whole CI on the predicted side (the placebo CI including 0 is not enough: the loss of sample widens it); 3 is null if the CI includes 0. Only placebo 3 decides whether the moment is evaluable. Placebos 1 and 2 are reported and interpreted with caution.\n")
    md.append("Variants of placebos 1 and 2 without the same-start-moment restriction (the literal reading of the pre-registration; sensitivity, descriptive). Placebo 1: the VR of the same player in the closest rest, of any moment, starting >= 60 s earlier. Placebo 2: teammate of the same line at rest, of any start moment.\n")
    rows = []
    for m in v.MOMENTS4:
        a = results[m]["temporal_any"]
        rows.append([MOMENT_NAME[m], a["n"], a["n_dropped"], ci(a["h3"]), "null" if a["h3"]["ci_low"] <= 0 <= a["h3"]["ci_high"] else "**not null**"])
    md.append("Placebo 1 (temporal), literal variant:\n")
    md.append(table(["Moment", "n", "no past", "Contrast of the VR from >= 60 s ago [CI]", "Null?"], rows))
    rows = []
    for m in v.MOMENTS4:
        c = results[m]["colleague_any"]
        rows.append([MOMENT_NAME[m], c["n"], c["n_dropped"], ci(c["real"]), ci(c["placebo"]), ci(c["diff"]), "passes" if c["passes"] else "does not pass"])
    md.append("Placebo 2 (teammate), literal variant:\n")
    md.append(table(["Moment", "n", "no teammate", "Real", "Placebo", "Real - placebo", "Passes?"], rows))

    md.append("### Outcomes by VR tercile (descriptive)\n")
    rows = []
    for m in v.MOMENTS4:
        for k, r in results[m]["desc"].iterrows():
            rows.append([MOMENT_NAME[m], ["low", "middle", "high"][int(k)], int(r["n"]), num(r["y"], 4, False), num(r["poss_s"], 1, False), (num(r["final_third"], 3, False) if m in ("def_org", "def_trans") else "-"), (num(r["loss"], 3, False) if m in ("off_org", "off_trans") else "-")])
    md.append(table(["Moment", "VR tercile", "n", "Mean maximum xT", "Possession in the window (s)", "Entry into the last third (when defending)", "Loss of possession (when attacking)"], rows))

    md.append("## T4 diagnostic (forced compensation; not a hypothesis)\n")
    md.append(f"Rests in defensive transition: {t4['rests']}; with T4 at the start frame (first scored frame, up to 0.4 s after the start): {t4['with_t4']}; with an identified play: {t4['with_play']}. After removing {t4['n_dropped_single']} rest(s) in plays with a single rest, {t4['n']} rests in {t4['n_plays']} plays remain. Count of teammates' sprints that enter within 10 m in the next 5 s: mean {num(t4['mean_sprints'], 3, False)}, {100 * t4['share_zero']:.0f}% with zero.\n")
    md.append(table(["Statistic", "Value"], [
        ["Mean count, T4 low tercile", num(t4["mean_low"], 3, False)], ["Mean count, T4 high tercile", num(t4["mean_high"], 3, False)],
        ["Contrast low - high (T)", num(t4["observed"], 4)], ["Mean of T under the permutation (2000)", num(t4["null_mean"], 4)],
        ["two-sided p", num(t4["p_two_sided"], 4, False)], ["one-sided p (T > 0: low T4 followed by more sprints)", num(t4["p_one_sided"], 4, False)],
    ]))
    md.append("Permutation of the T4 values among the rests of the same play (defensive-transition segment of the team). The count uses the future (5 s) and never enters any value.\n")

    md.append("## Sensitivities (descriptive)\n")
    md.append("Specification F (covariates read at the end of the rest, `xt_end` instead of `xt_start`), with the SkillCorner sub-phase (labelled looking at the whole possession, hence not causal), by batch and without match 1874553. H3 / H4 with 95% CI; the VR cut points are recomputed in each sample; in the by-batch and without-1874553 variants the bootstrap resamples only the matches of the subset (own Plan).\n")
    rows = []
    for m in v.MOMENTS4:
        for key in ("main", *SENSITIVITIES):
            f = results[m][key]
            rows.append([MOMENT_NAME[m], VARIANT_NAME[key], f["n"], ci(f["h3"]), ci(f["h4"])])
    md.append(table(["Moment", "Variant", "n", "H3: high - low [CI]", "H4: bottom decile - middle [CI]"], rows))

    md.append("## Implementation decisions (where the pre-registration does not settle the detail; the most conservative chosen)\n")
    for line in DECISIONS:
        md.append(f"- {line}")
    md.append("")
    md.append("## Limitations\n")
    for line in LIMITS:
        md.append(f"- {line}")
    md.append("")
    mp.report_path(paths.root, "phase5_h1_blockA", MODEL).write_text("\n".join(md), encoding="utf-8")


DECISIONS = [
    "**VR of the moving frames**: it was not on disk. `factor_sample.parquet` (raw factors of the frozen reference already stored) was scored with `score` and the ruler `factor_reference.parquet`, without recomputing factors or touching the frozen VR; the same code reproduces the VR of the rests of `rest_value.parquet` with a maximum difference of 0.",
    "**H1, stratum**: includes the position, so that each stratum belongs to a single cell. The third is that of the ball in the frame itself, from the perspective of the player's team. Frames without the ball drop out. The cell weights the strata by the harmonic mean 2 n_r n_m / (n_r + n_m). The p-value uses only the valid replicates (B = number of replicates with strata in the cell); «on the other side of 0» = <= 0 (positive estimate) or >= 0 (negative).",
    "**H1, movement frames** = `reference_targets` to the letter (all outfield players without the ball in one frame out of 25, standing or not); the variant without the frames inside rests is only descriptive.",
    "**Outcome window**: frames end + 1 ... end + 100 of the same period; contribution = ball xT (from the perspective of the team seen) only in the frames where `possession_team` is that team; no possession (empty) = 0. «Team seen» = the own team in the offensive moments, the opponent in the defensive ones (transitions included). Previous outcome: frames start - 100 ... start - 1, same rule.",
    "**`xt_start`**: ball xT at the start frame from the perspective of the team seen, linear and quadratic (the earlier analysis reported both forms); no possession mask. Ball third (3 classes) and corridor (central if |y| <= 11.33 m) at the start. Frames without the ball would leave the specification sample (none did).",
    "**Score state**: `result_state` uses the score of the last event with `frame_end` <= start (from the perspective of the event team, inverted to that of the player); before the first event, level. The events have `team_score`/`opponent_team_score` from the perspective of the event team (confirmed: the sign of the difference coincides with `game_state`).",
    "**Quarter hour**: per half, from the first frame of each half; stoppage time stays in the 4th quarter. **Duration** in seconds, linear. Numeric covariates standardised.",
    "**VR of the teammates at rest (covariate)**: teammates of the same team with >= 3 s of rest already elapsed at the start frame (start <= f - 29) and still at rest at f, mean across teammates of the mean of their VR with **only the frames scored up to f**; with none, 0 and indicator 1. In specification F, the same at the frame of the end of the rest.",
    "**VR cut points and categories**: bottom decile (<= P10), rest of the low tercile (P10-P33), middle (P33-P67), high (>= P67), per moment, computed once on the model sample and fixed across replicates. Model reference: «rest of the low tercile»; H3 = b(high) - w0 b(bottom decile), with w0 = n(decile)/(n(decile) + n(rest)). Trend: VR percentile (0-1) in a separate model. Monotonicity on the point estimates.",
    "**Block A bootstrap**: 2000 replicates of whole matches shared by all models (the difference real - placebo is paired), with no match or player fixed effects (pre-registered). Least squares with a 1e-9 regularisation only in the replicates, for the case of a missing category.",
    "**Temporal placebo**: most recent rest of the same player **and the same start moment** with start <= start - 600 frames (may be from another half). The pre-registration does not mention the moment; the same one was chosen so that the cuts per moment make sense; the literal reading (any moment) is reported alongside as a sensitivity. Without a past: it drops out and is counted.",
    "**Teammate placebo**: candidates = teammates of the same line (defenders: centre-back, full-back; midfielders: defensive, interior/attacking; forwards: winger, striker) with >= 3 s of rest already elapsed at f and still at rest at f, **and the same start moment** (the teammate VR stays on the same scale). Choice with a single seed (20261203) restarted in each match, in the order (player, start); the choice does not look at VR or anything later; if the chosen teammate has no VR, the rest drops out and is counted. The variant without the moment restriction (the literal reading of the pre-registration) is reported alongside as a sensitivity.",
    "**Verdicts**: applied to the letter in the order inconclusive (< 2 evaluable), then confirmed/refuted; if both clauses held at the same time (conflict), «partial» is returned and flagged.",
    "**T4**: raw value `raw__dtr_T4_zone_cover` of the frozen VR at the first scored frame of the rest (at 2 fps, up to 4 frames after the start). The count is anchored at the start frame of the rest: (outfield) teammates sprinting (`speed_band` = sprint) in the next 50 frames who enter within <= 10 m of the player's position at the start and were more than 10 m away at that frame; counts distinct teammates. Play = segment of `moments.parquet` of the team's defensive transition that contains the start. Statistic T = mean count in the low T4 tercile - in the high tercile. Two-sided p-value as the headline, one-sided alongside (the plan asks about «more sprints»).",
    "**Secondary outcomes** (descriptive): when defending, entry of the opponent with the ball into the last third (opponent x > 17.5 m from their perspective) in the window; when attacking, turnover to the opponent after the team had the ball in the window (proxy; it does not distinguish the ball out of play).",
]
LIMITS = [
    "No match or player fixed effects: the whole-match bootstrap handles the dependence within the match, but the player counts as a repeated observation without a model of their own.",
    "Only 20 matches and 2 batches; the transition moments have few rests and wide CIs.",
    "The ball-xT outcome is a proxy for danger; it does not distinguish who is on the pitch nor the cause of the danger. The previous-outcome placebo had already failed in defensive organisation in the earlier analysis and the pre-registration foresaw this case.",
    "The T4 diagnostic has few teammate sprints entering within 10 m (most counts at zero): it has little power.",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", choices=["prep", "analyse", "all"], default="all")
    ap.add_argument("--matches", type=int, nargs="*", default=list(MATCH_IDS))
    ap.add_argument("--estimate", action="store_true", help="measures the preparation time on one match and stops")
    ap.add_argument("--model", choices=mp.MODELS, default=mp.DEFAULT_MODEL, help="d27 (default) or d34: writes to data/processed/phase5_d34/ and phase5_h1_blockA_d34.md")
    args = ap.parse_args()
    global MODEL
    MODEL = args.model
    paths = Paths()
    if args.stage in ("prep", "all"):
        prepare(paths, args.matches, args.estimate)
    if args.stage in ("analyse", "all") and not args.estimate:
        analyse(paths)


if __name__ == "__main__":
    main()

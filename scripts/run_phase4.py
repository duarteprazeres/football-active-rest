"""Phase 4: «well positioned» rest by position x moment, individual profile and team style.

Stages (`--stages`, in this order; each one writes to data/processed/ and the next reads what was written):
  prepare  frames -> exposure.parquet and phase4/rests_features.parquet (exposure and context at the start frame, per rest)
  power    intraclass correlations and power per contrast and per cell (done BEFORE crossing position with class)
  profile  rest_profile.parquet, H2 test per moment, contrasts, sensitivities (incl. player-level permutation) and stability
  compare  main H2 with the exposure rule of the 1st run (counts extrapolated positions) against the current one (pre-registered addendum)
  pillars  player_rest_profile.parquet and team_rest_profile.parquet
  league   coherence with the league (table only)
  report   docs/results/phase4_profile.md (only the part between markers; the rest is written by hand)
`--model d34`: reads data/processed/d34/rests.parquet and writes everything to data/processed/phase4_d34/ and docs/results/phase4_profile_d34.md (nothing of d27 is touched).
Usage: PYTHONPATH=src:scripts .venv/bin/python scripts/run_phase4.py [--stages prepare,power,...] [--model d27|d34]
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

import model_paths as mp
from football_active_rest import profile as pf
from football_active_rest.config import BATCH_B_MATCHES, MATCH_IDS, MOMENTS, Paths
from football_active_rest.io.tables import load_aggregates, load_dynamic_events
from football_active_rest.provenance import result_header

STAGES = ("prepare", "power", "profile", "compare", "pillars", "league", "report")
FRAME_COLUMNS = [
    "match_id", "frame", "period", "player_id", "team_id", "team", "x", "y", "is_detected", "ball_x", "ball_y", "moment", "sub_phase",
    "position_group", "on_ball",
]  # fmt: skip
ANCHOR_COLUMNS = ["moment", "third", "ball_corr", "player_corr", "ball_dist", "res", "sub"]
DELTAS = [0.0] + [round(0.025 * k, 3) for k in range(1, 13)]
MARK_BEGIN, MARK_END = "<!-- AUTO:BEGIN -->", "<!-- AUTO:END -->"
PAPER = {"off_org": "offensive organisation", "def_org": "defensive organisation", "off_trans": "offensive transition", "def_trans": "defensive transition"}
POS_PT = {  # display names (the name is kept; the text is English)
    "centre_back": "centre-back", "full_back": "full-back", "defensive_midfielder": "defensive midfielder", "central_midfielder": "interior/attacking midfielder",
    "winger": "winger", "centre_forward": "striker",
}  # fmt: skip
# the names of the stability variants (stored in `h2.json` and shown as such in the report)
VARIANTS = (
    "no weights", "only frac_detected ≥ 0.8", "first-in-moment start variant", "without crosses_moment", "without INCONCLUSIVE", "batch A against batch B", "without 1874553",
    "sub-phase in the strata", "classes of the earlier configuration",
)  # fmt: skip


MODEL = mp.DEFAULT_MODEL  # `--model`: d27 (default, the usual paths) or d34 (inputs from d34/, outputs in phase4_d34/)


def p4dir(paths: Paths) -> Path:
    d = mp.output_dir(paths.processed, "phase4", MODEL)
    d.mkdir(parents=True, exist_ok=True)
    return d


# WHAT IT DOES: where a phase 4 table goes (root of data/processed/ with d27; phase4_d34/ with d34).
def table_path(paths: Paths, name: str) -> Path:
    p4dir(paths)
    return mp.table_path(paths.processed, "phase4", MODEL, name)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)  # noqa: T201


def fmt(x, d: int = 3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:.{d}f}"


def ci(est, lo, hi, d: int = 3) -> str:
    return f"{fmt(est, d)} [{fmt(lo, d)}; {fmt(hi, d)}]"


# ---------------------------------------------------------------------------------------------------------------- data


# WHAT IT DOES: the population: the rests of the model joined to rest_periods by (match, player, start).
def load_population(paths: Paths) -> pd.DataFrame:
    source = mp.input_dir(paths.processed, MODEL) / "rests.parquet"
    if not source.exists():
        raise SystemExit(f"missing {source}: run the `classify` stage of model {MODEL} first")
    d27 = pd.read_parquet(source)  # the classes of the chosen model (the column is called `class_d27` by inheritance, in any model)
    rp = pd.read_parquet(paths.processed / "rest_periods.parquet", columns=["match_id", "player_id", "start", "end", "n_frames", "position_group", "batch", "frac_on_ball"])
    pop = d27.merge(rp.rename(columns={"start": "rest_start"}), on=["match_id", "player_id", "rest_start"], how="left", validate="one_to_one")
    d22 = pd.read_parquet(paths.processed / "opportunity_cost_3b.parquet", columns=["match_id", "player_id", "rest_start", "class"])
    pop = pop.merge(d22.rename(columns={"class": "class_d22"}), on=["match_id", "player_id", "rest_start"], how="left")
    for c in ("class", "class_d22", "team", "moment_onset", "position_group", "batch"):
        pop[c] = pop[c].astype(object)
    pop["inconclusive"] = pop["inconclusive"].astype("boolean").fillna(False).astype(bool)
    return pop.rename(columns={"class": "class_d27"})


def team_names(paths: Paths) -> tuple[dict, dict]:
    names, home = {}, {}
    for m in MATCH_IDS:
        meta = json.loads((paths.raw_match(m) / f"{m}_match.json").read_text())
        names[meta["home_team"]["id"]] = meta["home_team"]["name"]
        names[meta["away_team"]["id"]] = meta["away_team"]["name"]
        home[m] = meta["home_team"]["id"]
    return names, home


# ---------------------------------------------------------------------------------------------------------------- prepare


# WHAT IT DOES: exposure and context at the start frame of all matches. `detected_only=False` = rule of the 1st run (comparison only).
def compute_features(paths: Paths, pop: pd.DataFrame, home: dict, detected_only: bool = True, tag: str = "prepare") -> tuple[pd.DataFrame, pd.DataFrame, list]:
    expo_parts, feat_parts, times = [], [], []
    for m in MATCH_IDS:
        t0 = time.time()
        frames = pd.read_parquet(paths.processed / "frames.parquet", columns=FRAME_COLUMNS, filters=[("match_id", "==", m)])
        rests = pop[pop["match_id"] == m].reset_index(drop=True)
        events = load_dynamic_events(m, paths)
        expo, feat = pf.match_features(frames, rests.rename(columns={"rest_start": "start"})[["player_id", "period", "start", "end"]], events, home[m], detected_only)
        expo_parts.append(expo)
        feat_parts.append(pd.concat([rests, feat.drop(columns=["player_id", "period", "start"])], axis=1))
        times.append(time.time() - t0)
        log(f"{tag} {m}: {len(rests)} rests, {len(expo)} exposure rows, {times[-1]:.1f} s")
    return pd.concat(expo_parts, ignore_index=True), pd.concat(feat_parts, ignore_index=True), times


def stage_prepare(paths: Paths) -> None:
    out = p4dir(paths)
    pop = load_population(paths)
    names, home = team_names(paths)
    (out / "team_names.json").write_text(json.dumps({str(k): v for k, v in names.items()}, ensure_ascii=False))
    expo, feat, times = compute_features(paths, pop, home)
    expo.to_parquet(table_path(paths, "exposure.parquet"), index=False)
    feat.to_parquet(out / "rests_features.parquet", index=False)
    (out / "prepare_timing.json").write_text(json.dumps({"seconds_per_match": times, "total_s": float(np.sum(times))}))
    log(f"prepare: exposure.parquet ({len(expo)} rows) and rests_features.parquet ({len(feat)} rests); {np.sum(times):.0f} s")


# ---------------------------------------------------------------------------------------------------------------- samples


def load_features(paths: Paths) -> pd.DataFrame:
    return pd.read_parquet(p4dir(paths) / "rests_features.parquet")


# WHAT IT DOES: the sample of a variant, with the columns of `profile.SAMPLE_COLUMNS` and coverage weights fitted ONCE to the sample.
def make_sample(pop: pd.DataFrame, d5: bool = False, class_col: str = "class_d27", refit: bool = True, weights: pd.Series | None = None, with_info: bool = False):
    suf = "_d5" if d5 else ""
    d = pop[pop["eligible" + suf]].copy()
    for c in ANCHOR_COLUMNS:
        d[c] = d[c + suf]
    d["cls"] = d[class_col].map({pf.CLS_GOOD: 1.0, pf.CLS_REP: 0.0}).astype(float)
    d["minutes"] = d["n_elig_frames"] / (10.0 * 60.0)
    ok = (d["class_d27"] == pf.CLS_REP) & (d["delta_rep"] > 0)
    d["ratio"] = np.where(ok, d["excess"] / d["delta_rep"], np.nan)
    if weights is None:
        ipw = pf.ipw_weights(d, d["cls"].notna().to_numpy())
        d["w"] = ipw["w"]
        d["p_cov"] = ipw["p"]
    else:
        d["w"] = weights.reindex(d.index).to_numpy()
        ipw = None
    d = d.reset_index(drop=True)
    return (d, ipw) if with_info else d


def exclusion_table(pop: pd.DataFrame) -> pd.DataFrame:
    steps = [("Rests of the model population (joined to rest_periods)", np.ones(len(pop), bool))]
    found = pop["found"].to_numpy(bool)
    steps.append(("with the start frame found in the tracking", found))
    is_pos = pop["position_group"].notna().to_numpy()
    steps.append(("without goalkeepers (position defined)", found & is_pos))
    four = pop["moment_onset"].isin(MOMENTS).to_numpy()
    steps.append(("start in one of the 4 moments (out: `contested` and no moment)", found & is_pos & four))
    elig = pop["eligible"].to_numpy(bool)
    steps.append(("with detected tracking, without the ball and context >= 0.7 at the start frame (main sample)", found & is_pos & four & elig))
    rows, prev = [], None
    for name, mask in steps:
        rows.append({"step": name, "rests": int(mask.sum()), "minutes": float(pop.loc[mask, "duration"].sum() / 60.0),
                     "removed": 0 if prev is None else int(prev.sum() - mask.sum()),
                     "removed_minutes": 0.0 if prev is None else float(pop.loc[prev & ~mask, "duration"].sum() / 60.0)})  # fmt: skip
        prev = mask
    t = pd.DataFrame(rows)
    sample = pop[pop["eligible"]]
    t.attrs["classified"] = int(sample["class_d27"].notna().sum())
    return t


def modal_table(expo: pd.DataFrame) -> pd.DataFrame:
    return pf.modal_positions(expo)


# ---------------------------------------------------------------------------------------------------------------- power


def label_sets(moment: str) -> dict:
    """Test labels (6 positions; 3 groups in the transitions) and the planned contrast of each moment."""
    six = {p: i for i, p in enumerate(pf.POSITIONS)}
    three = {p: pf.GROUP3_NAMES.index(pf.GROUPS3[p]) for p in pf.POSITIONS}
    if moment == "off_org":
        return {"label_of": six, "contrasts": {"(i) defensive midfielder against the others": ((six["defensive_midfielder"],), None)}}
    if moment == "def_org":
        return {"label_of": six, "contrasts": {"(ii) striker against the others": ((six["centre_forward"],), None)}}
    name = "(iii) defenders against forwards" if moment == "off_trans" else "(iv) defenders against forwards"
    return {"label_of": three, "contrasts": {name: ((0,), (2,))}}


def stage_power(paths: Paths) -> None:
    out = p4dir(paths)
    pop = load_features(paths)
    sample = make_sample(pop)
    expo = pd.read_parquet(table_path(paths, "exposure.parquet"))
    modal = modal_table(expo)
    cls = sample[sample["cls"].notna()]
    rho_player = pf.icc_anova(cls["cls"], cls["player_id"])
    rho_game = pf.icc_anova(cls["cls"], cls["match_id"])
    rho_unit = float(np.clip(rho_game / max(1e-9, 1.0 - rho_player), 0.0, 0.99))
    log(f"power: player ICC {rho_player:.4f}, match ICC {rho_game:.4f}, residual ICC per player-match {rho_unit:.4f}")
    result = {"icc_player": rho_player, "icc_game": rho_game, "rho_unit": rho_unit, "deltas": DELTAS, "cells": [], "n_sims": pf.POWER_SIMS, "n_perm": pf.POWER_PERMS}
    modal = modal.reset_index(drop=True)
    key = {(m, p): i for i, (m, p) in enumerate(zip(modal["match_id"], modal["player_id"]))}
    t0 = time.time()
    for moment in MOMENTS:
        c = cls[cls["moment"] == moment].copy()
        c["unit"] = [key.get((m, p), -1) for m, p in zip(c["match_id"], c["player_id"])]
        c = c[c["unit"] >= 0]
        # the SAME units that `h2_moment` permutes: all player-matches (those with no classified count n = 0)
        n_u = c.groupby("unit").size().reindex(range(len(modal)), fill_value=0)
        u = modal
        has = n_u.to_numpy() > 0
        group = pd.factorize(u["match_id"].astype(str) + "|" + u["team_id"].astype(str))[0]
        mu = float(c["cls"].mean())
        six = {p: i for i, p in enumerate(pf.POSITIONS)}
        lab6 = u["modal_position"].map(six).to_numpy()
        spec = label_sets(moment)
        lab_test = u["modal_position"].map(spec["label_of"]).to_numpy()
        settings = [(f"cell: {POS_PT[p]}", lab6, (i,), None) for p, i in six.items() if (lab6[has] == i).any() and (lab6 != i).any()]
        settings += [(name, lab_test, tgt, ref) for name, (tgt, ref) in spec["contrasts"].items()]
        for name, lab, tgt, ref in settings:
            power = pf.power_simulation(n_u.to_numpy(), lab, u["player_id"].to_numpy(), group, mu, rho_player, rho_unit, tgt, ref, DELTAS)
            result["cells"].append({
                "moment": moment, "name": name, "mu": mu, "n_units": int(has.sum()), "n_classified": int(n_u.sum()),
                "power05": power[:, 0].tolist(), "power0125": power[:, 1].tolist(),
                "mdd05": pf.minimum_detectable(DELTAS, power[:, 0]), "mdd0125": pf.minimum_detectable(DELTAS, power[:, 1]),
            })  # fmt: skip
        log(f"power {moment}: {len(settings)} cells/contrasts, {time.time() - t0:.0f} s accumulated")
    result["seconds"] = time.time() - t0
    (out / "power.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------------------------------------------------------- profile


def h2_all(sample: pd.DataFrame, modal: pd.DataFrame, matches, counts, levels: dict | None = None, policy: str = "with INCONCLUSIVE", n_perm: int = pf.N_PERM,
           by_player: bool = False) -> dict:  # fmt: skip
    out = {}
    for moment in MOMENTS:
        spec = label_sets(moment)
        d = sample[sample["moment"] == moment]
        d = pf.apply_policy(d, "without INCONCLUSIVE" if policy == "without INCONCLUSIVE" and moment in pf.DEFENCE_MOMENTS else "all")
        out[moment] = pf.h2_moment(d, modal, spec["label_of"], spec["contrasts"], matches, counts, None if levels is None else levels[moment], n_perm,
                                 by_player=by_player)  # fmt: skip
    return out


def holm_summary(h2: dict) -> dict:
    p_global = [h2[m]["result"].p_global for m in MOMENTS]
    p_contrast = [next(iter(h2[m]["result"].p_contrast.values())) for m in MOMENTS]
    hg, hc = pf.holm(p_global), pf.holm(p_contrast)
    return {"p_global": p_global, "p_global_holm": hg.tolist(), "p_contrast": p_contrast, "p_contrast_holm": hc.tolist(),
            "decision": pf.h2_decision(hg, hc)}  # fmt: skip


def m3_point(sample: pd.DataFrame, matches, moment: str, with_sub: bool = False, weighted: bool = True, standardise: bool = True) -> np.ndarray:
    gidx = {m: i for i, m in enumerate(matches)}
    d = sample[(sample["moment"] == moment) & sample["cls"].notna()].reset_index(drop=True)
    if not len(d):
        return np.full(len(pf.POSITIONS), np.nan)
    p = d["position_group"].map({q: i for i, q in enumerate(pf.POSITIONS)}).to_numpy()
    codes = pf.level_codes(d, with_sub)
    level, _ = pf.choose_level(p, codes, len(pf.POSITIONS))
    est = pf.m3_by_position(d["match_id"].map(gidx).to_numpy(), p, codes[level], d["w"].to_numpy(float), d["cls"].to_numpy(float), len(matches),
                            len(pf.POSITIONS), np.ones((1, len(matches))), weighted, standardise)["est"]  # fmt: skip
    return est


def h2_moment_json(h: dict) -> dict:
    r = h["result"]
    return {
        "T": r.t_obs, "p": r.p_global, "level": h["level"], "chosen_level": h["chosen_level"], "empties": h["empties"], "n_units": h["n_units"],
        "n_classified": h["n_classified"], "p_hat": [float(v) for v in r.p_hat], "raw_flag": [bool(v) for v in r.raw_flag],
        "contrasts": {k: {"d": r.d_obs[k], "p": r.p_contrast[k], "ci": list(h["ci"][k]) if "ci" in h else [float("nan")] * 2} for k in r.p_contrast},
    }  # fmt: skip


# WHAT IT DOES: the three H2 sensitivities (without INCONCLUSIVE when defending, without 1874553, one team left out at a time). ALL use
#   the collapse level of the main analysis (`levels` = the `level` of each moment in the main test), never that of the 6-position table.
def h2_sensitivities(sample: pd.DataFrame, modal: pd.DataFrame, matches, counts, levels: dict) -> dict:
    sens: dict = {}
    h2_without = h2_all(sample, modal, matches, counts, levels, "without INCONCLUSIVE")
    sens["without INCONCLUSIVE"] = {m: {"p": h2_without[m]["result"].p_global, "p_contrast": next(iter(h2_without[m]["result"].p_contrast.values()))} for m in MOMENTS}
    keep = sample["match_id"] != 1874553
    m2 = [m for m in matches if m != 1874553]
    h2_no = h2_all(sample[keep], modal[modal["match_id"] != 1874553], m2, pf.boot_counts(len(m2)), levels)
    sens["without 1874553"] = {m: {"p": h2_no[m]["result"].p_global, "p_contrast": next(iter(h2_no[m]["result"].p_contrast.values()))} for m in MOMENTS}
    teams = sorted(sample["team_id"].unique())
    loto = {m: {"p": [], "p_contrast": []} for m in MOMENTS}
    t2 = time.time()
    for team in teams:
        h = h2_all(sample[sample["team_id"] != team], modal[modal["team_id"] != team], matches, None, levels)
        for m in MOMENTS:
            loto[m]["p"].append(h[m]["result"].p_global)
            loto[m]["p_contrast"].append(next(iter(h[m]["result"].p_contrast.values())))
    log(f"profile: {len(teams)} runs without one team, {time.time() - t2:.0f} s")
    sens["one team left out"] = {m: {"p_min": float(np.min(v["p"])), "p_max": float(np.max(v["p"])), "pc_min": float(np.min(v["p_contrast"])), "pc_max": float(np.max(v["p_contrast"]))} for m, v in loto.items()}
    sens["one team left out"]["n_runs"] = len(teams)
    return sens


def stage_profile(paths: Paths) -> None:
    out = p4dir(paths)
    pop = load_features(paths)
    expo = pd.read_parquet(table_path(paths, "exposure.parquet"))
    modal = modal_table(expo)
    matches = sorted(pop["match_id"].unique())
    counts = pf.boot_counts(len(matches))
    sample, ipw = make_sample(pop, with_info=True)
    (out / "ipw.json").write_text(json.dumps({"coef": ipw["coef"], "cap": ipw["cap"], "n": int(len(sample)), "n_classified": int(sample["cls"].notna().sum())}, indent=1))
    t0 = time.time()
    table, info = pf.rest_profile(sample, expo, matches, counts)
    table.to_parquet(table_path(paths, "rest_profile.parquet"), index=False)
    log(f"profile: position x moment table ({len(table)} rows), {time.time() - t0:.0f} s")
    info_json = {f"{m}|{p}": {"level": v["level"], "empties": v["empties"], "n_classified": v["n_classified"], "n_rep_no_delta": v["n_rep_no_delta"]} for (m, p), v in info.items()}

    t1 = time.time()
    h2 = h2_all(sample, modal, matches, counts)
    summary = holm_summary(h2)
    log(f"profile: main H2 {summary['decision']}, {time.time() - t1:.0f} s")
    h2_json = {m: h2_moment_json(h2[m]) for m in MOMENTS}

    # sensitivities (same collapse level as the main one)
    levels = {m: h2[m]["level"] for m in MOMENTS}
    sens = h2_sensitivities(sample, modal, matches, counts, levels)

    # player-level permutation (pre-registered addendum): same statistic, same level, 2,000 permutations
    t1b = time.time()
    h2_pl = h2_all(sample, pf.player_modal_positions(expo), matches, counts, levels, by_player=True)
    summary_pl = holm_summary(h2_pl)
    log(f"profile: H2 by player {summary_pl['decision']}, {time.time() - t1b:.0f} s")
    by_player_json = {"summary": summary_pl, "moments": {m: h2_moment_json(h2_pl[m]) for m in MOMENTS}}

    # stability
    t3 = time.time()
    keep = sample["match_id"] != 1874553
    m2 = [m for m in matches if m != 1874553]
    main_est = {m: m3_point(sample, matches, m) for m in MOMENTS}
    variants: dict[str, dict] = {v: {} for v in VARIANTS}
    d5, ipw5 = make_sample(pop, d5=True, with_info=True)
    d22, ipw22 = make_sample(pop, class_col="class_d22", with_info=True)
    for m in MOMENTS:
        variants["no weights"][m] = m3_point(sample, matches, m, weighted=False)
        s80 = sample[sample["frac_detected"] >= 0.8]
        variants["only frac_detected ≥ 0.8"][m] = m3_point(s80, matches, m)
        variants["first-in-moment start variant"][m] = m3_point(d5, matches, m)
        variants["without crosses_moment"][m] = m3_point(sample[~sample["crosses_moment"].astype(bool)], matches, m)
        variants["without INCONCLUSIVE"][m] = m3_point(pf.apply_policy(sample, "without INCONCLUSIVE"), matches, m) if m in pf.DEFENCE_MOMENTS else main_est[m]
        a = m3_point(sample[sample["batch"] == "A"], sorted(set(matches) - set(BATCH_B_MATCHES)), m)
        b = m3_point(sample[sample["batch"] == "B"], sorted(set(matches) & set(BATCH_B_MATCHES)), m)
        variants["batch A against batch B"][m] = {"A": a, "B": b}
        variants["without 1874553"][m] = m3_point(sample[keep], m2, m)
        variants["sub-phase in the strata"][m] = m3_point(sample, matches, m, with_sub=True)
        variants["classes of the earlier configuration"][m] = m3_point(d22, matches, m)
    stab = {}
    for m in MOMENTS:
        entry = {"main": main_est[m].tolist(), "spearman": {}, "variants": {}}
        for v in VARIANTS:
            if v == "batch A against batch B":
                a, b = variants[v][m]["A"], variants[v][m]["B"]
                entry["spearman"][v] = pf.spearman(a, b)
                entry["spearman"]["batch A against the main one"] = pf.spearman(main_est[m], a)
                entry["spearman"]["batch B against the main one"] = pf.spearman(main_est[m], b)
                entry["variants"][v] = {"A": a.tolist(), "B": b.tolist()}
            else:
                est = variants[v][m]
                entry["spearman"][v] = pf.spearman(main_est[m], est)
                entry["variants"][v] = est.tolist()
        entry["stable"] = bool(all(np.isfinite(entry["spearman"][v]) and entry["spearman"][v] >= 0.8 for v in VARIANTS))
        stab[m] = entry
    log(f"profile: stability, {time.time() - t3:.0f} s")
    weights_info = {"d5": {"coef": ipw5["coef"], "cap": ipw5["cap"]}, "d22": {"coef": ipw22["coef"], "cap": ipw22["cap"]}}
    (out / "h2.json").write_text(json.dumps({"summary": summary, "moments": h2_json, "by_player": by_player_json, "sensitivity": sens, "stability": stab, "levels": info_json, "weights_variants": weights_info}, ensure_ascii=False, indent=1, default=float))
    log("profile: h2.json written")


# ---------------------------------------------------------------------------------------------------------------- compare


# WHAT IT DOES: main H2 with the exposure rule of the 1st run (the exposure and the start frame also count extrapolated positions),
#   only for the pre-registered comparison. It does not write any table of the analysis; the verdict of the rule is that of `profile`.
def stage_compare(paths: Paths) -> None:
    out = p4dir(paths)
    pop = load_population(paths)
    _, home = team_names(paths)
    expo, feat, times = compute_features(paths, pop, home, detected_only=False, tag="compare (1st run)")
    sample = make_sample(feat)
    matches = sorted(feat["match_id"].unique())
    h2 = h2_all(sample, modal_table(expo), matches, None)
    summary = holm_summary(h2)
    result = {
        "summary": summary, "n_main": int(len(sample)), "n_classified": int(sample["cls"].notna().sum()), "exposure_minutes": float(expo["minutes"].sum()),
        "moments": {m: {"T": h2[m]["result"].t_obs, "n_classified": h2[m]["n_classified"], "contrast": next(iter(h2[m]["result"].d_obs.values()))} for m in MOMENTS},
        "seconds": float(np.sum(times)),
    }  # fmt: skip
    (out / "h2_first_run.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float))
    log(f"compare: 1st run {summary['decision']} ({result['n_main']} rests in the main sample), {np.sum(times):.0f} s")


# ---------------------------------------------------------------------------------------------------------------- pillars


def stage_pillars(paths: Paths) -> None:
    out = p4dir(paths)
    pop = load_features(paths)
    expo = pd.read_parquet(table_path(paths, "exposure.parquet"))
    names = {int(k): v for k, v in json.loads((out / "team_names.json").read_text()).items()}
    sample = make_sample(pop)
    modal_pg = pf.modal_positions(expo)
    games = expo.groupby("player_id")["match_id"].nunique().rename("games")
    classified = sample[sample["cls"].notna()].groupby("player_id").size().rename("classified")
    players = pd.concat([games, classified], axis=1).fillna(0)
    eligible = players[(players["games"] >= 3) & (players["classified"] >= 60)].index
    pos = pf.player_modal_positions(expo).set_index("player_id")["modal_position"]
    team = modal_pg.groupby("player_id")["team_id"].agg(lambda s: s.mode().iloc[0]).rename("team_id")
    meta = pd.concat([pos, team], axis=1).reset_index()
    parts = []
    for policy in ("with INCONCLUSIVE", "without INCONCLUSIVE"):
        s = pf.apply_policy(sample, "without INCONCLUSIVE") if policy == "without INCONCLUSIVE" else sample
        # in the attacking moments the two policies coincide: only repeated when defending
        t = pf.player_profile_table(s, expo, meta, eligible, policy)
        if policy == "without INCONCLUSIVE":
            t = t[t["moment"].isin(pf.DEFENCE_MOMENTS)]
        else:
            t.loc[t["moment"].isin(pf.ATTACK_MOMENTS), "policy"] = "all"
        parts.append(t)
    prof = pd.concat(parts, ignore_index=True)
    prof["n_classified_total"] = prof["player_id"].map(players["classified"])
    prof["n_games"] = prof["player_id"].map(players["games"])
    allrests = sample.groupby("player_id").size()
    prof["pct_no_verdict"] = 1.0 - prof["player_id"].map(players["classified"]) / prof["player_id"].map(allrests)
    prof.to_parquet(table_path(paths, "player_rest_profile.parquet"), index=False)
    log(f"pillars: {len(eligible)} eligible players, {len(prof)} profile rows")
    team_parts = []
    for policy in ("with INCONCLUSIVE", "without INCONCLUSIVE"):
        s = pf.apply_policy(sample, "without INCONCLUSIVE") if policy == "without INCONCLUSIVE" else sample
        t = pf.team_profile(s, names, policy)
        if policy == "without INCONCLUSIVE":
            t = t[t["moment"].isin(pf.DEFENCE_MOMENTS)]
        else:
            t.loc[t["moment"].isin(pf.ATTACK_MOMENTS), "policy"] = "all"
        team_parts.append(t)
    pd.concat(team_parts, ignore_index=True).to_parquet(table_path(paths, "team_rest_profile.parquet"), index=False)
    log("pillars: team_rest_profile.parquet written")


# ---------------------------------------------------------------------------------------------------------------- league


def stage_league(paths: Paths) -> None:
    out = p4dir(paths)
    table = pd.read_parquet(table_path(paths, "rest_profile.parquet"))
    expo = pd.read_parquet(table_path(paths, "exposure.parquet"))
    base = pd.DataFrame({"position_group": list(pf.POSITIONS)})
    for m in MOMENTS:
        t = table[(table["moment"] == m) & (table["measure"] == "M3") & (table["version"] == "main") & (table["policy"] == pf.policies(m)[0])]
        base = base.merge(t[["position_group", "est"]].rename(columns={"est": f"m3_{m}"}), on="position_group", how="left")
    agg = load_aggregates("physical", paths)
    res = pf.league_coherence(base, agg, pf.player_modal_positions(expo))  # ONE modal position per player
    res.to_parquet(out / "league_coherence.parquet", index=False)
    log(f"league: league_coherence.parquet written ({int(res['n_players'].sum())} players with aggregates, {expo['player_id'].nunique()} with exposure)")


# ---------------------------------------------------------------------------------------------------------------- report


# WHAT IT DOES: the upstream exclusion of the model population: rests of outfield players with start in one of the 4 moments in `rest_periods` and how many
#   stay in the population (it only contains rests with at least one usable instant). In rests and in minutes.
def upstream_exclusion(pop: pd.DataFrame, rest_periods: pd.DataFrame) -> dict:
    four = rest_periods[rest_periods["moment_onset"].isin(MOMENTS) & rest_periods["position_group"].notna()]
    key = pop[["match_id", "player_id", "rest_start"]].rename(columns={"rest_start": "start"}).assign(in_d27=True)
    m = four.merge(key, how="left", on=["match_id", "player_id", "start"])
    inside = m["in_d27"].notna().to_numpy()
    minutes = m["duration"].to_numpy(float) / 60.0
    return {"n": int(len(m)), "minutes": float(minutes.sum()), "n_in": int(inside.sum()), "minutes_in": float(minutes[inside].sum()),
            "n_out": int((~inside).sum()), "minutes_out": float(minutes[~inside].sum())}  # fmt: skip


def md_table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def report_body(paths: Paths) -> str:
    out = p4dir(paths)
    pop = load_features(paths)
    h2 = json.loads((out / "h2.json").read_text())
    power = json.loads((out / "power.json").read_text())
    ipw = json.loads((out / "ipw.json").read_text())
    table = pd.read_parquet(table_path(paths, "rest_profile.parquet"))
    players = pd.read_parquet(table_path(paths, "player_rest_profile.parquet"))
    teams = pd.read_parquet(table_path(paths, "team_rest_profile.parquet"))
    league = pd.read_parquet(out / "league_coherence.parquet")
    expo = pd.read_parquet(table_path(paths, "exposure.parquet"))
    names = {int(k): v for k, v in json.loads((out / "team_names.json").read_text()).items()}
    timing = json.loads((out / "prepare_timing.json").read_text())
    s: list[str] = []
    add = s.append

    # 1 population
    ex = exclusion_table(pop)
    up = upstream_exclusion(pop, pd.read_parquet(paths.processed / "rest_periods.parquet", columns=["match_id", "player_id", "start", "moment_onset", "position_group", "duration"]))
    add("## 1. Population, exclusions and exposure\n")
    add("**Upstream exclusion of the model population (pre-registered addendum).** The population only contains rests with at least one usable instant; the coverage weights do not correct what was left out, "
        "so M1 and M2 are a lower bound.\n")
    add(md_table(["Step", "Rests", "Minutes", "Removed (rests)", "Removed (minutes)"],
                 [["rest_periods: outfield players with start in one of the 4 moments", up["n"], fmt(up["minutes"], 0), 0, fmt(0.0, 0)],
                  ["in the model population (upstream: no usable instant, almost all with `frac_detected` < 0.5)", up["n_in"], fmt(up["minutes_in"], 0), up["n_out"], fmt(up["minutes_out"], 0)]]))  # fmt: skip
    add(f"\n{up['n_out']} rests are left out of the model population ({fmt(100 * up['n_out'] / up['n'], 1)}% of the rests starting in one of the 4 moments; {fmt(up['minutes_out'], 0)} min).\n")
    add("\n**From the model population to the main sample:**\n")
    add(md_table(["Step", "Rests", "Minutes", "Removed (rests)", "Removed (minutes)"],
                 [[r.step, r.rests, fmt(r.minutes, 0), r.removed, fmt(r.removed_minutes, 0)] for r in ex.itertuples()]))  # fmt: skip
    n_cls = ex.attrs["classified"]
    n_main = int(ex["rests"].iloc[-1])
    add(f"\nOf the {n_main} rests of the main sample, {n_cls} have a verdict ({fmt(100 * n_cls / n_main, 1)}%); the remaining {n_main - n_cls} "
        f"({fmt(100 * (n_main - n_cls) / n_main, 1)}%) have no verdict and enter the coverage weights. Total eligible exposure: "
        f"{fmt(expo['minutes'].sum(), 0)} min, in {expo['player_id'].nunique()} outfield players.\n")
    by_m = expo.groupby("moment")["minutes"].sum()
    add(md_table(["Moment", "Eligible exposure (min)"], [[PAPER[m], fmt(by_m.get(m, 0.0), 0)] for m in MOMENTS]))

    # 2 weights
    add("\n## 2. Coverage weights (inverse probability)\n")
    add(f"Logistic model with L2 penalty = 1, fitted once on {ipw['n']} rests ({ipw['n_classified']} with a verdict). "
        f"Weights capped at the 99th percentile (w ≤ {fmt(ipw['cap'], 2)}).\n")
    add(md_table(["Term", "Coefficient"], [[k, fmt(v, 3)] for k, v in ipw["coef"].items()]))

    # 3 power
    add("\n## 3. Power (computed before crossing position with class)\n")
    add(f"Intraclass correlation of the binary class (one-way ANOVA, all classified, no position): **player {fmt(power['icc_player'], 3)}**, "
        f"**match {fmt(power['icc_game'], 3)}**. Simulation: {power['n_sims']} beta-binomial sets with the real structure and {power['n_perm']} permutations each; "
        f"minimum detectable difference at 80% power (in percentage points), with level 0.05 and with 0.0125 (worst case of Holm over 4). "
        f"«> 30» = no difference of the grid (up to 30 pp) reaches 80%. Above 15 pp, the cell does not support conclusions.\n")
    rows = []
    for c in power["cells"]:
        a, b = c["mdd05"], c["mdd0125"]
        bad = a is None or a != a or a * 100 > 15
        rows.append([PAPER[c["moment"]], c["name"], c["n_units"], c["n_classified"], "> 30" if a is None or a != a else fmt(100 * a, 1),
                     "> 30" if b is None or b != b else fmt(100 * b, 1), fmt(100 * c["power05"][0], 0) + "%", "yes" if bad else "no"])  # fmt: skip
    add(md_table(["Moment", "Cell or contrast", "Player-matches", "Classified", "MDD 0.05 (pp)", "MDD 0.0125 (pp)", "Rejection with difference 0 (level 0.05)", "Above 15 pp?"], rows))
    add("\nThe «rejection with difference 0» column is the false-positive rate of the same test in the simulations with no position effect. It is above the nominal level of 5%, because the permutation "
        "swaps labels between player-matches and does not keep together the matches of the same player (intra-player correlation). The MDDs above are therefore optimistic. Declared diagnostic, not pre-registered. The player-level permutation of section 5 (pre-registered addendum) respects that clustering.\n")

    # 4 tables per moment
    add("\n## 4. Results by position and moment\n")
    add("M1 = «well positioned» rests per 30 min; M2 = minutes in those rests per 30 min (both weighted, non-normalised sum of weights); M3 = proportion "
        "of «well positioned» (main = weighted and standardised; raw = no weights or strata); M4 = median excess of the «reposition» rests in units of δ (raw). "
        "CIs: match bootstrap (2,000 replicates, seed 20261203). Flagged cells (†): fewer than 8 players or a single player with more than 30% of the classified; "
        "(‡): inconclusive position (the place changes by more than 2 between the three versions); (§): raw cell because of an empty stratum.\n")
    for m in MOMENTS:
        for pol in pf.policies(m):
            t = table[(table["moment"] == m) & (table["policy"] == pol)]
            add(f"\n### {PAPER[m]}" + ("" if pol == "all" else f" ({pol})") + "\n")
            lvl = h2["levels"][f"{m}|{pol}"]
            add(f"Strata collapse: level {lvl['level']} (0 = third × corridor × score; 1 = third × score; 2 = third). Empty cells per level: {lvl['empties']}. "
                f"Classified: {lvl['n_classified']}; «reposition» without δ>0 (outside M4): {lvl['n_rep_no_delta']}.\n")
            rows = []
            for p in pf.POSITIONS:
                g = t[t["position_group"] == p]
                get = lambda meas, ver: g[(g["measure"] == meas) & (g["version"] == ver)].iloc[0]  # noqa: E731
                c = get("M3", "main")
                mark = ("†" if c["marked"] else "") + ("‡" if c["rank_unstable"] else "") + ("§" if c["raw_cell"] else "")
                b, m1, m2, m4 = get("M3", "raw"), get("M1", "weighted"), get("M2", "weighted"), get("M4", "raw")
                rows.append([POS_PT[p] + mark, c["n_rests"], c["n_classified"], c["n_players"], c["n_teams"], c["n_games"], fmt(100 * c["pct_no_verdict"], 0) + "%",
                             ci(b["est"], b["lo"], b["hi"]), ci(c["est"], c["lo"], c["hi"]), ci(m1["est"], m1["lo"], m1["hi"], 2), ci(m2["est"], m2["lo"], m2["hi"], 2),
                             f"{ci(m4['est'], m4['lo'], m4['hi'], 2)} (n={int(m4['n_m4'])})", f"{fmt(c['p_first'], 2)} / {fmt(c['p_last'], 2)}"])  # fmt: skip
            add(md_table(["Position", "Rests", "Classif.", "Players", "Teams", "Matches", "No verdict", "M3 raw", "M3 main", "M1", "M2 (min)", "M4 (δ)", "P(1st) / P(last)"], rows))
            rows = []
            for p in pf.POSITIONS:
                g = t[t["position_group"] == p]
                v = {r.version: r for r in g[g["measure"] == "M3"].itertuples()}
                m1b = g[(g["measure"] == "M1") & (g["version"] == "raw")].iloc[0]
                rows.append([POS_PT[p], fmt(v["weighted"].est), fmt(v["standardised"].est), fmt(v["frac80"].est), ci(m1b["est"], m1b["lo"], m1b["hi"], 2), fmt(v["main"].est)])
            add("\nM3 versions (estimates) and unweighted M1:\n")
            add(md_table(["Position", "Weights only", "Strata only (no weights)", "Main with only frac_detected ≥ 0.8", "Unweighted M1", "Main"], rows))

    # 5 H2
    add("\n## 5. H2 test\n")
    add("Global statistic per moment (T_m, main proportions; permutation of the modal position labels among player-matches within match × team, "
        f"{pf.N_PERM} permutations, p = (1 + #{{T* ≥ T}}) / {pf.N_PERM + 1}) and planned contrast of the moment (difference of proportions, two-sided, same permutations). Holm over the 4 moments and over the 4 contrasts.\n")
    sm = h2["summary"]
    rows = []
    for i, m in enumerate(MOMENTS):
        r = h2["moments"][m]
        (cname, c), = r["contrasts"].items()
        rows.append([PAPER[m], fmt(r["T"], 2), fmt(sm["p_global"][i], 4), fmt(sm["p_global_holm"][i], 4), cname, ci(c["d"], c["ci"][0], c["ci"][1]), fmt(sm["p_contrast"][i], 4), fmt(sm["p_contrast_holm"][i], 4),
                     f"{r['level']}", r["n_units"], r["n_classified"]])  # fmt: skip
    add(md_table(["Moment", "T_m", "p", "p (Holm)", "Contrast", "Difference [95% CI]", "p", "p (Holm)", "Collapse level", "Player-matches", "Classified"], rows))
    word = {"refuted": "REFUTED", "supported": "SUPPORTED", "partial": "PARTIAL"}[sm["decision"]]
    add(f"\n**H2 verdict by the pre-registered rule: {word}.** Rule: refuted = no moment with global p (Holm) < 0.05 and no contrast with p (Holm) < 0.05; "
        f"supported = at least one of each; partial = the rest. Moments with global p (Holm) < 0.05: "
        f"{[PAPER[m] for m, p in zip(MOMENTS, sm['p_global_holm']) if p < 0.05] or 'none'}; contrasts with p (Holm) < 0.05: "
        f"{[PAPER[m] for m, p in zip(MOMENTS, sm['p_contrast_holm']) if p < 0.05] or 'none'}.\n")
    add("\n### Declared sensitivities (raw permutation p-values)\n")
    sens = h2["sensitivity"]
    rows = []
    for m in MOMENTS:
        a, b = sens["without INCONCLUSIVE"][m], sens["without 1874553"][m]
        lo = sens["one team left out"][m]
        rows.append([PAPER[m], fmt(sm["p_global"][MOMENTS.index(m)], 4), fmt(a["p"], 4) if m in pf.DEFENCE_MOMENTS else "—", fmt(b["p"], 4), f"{fmt(lo['p_min'], 4)} a {fmt(lo['p_max'], 4)}",
                     fmt(sm["p_contrast"][MOMENTS.index(m)], 4), fmt(a["p_contrast"], 4) if m in pf.DEFENCE_MOMENTS else "—", fmt(b["p_contrast"], 4), f"{fmt(lo['pc_min'], 4)} a {fmt(lo['pc_max'], 4)}"])  # fmt: skip
    add(md_table(["Moment", "global p", "without INCONCLUSIVE", "without 1874553", f"one team left out ({sens['one team left out']['n_runs']} runs)", "contrast p", "without INCONCLUSIVE", "without 1874553", "one team left out"], rows))

    add("\n### Player-level permutation (pre-registered addendum)\n")
    pl = h2["by_player"]
    spl = pl["summary"]
    add(f"The main permutation swaps labels between player-matches and treats the matches of the same player as exchangeable. This version gives each player their modal position across all matches "
        f"and swaps the labels **among players of the same team** (unit = player; same statistic, same collapse level as the main one, {pf.N_PERM} permutations, Holm over the 4 moments and over the 4 contrasts). "
        "It is reported alongside the main one; **the H2 verdict remains that of the pre-registered rule applied to the main permutation.**\n")
    rows = []
    for i, m in enumerate(MOMENTS):
        r, q = h2["moments"][m], pl["moments"][m]
        (cname, c), = r["contrasts"].items()
        (_, cq), = q["contrasts"].items()
        rows.append([PAPER[m], fmt(sm["p_global"][i], 4), fmt(sm["p_global_holm"][i], 4), fmt(spl["p_global"][i], 4), fmt(spl["p_global_holm"][i], 4), cname,
                     fmt(sm["p_contrast"][i], 4), fmt(sm["p_contrast_holm"][i], 4), fmt(spl["p_contrast"][i], 4), fmt(spl["p_contrast_holm"][i], 4),
                     f"{r['n_units']} / {q['n_units']}", ci(cq["d"], cq["ci"][0], cq["ci"][1])])  # fmt: skip
    add(md_table(["Moment", "global p (player-match)", "p (Holm)", "global p (player)", "p (Holm)", "Contrast", "p (player-match)", "p (Holm)", "p (player)", "p (Holm)",
                  "Units with classified (player-match / player)", "Difference per player [95% CI]"], rows))
    word_pl = {"refuted": "REFUTED", "supported": "SUPPORTED", "partial": "PARTIAL"}[spl["decision"]]
    add(f"\nWith the player-level permutation the same rule gives: **{word_pl}**. Moments with global p (Holm) < 0.05: "
        f"{[PAPER[m] for m, p in zip(MOMENTS, spl['p_global_holm']) if p < 0.05] or 'none'}; contrasts with p (Holm) < 0.05: "
        f"{[PAPER[m] for m, p in zip(MOMENTS, spl['p_contrast_holm']) if p < 0.05] or 'none'}.\n")
    if spl["decision"] == sm["decision"]:
        add("The player-level version **agrees** with the main one: the H2 verdict does not depend on the matches of the same player being treated as exchangeable.\n")
    else:
        add(f"The player-level version **disagrees** with the main one ({word_pl} against {word}). **The result is not robust to clustering by player**: the verdict of the pre-registered rule stands, but it should not be read as a position effect independent of the player.\n")

    # exposure: 1st run against current
    fr = json.loads((out / "h2_first_run.json").read_text())
    add("\n### Exposure: 1st run against current (pre-registered addendum)\n")
    add("In the 1st run, «player tracking frames» also counted extrapolated positions (`is_detected = False`); the current analysis counts only detected ones (a change made after seeing the 1st run, declared in the pre-registered addendum). "
        "The «1st run» row is recomputed here with the old rule only for this comparison (same sample of model rests, same statistic, main permutation, no sensitivities).\n")
    sf = fr["summary"]
    rows = []
    for tag, summ, mom, n_main, n_cl in (("1st run (with extrapolated)", sf, fr["moments"], fr["n_main"], fr["n_classified"]),
                                         ("current (detected only)", sm, h2["moments"], ipw["n"], ipw["n_classified"])):  # fmt: skip
        for i, m in enumerate(MOMENTS):
            rows.append([tag, PAPER[m], fmt(summ["p_global"][i], 4), fmt(summ["p_global_holm"][i], 4), fmt(summ["p_contrast"][i], 4), fmt(summ["p_contrast_holm"][i], 4), mom[m]["n_classified"]])
    add(md_table(["Exposure rule", "Moment", "global p", "p (Holm)", "contrast p", "contrast p (Holm)", "Classified"], rows))
    dec = lambda d: {"refuted": "REFUTED", "supported": "SUPPORTED", "partial": "PARTIAL"}[d]  # noqa: E731
    add(f"\nH2 verdict: 1st run **{dec(sf['decision'])}** ({fr['n_main']} rests in the main sample, {fr['n_classified']} with a verdict); current **{dec(sm['decision'])}** "
        f"({ipw['n']} rests and {ipw['n_classified']} with a verdict). " + ("The verdict is the same under both rules.\n" if sf["decision"] == sm["decision"] else "**The verdict changes with the exposure rule.**\n"))

    # 6 stability
    add("\n## 6. Stability of the ranking of the 6 positions (Spearman of the main ranking against each variant)\n")
    st = h2["stability"]
    rows = []
    for m in MOMENTS:
        sp = st[m]["spearman"]
        rows.append([PAPER[m]] + [fmt(sp[v], 2) for v in VARIANTS] + ["yes" if st[m]["stable"] else "no"])
    add(md_table(["Moment"] + list(VARIANTS) + ["Stable (all ≥ 0.8)"], rows))
    add("\nIn the «batch A against batch B» variant the Spearman is between the rankings of the two batches; against the main one: "
        + "; ".join(f"{PAPER[m]} A {fmt(st[m]['spearman']['batch A against the main one'], 2)}, B {fmt(st[m]['spearman']['batch B against the main one'], 2)}" for m in MOMENTS) + ". "
        "In «without INCONCLUSIVE» the attack does not change by construction (Spearman 1).\n")
    add("\nMain ranking (1 = highest proportion of «well positioned»):\n")
    rows = []
    for m in MOMENTS:
        est = np.array(st[m]["main"], float)
        rk = pf.rank_positions(est)
        rows.append([PAPER[m]] + [f"{fmt(e, 3)} (#{int(r) if np.isfinite(r) else '—'})" for e, r in zip(est, rk)])
    add(md_table(["Moment"] + [POS_PT[p] for p in pf.POSITIONS], rows))

    # 7 pillar 2
    add("\n## 7. Pillar 2: individual profile (descriptive, no tests)\n")
    players_file = mp.display(paths.processed, table_path(paths, "player_rest_profile.parquet"))
    elig = players[players["policy"].isin(["with INCONCLUSIVE", "all"])]
    add(f"Eligible players (≥ 3 matches and ≥ 60 classified rests): **{elig['player_id'].nunique()}**. Proportion shrunk by beta-binomial (raw counts, prior per position × moment by maximum "
        "likelihood; with fewer than 8 players in the moment the prior of the position is used with the moments of the same side pooled: attack with attack, defence with defence, never both), rate per 30 min shrunk by gamma-Poisson. "
        "When the estimated overdispersion is ≤ 0, all the players of the position receive the position mean («flat» prior), with no interval. "
        "Clustering by match does not enter the posterior. In defensive organisation and transition the **without INCONCLUSIVE** version is also reported (the INCONCLUSIVE ones leave the classified). "
        f"Full table per player (classified, % with no verdict, matches, rates) in `{players_file}`; no tests.\n")
    rows = []
    for (pos, m, pol), g in players.groupby(["position_group", "moment", "policy"]):
        has = g[g["n"] > 0]
        rows.append([POS_PT[pos], PAPER[m], "—" if pol == "all" else pol, len(g), len(has), fmt(g["prior_mean"].iloc[0]), "flat (no overdispersion)" if g["prior_flat"].iloc[0] else fmt(g["prior_rho"].iloc[0], 3),
                     g["prior_scope"].iloc[0], f"{fmt(has['raw_prop'].min(), 2)} to {fmt(has['raw_prop'].max(), 2)}", f"{fmt(has['shrunk'].min(), 2)} to {fmt(has['shrunk'].max(), 2)}",
                     f"{fmt(has['raw_rate'].median(), 1)} / {fmt(has['rate_shrunk'].median(), 1)}"])  # fmt: skip
    rows.sort(key=lambda r: (MOMENTS.index(next(k for k, v in PAPER.items() if v == r[1])), list(POS_PT.values()).index(r[0]), r[2]))
    add(md_table(["Position", "Moment", "Policy", "Players", "With classified", "Prior mean", "Prior overdispersion", "Prior scope", "Raw (min to max)", "Shrunk (min to max)", "Rate per 30 min, raw / shrunk median"], rows))

    # 8 pillar 3
    add("\n## 8. Pillar 3: team style (descriptive, no tests)\n")
    add("Per team and moment: raw proportion, shrunk to the league mean (beta-binomial, raw counts) and standardised only by the position mix (CI by bootstrap of the team's matches, only with ≥ 3 matches). "
        "No weights or context strata. «short sample» = fewer than 3 matches.\n")
    for m in MOMENTS:
        for pol in pf.policies(m):
            t = teams[(teams["moment"] == m) & (teams["policy"] == pol)].sort_values("team")
            add(f"\n### {PAPER[m]}" + ("" if pol == "all" else f" ({pol})") + "\n")
            add(md_table(["Team", "Matches", "Classif.", "Raw", "Shrunk", "Standardised by the mix [95% CI]", "Note"],
                         [[r.team, r.games, int(r.n), fmt(r.raw_prop), fmt(r.shrunk), ci(r.std_prop, r.std_lo, r.std_hi) if not r.short_sample else fmt(r.std_prop),
                           ("short sample; " if r.short_sample else "") + ("raw (incomplete mix)" if r.std_raw else f"mix in {r.std_level} groups") + ("; flat prior" if r.prior_flat else "")] for r in t.itertuples()]))  # fmt: skip

    # 9 league
    add("\n## 9. Coherence with the league (table only, 6 points, no p-value)\n")
    add("HSR and sprints per 90 min in the season aggregates (`physicalaggregates`): rate of each row = count ÷ minutes × 90; average weighted by the total minutes of the row (minutes per match × `count_match`) "
        "of the players of each modal position (**one modal position per player**, measured in our 20 matches); «with ball» = `tip`, «without ball» = `otip`. "
        f"Players = distinct players with aggregates in each position (sum {int(league['n_players'].sum())}).\n")
    cols = ["position_group", "n_players", *[f"m3_{m}" for m in MOMENTS], "hsr_per90_all", "hsr_per90_tip", "hsr_per90_otip", "sprint_per90_all", "sprint_per90_tip", "sprint_per90_otip"]
    heads = ["Position", "Players", *[f"M3 {PAPER[m]}" for m in MOMENTS], "HSR/90 total", "HSR/90 with ball", "HSR/90 without ball", "Sprints/90 total", "Sprints/90 with ball", "Sprints/90 without ball"]
    add(md_table(heads, [[POS_PT[r.position_group]] + [int(getattr(r, c)) if c == "n_players" else fmt(getattr(r, c), 2) for c in cols[1:]] for r in league.itertuples()]))

    add(f"\n## 10. Reproduction\n\n{result_header({'seeds': '20261203', 'n_boot': pf.N_BOOT, 'n_perm': pf.N_PERM, 'power': f'{pf.POWER_SIMS}x{pf.POWER_PERMS}', 'prepare_s': round(timing['total_s'])})}")
    import pandas as _pd
    import scipy

    command_suffix = "" if MODEL == mp.DEFAULT_MODEL else f" --model {MODEL}"
    add(f"\nVersions: numpy {np.__version__}, pandas {_pd.__version__}, scipy {scipy.__version__}. Command: `PYTHONPATH=src:scripts .venv/bin/python scripts/run_phase4.py{command_suffix}`.\n")
    return "\n".join(s)


def stage_report(paths: Paths) -> None:
    doc = mp.report_path(paths.root, "phase4_profile", MODEL)
    body = report_body(paths)
    block = f"{MARK_BEGIN}\n{body}\n{MARK_END}"
    note = "" if MODEL == mp.DEFAULT_MODEL else f"Space model: **{MODEL}** (classes and instants from `data/processed/{MODEL}/`; outputs in `data/processed/phase4_{MODEL}/`). Where the text says «model population», read the population and classes of this model.\n\n"
    if doc.exists() and MARK_BEGIN in doc.read_text():
        text = doc.read_text()
        new = re.sub(re.escape(MARK_BEGIN) + r".*?" + re.escape(MARK_END), lambda _: block, text, flags=re.S)
    else:
        new = (
            "# Phase 4: «well positioned» rest by position, player and team\n\n"
            f"{note}{block}\n"
        )
    doc.write_text(new)
    log(f"report: {doc}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default=",".join(STAGES))
    ap.add_argument("--model", choices=mp.MODELS, default=mp.DEFAULT_MODEL, help="space model: d27 (default) or d34 (reads data/processed/d34/, writes to phase4_d34/ and phase4_profile_d34.md)")
    args = ap.parse_args()
    global MODEL
    MODEL = args.model
    paths = Paths()
    run = {"prepare": stage_prepare, "power": stage_power, "profile": stage_profile, "compare": stage_compare, "pillars": stage_pillars, "league": stage_league, "report": stage_report}
    for stage in args.stages.split(","):
        t0 = time.time()
        log(f"== {stage}")
        run[stage](paths)
        log(f"== {stage} finished in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

"""Gates G1-G4 of d34: compares `data/processed/d34/` with `data/processed/d27/` at the same instants -> docs/results/phase3b_d34_gates.md.

Rules written BEFORE computing (pre-registered gates for validation on the 20 matches); here they are only applied, without recalibrating:
- G1 (real offside at t + 3 s, attack): pause <= d27; run <= d27 + 3.0 pp.
- G2 (real line, defence): «behind the real line (> 0.5 m)» at rest <= d27 + 1.5 pp.
- G3 (geometry, defence): «away from the corridor (> 0.5 m)» at rest drops >= 15 pp; «empty space (> 10 m)» at rest drops; overlap < 2 m does not rise by more than 2 pp.
- G4 (causal H5b, h = 1 s and 3 s, 4 moments, gains over E + I and over xT + E + I): where the 95% CI of d27 was above zero, that of d34 too;
  paired difference (d34 - d27) without the whole 95% CI below zero; top-2 sprint in def_org does not fall by more than 0.03 against d27.
Decision: G1-G4 all met -> d34 is the final configuration; any failure -> negative result and the final configuration stays d27.

Interpretations (declared): «at rest» = rest instants (is_rest); «rest» in G1/G2/G3 = the pause ghost (`walk_*`); the run (`run_*`) is read in G1.
G4 is decided on the main reading of H5b (18 matches, without 1874553 and 1886347); the 20-match one is shown as a sensitivity and does not decide.
Rows: only those finite in both models (the same instants). CI by block bootstrap (`d25_report.block_ci`). G3 also shows the median of the nearest teammate (not a gate).
It only generates the official report with the 20 matches; with fewer, only with `--smoke` (never writes to docs/ and the numbers have no scientific value).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import d25_report as rep
from football_active_rest.config import MATCH_IDS, MOMENTS, Paths
from football_active_rest.provenance import result_header
from football_active_rest.simulate import SPRINT, action_set
from football_active_rest.space_d27 import (
    AWAY_M,
    BEHIND_MARGIN_M,
    EMPTY_M,
    H5B_GAINS,
    H5B_HORIZONS,
    H5B_LABELS,
    OFFSIDE_MARGIN_M,
    OVERLAP_M,
    SOURCES,
    h5b_cell,
    h5b_matches,
)
from football_active_rest.space_value import N_ACTIONS

KEYS = ["match_id", "frame", "period", "player_id", "team", "moment"]
RUN_SLACK_PP, LINE_SLACK_PP, CORRIDOR_DROP_PP, OVERLAP_SLACK_PP, TOP2_SLACK = 3.0, 1.5, 15.0, 2.0, 0.03
SAMPLES = ("18", "20")
DECIDING = "18"
ALL = frozenset(int(m) for m in MATCH_IDS)
KINDS = action_set()[0]
OFFICIAL_REPORT = Path("docs") / "results" / "phase3b_d34_gates.md"


def pp(flag) -> float:
    return 100.0 * float(np.mean(flag)) if len(flag) else float("nan")


def verdict(ok: bool | None) -> str:
    return "NOT ASSESSABLE" if ok is None else ("PASSES" if ok else "FAILS")


# WHAT IT DOES: combines gate results: a failure dominates; with no failures, a «not assessable» (None) makes the set not assessable.
def combine(*results: bool | None) -> bool | None:
    if any(r is False for r in results):
        return False
    return None if any(r is None for r in results) else True


# --- instants: G1, G2, G3 ------------------------------------------------------------------------------------------------------


# WHAT IT DOES: the rest instants common to both models, with the columns side by side (suffixes `_old` = d27, `_new` = d34).
def pair_instants(old: pd.DataFrame, new: pd.DataFrame, prefix: str) -> pd.DataFrame:
    take = lambda t: t[t["is_rest"].astype(bool) & t["moment"].astype(str).str.startswith(prefix)]
    return take(old).merge(take(new), on=KEYS, suffixes=("_old", "_new"), how="inner")


def _both_finite(t: pd.DataFrame, *columns: str) -> pd.DataFrame:
    ok = np.ones(len(t), bool)
    for c in columns:
        ok &= np.isfinite(t[f"{c}_old"].to_numpy(float)) & np.isfinite(t[f"{c}_new"].to_numpy(float))
    return t[ok]


# WHAT IT DOES: G1. Real offside (> 0 m) at t + 3 s when attacking, at rest: pause and run, d27 against d34.
def gate_g1(old: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, bool | None]:
    pairs = pair_instants(old, new, "off")
    rows, ok = [], True
    for mode, label, slack in (("walk", "pause", 0.0), ("run", "run", RUN_SLACK_PP)):
        t = _both_finite(pairs, f"{mode}_signal_m")
        a, b = pp(t[f"{mode}_signal_m_old"] > OFFSIDE_MARGIN_M), pp(t[f"{mode}_signal_m_new"] > OFFSIDE_MARGIN_M)
        passed = bool(len(t) and b <= a + slack + 1e-9)
        ok &= passed
        rows.append({"mode": label, "n": len(t), "d27 (%)": a, "d34 (%)": b, "difference (pp)": b - a, "limit (pp)": slack, "verdict": verdict(passed if len(t) else None)})
    return pd.DataFrame(rows), (ok if len(pairs) else None)


# WHAT IT DOES: G2. «Behind the real line (> 0.5 m)» when defending, at rest (pause ghost; the run is only informative).
def gate_g2(old: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, bool | None]:
    pairs = pair_instants(old, new, "def")
    rows, ok = [], True
    for mode, label in (("walk", "pause"), ("run", "run")):
        t = _both_finite(pairs, f"{mode}_signal_m")
        a, b = pp(t[f"{mode}_signal_m_old"] > BEHIND_MARGIN_M), pp(t[f"{mode}_signal_m_new"] > BEHIND_MARGIN_M)
        passed = bool(len(t) and b <= a + LINE_SLACK_PP + 1e-9)
        if mode == "walk":
            ok &= passed
        rows.append({"mode": label, "n": len(t), "d27 (%)": a, "d34 (%)": b, "difference (pp)": b - a, "limit (pp)": LINE_SLACK_PP, "verdict": verdict(passed if len(t) else None) if mode == "walk" else "informative"})
    return pd.DataFrame(rows), (ok if len(pairs) else None)


# WHAT IT DOES: G3. Geometry when defending at rest (pause): away from the corridor, empty space and overlap; and the median of the nearest teammate (informative).
def gate_g3(old: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, bool | None]:
    pairs = pair_instants(old, new, "def")
    t = _both_finite(pairs, "walk_corridor", "fact_corridor", "walk_foe_end", "walk_mate_end")
    if not len(t):
        return pd.DataFrame(), None
    away = lambda s: pp(t[f"walk_corridor_{s}"] > t[f"fact_corridor_{s}"] + AWAY_M)
    empty = lambda s: pp(t[f"walk_foe_end_{s}"] > EMPTY_M)
    overlap = lambda s: pp(t[f"walk_mate_end_{s}"] < OVERLAP_M)
    a_away, b_away, a_empty, b_empty, a_over, b_over = away("old"), away("new"), empty("old"), empty("new"), overlap("old"), overlap("new")
    checks = [
        ("away from the corridor (> 0.5 m) (%)", a_away, b_away, f"drops >= {CORRIDOR_DROP_PP:.0f} pp", a_away - b_away >= CORRIDOR_DROP_PP),
        ("empty space (> 10 m) (%)", a_empty, b_empty, "drops", b_empty < a_empty),
        ("overlap < 2 m (%)", a_over, b_over, f"rises <= {OVERLAP_SLACK_PP:.0f} pp", b_over <= a_over + OVERLAP_SLACK_PP + 1e-9),
    ]
    rows = [{"measure (pause, rest)": name, "n": len(t), "d27": a, "d34": b, "difference": b - a, "rule": rule, "verdict": verdict(bool(ok))} for name, a, b, rule, ok in checks]
    rows.append({"measure (pause, rest)": "nearest teammate, median (m)", "n": len(t), "d27": float(t["walk_mate_end_old"].median()), "d34": float(t["walk_mate_end_new"].median()), "difference": float(t["walk_mate_end_new"].median() - t["walk_mate_end_old"].median()), "rule": "informative", "verdict": "informative"})
    return pd.DataFrame(rows), all(bool(c[-1]) for c in checks)


# --- H5b: G4 --------------------------------------------------------------------------------------------------------------------


# WHAT IT DOES: reads the `h5b_parts/*.npz` of a folder for the given matches: meta and, per horizon, {source: {v, e, i, x, observed}}.
def load_h5b(folder: Path, matches: list) -> tuple[pd.DataFrame, dict]:
    files = [Path(folder) / "h5b_parts" / f"{m}.npz" for m in matches]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise SystemExit(f"H5b parts are missing: {missing[:3]}")
    zs = [np.load(f) for f in files]
    try:
        meta = pd.DataFrame({k: np.concatenate([z[k] for z in zs]) for k in ("match_id", "period", "frame", "moment")})
        data = {h: {s: {k: np.concatenate([z[f"{s}|{h}|{k}"] for z in zs]) for k in ("v", "e", "i", "x", "observed")} for s in SOURCES} for h in H5B_HORIZONS}
    finally:
        for z in zs:
            z.close()
    return meta, data


def _finite_rows(data: dict) -> np.ndarray:
    ok = np.ones(len(next(iter(data.values()))["v"]), bool)
    for s in SOURCES:
        for k in ("v", "e", "i", "x"):
            ok &= np.isfinite(data[s][k][:, :N_ACTIONS]).all(axis=1)
    return ok


# WHAT IT DOES: the rows in which the observed sprint is in the top-2 of V of the sprint actions (causal state, def_org), within the given rows.
def sprint_top2(v: np.ndarray, observed: np.ndarray) -> np.ndarray:
    chosen = np.asarray(observed, int)
    some = np.flatnonzero(KINDS[chosen] == SPRINT)
    mine = v[some, chosen[some]][:, None]
    better = ((v[some, :N_ACTIONS] > mine) & (KINDS[None, :] == SPRINT)).sum(axis=1)
    return some[better < 2], some


# WHAT IT DOES: G4 for a sample («18» decides, «20» is a sensitivity). Returns (gains and paired difference, top-2 sprint, ok): `ok` is False if anything fails, None if nothing fails but some cell is not assessable.
def gate_g4(meta: pd.DataFrame, old: dict, new: dict, sample: str, ci=rep.block_ci, folds: int = rep.FOLDS, block_frames: int = rep.BLOCK_FRAMES) -> tuple[pd.DataFrame, pd.DataFrame, bool | None]:
    have = sorted({int(m) for m in meta["match_id"].unique()})
    in_sample = meta["match_id"].isin(h5b_matches(sample, have)).to_numpy()
    blocks_all = meta["match_id"].to_numpy(np.int64) * 10_000 + meta["period"].to_numpy(np.int64) * 1000 + meta["frame"].to_numpy(np.int64) // block_frames
    moment_of = meta["moment"].to_numpy(str)
    rows, sprint_rows, ok = [], [], True
    for h in H5B_HORIZONS:
        common = _finite_rows(old[h]) & _finite_rows(new[h])
        for moment in MOMENTS:
            mask = (moment_of == moment) & in_sample & common
            c_old, c_new = h5b_cell(old[h], mask, blocks_all, folds), h5b_cell(new[h], mask, blocks_all, folds)
            if c_old is None or c_new is None:
                ok = combine(ok, None)
                rows.append({"moment": moment, "h": h, "n": int(mask.sum()), "gain": "(not enough rows)", "verdict": "NOT ASSESSABLE"})
                continue
            assert c_old["n"] == c_new["n"]
            for label, _, _ in H5B_GAINS:
                g_old, g_new = ci(c_old["gains"]["causal"][label], c_old["blocks"]), ci(c_new["gains"]["causal"][label], c_new["blocks"])
                diff = ci(c_new["gains"]["causal"][label] - c_old["gains"]["causal"][label], c_new["blocks"])
                keeps_positive = not (g_old[1] > 0) or g_new[1] > 0
                not_worse = diff[2] >= 0
                passed = bool(keeps_positive and not_worse)
                ok = combine(ok, passed)
                rows.append({
                    "moment": moment, "h": h, "n": c_old["n"], "gain": label, "d27": rep.interval(g_old), "d34": rep.interval(g_new), "d34 − d27": rep.interval(diff),
                    "CI d27 > 0": bool(g_old[1] > 0), "CI d34 > 0": bool(g_new[1] > 0), "keeps the positive": bool(keeps_positive), "CI of the difference not all < 0": bool(not_worse), "verdict": verdict(passed),
                })  # fmt: skip
        mask = (moment_of == "def_org") & in_sample & common
        top_new, some = sprint_top2(new[h]["causal"]["v"], new[h]["causal"]["observed"])
        top_old, _ = sprint_top2(old[h]["causal"]["v"], old[h]["causal"]["observed"])
        some = some[mask[some]]
        t_old, t_new = np.isin(some, top_old).mean() if len(some) else float("nan"), np.isin(some, top_new).mean() if len(some) else float("nan")
        passed = bool(len(some) and t_new >= t_old - TOP2_SLACK - 1e-9)
        ok = combine(ok, passed if len(some) else None)
        sprint_rows.append({"moment": "def_org", "h": h, "n (observed sprints)": len(some), "d27 top-2": t_old, "d34 top-2": t_new, "difference": t_new - t_old, "limit": -TOP2_SLACK, "verdict": verdict(passed if len(some) else None)})
    return pd.DataFrame(rows), pd.DataFrame(sprint_rows), ok


# --- report ---------------------------------------------------------------------------------------------------------------------


def md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False, floatfmt=".2f") if len(df) else "(no rows)"


def comma(x: float, signed: bool = False) -> str:
    return f"{x:+.2f}" if signed else f"{x:.2f}"


G1_NOTE = (
    "Note: the pause is identical by construction (pre-registered clarification: the pause ghost uses the static rule of d27), so the «pause» row of this gate "
    "does not test the pause; only the run can differ between d27 and d34."
)
SPRINT_NOTE = (
    "Note: the n of observed sprints differs between h = 1 s and h = 3 s because the type of observed action depends on the horizon "
    "(n is not compared across horizons)."
)
LIMITS = (
    "## Declared limits",
    "",
    "- The defence did not pass rule R5 of the earlier pre-registration (0.517 m against 0.50 m, 1.7 cm above the limit); adopting d34 is a scope decision, not a pass by rule.",
    "- The code uses `g_rel` without checking whether the player is onside at `s_rel` (conservative reading).",
    "- The labels «causal» and «recorded» in the h5b tables of d34 are only names.",
    "- The order pre-registration -> result is only proven by the file dates (the pre-registered rules before the d34 data).",
)


# WHAT IT DOES: descriptive sentence about the run in G2 (informative, outside the verdict), with the numbers read from the table.
def g2_run_note(g2: pd.DataFrame) -> str:
    row = g2[g2["mode"] == "run"]
    if not len(row):
        return ""
    r = row.iloc[0]
    diff, slack = float(r["difference (pp)"]), float(r["limit (pp)"])
    where = "within" if diff <= slack + 1e-9 else "outside"
    return (
        f"Note: the run (informative) goes from {comma(float(r['d27 (%)']))} % in d27 to {comma(float(r['d34 (%)']))} % in d34, "
        f"{comma(diff, True)} pp ({where} the slack of {comma(slack)} pp of the pause; n = {int(r['n'])}); it does not enter the verdict."
    )


def build(d27: Path, d34: Path, smoke: bool, root: Path) -> tuple[str, dict]:
    cols = [*KEYS, "is_rest", "walk_signal_m", "run_signal_m", "walk_corridor", "fact_corridor", "walk_foe_end", "walk_mate_end"]
    old, new = (pd.read_parquet(f / "instants.parquet", columns=cols) for f in (d27, d34))
    matches = sorted(int(m) for m in new["match_id"].unique())
    if not smoke and set(matches) != ALL:
        raise SystemExit(f"d34 has {len(matches)} matches and the official report requires {len(ALL)} (or `--smoke`)")
    old = old[old["match_id"].isin(matches)]
    g1, ok1 = gate_g1(old, new)
    g2, ok2 = gate_g2(old, new)
    g3, ok3 = gate_g3(old, new)
    meta, h_old = load_h5b(d27, matches)
    meta_new, h_new = load_h5b(d34, matches)
    if not all(np.array_equal(meta[c].to_numpy(), meta_new[c].to_numpy()) for c in meta.columns):
        raise SystemExit("d27 and d34 do not have the same choice instants (match_id, period, frame, moment)")
    for h in H5B_HORIZONS:
        for s in SOURCES:
            if not np.array_equal(h_old[h][s]["observed"], h_new[h][s]["observed"]):
                raise SystemExit(f"the observed action differs between d27 and d34 (h = {h}, {s}): the instants do not coincide")
    g4 = {s: gate_g4(meta, h_old, h_new, s) for s in SAMPLES}
    overall = {"G1": ok1, "G2": ok2, "G3": ok3, "G4": g4[DECIDING][2]}
    final = combine(*overall.values())
    lines = [
        "# Gates of d34: d34 (compact_half_d33 + dynamic_d33) against d27, at the same instants",
        "",
        result_header({"script": "check_d34_gates.py", "matches": len(matches), "G4_reading": H5B_LABELS[DECIDING]}, root=root),
        "",
        "Pre-registered rules (written before computing); cuts equal to those of the earlier pre-registration, without recalibrating. Interpretations and limits in the header of `scripts/check_d34_gates.py`.",
        "",
    ]
    if smoke:
        lines += [f"**SMOKE: {len(matches)} match(es); numbers with no scientific value. Not the official report.**", ""]
    lines += [
        "## Verdict",
        "",
        md(pd.DataFrame([{"gate": k, "result": verdict(v)} for k, v in overall.items()])),
        "",
        f"**Decision:** {'d34 becomes the final configuration; the later analyses run on it.' if final else ('not decidable with these data (smoke).' if final is None else 'FAILS: negative result; the final configuration stays d27 (fallback). The project owner decides what to do next.')}",
        "",
        "## G1: real offside at t + 3 s (attack, rests)", "", md(g1), "", G1_NOTE, "",
        "## G2: behind the real line (> 0.5 m) (defence, rests)", "", md(g2), "", g2_run_note(g2), "",
        "## G3: geometry (defence, rests, pause)", "", md(g3), "",
        f"## G4: causal H5b ({H5B_LABELS[DECIDING]}: decides)", "", md(g4[DECIDING][0]), "",
        f"### G4: top-2 sprint in def_org ({H5B_LABELS[DECIDING]})", "", md(g4[DECIDING][1]), "", SPRINT_NOTE, "",
        f"### G4: sensitivity ({H5B_LABELS['20']}; does not decide)", "", md(g4["20"][0]), "", md(g4["20"][1]), "",
        *LIMITS, "",
    ]
    return "\n".join(lines), {"final": final, **overall}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--d27", type=Path, default=None, help="d27 folder (default data/processed/d27)")
    ap.add_argument("--d34", type=Path, default=None, help="d34 folder (default data/processed/d34; in smoke, data/processed/d34/smoke)")
    ap.add_argument("--smoke", action="store_true", help="accepts fewer than 20 matches; writes to <d34>/gates_smoke.md, never to docs/")
    ap.add_argument("--out", type=Path, default=None, help="report (default docs/results/phase3b_d34_gates.md; in smoke, <d34>/gates_smoke.md)")
    args = ap.parse_args()
    paths = Paths()
    d27 = args.d27 or paths.processed / "d27"
    d34 = args.d34 or (paths.processed / "d34" / "smoke" if args.smoke else paths.processed / "d34")
    out = args.out or (d34 / "gates_smoke.md" if args.smoke else paths.root / OFFICIAL_REPORT)
    if args.smoke and (paths.root / "docs") in out.resolve().parents:
        raise SystemExit("smoke never writes to docs/")
    if not (d34 / "instants.parquet").exists():
        raise SystemExit(f"no {d34 / 'instants.parquet'}: run run_d34 first (classify, h5b)")
    text, summary = build(d27, d34, args.smoke, paths.root)
    out.write_text(text)
    print(f"{out}: {summary}", flush=True)


if __name__ == "__main__":
    main()

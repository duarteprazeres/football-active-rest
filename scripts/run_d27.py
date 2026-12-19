"""Opportunity cost, final configuration (offside line in attack + defensive line rule, speeds from the past only, causal replanning at 0.3 s) -> data/processed/d27/.

Stages (`--stages`): `prep` (causal estimator and damping per match, with the other matches), `instants` (CO, delta and reading 2 at the
instants of each match), `classify` (delta, classes, reading 2, INCONCLUSIVE), `h5b` and `h5b_tables` (causal H5b), `step`
(step sensitivity, 0.3 against 0.1 s). Measurement modes: `--repro` (reproduces the earlier run on match 1874553), `--bench` (about 2 min of
one match and the estimate for the 20 matches). NEVER overwrites the *_3b files, opportunity_cost.parquet
nor the earlier summary. The heavy stages require `--matches` or `--all-matches` (recomputing the 20 matches only with approval).
The official run requires the 20 matches in the prep, in delta/classes and in H5b: with fewer, only with `--smoke` (numbers have no scientific value).
The `step` stage (about 3 times slower) requires `--confirm-step`.
`--smoke` writes by default to data/processed/d27/smoke/ (never to the official folders). Each per-match part stores the origin of the prep
(file and matches): `--resume` refuses parts from another origin and the official run refuses the smoke ones and those from the earlier d25 prep.
NOTE (official run): the `prep` stage over the 20 matches runs FIRST; match 1874553 uses d27/prep.json like the other matches.
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import d25_report as rep  # noqa: E402
import rehearsal_d25 as r  # noqa: E402
from compute_space_instants import load_frames  # noqa: E402
from football_active_rest.config import MATCH_IDS, MAX_SPEED_MS, Paths  # noqa: E402
from football_active_rest.passing import XThreat  # noqa: E402
from football_active_rest.space_causal import causal_estimators, causal_velocity, projection_sums  # noqa: E402
from football_active_rest.space_d27 import (  # noqa: E402
    ALL_MATCHES,
    CONFIG,
    H5B_HORIZONS,
    KAPPA_MIN,
    MODES,
    RATIO_MAX,
    SOURCES,
    MatchContext,
    attach_peak,
    bench_folder,
    choice_features,
    class_sensitivity,
    classify_table,
    compare_column,
    damping_of,
    estimator_name,
    exclusion_summary,
    h5b_tables,
    inconclusive_comparison,
    locate_prep,
    offside_check,
    output_folder,
    prep_difference,
    prep_filename,
    readings_d27,
    repro_passes,
    require_origin,
    require_prep_matches,
    run_reading,
    score_group,
    select_estimator,
    sensitivity_matches,
    step_sensitivity,
)
from football_active_rest.space_mpc import MPCConfig  # noqa: E402
from football_active_rest.space_readings import REST_KEYS  # noqa: E402
from football_active_rest.space_value import N_ACTIONS, damping_sums  # noqa: E402

TARGET = r.TARGET
HORIZONS = (1.0, CONFIG.predict_s, 3.0)  # the damping needs the replanning horizon and those of H5b
HEAVY = ("prep", "instants", "h5b")
HEAD = ["match_id", "frame", "period", "player_id", "team", "moment", "position_group", "is_rest", "rest_start", "inside_rest", "in_choice", "factual_eligible", "context_conf", "ball_xt", "kind"]
BENCH_SECONDS = 120.0
PRIOR_S_PER_INSTANT = 0.045  # wall clock per instant, with 8 processes, measured in an earlier run
REPRO_TOLERANCE = 1e-6
OUT = Path()
SMOKE = False  # only in the main processes: the workers receive it through `initargs`


def folder(paths: Paths, name: str | None = None) -> Path:
    out = OUT if name is None else OUT / name
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, "item") else str(x)))


# WHAT IT DOES: the origin of the prep of each per-match part is kept in a file alongside (`<match>.origin.json`), saved BEFORE the part (which only exists complete).
def origin_path(part: Path) -> Path:
    return part.with_suffix(".origin.json")


def read_origin(part: Path) -> dict | None:
    path = origin_path(part)
    return json.loads(path.read_text()) if path.exists() else None


# WHAT IT DOES: refuses (SystemExit) the parts whose origin is not acceptable: no origin, smoke or d25 in the official run and, with `expected`, from
#   a prep other than the one in use. `expected` {match: origin} (only for `--resume`).
def check_parts(parts: list, smoke: bool, expected: dict | None = None) -> None:
    for part in parts:
        try:
            require_origin(read_origin(part), None if expected is None else expected[int(part.stem)], smoke)
        except ValueError as error:
            raise SystemExit(f"{part}: {error}")


# --- preparation: causal estimator and damping per match ------------------------------------------------------------------


def prep_worker(args):
    root, mid = args
    f = load_frames(Paths(Path(root)), mid, ["frame", "period", "player_id", "role", "x", "y", "vx", "vy", "is_detected", "valid"])
    frames_h = int(round(CONFIG.predict_s * 10))
    estimators, damping = {}, {}
    for window, order in causal_estimators():
        name = estimator_name(window, order)
        vx, vy = causal_velocity(f, window, order)
        estimators[name] = projection_sums(f, vx, vy, frames_h).tolist()
        g = f.assign(vx=vx, vy=vy, valid=np.hypot(vx, vy) <= MAX_SPEED_MS)
        damping[name] = {str(h): list(damping_sums(g, int(round(h * 10)))) for h in HORIZONS}
    stored = {str(h): list(damping_sums(f, int(round(h * 10)))) for h in HORIZONS}
    return mid, estimators, damping, stored


# WHAT IT DOES: the prep of the requested matches. The official run requires the 20 (writes d27/prep.json); with `--smoke` it accepts fewer and writes
#   d27/prep_smoke.json, never the official one.
def run_prep(paths: Paths, workers: int, matches: list, smoke: bool = False) -> None:
    try:
        require_prep_matches(matches, smoke)
    except ValueError as error:
        raise SystemExit(str(error))
    start = time.time()
    with ProcessPoolExecutor(workers) as ex:
        results = list(ex.map(prep_worker, [(str(paths.root), m) for m in matches]))
    names = list(results[0][1])
    save_json(folder(paths) / prep_filename(smoke), {
        "matches": list(matches), "horizons": list(HORIZONS), "estimators": {n: {str(m): e[n] for m, e, _, _ in results} for n in names},
        "damping_causal": {n: {str(m): d[n] for m, _, d, _ in results} for n in names}, "damping_stored": {str(m): s for m, _, _, s in results}, "seconds": time.time() - start,
    })  # fmt: skip
    print(f"prep: {len(matches)} matches in {time.time() - start:.0f} s", flush=True)


# WHAT IT DOES: (window, order) and damping of ONE match from each prep file, chosen with the other matches.
def prep_choice_d27(info: dict, mid: int) -> tuple[int, int, dict]:
    window, order = select_estimator({n: {int(m): s for m, s in by.items()} for n, by in info["estimators"].items()}, mid)
    name = estimator_name(window, order)
    damping = {}
    for h in HORIZONS:
        damping[("causal", h)] = damping_of({int(m): d[str(h)] for m, d in info["damping_causal"][name].items()}, mid)
        damping[("stored", h)] = damping_of({int(m): d[str(h)] for m, d in info["damping_stored"].items()}, mid)
    return window, order, damping


def prep_choice_d25(info: dict, mid: int) -> tuple[int, int, dict]:
    damping = {}
    for h in HORIZONS:
        for source, k in (("causal", 0), ("stored", 1)):
            damping[(source, h)] = damping_of({int(m): d[str(h)][k] for m, d in info["damping"].items()}, mid)
    return int(info["window"]), int(info["order"]), damping


# WHAT IT DOES: (window, order), damping and origin of the prep of ONE match, chosen with the other matches (`space_d27.locate_prep`).
#   Official: only d27/prep.json with the 20 matches (the `prep` stage over the 20 runs first; match 1874553 uses it too). Smoke: only d27/smoke/prep_smoke.json;
#   without it, only match 1874553 uses the d25 prep (an explicit case; the origin is recorded). `d25` (reproduction only) lets match 1874553 use the d25 one.
def prep_for(paths: Paths, mid: int, smoke: bool = False, d25: bool = False) -> tuple[int, int, dict, dict]:
    try:
        info, origin, kind = locate_prep(OUT, paths.processed / "d25" / "prep.json", mid, smoke, d25)
    except ValueError as error:
        raise SystemExit(str(error))
    return *(prep_choice_d27 if kind == "d27" else prep_choice_d25)(info, mid), origin


# WHAT IT DOES: compares, for match 1874553, the d25 prep with the new one (d27/prep.json). It only verifies when the new prep exists and covers the 20 matches.
def prep_equality(paths: Paths) -> dict:
    own, old = OUT / prep_filename(False), paths.processed / "d25" / "prep.json"
    if not own.exists() or not old.exists():
        return {"verified": False, "reason": f"missing {'d27/prep.json' if not own.exists() else 'd25/prep.json'}: the `prep` stage over the 20 matches has not been run yet"}
    info = json.loads(own.read_text())
    if {int(m) for m in info["matches"]} != set(ALL_MATCHES):
        return {"verified": False, "reason": "d27/prep.json does not cover the 20 matches"}
    return {"verified": True, **prep_difference(prep_choice_d27(info, TARGET), prep_choice_d25(json.loads(old.read_text()), TARGET))}


def pool(paths: Paths, workers: int, mid: int, d25: bool = False) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(workers, initializer=init_match, initargs=(str(paths.root), mid, str(OUT), SMOKE, d25))


def load_match(paths: Paths, mid: int, smoke: bool = False, d25: bool = False) -> MatchContext:
    window, order, damping, _ = prep_for(paths, mid, smoke, d25)
    meta = json.load(open(paths.raw_match(mid) / f"{mid}_match.json"))
    return MatchContext.build(
        load_frames(paths, mid), pd.read_parquet(paths.processed / "player_profile.parquet"), float(meta["pitch_length"]), float(meta["pitch_width"]),
        window, order, damping, XThreat.load(paths.processed / "xt_surface.npy"),
    )  # fmt: skip


_MATCH: MatchContext | None = None
_WORLDS: dict = {}


def init_match(root: str, mid: int, out: str, smoke: bool = False, d25: bool = False) -> None:
    global _MATCH, OUT
    OUT = Path(out)
    _MATCH = load_match(Paths(Path(root)), mid, smoke, d25)


# --- the instants of a match -------------------------------------------------------------------------------------------------


def grid_instants(paths: Paths, mid: int) -> pd.DataFrame:
    t = pd.read_parquet(paths.processed / "decision_instants_3b.parquet", filters=[("match_id", "=", mid)])
    t = t[t["grid"].astype(bool)].reset_index(drop=True)
    for column in ("moment", "team", "position_group", "batch"):
        t[column] = t[column].astype(str)
    return t


def pick_sample(table: pd.DataFrame, sample: int | None) -> pd.DataFrame:
    if sample is None or sample >= len(table):
        return table
    return table.iloc[np.sort(np.random.default_rng(27).choice(len(table), sample, replace=False))].reset_index(drop=True)


# WHAT IT DOES: the tasks of a match: the rest instants (rest and run) and the non-rest decisions with an eligible factual
#   (rest only, for delta). `sample` keeps N instants at random (seed 27), to measure timings.
def tasks_for(paths: Paths, mid: int, sample: int | None = None) -> pd.DataFrame:
    t = grid_instants(paths, mid)
    rest = t["is_rest"].astype(bool)
    other = t["in_choice"].astype(bool) & ~rest & t["factual_eligible"].astype(bool)
    out = pd.concat([t[rest].assign(kind="rest"), t[other].assign(kind="delta")], ignore_index=True)
    out = out.sort_values(["frame", "team", "player_id"], kind="stable").reset_index(drop=True)
    return pick_sample(out[[*HEAD, "batch"]], sample)


# WHAT IT DOES: the choice instants of a match (H5b), all of them, with or without rest.
def choice_tasks(paths: Paths, mid: int, sample: int | None = None) -> pd.DataFrame:
    t = grid_instants(paths, mid)
    out = t[t["in_choice"].astype(bool)].assign(kind="choice").sort_values(["frame", "team", "player_id"], kind="stable").reset_index(drop=True)
    return pick_sample(out[[*HEAD, "batch"]], sample)


def parts_of(table: pd.DataFrame, size: int | None = None, count: int = 64) -> list:
    parts = max(1, int(np.ceil(len(table) / size))) if size else count
    return [table.iloc[a] for a in np.array_split(np.arange(len(table)), min(parts, max(len(table), 1))) if len(a)]


# WHAT IT DOES: the replanning and the real-world evaluation of the instants of a task. `walk_only` (step sensitivity) only plans the rest.
# OUTPUT: (rows, seconds spent per instant type).
def instants_worker(args):
    table, step_s, walk_only = args
    c = _MATCH
    config = MPCConfig(step_s=step_s, delay_s=CONFIG.delay_s, look_s=CONFIG.look_s)
    rows, spent = [], {"rest": 0.0, "delta": 0.0}
    for (frame, team, moment, kind), group in table.groupby(["frame", "team", "moment", "kind"], sort=True):
        attacking = moment.startswith("off")
        modes = ("walk",) if (kind == "delta" or walk_only) else MODES
        start = time.perf_counter()
        scored = score_group(c, int(frame), team, attacking, [(int(p), int(q)) for p, q in zip(group["player_id"], group["period"])], modes, config, _WORLDS.setdefault(attacking, {}))
        spent[kind] += time.perf_counter() - start
        rows += [{**item, **s} for item, s in zip(group.to_dict("records"), scored)]
    return rows, spent


def run_instants(paths: Paths, workers: int, matches: list, sample: int | None, resume: bool, smoke: bool = False) -> None:
    out = folder(paths, "parts" if sample is None else "parts_sample")
    for mid in matches:
        origin = prep_for(paths, mid, smoke)[3]  # fails here already if there is no legitimate prep (before spending time)
        if resume and (out / f"{mid}.parquet").exists():
            check_parts([out / f"{mid}.parquet"], smoke, {mid: origin})
            continue
        start = time.time()
        origin_path(out / f"{mid}.parquet").unlink(missing_ok=True)  # without an origin, an old part is not reused (the origin is saved after the part)
        table = tasks_for(paths, mid, sample)
        with pool(paths, workers, mid) as ex:
            results = list(ex.map(instants_worker, [(part, CONFIG.step_s, False) for part in parts_of(table)]))
        done = pd.DataFrame([row for rows, _ in results for row in rows])
        temporary = out / f"{mid}.tmp"
        done.to_parquet(temporary, index=False)
        os.replace(temporary, out / f"{mid}.parquet")  # the file only exists if the match was completed
        save_json(origin_path(out / f"{mid}.parquet"), origin)
        print(f"{mid}: {len(done):,} instants ({int((done['kind'] == 'rest').sum()):,} rest) in {(time.time() - start) / 60:.1f} min", flush=True)


# --- delta, classes, reading 2 and INCONCLUSIVE ---------------------------------------------------------------------------------------


def run_classify(paths: Paths, smoke: bool = False) -> None:
    parts = sorted((OUT / "parts").glob("*.parquet"))
    if not parts:
        raise SystemExit("no instants in d27/parts: run the `instants` stage first")
    check_parts(parts, smoke)
    base = readings_d27(pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True))
    expected = None if smoke else ALL_MATCHES  # delta and terciles of each match come from the other 19: requires the 20
    table, thresholds, rests = classify_table(base, expected=expected)
    rest = pd.read_parquet(paths.processed / "rest_periods.parquet").rename(columns={"start": "rest_start"})
    info = rest[[*REST_KEYS, "team", "moment_onset", "crosses_moment", "duration", "frac_detected", "mean_conf"]]
    rests = rests.merge(run_reading(table), on=REST_KEYS, how="left").merge(info, on=REST_KEYS, how="left")
    rests = attach_peak(rests, table[table["is_rest"].astype(bool)])
    table.to_parquet(folder(paths) / "instants.parquet", index=False)
    thresholds.to_parquet(folder(paths) / "thresholds.parquet", index=False)
    rests.to_parquet(folder(paths) / "rests.parquet", index=False)
    class_sensitivity(table, rests, expected).to_parquet(folder(paths) / "class_sensitivity.parquet", index=False)
    inconclusive_comparison(rests).to_parquet(folder(paths) / "inconclusive_comparison.parquet", index=False)
    check = offside_check(table)  # validation of the offside line
    check.to_parquet(folder(paths) / "offside_check.parquet", index=False)
    summary = exclusion_summary(table, rests, check)
    save_json(folder(paths) / "exclusions.json", summary)
    for warning in summary["warnings"]:
        print(f"WARNING: {warning}", flush=True)
    classified = rests["class"].notna()
    print(f"{int(classified.sum()):,} rests classified out of {len(rests):,}; INCONCLUSIVE in {int(rests['inconclusive'].fillna(False).astype(bool).sum()):,}; {summary['instants without an observed world (excluded)']:,} instants without an observed world (excluded)", flush=True)


# --- causal H5b ------------------------------------------------------------------------------------------------------------------


def h5b_worker(table: pd.DataFrame) -> dict:
    c = _MATCH
    n = len(table)
    keys = [(source, h, k) for source in SOURCES for h in H5B_HORIZONS for k in ("v", "e", "i", "x")]
    out = {key: np.zeros((n, N_ACTIONS + 1), np.float32) for key in keys}
    observed = {(source, h): np.zeros(n, np.int64) for source in SOURCES for h in H5B_HORIZONS}
    worlds: dict = {}
    for row, item in enumerate(table.itertuples(index=False)):
        for source in SOURCES:
            for h in H5B_HORIZONS:
                f = choice_features(c, int(item.frame), item.team, int(item.player_id), int(item.period), item.moment.startswith("off"), h, source, worlds)
                for k in ("v", "e", "i", "x"):
                    out[(source, h, k)][row] = f[k]
                observed[(source, h)][row] = f["observed"]
    return {"out": out, "observed": observed}


def run_h5b(paths: Paths, workers: int, matches: list, sample: int | None, resume: bool, smoke: bool = False) -> None:
    out = folder(paths, "h5b_parts" if sample is None else "h5b_parts_sample")
    for mid in matches:
        origin = prep_for(paths, mid, smoke)[3]
        if resume and (out / f"{mid}.npz").exists():
            check_parts([out / f"{mid}.npz"], smoke, {mid: origin})
            continue
        start = time.time()
        origin_path(out / f"{mid}.npz").unlink(missing_ok=True)
        table = choice_tasks(paths, mid, sample)
        with pool(paths, workers, mid) as ex:
            parts = list(ex.map(h5b_worker, parts_of(table)))
        arrays = {f"{s}|{h}|{k}": np.concatenate([p["out"][(s, h, k)] for p in parts]) for s in SOURCES for h in H5B_HORIZONS for k in ("v", "e", "i", "x")}
        arrays |= {f"{s}|{h}|observed": np.concatenate([p["observed"][(s, h)] for p in parts]) for s in SOURCES for h in H5B_HORIZONS}
        np.savez_compressed(out / f"{mid}.tmp.npz", frame=table["frame"].to_numpy(), period=table["period"].to_numpy(), moment=table["moment"].to_numpy(str), match_id=table["match_id"].to_numpy(), **arrays)
        os.replace(out / f"{mid}.tmp.npz", out / f"{mid}.npz")
        save_json(origin_path(out / f"{mid}.npz"), origin)
        print(f"H5b {mid}: {len(table):,} choice instants in {(time.time() - start) / 60:.1f} min", flush=True)


# WHAT IT DOES: the H5b tables for the requested samples: "18" (main reading, without 1874553 and 1886347) and "20"
#   (sensitivity). Each row carries the `sample` column. The "difference against the stored state" is the one in the V GAIN (computed within each state),
#   not in the total likelihoods. The aggregation lives in `space_d27.h5b_tables` (pure, tested).
def run_h5b_tables(paths: Paths, samples: tuple = ("18", "20"), smoke: bool = False) -> None:
    files = sorted((OUT / "h5b_parts").glob("*.npz"))
    if not files:
        raise SystemExit("no d27/h5b_parts: run the `h5b` stage first")
    check_parts(files, smoke)

    def read(keys: list) -> dict:
        got = {key: [] for key in keys}
        for f in files:
            with np.load(f) as z:  # closes each file; each key is decompressed once per read
                for key in keys:
                    got[key].append(z[key])
        return {key: np.concatenate(parts) for key, parts in got.items()}

    meta = pd.DataFrame(read(["match_id", "period", "frame", "moment"]))
    have = {int(m) for m in meta["match_id"].unique()}
    if not smoke and have != set(ALL_MATCHES):
        raise SystemExit(f"d27/h5b_parts has {len(have)} matches and the official tables require the {len(ALL_MATCHES)} (or `--smoke`)")

    def load(h: float) -> dict:
        keys = [f"{s}|{h}|{k}" for s in SOURCES for k in ("v", "e", "i", "x", "observed")]
        got = read(keys)
        return {s: {k: got[f"{s}|{h}|{k}"] for k in ("v", "e", "i", "x", "observed")} for s in SOURCES}

    gains, paired = h5b_tables(meta, load, samples, rep.block_ci, rep.FOLDS, rep.BLOCK_FRAMES)
    gains.to_parquet(folder(paths) / "h5b_gains.parquet", index=False)
    paired.to_parquet(folder(paths) / "h5b_paired.parquet", index=False)
    if len(gains):
        print(gains[["sample", "moment", "h", "state", "n", "V over E + I", "V over xT + E + I"]].to_string(index=False), flush=True)
    else:
        print("h5b_tables: no cell with enough rows", flush=True)


# --- step sensitivity (0.3 against 0.1 s) ----------------------------------------------------------------------------------


def run_step(paths: Paths, workers: int, sample: int | None) -> None:
    main = pd.read_parquet(OUT / "instants.parquet")
    chosen = sensitivity_matches(MATCH_IDS)
    fine_parts = []
    for mid in chosen:
        start = time.time()
        rest = main[(main["match_id"] == mid) & main["is_rest"].astype(bool) & main["co_walk"].notna()]
        table = rest[HEAD].sort_values(["frame", "team", "player_id"], kind="stable").reset_index(drop=True)
        table = pick_sample(table, sample)
        with pool(paths, workers, mid) as ex:
            results = list(ex.map(instants_worker, [(part, 0.1, True) for part in parts_of(table)]))
        done = pd.DataFrame([row for rows, _ in results for row in rows])
        fine_parts.append(readings_d27(done.assign(run_v=np.nan, run_energy=np.nan, walk_action0=done["walk_action0"]))[["match_id", "player_id", "period", "frame", "co_walk"]])
        print(f"step 0.1 s {mid}: {len(done):,} instants in {(time.time() - start) / 60:.1f} min", flush=True)
    fine = pd.concat(fine_parts, ignore_index=True)
    result = step_sensitivity(main[main["match_id"].isin(chosen)], fine)
    fine.to_parquet(folder(paths) / "step_fine.parquet", index=False)
    save_json(folder(paths) / "step_sensitivity.json", {"matches": chosen, "seed": 27, "thresholds": {"kappa": KAPPA_MIN, "ratio": RATIO_MAX}, **result})
    print(json.dumps({"matches": chosen, **result}, indent=1, default=float), flush=True)


# --- reproduction of the earlier run -----------------------------------------------------------------------------------------------------------


# WHAT IT DOES: runs the new pipeline on the defensive rests of match 1874553 and compares with data/processed/d26/mpc.parquet (earlier
#   defensive value + replanning at 0.3 s). COVERS ONLY DEFENDING and only what the earlier run stored (neither sequences nor V): final position, corridor,
#   distances, real line, energy and number of action switches.
# NOTE: the earlier run read the current frame when there was no observed frame; the new one excludes those instants. How many they are is reported and
#   the rest is compared. The NaN masks must coincide (NaN on only one side counts as a failure). It passes according to `repro_passes`:
#   finite difference < 1e-6 in all columns (no comparable pairs = failure), 0 differences in the action switches (walk and run), compared
#   rows > 0, no missing rows from the earlier run and no asymmetric NaN.
def run_repro(paths: Paths, workers: int, sample: int | None) -> None:
    old = pd.read_parquet(paths.processed / "d26" / "mpc.parquet")
    old = old[old["variant"].isin(["earlier_defence", "what_it_did"])]
    table = tasks_for(paths, TARGET)
    table = table[(table["kind"] == "rest") & table["moment"].str.startswith("def")].reset_index(drop=True)
    table = pick_sample(table, sample)
    start = time.time()
    with pool(paths, workers, TARGET, d25=True) as ex:  # the reproduction may use the d25 prep (the one the earlier run used) if d27 does not exist yet
        results = list(ex.map(instants_worker, [(part, CONFIG.step_s, False) for part in parts_of(table)]))
    new = pd.DataFrame([row for rows, _ in results for row in rows]).set_index(["frame", "player_id"])
    same = {"end_x": "end_x", "end_y": "end_y", "corridor": "corridor", "ball_dist": "ball_dist", "foe_end": "foe_end", "mate_end": "mate_end", "mate_min": "mate_min", "behind_end": "signal_m", "behind_share": "signal_share", "energy": "energy"}
    unseen = (new["walk_unobserved"] > 0) | (new["run_unobserved"] > 0)
    report = {
        "scope": "defending only: final position, measures and number of action switches (the earlier mpc.parquet stores neither sequences nor V)",
        "new instants": len(new), "seconds": time.time() - start, "excluded instants (no observed frame at the delayed instant)": int(unseen.sum()),
        "frames of the excluded instants": sorted({int(f) for f, _ in new.index[unseen.to_numpy()]}), "columns": {},
    }  # fmt: skip
    worst, missing, asymmetric = 0.0, 0, 0
    columns, switches, compared = {}, {}, {}
    for mode, label in (("walk", "walk"), ("run", "run"), ("factual", "fact")):
        part = old[old["mode"] == mode]
        part = part.drop_duplicates(["frame", "player_id"]).set_index(["frame", "player_id"]) if mode == "factual" else part.set_index(["frame", "player_id"])
        common = part.index.intersection(new.index)
        missing += (len(part) if sample is None else len(new)) - len(common)
        have = common if mode == "factual" else common.difference(new.index[unseen.to_numpy()])  # the factual does not read the delayed world
        for column, mine in same.items():
            result = compare_column(part.loc[have, column].to_numpy(float), new.loc[have, f"{label}_{mine}"].to_numpy(float))
            columns[f"{mode}.{column}"] = report["columns"][f"{mode}.{column}"] = result
            asymmetric += result["NaN on only one side"]
            if np.isfinite(result["largest difference"]):
                worst = max(worst, result["largest difference"])
        if mode != "factual":
            switches[mode] = report[f"{mode}: different action switches"] = int((part.loc[have, "switches"].to_numpy(int) != new.loc[have, f"{label}_switches"].to_numpy(int)).sum())
        compared[mode] = report[f"{mode}: compared rows"] = len(have)
    report |= {
        "earlier-run rows without a match": missing, "NaN on only one side (total)": asymmetric, "largest difference": worst, "tolerance": REPRO_TOLERANCE,
        "passes": repro_passes(columns, switches, compared, missing, sample is None, REPRO_TOLERANCE), "equality of d25/prep.json against d27/prep": prep_equality(paths),
    }  # fmt: skip
    save_json(folder(paths) / "repro_d26.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("columns", "frames of the excluded instants")}, indent=1, ensure_ascii=False, default=float), flush=True)


# --- timing -----------------------------------------------------------------------------------------------------------------------


# WHAT IT DOES: about `seconds` of rests (and non-rest decisions) of a match: a continuous stretch of instants, split into as many continuous
#   parts as processes (as in the real run, with the same reuse of frames), and the estimate for the 20 matches
#   (replanning and evaluation only; without H5b, without the 0.1 s step and without loading the matches).
# NOTE: the number of instants comes from `PRIOR_S_PER_INSTANT` (the earlier run's, 8 processes), so that the stretch lasts about `seconds`.
def run_bench(paths: Paths, workers: int, mid: int, seconds: float) -> None:
    table = tasks_for(paths, mid)
    start_at = int(0.2 * len(table))  # after the kick-off
    table = table.iloc[start_at : start_at + int(seconds / PRIOR_S_PER_INSTANT)].reset_index(drop=True)
    parts = [table.iloc[a] for a in np.array_split(np.arange(len(table)), workers)]
    with pool(paths, workers, mid, d25=True) as ex:  # only measures time: match 1874553 may use the d25 prep (a declared case); the official d27/prep.json, if it exists, takes priority
        list(ex.map(time.sleep, [1.0] * (2 * workers)))  # starts and warms up all processes before timing
        start = time.time()
        results = list(ex.map(instants_worker, [(part, CONFIG.step_s, False) for part in parts]))
        wall = time.time() - start
    done = [row for rows, _ in results for row in rows]
    spent = {k: sum(cpu[k] for _, cpu in results) for k in ("rest", "delta")}
    kinds = pd.Series([row["kind"] for row in done]).value_counts()
    n = {k: int(kinds.get(k, 0)) for k in spent}
    share = {k: spent[k] / max(sum(spent.values()), 1e-9) for k in spent}
    per = {k: wall * share[k] / max(n[k], 1) for k in spent}  # wall-clock seconds per instant, with the processes in parallel
    every = pd.read_parquet(paths.processed / "decision_instants_3b.parquet", columns=["grid", "is_rest", "in_choice", "factual_eligible"])
    every = every[every["grid"].astype(bool)]
    counts = {"rest": int(every["is_rest"].sum()), "delta": int((every["in_choice"] & ~every["is_rest"] & every["factual_eligible"]).sum())}
    minutes = {k: per[k] * counts[k] / 60 for k in counts}
    result = {
        "match": mid, "processes": workers, "wall-clock seconds": wall, "rest instants": n["rest"], "non-rest instants": n["delta"],
        "s per rest instant (rest and run)": per["rest"], "s per non-rest instant (rest)": per["delta"], "instants in the 20 matches": counts,
        "estimate 20 matches (min), rests only": minutes["rest"], "estimate 20 matches (min), rests and delta": minutes["rest"] + minutes["delta"],
        "note": "without H5b, without the 0.1 s sensitivity and without loading the matches; continuous stretch split per process",
    }  # fmt: skip
    bench_out = bench_folder(paths.processed)
    bench_out.mkdir(parents=True, exist_ok=True)
    save_json(bench_out / "bench.json", result)  # only in the smoke folder (never in the official d27/)
    print(json.dumps(result, indent=1, ensure_ascii=False, default=float), flush=True)


# --- ----------------------------------------------------------------------------------------------------------------------------


def main() -> None:
    global OUT, SMOKE
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=8, help="processes (8 by default)")
    ap.add_argument("--stages", nargs="*", default=[], choices=["prep", "instants", "classify", "h5b", "h5b_tables", "step"])
    ap.add_argument("--matches", type=int, nargs="*", default=None, help="matches to compute (none by default in the heavy stages)")
    ap.add_argument("--all-matches", action="store_true", help="the 20 matches (only with approval)")
    ap.add_argument("--sample", type=int, default=None, help="only N instants per match, at random (seed 27), to measure timings; writes to *_sample")
    ap.add_argument("--resume", action="store_true", help="reuses the matches already saved")
    ap.add_argument("--smoke", action="store_true", help="accepts fewer than 20 matches in the prep, in delta/classes and in the H5b tables (numbers have no scientific value); writes to data/processed/d27/smoke/ (prep_smoke.json), never to the official folder")
    ap.add_argument("--confirm-step", action="store_true", help="confirms the `step` stage (about 3 times slower)")
    ap.add_argument("--h5b-sample", choices=["both", "18", "20"], default="both", help="sample of the H5b tables: 18 matches (main), 20 (sensitivity) or both")
    ap.add_argument("--repro", action="store_true", help="reproduces the earlier run on match 1874553 and reports the difference")
    ap.add_argument("--bench", action="store_true", help="about 2 min of rests of one match and the estimate for the 20")
    ap.add_argument("--bench-seconds", type=float, default=BENCH_SECONDS)
    ap.add_argument("--out", type=Path, default=None, help="output folder (default data/processed/d27; in smoke mode, data/processed/d27/smoke)")
    args = ap.parse_args()
    paths = Paths()
    try:
        OUT, SMOKE = output_folder(paths.processed, args.out, args.smoke), args.smoke
    except ValueError as error:
        raise SystemExit(str(error))
    OUT.mkdir(parents=True, exist_ok=True)
    matches = list(MATCH_IDS) if args.all_matches else args.matches
    for stage in args.stages:
        if stage in HEAVY and not matches:
            raise SystemExit(f"stage `{stage}` needs `--matches ...` (or `--all-matches`, only with approval)")
    if "step" in args.stages and not args.confirm_step:
        raise SystemExit("stage `step` (0.1 s, about 3 times slower) needs `--confirm-step`")
    if args.repro:
        print("=== repro", flush=True)
        run_repro(paths, args.workers, args.sample)
    if args.bench:
        print("=== bench", flush=True)
        run_bench(paths, args.workers, (matches or [TARGET])[0], args.bench_seconds)
    for stage in args.stages:
        print(f"=== {stage}", flush=True)
        if stage == "prep":
            run_prep(paths, args.workers, matches, args.smoke)
        elif stage == "instants":
            run_instants(paths, args.workers, matches, args.sample, args.resume, args.smoke)
        elif stage == "classify":
            run_classify(paths, args.smoke)
        elif stage == "h5b":
            run_h5b(paths, args.workers, matches, args.sample, args.resume, args.smoke)
        elif stage == "h5b_tables":
            run_h5b_tables(paths, ("18", "20") if args.h5b_sample == "both" else (args.h5b_sample,), args.smoke)
        elif stage == "step":
            run_step(paths, args.workers, args.sample)


if __name__ == "__main__":
    main()

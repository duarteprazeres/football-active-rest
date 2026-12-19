"""Opportunity cost, final model: the 20 matches with the final model (defence `compact_half_d33` + attack `dynamic_d33`) -> data/processed/d34/.

Same configuration as `run_d27.py` (h = 3 s, causal replanning at 0.3 s, same instants, samples and seeds); only the value changes
(`space_d34`: the two modes are always passed explicitly). Same stages (`--stages`) and same output file names as d27:
`prep` (copies d27/prep.json: the causal estimator and the damping do not depend on the space model; without it, computes it),
`instants` (CO, delta and reading 2 at the instants of each match), `classify`, `h5b` and `h5b_tables`. There is no `step` and no `--repro` (not part of this run).
NEVER writes to d27/, d32/ or d33/ (`space_d34.output_folder`), nor to opportunity_cost.parquet. The heavy stages require `--matches`
or `--all-matches` (recomputing the 20 matches only with approval). `--smoke` writes by default to data/processed/d34/smoke/ (never to the official one;
numbers have no scientific value). Each per-match stage logs its time in `timings.json` in the output folder.
NOTE: `classify` and `h5b_tables` are the `run_d27` ones (they do not depend on the model) writing to the d34 folder; their error messages mention d27/.
"""
import argparse
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import run_d27 as base  # noqa: E402
from compute_space_instants import load_frames  # noqa: E402
from football_active_rest.config import MATCH_IDS, Paths  # noqa: E402
from football_active_rest.passing import XThreat  # noqa: E402
from football_active_rest.space_d27 import ALL_MATCHES, CONFIG, H5B_HORIZONS, MODES, SOURCES, MatchContext, locate_prep, prep_filename, require_prep_matches  # noqa: E402
from football_active_rest.space_d32 import RealWorldD32  # noqa: E402
from football_active_rest.space_d34 import ATTACK_OFFSIDE, DEF_VARIANT, choice_features, output_folder, score_group  # noqa: E402
from football_active_rest.space_value import N_ACTIONS  # noqa: E402

NO_D25 = Path("no_d25_prep")  # this run never uses the d25 prep (the folder does not exist, on purpose)
OUT = Path()
SMOKE = False  # only in the main processes: the workers receive it through `initargs`
_MATCH: MatchContext | None = None
_RW: RealWorldD32 | None = None
_WORLDS: dict = {}


def bind(out: Path, smoke: bool) -> None:
    """Sets the output folder here and in the shared run_d27 stages (which write to `base.OUT`)."""
    global OUT, SMOKE
    OUT, SMOKE = out, smoke
    base.OUT, base.SMOKE = out, smoke


# --- timings -------------------------------------------------------------------------------------------------------------------


def log_time(stage: str, seconds: float, match: int | None = None, rows: int | None = None, extra: dict | None = None) -> None:
    path = OUT / "timings.json"
    data = json.loads(path.read_text()) if path.exists() else {"stages_s": {}, "matches": {}}
    if match is None:
        data["stages_s"][stage] = round(seconds, 1)
    else:
        data["matches"].setdefault(stage, {})[str(match)] = {"s": round(seconds, 1), "rows": rows, **(extra or {})}
    base.save_json(path, data)


# --- preparation: reuses the d27 prep -----------------------------------------------------------------------------------------


# WHAT IT DOES: the prep of this run. The causal estimator and the damping only depend on the speeds (not on the space model): copies
#   d27/prep.json (read only) if it covers the 20 matches, with the checksum alongside; without it, computes it (as d27 does).
def run_prep(paths: Paths, workers: int, matches: list, smoke: bool = False) -> None:
    try:
        require_prep_matches(matches, smoke)
    except ValueError as error:
        raise SystemExit(str(error))
    source, target = paths.processed / "d27" / "prep.json", OUT / prep_filename(smoke)
    start = time.time()
    if source.exists() and {int(m) for m in json.loads(source.read_text())["matches"]} == set(ALL_MATCHES):
        temporary = target.with_suffix(".tmp")
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)
        base.save_json(OUT / "prep_source.json", {"source": "data/processed/d27/prep.json", "sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "note": "prep independent of the space model; copied, not recomputed"})
        print(f"prep: copied from d27/prep.json ({target.name})", flush=True)
    else:
        base.run_prep(paths, workers, matches, smoke)
    log_time("prep", time.time() - start)


# WHAT IT DOES: (window, order), damping and origin of the prep of ONE match (only this run's `prep`; never the d25 one).
def prep_for(paths: Paths, mid: int, smoke: bool = False) -> tuple[int, int, dict, dict]:
    try:
        info, origin, _ = locate_prep(OUT, paths.processed / NO_D25, mid, smoke, False)
    except ValueError as error:
        raise SystemExit(str(error))
    return *base.prep_choice_d27(info, mid), origin


def load_match(paths: Paths, mid: int, smoke: bool = False) -> MatchContext:
    window, order, damping, _ = prep_for(paths, mid, smoke)
    meta = json.load(open(paths.raw_match(mid) / f"{mid}_match.json"))
    return MatchContext.build(
        load_frames(paths, mid), pd.read_parquet(paths.processed / "player_profile.parquet"), float(meta["pitch_length"]), float(meta["pitch_width"]),
        window, order, damping, XThreat.load(paths.processed / "xt_surface.npy"),
    )  # fmt: skip


def init_match(root: str, mid: int, out: str, smoke: bool = False) -> None:
    global _MATCH, _RW
    bind(Path(out), smoke)
    _MATCH = load_match(Paths(Path(root)), mid, smoke)
    _RW = RealWorldD32(_MATCH.builders["stored"], _MATCH.grid)


def pool(paths: Paths, workers: int, mid: int) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(workers, initializer=init_match, initargs=(str(paths.root), mid, str(OUT), SMOKE))


# --- the instants of a match ---------------------------------------------------------------------------------------------------


# WHAT IT DOES: the replanning and the real-world evaluation of the instants of a task, with this run's model (like `run_d27.instants_worker`).
# OUTPUT: (rows, seconds spent per instant type).
def instants_worker(table: pd.DataFrame):
    c = _MATCH
    rows, spent = [], {"rest": 0.0, "delta": 0.0}
    for (frame, team, moment, kind), group in table.groupby(["frame", "team", "moment", "kind"], sort=True):
        attacking = moment.startswith("off")
        modes = ("walk",) if kind == "delta" else MODES
        start = time.perf_counter()
        scored = score_group(c, _RW, int(frame), team, attacking, [(int(p), int(q)) for p, q in zip(group["player_id"], group["period"])], modes, CONFIG, _WORLDS.setdefault(attacking, {}), DEF_VARIANT, ATTACK_OFFSIDE)
        spent[kind] += time.perf_counter() - start
        rows += [{**item, **s} for item, s in zip(group.to_dict("records"), scored)]
    return rows, spent


def run_instants(paths: Paths, workers: int, matches: list, sample: int | None, resume: bool, smoke: bool = False) -> None:
    out = base.folder(paths, "parts" if sample is None else "parts_sample")
    for mid in matches:
        origin = prep_for(paths, mid, smoke)[3]  # fails here already if there is no legitimate prep
        if resume and (out / f"{mid}.parquet").exists():
            base.check_parts([out / f"{mid}.parquet"], smoke, {mid: origin})
            continue
        start = time.time()
        base.origin_path(out / f"{mid}.parquet").unlink(missing_ok=True)
        table = base.tasks_for(paths, mid, sample)
        with pool(paths, workers, mid) as ex:
            results = list(ex.map(instants_worker, base.parts_of(table)))
        done = pd.DataFrame([row for rows, _ in results for row in rows])
        temporary = out / f"{mid}.tmp"
        done.to_parquet(temporary, index=False)
        os.replace(temporary, out / f"{mid}.parquet")  # the file only exists if the match was completed
        base.save_json(base.origin_path(out / f"{mid}.parquet"), origin)
        seconds = time.time() - start
        cpu = {k: round(sum(c[k] for _, c in results), 1) for k in ("rest", "delta")}
        log_time("instants" if sample is None else "instants_sample", seconds, mid, len(done), {"rests": int((done["kind"] == "rest").sum()), "cpu_s": cpu, "processes": workers})
        print(f"{mid}: {len(done):,} instants ({int((done['kind'] == 'rest').sum()):,} rest) in {seconds / 60:.1f} min", flush=True)


# --- causal H5b ---------------------------------------------------------------------------------------------------------------------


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
                f = choice_features(c, int(item.frame), item.team, int(item.player_id), int(item.period), item.moment.startswith("off"), h, source, worlds, DEF_VARIANT, ATTACK_OFFSIDE)
                for k in ("v", "e", "i", "x"):
                    out[(source, h, k)][row] = f[k]
                observed[(source, h)][row] = f["observed"]
    return {"out": out, "observed": observed}


def run_h5b(paths: Paths, workers: int, matches: list, sample: int | None, resume: bool, smoke: bool = False) -> None:
    out = base.folder(paths, "h5b_parts" if sample is None else "h5b_parts_sample")
    for mid in matches:
        origin = prep_for(paths, mid, smoke)[3]
        if resume and (out / f"{mid}.npz").exists():
            base.check_parts([out / f"{mid}.npz"], smoke, {mid: origin})
            continue
        start = time.time()
        base.origin_path(out / f"{mid}.npz").unlink(missing_ok=True)
        table = base.choice_tasks(paths, mid, sample)
        with pool(paths, workers, mid) as ex:
            parts = list(ex.map(h5b_worker, base.parts_of(table)))
        arrays = {f"{s}|{h}|{k}": np.concatenate([p["out"][(s, h, k)] for p in parts]) for s in SOURCES for h in H5B_HORIZONS for k in ("v", "e", "i", "x")}
        arrays |= {f"{s}|{h}|observed": np.concatenate([p["observed"][(s, h)] for p in parts]) for s in SOURCES for h in H5B_HORIZONS}
        np.savez_compressed(out / f"{mid}.tmp.npz", frame=table["frame"].to_numpy(), period=table["period"].to_numpy(), moment=table["moment"].to_numpy(str), match_id=table["match_id"].to_numpy(), **arrays)
        os.replace(out / f"{mid}.tmp.npz", out / f"{mid}.npz")
        base.save_json(base.origin_path(out / f"{mid}.npz"), origin)
        seconds = time.time() - start
        log_time("h5b" if sample is None else "h5b_sample", seconds, mid, len(table), {"processes": workers})
        print(f"H5b {mid}: {len(table):,} choice instants in {seconds / 60:.1f} min", flush=True)


# --- ----------------------------------------------------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=8, help="processes (8 by default)")
    ap.add_argument("--stages", nargs="*", default=[], choices=["prep", "instants", "classify", "h5b", "h5b_tables"])
    ap.add_argument("--matches", type=int, nargs="*", default=None, help="matches to compute (none by default in the heavy stages)")
    ap.add_argument("--all-matches", action="store_true", help="the 20 matches (only with approval)")
    ap.add_argument("--sample", type=int, default=None, help="only N instants per match, at random (seed 27), to measure timings; writes to *_sample")
    ap.add_argument("--resume", action="store_true", help="reuses the matches already saved")
    ap.add_argument("--smoke", action="store_true", help="accepts fewer than 20 matches (numbers have no scientific value); writes to data/processed/d34/smoke/, never to the official folder")
    ap.add_argument("--h5b-sample", choices=["both", "18", "20"], default="both", help="sample of the H5b tables: 18 matches (main), 20 (sensitivity) or both")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default data/processed/d34; in smoke mode, data/processed/d34/smoke)")
    args = ap.parse_args()
    paths = Paths()
    try:
        bind(output_folder(paths.processed, args.out, args.smoke), args.smoke)
    except ValueError as error:
        raise SystemExit(str(error))
    OUT.mkdir(parents=True, exist_ok=True)
    matches = list(MATCH_IDS) if args.all_matches else args.matches
    for stage in args.stages:
        if stage in base.HEAVY and not matches:
            raise SystemExit(f"stage `{stage}` needs `--matches ...` (or `--all-matches`, only with approval)")
    for stage in args.stages:
        print(f"=== {stage}", flush=True)
        start = time.time()
        if stage == "prep":
            run_prep(paths, args.workers, matches, args.smoke)
        elif stage == "instants":
            run_instants(paths, args.workers, matches, args.sample, args.resume, args.smoke)
        elif stage == "classify":
            base.run_classify(paths, args.smoke)
        elif stage == "h5b":
            run_h5b(paths, args.workers, matches, args.sample, args.resume, args.smoke)
        elif stage == "h5b_tables":
            base.run_h5b_tables(paths, ("18", "20") if args.h5b_sample == "both" else (args.h5b_sample,), args.smoke)
        if stage != "prep":
            log_time(stage + ("_sample" if args.sample and stage in ("instants", "h5b") else ""), time.time() - start)


if __name__ == "__main__":
    main()

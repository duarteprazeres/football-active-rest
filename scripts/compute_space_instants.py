"""Opportunity cost: the instants of the 20 matches in world C -> data/processed/decision_instants_3b.parquet.

One process per match. For each instant: V (world C and C0), placebo, energy and distance to inertia of the 25 actions and of what
the player did (see space_value.py). The damping k, m of each match comes from the other 19.
`--resume` reuses the matches already saved in instants3b_parts (after an interruption); `--limit N` is a trial run.
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")  # one process per match: no internal threads competing for the same cores

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from football_active_rest.config import MATCH_IDS, Paths  # noqa: E402
from football_active_rest.geometry import FrameBuilder  # noqa: E402
from football_active_rest.passing import XThreat  # noqa: E402
from football_active_rest.provenance import add_batch  # noqa: E402
from football_active_rest.space_value import compute_space_instants, damping_for, damping_sums  # noqa: E402


def load_frames(paths: Paths, mid: int, columns=None) -> pd.DataFrame:
    pf = pq.ParquetFile(paths.processed / "frames.parquet")
    for g in range(pf.num_row_groups):
        if int(pf.read_row_group(g, columns=["match_id"]).column(0)[0].as_py()) == mid:
            return pf.read_row_group(g, columns=columns).to_pandas()
    raise KeyError(mid)


def sums_worker(args):
    root, mid = args
    columns = ["role", "player_id", "period", "frame", "x", "y", "vx", "vy", "is_detected", "valid"]
    return mid, damping_sums(load_frames(Paths(Path(root)), mid, columns))


def off_ball_runs(paths: Paths, mid: int) -> pd.DataFrame:
    ev = pd.read_csv(paths.raw_match(mid) / f"{mid}_dynamic_events.csv", usecols=["event_type", "frame_start", "player_id"], low_memory=False)
    ev = ev.loc[ev["event_type"] == "off_ball_run", ["frame_start", "player_id"]].dropna().astype(np.int64)
    return ev.rename(columns={"frame_start": "frame"}).drop_duplicates().reset_index(drop=True)


def worker(args):
    root, mid, coef, limit = args
    start, cpu = time.time(), time.process_time()
    paths = Paths(Path(root))
    frames = load_frames(paths, mid)
    rest = pd.read_parquet(paths.processed / "rest_periods.parquet")
    rest = rest[rest["match_id"] == mid]
    meta = json.load(open(paths.raw_match(mid) / f"{mid}_match.json"))
    builder = FrameBuilder(frames, pd.read_parquet(paths.processed / "player_profile.parquet"), float(meta["pitch_length"]), float(meta["pitch_width"]))
    out = compute_space_instants(builder, frames, rest, XThreat.load(paths.processed / "xt_surface.npy"), *coef, runs=off_ball_runs(paths, mid), limit=limit)
    out = add_batch(out)
    if limit is None:
        folder = paths.processed / "instants3b_parts"
        folder.mkdir(exist_ok=True)
        temporary = folder / f"{mid}.tmp"
        out.to_parquet(temporary, index=False)
        os.replace(temporary, folder / f"{mid}.parquet")  # the file only exists if the match was completed
    counts = {"instants": len(out), "rest": int(out["is_rest"].sum()), "choice": int(out["in_choice"].sum()), "runs": int(out["is_obr"].sum())}
    return mid, {**counts, "k": coef[0], "m": coef[1], "seconds": time.time() - start, "cpu_seconds": time.process_time() - cpu}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--matches", type=int, nargs="*", default=list(MATCH_IDS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    paths = Paths()
    start = time.time()
    folder = paths.processed / "instants3b_parts"
    with ProcessPoolExecutor(args.workers) as ex:
        sums = dict(ex.map(sums_worker, [(str(paths.root), m) for m in MATCH_IDS]))
        coef = {m: damping_for(sums, m) for m in MATCH_IDS}
        print(f"damping in {time.time() - start:.0f} s: k {min(c[0] for c in coef.values()):.3f}-{max(c[0] for c in coef.values()):.3f} s", flush=True)
        todo = [m for m in args.matches if not (args.resume and (folder / f"{m}.parquet").exists())]
        stats = {}
        for mid, s in ex.map(worker, [(str(paths.root), m, coef[m], args.limit) for m in todo]):
            stats[mid] = s
            print(f"{mid}: {s['instants']} instants in {s['seconds']:.0f} s ({time.time() - start:.0f} s in total)", flush=True)
    if args.limit is not None:
        total = sum(s["instants"] for s in stats.values())
        print(f"trial run: {total} instants, {1000 * sum(s['seconds'] for s in stats.values()) / max(total, 1):.1f} ms per instant and process")
        return
    if set(args.matches) != set(MATCH_IDS):
        return
    table = pd.concat([pd.read_parquet(folder / f"{m}.parquet") for m in MATCH_IDS], ignore_index=True)
    table["batch"] = table["batch"].astype("category")
    table.to_parquet(paths.processed / "decision_instants_3b.parquet", index=False, compression="zstd")
    wall = time.time() - start
    run = {"wall_seconds": wall, "cpu_seconds": sum(s["cpu_seconds"] for s in stats.values()), "workers": args.workers,
           "computed_now": len(stats), "matches": {str(k): v for k, v in stats.items()}, "damping": {str(m): list(c) for m, c in coef.items()}}
    (paths.processed / "decision_instants_3b_run.json").write_text(json.dumps(run, indent=1))
    print(f"decision_instants_3b.parquet: {len(table):,} instants in {wall / 60:.1f} min")


if __name__ == "__main__":
    main()

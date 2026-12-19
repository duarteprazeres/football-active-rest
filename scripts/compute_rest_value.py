"""Rest value (VR) over the 20 matches. data/processed -> factor_reference.parquet, rest_value.parquet and a markdown summary.

Steps (each one parallel by match, one process per match):
  0. reference positions by role (all matches) -> reference_positions.parquet;
  1. frozen factor reference: factors of ALL players (still or moving) in one frame every
     REF_SAMPLE_STEP -> quantiles per (factor, position, moment) and standard deviation per (family, position, moment) -> factor_reference.parquet;
  2. factors of the rest frames (at 2 fps, conf >= 0.5 in the frame itself, inside a rest period from the pre-processing);
  3. z-scores, families and VR -> rest_value.parquet, plus the markdown summary in docs/results/.
Models used if they exist (otherwise the default values): xt_surface.npy, pass_model.json (scripts/fit_pass_model.py).
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from football_active_rest.config import KNOTS_MAX, MATCH_IDS, REF_SAMPLE_STEP, SUSPENDED_FACTORS, Paths
from football_active_rest.factors import FACTORS
from football_active_rest.gate import rest_level_value
from football_active_rest.geometry import FrameBuilder
from football_active_rest.inference import bootstrap_mean_by_match
from football_active_rest.loss import LossModel
from football_active_rest.passing import PassModel, XThreat
from football_active_rest.provenance import add_batch, result_header
from football_active_rest.reference import FactorReference, ReferencePositions, norm_group
from football_active_rest.rest_value import compute_raw, fit_reference, reference_targets, rest_targets, score


def _row_groups(pf: pq.ParquetFile) -> dict[int, int]:
    return {int(pf.read_row_group(i, columns=["match_id"]).column(0)[0].as_py()): i for i in range(pf.num_row_groups)}


def _models(paths: Paths):
    xt_path, pm_path, ref_path = paths.processed / "xt_surface.npy", paths.processed / "pass_model.json", paths.processed / "reference_positions.parquet"
    xt = XThreat.load(xt_path) if xt_path.exists() else XThreat()
    model = PassModel.load(pm_path) if pm_path.exists() else PassModel()
    ref = ReferencePositions.from_frame(pd.read_parquet(ref_path)) if ref_path.exists() else None
    loss_path = paths.processed / "loss_model.json"
    return xt, model, ref, (LossModel.load(loss_path) if loss_path.exists() else None)


def _builder(paths: Paths, mid: int, frames: pd.DataFrame) -> FrameBuilder:
    meta = json.load(open(paths.raw_match(mid) / f"{mid}_match.json"))
    profiles = pd.read_parquet(paths.processed / "player_profile.parquet")
    return FrameBuilder(frames, profiles, float(meta["pitch_length"]), float(meta["pitch_width"]))


def worker_reference(args):
    root, mid, step = args
    paths = Paths(Path(root))
    pf = pq.ParquetFile(paths.processed / "frames.parquet")
    frames = pf.read_row_group(_row_groups(pf)[mid]).to_pandas()
    xt, model, ref, loss = _models(paths)
    raw = compute_raw(_builder(paths, mid, frames), reference_targets(frames, step), xt, model, ref, loss_model=loss)
    raw.insert(0, "match_id", mid)
    return mid, add_batch(raw), len(raw), raw.attrs["errors"]


def worker_rest(args):
    root, mid = args
    paths = Paths(Path(root))
    pf = pq.ParquetFile(paths.processed / "frames.parquet")
    frames = pf.read_row_group(_row_groups(pf)[mid]).to_pandas()
    rest = pd.read_parquet(paths.processed / "rest_periods.parquet")
    rest = rest[rest["match_id"] == mid]
    xt, model, ref, loss = _models(paths)
    targets = rest_targets(frames, rest)
    raw = compute_raw(_builder(paths, mid, frames), targets, xt, model, ref, loss_model=loss)
    raw.insert(0, "match_id", mid)
    on_ball = add_batch(targets.attrs["on_ball"].assign(match_id=mid))
    return mid, add_batch(raw), raw.attrs["errors"], on_ball


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--matches", type=int, nargs="*", default=list(MATCH_IDS))
    ap.add_argument("--ref-step", type=int, default=REF_SAMPLE_STEP)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", default="", help="suffix of the output files (for partial runs)")
    ap.add_argument("--rescore", action="store_true", help="redoes only the reference and the score from the raw values already computed (without recomputing factors)")
    args = ap.parse_args()
    paths = Paths()
    root = str(paths.root)
    t0 = time.time()

    if args.rescore:  # normalisation and score only: uses the saved sample and raw values
        reference = fit_reference(pd.read_parquet(paths.processed / f"factor_sample{args.tag}.parquet"))
        reference.save(paths.processed / f"factor_reference{args.tag}.parquet")
        res = score(pd.read_parquet(paths.processed / f"rest_value{args.tag}.parquet"), reference)
        res.to_parquet(paths.processed / f"rest_value{args.tag}.parquet", index=False)
        write_summary(paths, res, reference, {}, args.tag, args.ref_step)
        print(f"[rescore] {len(reference.table)} cells; {len(res)} rows; median VR {res['VR'].median():.3f}")
        return

    # 0. reference positions by role
    pf = pq.ParquetFile(paths.processed / "frames.parquet")
    groups = _row_groups(pf)
    cols = ["team", "role", "x", "y", "ball_x", "ball_y", "moment"]
    parts = [pf.read_row_group(groups[m], columns=cols).to_pandas() for m in args.matches]
    refpos = ReferencePositions.fit(pd.concat(parts, ignore_index=True))
    refpos.to_frame().to_parquet(paths.processed / f"reference_positions{args.tag}.parquet", index=False)
    del parts
    print(f"[0] reference positions: {len(refpos.table)} cells, {len(refpos.fallback_role)} roles ({time.time() - t0:.0f}s)", flush=True)
    if args.tag:  # the worker functions read the file without a suffix
        refpos.to_frame().to_parquet(paths.processed / "reference_positions.parquet", index=False)

    # 1. frozen factor reference
    errors: dict[str, int] = {}
    samples, n_ref = [], 0
    with ProcessPoolExecutor(args.workers) as ex:
        for mid, sample, n, err in ex.map(worker_reference, [(root, m, args.ref_step) for m in args.matches]):
            samples.append(sample)
            n_ref += n
            for k, v in err.items():
                errors[k] = errors.get(k, 0) + v
            print(f"[1] {mid}: {n} player-frames in the sample ({time.time() - t0:.0f}s)", flush=True)
    sample_all = pd.concat(samples, ignore_index=True)
    sample_all.to_parquet(paths.processed / f"factor_sample{args.tag}.parquet", index=False)  # allows --rescore and auditing
    reference = fit_reference(sample_all)
    reference.save(paths.processed / f"factor_reference{args.tag}.parquet")
    print(f"[1] reference: {len(reference.table)} cells (factors and families x group x moment) from {n_ref} player-frames", flush=True)

    # 2. factors of the rests
    raws, held = [], []
    with ProcessPoolExecutor(args.workers) as ex:
        for mid, raw, err, on_ball in ex.map(worker_rest, [(root, m) for m in args.matches]):
            raws.append(raw)
            held.append(on_ball)
            for k, v in err.items():
                errors[k] = errors.get(k, 0) + v
            print(f"[2] {mid}: {len(raw)} rests scored ({time.time() - t0:.0f}s)", flush=True)
    raw = pd.concat(raws, ignore_index=True)
    pd.concat(held, ignore_index=True).to_parquet(paths.processed / f"rest_on_ball{args.tag}.parquet", index=False)  # outside the VR

    # 3. score
    res = score(raw, reference)
    res.to_parquet(paths.processed / f"rest_value{args.tag}.parquet", index=False)
    write_summary(paths, res, reference, errors, args.tag, args.ref_step)
    print(f"[3] rest_value{args.tag}.parquet: {len(res)} rows; median VR {res['VR'].median():.3f} ({time.time() - t0:.0f}s)", flush=True)


def write_summary(paths: Paths, res: pd.DataFrame, reference: FactorReference, errors: dict, tag: str, ref_step: int = REF_SAMPLE_STEP) -> None:
    md = ["# Rest-value summary (generated by `scripts/compute_rest_value.py`)\n"]
    md.append(result_header({"ref_step": ref_step, "knots": KNOTS_MAX, "suspended": ",".join(SUSPENDED_FACTORS), "bootstrap": 2000}, paths.root))
    md.append(f"{res['match_id'].nunique()} matches, {len(res):,} rest player-frames (2 fps, conf >= 0.5). Reference: {len(reference.table)} cells.\n")
    md.append(f"Factor errors (counted, never silent): {errors or 'none'}.\n")
    held_path = paths.processed / f"rest_on_ball{tag}.parquet"
    if held_path.exists():
        held = pd.read_parquet(held_path)
        total = pd.concat([res[["moment", "position_group"]].assign(on_ball=False), held[["moment", "position_group"]].assign(on_ball=True)])
        md.append("## Rest frames with the ball (`on_ball`): outside the VR, the opportunity cost and the position x moment analysis\n")
        md.append(f"{len(held):,} player-frames (2 fps). Count by position x moment:\n")
        md.append(pd.crosstab(held["position_group"], held["moment"]).to_markdown() + "\n")
        share = total.pivot_table(index="position_group", columns="moment", values="on_ball", aggfunc="mean")
        md.append("Fraction of rest frames in which the player had the ball (ball-in-possession moments only):\n")
        md.append(share[[c for c in ("off_org", "off_trans") if c in share]].round(3).to_markdown() + "\n")
    md.append("## Scored rests by position x moment (number of player-frames)\n")
    md.append(pd.crosstab(res["position_group"], res["moment"]).to_markdown() + "\n")
    rests = rest_level_value(pd.read_parquet(paths.processed / "rest_periods.parquet"), res)
    rests = rests[rests["match_id"].isin(res["match_id"].unique())]
    md.append(
        "## VR per REST, position x moment at onset: mean [95% CI, match bootstrap]\n\n"
        f"{len(rests):,} rests with VR. The VR of a rest is the mean of its frames in the moment in which it started.\n"
    )
    for name, subset in (("all", rests), ("batch A", rests[rests["batch"] == "A"]), ("batch B", rests[rests["batch"] == "B"])):
        cells = {}
        for (group, moment), cell in subset.groupby(["position_group", "moment_onset"], observed=True):
            mean, low, high = bootstrap_mean_by_match(cell["vr"], cell["match_id"])
            cells.setdefault(moment, {})[group] = f"{mean:+.3f} [{low:+.3f}; {high:+.3f}] (n={len(cell)})"
        md.append(f"### {name}\n")
        md.append(pd.DataFrame(cells).sort_index().to_markdown() + "\n")
    md.append("## Fraction of rests with VR < 0\n")
    md.append(rests.assign(neg=rests["vr"] < 0).pivot_table(index="position_group", columns="moment_onset", values="neg", aggfunc="mean", observed=True).round(3).to_markdown() + "\n")
    if "p_loss_default" in res:
        off = res[res["moment"].isin(["off_org", "off_trans"])]
        md.append(f"Default `p_loss` in {off['p_loss_default'].mean() * 100:.3f}% of the offensive frames; mean `p_loss` {off['p_loss'].mean():.3f}.\n")
    rows = []
    for f in FACTORS:
        sel = res[res["moment"] == f.moment]
        if len(sel) == 0 or f"w__{f.name}" not in res:
            continue
        w = sel[f"w__{f.name}"]
        z = sel.get(f"z__{f.name}")
        rows.append({"factor": f.name, "moment": f.moment, "family": f.family, "n": len(sel), "applicable": float((w > 0).mean()),
                     "z_mean": float(z[w > 0].mean()) if z is not None and (w > 0).any() else np.nan, "z_nan": float(z[w > 0].isna().mean()) if z is not None and (w > 0).any() else np.nan})  # fmt: skip
    md.append("## Applicability and mean z per factor (over the rests; z_nan only counts where the factor applies)\n")
    md.append(pd.DataFrame(rows).round(3).to_markdown(index=False) + "\n")
    z_cols = [f"z__{f.name}" for f in FACTORS if f"z__{f.name}" in res]
    corr_rows = []
    for moment in ("off_org", "def_org", "def_trans", "off_trans"):
        cols = [f"z__{f.name}" for f in FACTORS if f.moment == moment and f"z__{f.name}" in res]
        sub = res.loc[res["moment"] == moment, cols].dropna(axis=1, how="all")
        if sub.shape[1] < 2 or len(sub) < 50:
            continue
        c = sub.corr()
        for i, a in enumerate(c.columns):
            for b in c.columns[i + 1 :]:
                if abs(c.loc[a, b]) > 0.7:
                    corr_rows.append({"moment": moment, "a": a[3:], "b": b[3:], "corr": round(float(c.loc[a, b]), 3)})
    md.append("## Factor pairs with |correlation| > 0.7 (merge candidates)\n")
    md.append((pd.DataFrame(corr_rows).to_markdown(index=False) if corr_rows else "None.") + "\n")
    (paths.root / "docs" / "results" / f"phase2_summary{tag}.md").write_text("\n".join(md))


if __name__ == "__main__":
    main()

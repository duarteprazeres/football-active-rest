"""Phase 5, Block P: runs P1-P5 on matches 1925299 and 1996435 and writes `docs/results/phase5_pose.md`.

NOTE: needs the pose zips (`scripts/download_pose.py`, only with the owner's go-ahead). Without them, it exits with a clear message.
Outputs: `data/processed/phase5/pose_*.parquet` and the report (the part after the final marker is manual and is not regenerated).
Time (estimate, not measured): reading each zip (3.3 GB of JSON) a few minutes; P2-P5 and the bootstraps, a few minutes.
Usage: `PYTHONPATH=src:scripts .venv/bin/python scripts/run_pose.py [--reload] [--boot 2000]`
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from football_active_rest import pose
from football_active_rest.config import Paths
from football_active_rest.gate import rest_level_value
from football_active_rest.provenance import result_header
from football_active_rest.space_causal import causal_frames
from football_active_rest.space_d27 import select_estimator

MANUAL_MARKER = "<!-- end of the generated part: the text below is manual and the script does not touch it -->"
FRAME_COLUMNS = ["match_id", "frame", "period", "player_id", "x", "y", "is_detected", "role", "team", "position_group", "moment"]


def md_table(df: pd.DataFrame, digits: int = 2) -> str:
    if df.empty:
        return "(no rows)\n"
    cell = lambda v: f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v)  # noqa: E731
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def write_report(path: Path, generated: str) -> None:
    manual = ""
    if path.exists() and MANUAL_MARKER in (old := path.read_text(encoding="utf-8")):
        manual = old.split(MANUAL_MARKER, 1)[1]
    path.write_text(generated.rstrip("\n") + "\n\n" + MANUAL_MARKER + (manual if manual else "\n"), encoding="utf-8")


def need_data(paths: Paths) -> None:
    missing = []
    for mid in pose.POSE_MATCHES:
        try:
            pose.verify_pose_file(paths, mid)
        except FileNotFoundError as error:
            missing.append(str(error))
    if missing:
        raise SystemExit("No pose data, Block P does not run.\n" + "\n".join(missing))


# WHAT IT DOES: tracking of a match with the speed and confidence using only the past (estimator chosen on the other 19 matches).
def causal_tracking(paths: Paths, mid: int) -> pd.DataFrame:
    frames = pd.read_parquet(paths.processed / "frames.parquet", filters=[("match_id", "==", mid)], columns=FRAME_COLUMNS)
    info = json.loads((paths.processed / "d27" / "prep.json").read_text())
    window, order = select_estimator({n: {int(m): s for m, s in by.items()} for n, by in info["estimators"].items()}, mid)
    out = causal_frames(frames, window, order)
    out["speed_kmh"] = out["speed"] * 3.6
    out["detected"] = out["is_detected"].astype(bool)
    out.attrs["estimator"] = (window, order)
    return out


def load_rests(paths: Paths) -> pd.DataFrame:
    rests = pd.read_parquet(paths.processed / "rest_periods.parquet")
    rests = rests[rests["match_id"].isin(pose.POSE_MATCHES)].copy()
    rests["team"] = rests["team"].astype(str)
    klass = pd.read_parquet(paths.processed / "d27" / "rests.parquet", columns=["match_id", "player_id", "period", "rest_start", "class", "inconclusive"])
    klass = klass.rename(columns={"rest_start": "start"}).astype({"match_id": "int64", "player_id": "int64", "period": "int64", "start": "int64"})
    rests = rests.astype({"match_id": "int64", "player_id": "int64", "period": "int64", "start": "int64", "end": "int64"})
    rests = rests.merge(klass, on=["match_id", "player_id", "period", "start"], how="left")
    scored = pd.read_parquet(paths.processed / "rest_value.parquet", columns=["match_id", "player_id", "frame", "moment", "VR"])
    scored = scored[scored["match_id"].isin(pose.POSE_MATCHES)]
    vr = rest_level_value(rests, scored)[["match_id", "player_id", "start", "vr", "n_scored"]]
    return rests.merge(vr, on=["match_id", "player_id", "start"], how="left")


# WHAT IT DOES: pose table of a match (from the cache or read from the zip) with outfield players only, and the reading counts (frames read
#   and dropped for having no period; kept in a file next to the cache so the report can give them even when the cache is used).
def pose_for(paths: Paths, mid: int, trk: pd.DataFrame, reload: bool, meta: dict) -> tuple[pd.DataFrame, dict]:
    cache = paths.processed / "phase5" / f"pose_frames_{mid}.parquet"
    counts_file = cache.with_name(f"pose_load_{mid}.json")
    pose.verify_pose_file(paths, mid)  # the SHA-256 is always checked, even with the cache
    if cache.exists() and not reload:
        table = pd.read_parquet(cache)
        counts = json.loads(counts_file.read_text()) if counts_file.exists() else {}
    else:
        counts = {}
        table = pose.load_match_pose(paths, mid, pose.attack_signs(meta["home_team_side"]), stats=counts)
        cache.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(cache, index=False)
        counts_file.write_text(json.dumps(counts, indent=1) + "\n")
    outfield = set(trk.loc[trk["position_group"].notna(), "player_id"].unique())
    return table[table["player_id"].isin(outfield)].reset_index(drop=True), counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reload", action="store_true", help="re-reads the zips even with the cache in data/processed/phase5")
    ap.add_argument("--boot", type=int, default=2000, help="replicates of the player bootstraps (common rule: 2000)")
    args = ap.parse_args()
    paths = Paths()
    need_data(paths)
    out_dir = paths.processed / "phase5"
    out_dir.mkdir(parents=True, exist_ok=True)

    rests = load_rests(paths)
    pose_all, trk_all, lengths, estimators, shifts, loads = [], {}, {}, {}, {}, {}
    for mid in pose.POSE_MATCHES:
        meta = json.loads((paths.raw_match(mid) / f"{mid}_match.json").read_text())
        trk = causal_tracking(paths, mid)
        table, loads[mid] = pose_for(paths, mid, trk, args.reload, meta)
        shifts[mid] = pose.check_alignment(table, trk)  # if it fails (AlignmentError): the block stops and the owner decides
        pose_all.append(table)
        trk_all[mid], lengths[mid], estimators[mid] = trk, float(meta["pitch_length"]), trk.attrs["estimator"]
    trk = pd.concat(trk_all.values(), ignore_index=True)
    poses = pd.concat(pose_all, ignore_index=True)

    # ---- P1: loader summary ----
    p1 = poses.groupby("match_id").agg(
        player_frames=("frame", "size"), torso_ok=("torso_source", lambda s: float((s > 0).mean())), shoulders=("torso_source", lambda s: float((s == 1).mean())),
        flipped=("flipped", "mean"), hip_diff_median=("hip_diff_deg", "median"), hip_diff_p90=("hip_diff_deg", lambda s: float(s.quantile(0.9))),
        err_torso_median_cm=("err_torso_cm", "median"), head_ok=("head_rel_deg", lambda s: float(s.notna().mean())),
    ).reset_index()  # fmt: skip
    p1["alignment_median_m"] = p1["match_id"].map(shifts)
    reading = pd.DataFrame(
        [{"match_id": m, "frames_read": c.get("frames_read"), "no_period_dropped": c.get("frames_no_period"), "of_which_with_players": c.get("frames_no_period_with_players")} for m, c in loads.items()]
    )

    # ---- P2 ----
    aligned = pose.link_tracking(poses, trk, ["x", "y", "team", "position_group", "moment", "vx", "vy", "speed"], aligned_only=True)
    p2 = pose.in_rests(aligned, rests)
    p2 = p2[p2["torso_deg"].notna() & p2["ball_x"].notna() & p2["trk_vx"].notna()]
    p2 = pd.concat([pose.p2_inputs(p2[p2["match_id"] == m], lengths[m]) for m in pose.POSE_MATCHES], ignore_index=True)
    summary = pose.p2_summary(p2)
    median = float(summary["global"]["median_deg"].iloc[0])
    rule = pose.p2_rule(median)
    model = pose.leave_game_out(p2) if rule == "model" else None
    if model is not None:
        w_all = pose.fit_circular_model(p2["torso_deg"], p2["ball_deg"], p2["goal_deg"], p2["trk_vx"], p2["trk_vy"])
        model["weights_2_matches"] = [float(v) for v in w_all]
        model["median_error_2_matches_deg"] = float(
            np.median(pose.angle_error_deg(p2["torso_deg"], pose.predict_circular(w_all, p2["ball_deg"], p2["goal_deg"], p2["trk_vx"], p2["trk_vy"])))
        )
    p2.to_parquet(out_dir / "pose_p2_frames.parquet", index=False)

    # ---- P3 ----
    linked = pose.link_tracking(poses, trk, ["speed_kmh", "detected"])
    windows = pose.flight_windows(linked)
    player = windows["player_id"].to_numpy(np.int64)  # resamples by player (player_id), not by player-match
    p50, low, high, n_boot = pose.point50_bootstrap(windows["v_kmh"], windows["flight"], player, n_boot=args.boot)
    classes = pose.speed_classes(windows)
    windows.to_parquet(out_dir / "pose_p3_windows.parquet", index=False)

    # ---- P4 ----
    steps = pose.step_frames(linked)
    step_windows = pose.rest_step_windows(steps, rests)
    step_windows = step_windows.merge(rests[["match_id", "player_id", "start", "class"]].rename(columns={"start": "rest_start"}), on=["match_id", "player_id", "rest_start"], how="left")
    step_windows.to_parquet(out_dir / "pose_p4_windows.parquet", index=False)

    # ---- P5 ----
    rates = pose.rest_rotation_rates(poses, rests).merge(rests[["match_id", "player_id", "start", "class", "vr"]], on=["match_id", "player_id", "start"], how="left")
    rates.to_parquet(out_dir / "pose_p5_rests.parquet", index=False)
    who = rates["player_id"].to_numpy(np.int64)
    rho_vr = pose.spearman_bootstrap(rates["rate_10s"], rates["vr"], who, n_boot=args.boot)
    reposition = (rates["class"] == "reposition").astype(float).where(rates["class"].notna())
    rho_class = pose.spearman_bootstrap(rates["rate_10s"], reposition, who, n_boot=args.boot)

    # ---- report ----
    params = {"seed": pose.SEED, "boot": args.boot, "p90_max_cm": pose.P90_MAX_CM, "flight_margin_m": pose.FLIGHT_MARGIN_M, "window_P3_frames": pose.WINDOW_FRAMES}
    versions = f"python {sys.version.split()[0]}, numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__}"
    zero = float((step_windows["steps"] == 0).mean()) if len(step_windows) else float("nan")
    text = [
        "# Phase 5, Block P: 3D pose\n",
        result_header(params) + f"Versions: {versions}. Causal speed estimator per match: {estimators}.\n",
        "Two matches (1925299, 1996435), four teams, batch B; only detected players, hence rests close to the camera. It serves to calibrate and describe; nothing is generalised. The rules are the pre-registered ones for Block P.\n",
        "## P1: loader\n",
        md_table(p1, 3),
        f"Alignment: median pose-tracking distance on the even frames (limit {pose.ALIGNMENT_MAX_MEDIAN_M} m for the block to continue).\n",
        "Reading: frames with `period: null` (before the first whistle and at half-time; no players) are not play and are dropped; count per match (empty = read from a cache that predates the count):\n",
        md_table(reading, 0),
        "## P2: torso orientation against «facing the ball»\n",
        f"Rest frames (even, with pose, torso and ball valid): {len(p2)}. **Global median error: {median:.1f}°**. Pre-registered rule: {rule}.\n",
        md_table(summary["global"], 2),
        "By match\n",
        md_table(summary["match"], 2),
        "By position (descriptive)\n",
        md_table(summary["position"], 2),
        "By moment (descriptive)\n",
        md_table(summary["moment"], 2),
        "By distance to the ball, in metres (descriptive)\n",
        md_table(summary["distance"], 2),
        {
            "proxy": "**Consequence:** the «facing the ball» proxy re-enters (B1 and the orientation weight of B2 may return). Any change to the frozen VR requires a new pre-registered entry and a decision of the project owner.\n",
            "model": "**Consequence:** the circular model (ball, goal, velocity) is fitted on one match and tested on the other.\n",
            "b1_out": "**Consequence:** B1 is dropped for good and B2 stays at 360°. Any change to the frozen VR requires a new pre-registered entry and a decision of the project owner.\n",
        }.get(rule, "Indeterminate.\n"),
        "" if model is None else "Circular model, leave-one-match-out validation (median error on the test match; accepted if ≤ 30° in both directions):\n\n"
        + md_table(pd.DataFrame([{"fit": d["fit"], "test": d["test"], "median_error_deg": d["median_error_deg"]} for d in model["directions"]]), 1)
        + f"\nAccepted: **{model['accepted']}** ({'applies to the 20 matches, with a new pre-registered entry' if model['accepted'] else 'B1 is dropped'}). Weights (ball, goal, velocity) on the 2 matches: {np.round(model['weights_2_matches'], 3).tolist()}; median error with those weights: {model['median_error_2_matches_deg']:.1f}°.\n",
        "## P3: does the 6 km/h threshold separate walking from running?\n",
        f"Complete 0.4 s windows: {len(windows)} ({int(windows['flight'].sum())} with a flight phase), {windows[['match_id', 'player_id']].drop_duplicates().shape[0]} players.\n",
        f"**50% point: {p50:.2f} km/h** (95% CI by player bootstrap: {low:.2f} to {high:.2f}; {n_boot} valid replicates). Pre-registered rule: "
        + {"keep_6": "between 5 and 7 km/h, 6 is kept.", "owner_decides": "outside 5-7 km/h: **the project owner decides** whether the threshold changes; the earlier stages are not repeated without that decision.", "undetermined": "indeterminate."}[pose.p3_rule(p50)] + "\n",
        "Flight probability per 0.5 km/h class\n",
        md_table(classes, 3),
        "## P4: standing against walking (descriptive)\n",
        f"Complete 1 s rest windows: {len(step_windows)}. **Fraction with no step: {zero:.3f}**.\n",
        md_table(step_windows.groupby("class", dropna=False)["steps"].agg(n="size", no_steps=lambda s: float((s == 0).mean()), mean_steps="mean").reset_index(), 3),
        "## P5: visual scanning (H7, descriptive only)\n",
        f"Rests with the head observed ≥ {pose.MIN_OBSERVED_S:.0f} s: {len(rates)}. Median rate: {rates['rate_10s'].median():.2f} rotations > 45° per 10 s.\n",
        f"Spearman rate vs VR: {rho_vr[0]:.3f} (95% CI {rho_vr[1]:.3f} to {rho_vr[2]:.3f}; n = {rho_vr[3]}). Spearman rate vs class (reposition = 1): {rho_class[0]:.3f} (95% CI {rho_class[1]:.3f} to {rho_class[2]:.3f}; n = {rho_class[3]}).\n",
        md_table(rates.groupby("class", dropna=False)["rate_10s"].agg(n="size", mean="mean", median="median").reset_index(), 3),
        "Caveat: the rate uses the time of the rest itself and the VR is that of the rest; no conclusions are drawn.\n",
    ]
    write_report(paths.root / "docs" / "results" / "phase5_pose.md", "\n".join(text))
    print(f"P2 median {median:.1f}° ({rule}); P3 50% point {p50:.2f} km/h ({pose.p3_rule(p50)}); P4 no steps {zero:.3f}; P5 n={len(rates)}")


if __name__ == "__main__":
    main()

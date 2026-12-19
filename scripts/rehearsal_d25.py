"""TRIAL: defensive value with the ball transition and step-by-step causal replanning, on match 1874553 ->
data/processed/d25/ (results) and a markdown report in docs/results/ (written by d25_report.py).

Stages: `prep` (causal estimator, damping and ball transition from the other matches), `h5b` (fixed value and causal
choice test), `fixed` (fixed 3 s trajectories evaluated in the real world) and `mpc` (step-by-step replanning).
The definitions and the reading rule were written down before computing. It does not recompute the 20 matches.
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

from compute_space_instants import load_frames  # noqa: E402
from football_active_rest.config import MATCH_IDS, Paths  # noqa: E402
from football_active_rest.energy import path_energy  # noqa: E402
from football_active_rest.geometry import FrameBuilder  # noqa: E402
from football_active_rest.passing import XThreat  # noqa: E402
from football_active_rest.simulate import WALK, action_set, observed_action  # noqa: E402
from football_active_rest.space_causal import (  # noqa: E402
    BallTransition,
    ball_pairs,
    causal_estimators,
    causal_frames,
    causal_velocity,
    projection_error,
    projection_sums,
    select_transition,
)
from football_active_rest.space_mpc import MPCConfig, RealWorld, marker_at, replan  # noqa: E402
from football_active_rest.space_value import N_ACTIONS, SpaceWorld, ThreatGrid, candidate_paths, damping_for, damping_sums, factual_path, permitted_actions  # noqa: E402

TARGET = 1874553
HORIZONS = (1.0, 1.3, 3.0)
YARD_LAG = 1.3
KINDS = action_set()[0]
WALK_COLS, RUN_COLS = np.flatnonzero(KINDS <= WALK), np.flatnonzero(KINDS > WALK)
KEYS = ["match_id", "player_id", "period", "frame"]
VARIANTS = (  # name, state, horizon, mode
    ("line centred h=3", "stored", 3.0, "attackers"),
    ("line causal h=1", "causal", 1.0, "attackers"), ("ball h=1", "causal", 1.0, "ball"), ("T only h=1", "causal", 1.0, "ball_t"), ("n0 only h=1", "causal", 1.0, "ball_n"),
    ("line causal h=3", "causal", 3.0, "attackers"), ("ball h=3", "causal", 3.0, "ball"), ("T only h=3", "causal", 3.0, "ball_t"), ("n0 only h=3", "causal", 3.0, "ball_n"),
)  # fmt: skip
CONFIGS = {"main": MPCConfig(0.2, 0.3), "step 0.1 s": MPCConfig(0.1, 0.3), "step 0.3 s": MPCConfig(0.3, 0.3), "lag 0": MPCConfig(0.2, 0.0)}


def folder(paths: Paths) -> Path:
    out = paths.processed / "d25"
    out.mkdir(exist_ok=True)
    return out


# --- preparation -----------------------------------------------------------------------------------------------------------


def estimator_worker(args):
    root, mid = args
    f = load_frames(Paths(Path(root)), mid, ["frame", "period", "player_id", "role", "team", "x", "y", "vx", "vy", "is_detected", "ball_x", "ball_y", "ball_is_detected", "moment"])
    frames_h = int(round(YARD_LAG * 10))
    sums = {f"{w}_{o}": projection_sums(f, *causal_velocity(f, w, o), frames_h).tolist() for w, o in causal_estimators()}
    sums["centred (sees the future)"] = projection_sums(f, f["vx"].to_numpy(float), f["vy"].to_numpy(float), frames_h).tolist()
    pairs = {str(h): ball_pairs(f, int(round(h * 10))) for h in HORIZONS}
    return mid, sums, pairs


def damping_worker(args):
    root, mid, window, order = args
    f = load_frames(Paths(Path(root)), mid, ["frame", "period", "player_id", "role", "x", "y", "is_detected"])
    vx, vy = causal_velocity(f, window, order)
    f = f.assign(vx=vx, vy=vy, valid=np.hypot(vx, vy) <= 10.5)
    stored = load_frames(Paths(Path(root)), mid, ["frame", "period", "player_id", "role", "x", "y", "vx", "vy", "is_detected", "valid"])
    return mid, {str(h): [damping_sums(f, int(round(h * 10))), damping_sums(stored, int(round(h * 10)))] for h in HORIZONS}


def transition_worker(args):
    lag, pairs, cx, cy = args
    best, table = select_transition(pairs, cx, cy)
    return lag, best, table


def prep(paths: Paths, workers: int) -> None:
    start = time.time()
    out = folder(paths)
    root = str(paths.root)
    with ProcessPoolExecutor(workers) as ex:
        results = list(ex.map(estimator_worker, [(root, m) for m in MATCH_IDS]))
        names = list(results[0][1])
        total = {n: sum(np.array(s[n]) for m, s, _ in results if m != TARGET) for n in names}
        errors = {n: projection_error(total[n]) for n in names}
        window, order = (int(x) for x in min((n for n in names if "_" in n), key=errors.get).split("_"))
        print(f"causal estimator: window {window}, order {order} ({time.time() - start:.0f} s)", flush=True)
        damping = dict(ex.map(damping_worker, [(root, m, window, order) for m in MATCH_IDS]))
        print(f"damping ({time.time() - start:.0f} s)", flush=True)
        pairs = {str(h): {m: p[str(h)] for m, _, p in results} for h in HORIZONS}
        np.savez_compressed(out / "ball_pairs.npz", **{f"{h}|{m}": v for h, by in pairs.items() for m, v in by.items()})
        grid = ThreatGrid(105.0, 68.0, XThreat.load(paths.processed / "xt_surface.npy"))
        chosen, tables = {}, {}
        for lag, best, table in ex.map(transition_worker, [(h, {m: v for m, v in by.items() if m != TARGET}, grid.cx, grid.cy) for h, by in pairs.items()]):
            chosen[lag], tables[lag] = list(best), table.to_dict(orient="records")
            print(f"transition L={lag} s: {best} ({time.time() - start:.0f} s)", flush=True)
    uniform = float(-np.log(len(grid.cx)))
    (out / "prep.json").write_text(json.dumps({
        "window": window, "order": order, "errors": errors, "damping": {str(m): d for m, d in damping.items()}, "transition": chosen,
        "transition_tables": tables, "uniform_loglik": uniform, "pairs": {h: int(sum(len(v) for m, v in by.items() if m != TARGET)) for h, by in pairs.items()},
        "seconds": time.time() - start,
    }))  # fmt: skip


# WHAT IT IS: everything a match needs, with what is estimated taken from the OTHER matches.
class Match:
    def __init__(self, paths: Paths, mid: int):
        out = folder(paths)
        info = json.loads((out / "prep.json").read_text())
        self.mid, self.info = mid, info
        frames = load_frames(paths, mid)
        causal = causal_frames(frames, info["window"], info["order"])
        meta = json.load(open(paths.raw_match(mid) / f"{mid}_match.json"))
        profiles = pd.read_parquet(paths.processed / "player_profile.parquet")
        size = float(meta["pitch_length"]), float(meta["pitch_width"])
        self.builders = {"stored": FrameBuilder(frames, profiles, *size), "causal": FrameBuilder(causal, profiles, *size)}
        self.xt = XThreat.load(paths.processed / "xt_surface.npy")
        self.grid = ThreatGrid(*size, self.xt)
        self.damping, self.transition = {}, {}
        pairs = np.load(out / "ball_pairs.npz")
        for h in HORIZONS:
            for source, k in (("causal", 0), ("stored", 1)):
                self.damping[(source, h)] = damping_for({int(m): tuple(d[str(h)][k]) for m, d in info["damping"].items()}, mid)
            train = np.concatenate([pairs[f"{h}|{m}"] for m in MATCH_IDS if m != mid])
            self.transition[h] = BallTransition.fit(train, *info["transition"][str(h)][:2], info["transition"][str(h)][2])
        self.arrays = {}
        for source, table in (("stored", frames), ("causal", causal)):
            f = table.sort_values(["player_id", "period", "frame"], kind="stable").reset_index(drop=True)
            self.arrays[source] = {c: f[c].to_numpy(float) for c in ("x", "y", "vx", "vy", "speed", "conf")}
        f = frames.sort_values(["player_id", "period", "frame"], kind="stable").reset_index(drop=True)
        self.row_of = {key: r for r, key in enumerate(zip(f["player_id"].to_numpy(), f["period"].to_numpy(), f["frame"].to_numpy()))}
        self.real = RealWorld(self.builders["stored"], self.grid, self.transition[YARD_LAG])


_MATCH: Match | None = None


def init_match(root: str, mid: int) -> None:
    global _MATCH
    _MATCH = Match(Paths(Path(root)), mid)


def chunks(table: pd.DataFrame, parts: int = 64) -> list:
    ordered = table.sort_values(["frame", "team", "player_id"], kind="stable")
    return [ordered.iloc[a] for a in np.array_split(np.arange(len(ordered)), parts) if len(a)]


# --- H5b and fixed values ----------------------------------------------------------------------------------------------------


# WHAT IT DOES: for each defending instant and each variant, V of the 25 actions and of what the player did, and the features of the
#   choice test at the horizon of the variant.
def value_worker(table: pd.DataFrame) -> dict:
    c = _MATCH
    n = len(table)
    out = {name: {k: np.zeros((n, N_ACTIONS + 1), np.float32) for k in ("v", "e", "i", "x", "d")} | {"observed": np.zeros(n, int)} for name, *_ in VARIANTS}
    cache: dict = {}
    for r, item in enumerate(table.itertuples(index=False)):
        frame, team, pid, period = int(item.frame), str(item.team), int(item.player_id), int(item.period)
        sign = 1.0 if team == "home" else -1.0
        groups: dict = {}
        for name, source, h, mode in VARIANTS:
            if (source, h) not in groups:
                st = c.builders[source].state(frame, team)
                i = st.index_of(pid)
                kinds, pos, vel = candidate_paths(st, i, h)
                real_pos, real_vel, _ = factual_path(c.arrays[source], c.row_of[(pid, period, frame)], sign, int(round(h * 10)))
                observed = observed_action(pos[:, -1, 0], pos[:, -1, 1], real_pos[-1, 0], real_pos[-1, 1])
                end = np.concatenate([pos[:, -1], real_pos[-1:]])
                k, m = c.damping[(source, h)]
                drift = np.array([st.x[i], st.y[i]]) + k * np.nan_to_num([st.vx[i], st.vy[i]])
                features = {
                    "e": np.r_[path_energy(np.hypot(vel[..., 0], vel[..., 1]))[0], 0.0],
                    "i": np.hypot(end[:, 0] - drift[0], end[:, 1] - drift[1]),
                    "x": np.asarray(c.xt.value(-end[:, 0], -end[:, 1])),
                }
                groups[(source, h)] = (st, i, np.concatenate([pos, real_pos[None]]), np.concatenate([vel, real_vel[None]]), end, observed, features)
            st, i, pos, vel, end, observed, features = groups[(source, h)]
            key = (source, h, mode, frame, team)
            if key not in cache:
                if len(cache) > 200:
                    cache.clear()
                cache[key] = SpaceWorld(st, c.grid, *c.damping[(source, h)], defence=mode, transition=c.transition[h])
            world = cache[key]
            out[name]["v"][r] = world.evaluate(i, False, pos, vel)["v"]
            out[name]["d"][r] = world.line_drop(i, end[:, 0])
            for k, value in features.items():
                out[name][k][r] = value
            out[name]["observed"][r] = observed
    return {"index": table["row"].to_numpy(), "values": out}


def h5b(paths: Paths, workers: int) -> None:
    start = time.time()
    saved = defending(paths)
    with ProcessPoolExecutor(workers, initializer=init_match, initargs=(str(paths.root), TARGET)) as ex:
        parts = list(ex.map(value_worker, chunks(saved)))
    order = np.argsort(np.concatenate([p["index"] for p in parts]))
    arrays = {}
    for name, *_ in VARIANTS:
        for k in ("v", "e", "i", "x", "d", "observed"):
            arrays[f"{name}|{k}"] = np.concatenate([p["values"][name][k] for p in parts])[order]
    columns = [f"v{a}" for a in range(N_ACTIONS)]
    gap = float(np.abs(arrays["line centred h=3|v"][:, :N_ACTIONS] - saved[columns].to_numpy(float)).max())
    print(f"regression: the centred reference variant reproduces the stored V, maximum difference {gap:.2e}", flush=True)
    assert gap < 1e-2
    np.savez_compressed(folder(paths) / "values.npz", **arrays, regression=gap, seconds=time.time() - start)
    print(f"values in {time.time() - start:.0f} s", flush=True)


# WHAT IT DOES: the grid instants of the trial match, with the row number.
def instants(paths: Paths) -> pd.DataFrame:
    t = pd.read_parquet(paths.processed / "decision_instants_3b.parquet", filters=[("match_id", "=", TARGET)])
    t = t[t["grid"].astype(bool)].reset_index(drop=True)
    for column in ("moment", "team"):
        t[column] = t[column].astype(str)
    return t


def defending(paths: Paths) -> pd.DataFrame:
    t = instants(paths)
    t = t[t["moment"].str.startswith("def")].reset_index(drop=True)
    t["row"] = np.arange(len(t))
    return t


# --- fixed trajectories and MPC, evaluated in the real world -----------------------------------------------------------------------


# WHAT IT DOES: the measures of a 3 s path in the real world (the same for the fixed ghost, the MPC and what the player did).
def measure(c: Match, frame: int, team: str, pid: int, pos: np.ndarray, vel: np.ndarray, attacking: bool, marker=None) -> dict:
    along = c.real.along(frame, team, pid, pos, vel, attacking, marker=marker)
    stored = c.builders["stored"]
    now, later = stored.state(frame, team), stored.state(frame + 30, team)
    end = pos[-1]
    i = now.index_of(pid)
    others = later.pid != pid
    distance = np.hypot(later.x - end[0], later.y - end[1])
    goal = np.array([-now.length / 2, 0.0])
    ball = np.array([later.ball_x, later.ball_y])
    seg = goal - ball
    share = np.clip((end - ball) @ seg / max(seg @ seg, 1e-9), 0.0, 1.0)
    out = {
        "end_x": float(end[0]), "end_y": float(end[1]), "abs_y": abs(float(end[1])), "ball_dist": float(np.hypot(*(end - ball))),
        "corridor": float(np.hypot(*(end - ball - share * seg))), "foe_end": float(distance[~later.own].min()),
        "mate_end": float(distance[later.own & others].min()), "mate_min": float(np.nanmin(along["mate"])),
        "energy": float(path_energy(np.hypot(vel[:, 0], vel[:, 1]))[0]),
    }  # fmt: skip
    if attacking:
        real_limit = float(np.nanmax([np.sort(later.x[~later.own])[-2], later.ball_x, 0.0]))
        out["offside_end"] = max(float(end[0]) - real_limit, 0.0)
        out["offside_share"] = float(np.nanmean(along["offside"] > 0.5))
        out["off_end"], out["off_mean"] = float(along["off"][-1]), float(np.nanmean(along["off"]))
    else:
        world = SpaceWorld(now, c.grid, 0.0, 1.0)
        out["behind_end"] = float(world.real_drop(i, end[:1], later)[0])  # the reference definition: teammates at t + 3 s, ball at t
        out["behind_share"] = float(np.nanmean(along["behind"] > 0.5))
        for name in ("ball", "d22"):
            out[f"{name}_end"], out[f"{name}_mean"] = float(along[name][-1]), float(np.nanmean(along[name]))
    return out


def real_path(c: Match, frame: int, team: str, pid: int, period: int):
    pos, vel, _ = factual_path(c.arrays["stored"], c.row_of[(pid, period, frame)], 1.0 if team == "home" else -1.0)
    return pos, vel


def meta(item) -> dict:
    return {k: getattr(item, k) for k in ("frame", "period", "player_id", "team", "moment")}


# WHAT IT DOES: for each rest instant, the fixed 3 s paths of the two versions and what the player did.
#   `choices` carries the actions chosen per version (columns `d22_walk`, `d22_run`, `new_walk`, `new_run`).
def fixed_worker(table: pd.DataFrame) -> list:
    c = _MATCH
    rows = []
    for item in table.itertuples(index=False):
        frame, team, pid, period = int(item.frame), item.team, int(item.player_id), int(item.period)
        attacking = item.moment.startswith("off")
        factual = measure(c, frame, team, pid, *real_path(c, frame, team, pid, period), attacking)
        rows.append({**meta(item), "version": "what_it_did", "mode": "factual", **factual})
        for version, source in (("static line (current)", "stored"), ("static line, causal speeds", "causal")):
            st = c.builders[source].state(frame, team)
            i = st.index_of(pid)
            _, pos, vel = candidate_paths(st, i)
            marker = marker_at(SpaceWorld(st, c.grid, 0.0, 1.0), i) if attacking else None
            if attacking and source == "causal":  # attack does not change formula: only the speeds become causal
                value = SpaceWorld(st, c.grid, *c.damping[(source, 3.0)]).evaluate(i, True, pos, vel)["v"]
                real_pos, real_vel, _ = factual_path(c.arrays[source], c.row_of[(pid, period, frame)], 1.0 if team == "home" else -1.0)
                value_f = float(SpaceWorld(st, c.grid, *c.damping[(source, 3.0)]).evaluate(i, True, real_pos[None], real_vel[None])["v"][0])
                best = {"walk": int(WALK_COLS[value[WALK_COLS].argmax()]), "run": int(RUN_COLS[value[RUN_COLS].argmax()])}
                own = {"co_walk": float(value[best["walk"]] - value_f)}
            else:
                prefix = "d22" if source == "stored" else "new"
                best = {"walk": int(getattr(item, f"{prefix}_walk")), "run": int(getattr(item, f"{prefix}_run"))}
                own = {}
            for mode, action in best.items():
                rows.append({**meta(item), "version": version, "mode": mode, "action": action, **(own if mode == "walk" else {}), **measure(c, frame, team, pid, pos[action], vel[action], attacking, marker)})
    return rows


def mpc_worker(table: pd.DataFrame) -> list:
    c = _MATCH
    rows, factual = [], {}
    for item in table.itertuples(index=False):
        frame, team, pid, period = int(item.frame), item.team, int(item.player_id), int(item.period)
        attacking = item.moment.startswith("off")
        config = CONFIGS[item.config]
        start = time.perf_counter()
        defence = getattr(item, "defence", "ball")
        ghost = replan(c.builders["causal"], frame, team, pid, item.mode, attacking, c.damping[("causal", config.predict_s)], c.grid, c.transition[config.predict_s], config, defence=defence)
        planned = time.perf_counter()
        out = measure(c, frame, team, pid, ghost["pos"], ghost["vel"], attacking, ghost["marker"])
        base = factual.setdefault((frame, pid), measure(c, frame, team, pid, *real_path(c, frame, team, pid, period), attacking))
        rows.append({
            **meta(item), "config": item.config, "mode": item.mode, "is_rest": bool(item.is_rest), "in_choice": bool(item.in_choice), "factual_eligible": bool(item.factual_eligible),
            "ball_xt": float(item.ball_xt), "switches": int(np.sum(np.diff(ghost["actions"]) != 0)), "fallback": ghost["fallback"],
            "plan_s": planned - start, "eval_s": time.perf_counter() - planned, **out, **{f"fact_{k}": v for k, v in base.items()},
        })  # fmt: skip
    return rows


def mpc_tasks(paths: Paths) -> pd.DataFrame:
    t = instants(paths)
    rest = t["is_rest"].astype(bool)
    defence = t["moment"].str.startswith("def")
    jobs = [
        t[rest | (defence & t["in_choice"].astype(bool) & t["factual_eligible"].astype(bool))].assign(config="main", mode="walk"),
        t[rest].assign(config="main", mode="run"),
    ]
    for config in ("step 0.1 s", "step 0.3 s", "lag 0"):
        jobs += [t[rest & defence].assign(config=config, mode=mode) for mode in ("walk", "run")]
    keep = ["frame", "period", "player_id", "team", "moment", "is_rest", "in_choice", "factual_eligible", "ball_xt", "config", "mode"]
    return pd.concat(jobs, ignore_index=True)[keep]


def run_mpc(paths: Paths, workers: int) -> None:
    start = time.time()
    tasks = mpc_tasks(paths)
    print(f"{len(tasks):,} replanned paths to compute", flush=True)
    with ProcessPoolExecutor(workers, initializer=init_match, initargs=(str(paths.root), TARGET)) as ex:
        rows = []
        for k, part in enumerate(ex.map(mpc_worker, chunks(tasks, 160)), 1):
            rows += part
            if k % 32 == 0:
                print(f"{len(rows):,} in {time.time() - start:.0f} s", flush=True)
    pd.DataFrame(rows).to_parquet(folder(paths) / "mpc.parquet", index=False)
    (folder(paths) / "mpc_run.json").write_text(json.dumps({"wall_seconds": time.time() - start, "workers": workers, "paths": len(rows)}))
    print(f"MPC in {(time.time() - start) / 60:.1f} min", flush=True)


# WHAT IT DOES: the reference value + MPC arm (an addition to the trial), defending only.
def run_mpc_d22(paths: Paths, workers: int) -> None:
    start = time.time()
    tasks = mpc_tasks(paths)
    tasks = tasks[(tasks["config"] == "main") & tasks["moment"].str.startswith("def")].assign(defence="attackers")
    print(f"{len(tasks):,} reference value + MPC paths", flush=True)
    with ProcessPoolExecutor(workers, initializer=init_match, initargs=(str(paths.root), TARGET)) as ex:
        rows = [row for part in ex.map(mpc_worker, chunks(tasks, 64)) for row in part]
    pd.DataFrame(rows).to_parquet(folder(paths) / "mpc_d22.parquet", index=False)
    print(f"Reference value + MPC in {(time.time() - start) / 60:.1f} min", flush=True)


def run_fixed(paths: Paths, workers: int) -> None:
    from d25_report import fixed_choices

    start = time.time()
    table = fixed_choices(paths)
    with ProcessPoolExecutor(workers, initializer=init_match, initargs=(str(paths.root), TARGET)) as ex:
        rows = [r for part in ex.map(fixed_worker, chunks(table)) for r in part]
    pd.DataFrame(rows).to_parquet(folder(paths) / "fixed.parquet", index=False)
    print(f"fixed trajectories in {time.time() - start:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stages", nargs="*", default=["prep", "h5b", "fixed", "mpc"])
    args = ap.parse_args()
    paths = Paths()
    for stage in args.stages:
        print(f"=== {stage}", flush=True)
        {"prep": prep, "h5b": h5b, "fixed": run_fixed, "mpc": run_mpc, "mpc22": run_mpc_d22}[stage](paths, args.workers)


if __name__ == "__main__":
    main()

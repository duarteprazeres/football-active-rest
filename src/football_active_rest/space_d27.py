"""Phase 3b: the final configuration, computed at the instants of a match.

NOTE (the configuration): attack value with the static offside gate and defence value with the attacker-based rule; velocities from the past only; causal replanning with step
0.3 s, delay 0.3 s and prediction 1.0 s (`CONFIG`, equal to the default `MPCConfig()`). The causal estimator (W, degree) and the
damping (k, m) of each match come from the OTHER matches.

NOTE (the ruler): the ghost and what the player did are evaluated in the REAL world of each instant s in (t, t + 3 s] at 10 Hz, without
projection, with the mean over the window. The real teammates reacted to the real player, not to the ghost: this is a bias that is stated openly.

NOTE (what is still not causal): extrapolated positions, SkillCorner's ball, moment and marker (fixed at t),
profiles and xT. The player's own state at t (position and velocity) is also that of t: only the WORLD is read with a delay.

NOTE (instants without an observed world): at the start of a period (or on a tracking failure) there is no observed frame at the delayed
instant and the current frame is NOT read. The instant is marked (`walk_unobserved`, `run_unobserved`), the ghost measures stay
NaN and it stays out of the CO, of δ and of the classes.

NOTE (earlier scripts): the earlier trial scripts (`rehearsal_d25`) do not pass `period_start` to `replan_many`: at the
start of a period they may read frames from the previous period and mark actions -1. Their numbers stop coinciding with
the earlier ones at those instants; they are NOT re-run to obtain numbers (the reproduction of the earlier configuration is done with `run_d27 --repro`).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from football_active_rest.choice import fit_logit, log_likelihood
from football_active_rest.config import FRAME_RATE_HZ, LINE_DROP_MARGIN_M, MATCH_IDS, MOMENTS
from football_active_rest.energy import path_energy
from football_active_rest.geometry import FrameBuilder
from football_active_rest.passing import XThreat
from football_active_rest.simulate import observed_action
from football_active_rest.space_causal import causal_frames, projection_error
from football_active_rest.space_mpc import MPCConfig, RealWorld, replan_many
from football_active_rest.space_readings import (
    CLASSES,
    PLAYER_KEYS,
    REST_KEYS,
    _peak_windows,
    classify_reposition,
    gain_per_energy,
    reposition_thresholds,
    with_thresholds,
)
from football_active_rest.space_value import DEFENCE_DEFAULT, HORIZON_FRAMES, N_ACTIONS, SpaceWorld, ThreatGrid, candidate_paths, damping_for, factual_path

CONFIG = MPCConfig()  # step 0.3 s, delay 0.3 s, prediction 1.0 s, 3 s window
MODES = ("walk", "run")
H5B_HORIZONS = (1.0, 3.0)
BEHIND_MARGIN_M = LINE_DROP_MARGIN_M  # when defending: more than 0.5 m behind the line of the observed teammates
OFFSIDE_MARGIN_M = 0.0  # when attacking: literal offside against the line of the observed opponents
ALL_MATCHES = frozenset(MATCH_IDS)
REFERENCE_MATCH = 1874553  # where the configuration was tuned: reference of validation 5 and the only match with a prep from the earlier trial
H5B_EXCLUDED = (1874553, 1886347)  # outside the main reading of the choice test: where the configuration was tuned and the match excluded earlier
EMPTY_M, OVERLAP_M, AWAY_M = 10.0, 2.0, 0.5  # measures independent of V
KAPPA_MIN, RATIO_MAX = 0.8, 0.10  # the step sensitivity (validation 4)
SENSITIVITY_SEED, SENSITIVITY_MATCHES = 27, 3
INCONCLUSIVE = "INCONCLUSIVE"
SOURCES = {"causal": "causal", "stored": "recorded_non_causal"}  # state of the velocities in the choice test
H5B_LABELS = {"18": "18 matches (main)", "20": "20 matches (sensitivity)"}
H5B_MODELS = (("E", "I"), ("V", "E", "I"), ("X", "E", "I"), ("V", "X", "E", "I"))
H5B_GAINS = (("V over E + I", ("V", "E", "I"), ("E", "I")), ("V over xT + E + I", ("V", "X", "E", "I"), ("X", "E", "I")))  # (label, with V, without V)
H5B_MIN_ROWS = 100
PREP_FILE, PREP_SMOKE_FILE = "prep.json", "prep_smoke.json"


# --- the match -----------------------------------------------------------------------------------------------------------


# WHAT IT IS: everything the calculation of a match needs: the two frame builders (stored and causal), the grid, the
#   damping per (source, horizon), the arrays for the real path and the real world reused between instants.
@dataclass
class MatchContext:
    builders: dict
    grid: ThreatGrid
    xt: XThreat
    damping: dict
    arrays: dict
    row_of: dict
    real: RealWorld
    first_frame: dict  # period -> first frame (reading the world does not cross periods)

    # PARAMETERS: `damping` {(source, h): (k, m)} with source "causal" or "stored"; h in seconds.
    @classmethod
    def build(cls, frames: pd.DataFrame, profiles: pd.DataFrame | None, length: float, width: float, window: int, order: int, damping: dict, xt: XThreat) -> MatchContext:
        causal = causal_frames(frames, window, order)
        builders = {"stored": FrameBuilder(frames, profiles, length, width), "causal": FrameBuilder(causal, profiles, length, width)}
        grid = ThreatGrid(length, width, xt)
        arrays = {}
        for source, table in (("stored", frames), ("causal", causal)):
            f = table.sort_values(["player_id", "period", "frame"], kind="stable").reset_index(drop=True)
            arrays[source] = {c: f[c].to_numpy(float) for c in ("x", "y", "vx", "vy", "speed", "conf")}
        f = frames.sort_values(["player_id", "period", "frame"], kind="stable").reset_index(drop=True)
        row_of = {key: r for r, key in enumerate(zip(f["player_id"].to_numpy(), f["period"].to_numpy(), f["frame"].to_numpy()))}
        first = {int(k): int(v) for k, v in frames.groupby("period")["frame"].min().items()}
        return cls(builders, grid, xt, damping, arrays, row_of, RealWorld(builders["stored"], grid, None), first)

    # WHAT IT DOES: what the player did from t to t + 3 s (path and velocities), from his team's perspective.
    def real_path(self, frame: int, team: str, pid: int, period: int) -> tuple[np.ndarray, np.ndarray]:
        pos, vel, _ = factual_path(self.arrays["stored"], self.row_of[(pid, period, frame)], 1.0 if team == "home" else -1.0)
        return pos, vel


# --- causal estimator and damping per match (with the other matches) --------------------------------------------------------------


def estimator_name(window: int, order: int) -> str:
    return f"{window}_{order}"


# WHAT IT DOES: (W, degree) of the causal estimator with the smallest squared error of p(t + 1.3 s) = p + k v in the matches that are NOT `held`.
# INPUT -> OUTPUT: {name: {match: sums}} (those of `projection_sums`) and the evaluated match -> (window, degree).
def select_estimator(sums: dict, held: int) -> tuple[int, int]:
    errors = {name: projection_error(np.sum([np.asarray(s, float) for m, s in by.items() if m != held], axis=0)) for name, by in sums.items()}
    window, order = min(errors, key=errors.get).split("_")
    return int(window), int(order)


# WHAT IT DOES: (k, m) of a match and a source, with the sums of the other matches. `sums` {match: sums}.
def damping_of(sums: dict, held: int) -> tuple[float, float]:
    return damping_for({int(m): tuple(s) for m, s in sums.items()}, held)


# --- the replanning evaluated in the real world ----------------------------------------------------------------------------------


def _nan_mean(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else float("nan")


def _nan_min(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.min()) if len(x) else float("nan")


# WHAT IT DOES: the measures of ONE path in the real world: mean value over the window, energy and, at t + 3 s, distances and the sign of the
#   real line (m behind the line of the observed teammates when defending; m beyond the line of the observed opponents when attacking).
# NOTE (the ball): `signal_m` (what enters the INCONCLUSIVE flag) uses the ball at t, when attacking and defending. The corridor and the distance to the ball
#   use the ball at t + 3 s, as in the earlier ruler. `signal_share` when attacking uses the ball of each frame of the real world
#   (`RealWorld.along_many`) and serves only for reproduction and description: it does not enter the INCONCLUSIVE flag.
# INPUT -> OUTPUT: context, instant, path (31, 2), velocities, the rulers along it (`RealWorld.along_many`) -> dict.
def path_measures(ctx: MatchContext, frame: int, team: str, pid: int, pos: np.ndarray, vel: np.ndarray, along: dict, attacking: bool) -> dict:
    stored = ctx.builders["stored"]
    now, later = stored.state(frame, team), stored.state(frame + HORIZON_FRAMES, team)  # the signal uses the ball of `now` (t); the corridor and the distance to the ball use that of `later`
    i = now.index_of(pid)
    end = pos[-1]
    others = later.pid != pid
    distance = np.hypot(later.x - end[0], later.y - end[1])
    ball = np.array([later.ball_x, later.ball_y])
    seg = np.array([-now.length / 2, 0.0]) - ball
    share = np.clip((end - ball) @ seg / max(seg @ seg, 1e-9), 0.0, 1.0)
    if attacking:
        foes = later.x[~later.own]
        foes = np.sort(foes[np.isfinite(foes)])
        key, margin = "offside", OFFSIDE_MARGIN_M
        signal = max(float(end[0]) - float(np.nanmax([foes[-2], now.ball_x, 0.0])), 0.0) if len(foes) >= 2 else float("nan")  # without two observed opponents there is no line
    else:
        signal, key, margin = float(ctx.real.at(frame, team).real_drop(i, end[:1], later)[0]), "behind", BEHIND_MARGIN_M
    return {
        "v": _nan_mean(along["off" if attacking else "d22"]), "energy": float(path_energy(np.hypot(vel[:, 0], vel[:, 1]))[0]),
        "end_x": float(end[0]), "end_y": float(end[1]), "corridor": float(np.hypot(*(end - ball - share * seg))), "ball_dist": float(np.hypot(*(end - ball))),
        "foe_end": float(distance[~later.own].min()), "mate_end": float(distance[later.own & others].min()), "mate_min": _nan_min(along["mate"]),
        "signal_m": signal, "signal_share": float(np.mean(along[key] > margin)),
    }  # fmt: skip


# WHAT IT DOES: the causal replanning (rest and/or run) of several players of the same team from the same frame and the
#   evaluation, on the same ruler, of the ghosts and of what each player did. Reuses the observed world of each step.
# PARAMETERS: `rows` [(player_id, period)]; `modes` subset of ("walk", "run"); `worlds` keeps worlds between calls (only
#   with the same builder, damping and config).
# OUTPUT: a list, in the order of `rows`, of flat dicts with the prefixes `fact_` (what he did), `walk_` and `run_` (ghosts):
#   v, energy, end_x, end_y, corridor, ball_dist, foe_end, mate_end, mate_min, signal_m, signal_share; the ghosts also have
#   `switches`, `fallback`, `unobserved` and `action0` (the first action, 0 to 24). If the ghost had steps without an observed world
#   (`unobserved` > 0), its measures stay NaN: the instant is excluded from the CO, from δ and from the classes.
def score_group(ctx: MatchContext, frame: int, team: str, attacking: bool, rows: list, modes: tuple = MODES, config: MPCConfig = CONFIG, worlds: dict | None = None) -> list:
    requests = [(pid, mode) for pid, _ in rows for mode in modes]
    start = ctx.first_frame[int(rows[0][1])]
    ghosts = replan_many(ctx.builders["causal"], frame, team, requests, attacking, ctx.damping[("causal", config.predict_s)], ctx.grid, None, config, DEFENCE_DEFAULT, None, worlds, start)
    out = []
    for n, (pid, period) in enumerate(rows):
        mine = ghosts[n * len(modes) : (n + 1) * len(modes)]
        real_pos, real_vel = ctx.real_path(frame, team, pid, period)
        paths = [(real_pos, real_vel, None), *[(g["pos"], g["vel"], g["marker"]) for g in mine]]
        along = ctx.real.along_many(frame, team, pid, paths, attacking, rulers=("d22",))
        row = {f"fact_{k}": v for k, v in path_measures(ctx, frame, team, pid, real_pos, real_vel, along[0], attacking).items()}
        for mode, g, a in zip(modes, mine, along[1:]):
            measures = path_measures(ctx, frame, team, pid, g["pos"], g["vel"], a, attacking)
            row |= {f"{mode}_{k}": (np.nan if g["unobserved"] else v) for k, v in measures.items()}
            row |= {f"{mode}_switches": int(np.sum(np.diff(g["actions"]) != 0)), f"{mode}_fallback": int(g["fallback"]), f"{mode}_unobserved": int(g["unobserved"]), f"{mode}_action0": int(g["actions"][0])}
        out.append(row)
    return out


# --- choice test with the causal state -------------------------------------------------------------------------------------------


# WHAT IT DOES: the features of the choice test for ONE instant: V of the 25 actions and of what the player did (last), the energy,
#   the distance to inertia and the threat placebo at the destination, plus the observed action. `source` "causal" or "stored".
# PARAMETERS: `worlds` (optional) keeps worlds per (source, h, frame, team).
def choice_features(ctx: MatchContext, frame: int, team: str, pid: int, period: int, attacking: bool, h: float, source: str, worlds: dict | None = None) -> dict:
    st = ctx.builders[source].state(frame, team)
    i = st.index_of(pid)
    _, pos, vel = candidate_paths(st, i, h)
    real_pos, real_vel, _ = factual_path(ctx.arrays[source], ctx.row_of[(pid, period, frame)], 1.0 if team == "home" else -1.0, int(round(h * FRAME_RATE_HZ)))
    k, m = ctx.damping[(source, h)]
    key = (source, h, frame, team)
    worlds = {} if worlds is None else worlds
    if key not in worlds:
        if len(worlds) > 200:
            worlds.clear()
        worlds[key] = SpaceWorld(st, ctx.grid, k, m)
    all_pos, all_vel = np.concatenate([pos, real_pos[None]]), np.concatenate([vel, real_vel[None]])
    out = worlds[key].evaluate(i, attacking, all_pos, all_vel)
    end = all_pos[:, -1]
    drift = np.array([st.x[i], st.y[i]]) + k * np.nan_to_num([st.vx[i], st.vy[i]])
    return {
        "v": out["v"], "e": np.r_[path_energy(np.hypot(vel[..., 0], vel[..., 1]))[0], 0.0], "i": np.hypot(end[:, 0] - drift[0], end[:, 1] - drift[1]),
        "x": out["x"], "observed": observed_action(pos[:, -1, 0], pos[:, -1, 1], real_pos[-1, 0], real_pos[-1, 1]),
    }  # fmt: skip


# --- CO, δ and classes -----------------------------------------------------------------------------------------------------


# WHAT IT DOES: the readings of each instant from the mean values over the window:
#   co_walk = V(rest ghost) − V(what he did), only with an eligible factual; dv_run = V(run) − V(rest); de_run the energy.
#   `best_walk` keeps the first action of the rest ghost (the persistence analysis only needs one column).
def readings_d27(table: pd.DataFrame) -> pd.DataFrame:
    t = table.copy()
    walk, fact, run = (t[c].to_numpy(float) for c in ("walk_v", "fact_v", "run_v"))
    ok = t["factual_eligible"].astype(bool).to_numpy() & np.isfinite(walk) & np.isfinite(fact)
    t["co_walk"] = np.where(ok, walk - fact, np.nan)
    t["dv_run"] = np.where(np.isfinite(walk) & np.isfinite(run), run - walk, np.nan)
    t["de_run"] = t["run_energy"].to_numpy(float) - t["walk_energy"].to_numpy(float)
    t["best_walk"] = t["walk_action0"].fillna(-1).astype(np.int64)
    return t


# WHAT IT DOES: requires the table to have exactly the expected matches (by default the 20): δ is that of the OTHER 19 of each match.
#   `expected=None` only serves for smoke modes and tests.
def require_matches(table: pd.DataFrame, expected=ALL_MATCHES) -> None:
    if expected is not None and {int(m) for m in table["match_id"].unique()} != {int(m) for m in expected}:
        found = sorted(int(m) for m in table["match_id"].unique())
        raise ValueError(f"the table has {len(found)} matches ({found}) and the official run requires all {len(expected)}: δ, terciles and estimator are those of the other matches; fewer are only accepted in smoke mode")


# WHAT IT DOES: classes of reading 1 with δ (P90 in the other 19 matches, moment × ball-xT tercile).
# INPUT -> OUTPUT: table from `readings_d27` (all matches) -> (table with tercile and delta, thresholds, classified rests).
def classify_table(table: pd.DataFrame, quantile: float = 0.90, stratify: bool = True, expected=ALL_MATCHES) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    require_matches(table, expected)
    thresholds = reposition_thresholds(table, quantile=quantile, stratify=stratify)
    with_delta = with_thresholds(table, thresholds)
    return with_delta, thresholds, classify_reposition(with_delta)


# WHAT IT DOES: reading 2 of each rest: the window of two consecutive instants with the highest mean gain from running versus
#   staying or walking (informative; no class).
# OUTPUT: run_dv, run_de, run_ratio and run_frame per rest.
def run_reading(table: pd.DataFrame) -> pd.DataFrame:
    t = table.loc[table["is_rest"].astype(bool) & table["dv_run"].notna()].sort_values([*REST_KEYS, "frame"]).reset_index(drop=True)
    dv, de = t["dv_run"].to_numpy(float), t["de_run"].to_numpy(float)
    w = _peak_windows(t, dv, REST_KEYS)
    a, b, high = (w[c].to_numpy(int) for c in ("a", "b", "high"))
    out = w[REST_KEYS].copy()
    out["run_dv"], out["run_de"] = 0.5 * (dv[a] + dv[b]), 0.5 * (de[a] + de[b])
    out["run_ratio"] = gain_per_energy(out["run_dv"], out["run_de"])
    out["run_frame"] = t["frame"].to_numpy()[high]
    return out


# WHAT IT DOES: the sensitivities: δ at P75 and δ only by moment (no terciles).
def class_sensitivity(table: pd.DataFrame, main: pd.DataFrame, expected=ALL_MATCHES) -> pd.DataFrame:
    base = main.set_index(REST_KEYS)["class"].astype(object)
    rows = []
    for name, kwargs in (("main (P90, moment x tercile)", {}), ("δ at P75", {"quantile": 0.75}), ("δ by moment only", {"stratify": False})):
        cls = classify_table(table, expected=expected, **kwargs)[2]
        x = cls.set_index(REST_KEYS)["class"].astype(object).reindex(base.index)
        both = base.notna() & x.notna()
        n = int(cls["class"].notna().sum())
        rows.append({"variant": name, "classified": n, "reposition": float((cls["class"] == CLASSES[1]).sum() / max(n, 1)), "change class vs the main one": float((base[both] != x[both]).mean())})
    return pd.DataFrame(rows)


# --- real-line signals and INCONCLUSIVE -------------------------------------------------------------------------------------


# WHAT IT DOES: at the peak instant of each rest, the suggestion (rest ghost at t + 3 s) against the real line and the measures
#   independent of V. `inconclusive` = the suggestion meets the signal; it changes neither V, δ nor the classes. When defending the signal is
#   being more than 0.5 m behind the line of the observed teammates; when attacking, being offside (margin 0 m) against the line of the
#   opponents observed at t + 3 s; the ball is that of t.
#   Each flag is NA (and not false) when any of its OWN inputs is not finite (or there is no peak).
# INPUT -> OUTPUT: rests (with peak_frame) and the table of rest instants -> rests with peak_signal_m, inconclusive
#   (boolean, NA without peak or without signal), peak_empty, peak_away, peak_overlap (booleans, NA without their inputs).
def attach_peak(rests: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    keys = [*PLAYER_KEYS, "frame"]
    columns = ["walk_signal_m", "walk_foe_end", "walk_corridor", "fact_corridor", "walk_mate_end"]
    look = table[[*keys, *columns]].set_index(keys)
    frame = rests["peak_frame"].fillna(-1).astype(np.int64)
    at = look.reindex(pd.MultiIndex.from_arrays([rests[c] for c in PLAYER_KEYS] + [frame]))
    out = rests.copy()
    signal, foe, walk_corridor, fact_corridor, mate = (at[c].to_numpy(float) for c in columns)
    out["peak_signal_m"] = signal
    attacking = rests["peak_moment"].astype(str).str.startswith("off").to_numpy()
    margin = np.where(attacking, OFFSIDE_MARGIN_M, BEHIND_MARGIN_M)
    flags = {
        "inconclusive": (np.isfinite(signal), signal > margin),
        "peak_empty": (np.isfinite(foe), foe > EMPTY_M),
        "peak_away": (np.isfinite(walk_corridor) & np.isfinite(fact_corridor), walk_corridor > fact_corridor + AWAY_M),
        "peak_overlap": (np.isfinite(mate), mate < OVERLAP_M),
    }
    for name, (known, flag) in flags.items():
        out[name] = pd.array(np.where(known, flag, None), dtype="boolean")
    return out


def _share(flags: pd.Series) -> float:
    known = flags.dropna()
    return float(known.astype(float).mean()) if len(known) else float("nan")


# WHAT IT DOES: the defensive comparisons of the "reposition" rests, with and without the INCONCLUSIVE ones. The fractions ignore the NA of each
#   flag (they do not count them as false); `n` counts all the rests of the row.
def inconclusive_comparison(rests: pd.DataFrame) -> pd.DataFrame:
    moves = rests[(rests["class"] == CLASSES[1]) & rests["peak_moment"].astype(str).str.startswith("def") & rests["inconclusive"].notna()]
    rows = []
    for label, part in (("all", moves), (f"without {INCONCLUSIVE}", moves[~moves["inconclusive"].astype(bool)]), (f"only {INCONCLUSIVE}", moves[moves["inconclusive"].astype(bool)])):
        rows.append({
            "rests to reposition (defending)": label, "n": len(part), "empty space (> 10 m)": _share(part["peak_empty"]),
            "further from the corridor than what the player did": _share(part["peak_away"]), "< 2 m from a teammate (t+3)": _share(part["peak_overlap"]),
            "behind the real line (m, median)": float(part["peak_signal_m"].median()),
        })  # fmt: skip
    return pd.DataFrame(rows)


# --- validation 5: offside when attacking, per match ----------------------------------------------------------------------------


# WHAT IT DOES: per match, the fraction of attacking rests in which the suggestion (rest) and the run ghost end up offside
#   against the real line (margin 0 m), the counts of unexpected NaN (in the signal and, if it exists, in V; not counting the instants without an
#   observed world, which are counted separately) and the flag of matches with more than double the fraction of the reference match (1874553, in
#   rest or in run), to be explained in the report. There is ALWAYS one row per expected match (`expected`, by default the 20; `None` only
#   with the matches present): matches without attacking rests are marked in `no attacking rests` (NaN fraction, counts 0).
# INPUT -> OUTPUT: table of instants (with is_rest, moment, walk_signal_m, run_signal_m and, if they exist, *_unobserved and *_v) -> one row per match.
def offside_check(table: pd.DataFrame, reference: int = REFERENCE_MATCH, margin: float = OFFSIDE_MARGIN_M, expected=ALL_MATCHES) -> pd.DataFrame:
    t = table.loc[table["is_rest"].astype(bool) & table["moment"].astype(str).str.startswith("off")]
    present = {int(m) for m in table["match_id"].unique()}
    rows = []
    for match in sorted(present | {int(m) for m in (expected or ())}):
        g = t.loc[t["match_id"] == match]
        row = {"match_id": match, "attacking rest instants": len(g), "no attacking rests": len(g) == 0}
        for mode, label in (("walk", "rest"), ("run", "run")):
            signal = g[f"{mode}_signal_m"].to_numpy(float)
            unseen = g[f"{mode}_unobserved"].to_numpy(float) > 0 if f"{mode}_unobserved" in g else np.zeros(len(g), bool)
            finite = np.isfinite(signal)
            row[f"offside, {label}"] = float((signal[finite] > margin).mean()) if finite.any() else float("nan")
            row[f"NaN, {label}"] = int((~finite & ~unseen).sum())
            if f"{mode}_v" in g:
                row[f"NaN of V, {label}"] = int((~np.isfinite(g[f"{mode}_v"].to_numpy(float)) & ~unseen).sum())
            row[f"no observed world, {label}"] = int((unseen).sum())
        rows.append(row)
    out = pd.DataFrame(rows)
    ref = out.loc[out["match_id"] == reference]
    if len(ref):
        walk, run = float(ref["offside, rest"].iloc[0]), float(ref["offside, run"].iloc[0])
        out["more than double 1874553"] = pd.array((out["offside, rest"] > 2 * walk) | (out["offside, run"] > 2 * run), dtype="boolean")
    else:
        out["more than double 1874553"] = pd.array([None] * len(out), dtype="boolean")
    out["no NaN"] = (out[[c for c in out.columns if c.startswith("NaN")]] == 0).all(axis=1)
    return out


# WHAT IT DOES: the summary of the classification closure (exclusions.json): instants excluded for having no observed world, unexpected NaN
#   in V (all unmarked instants), rests with a peak but no signal (inconclusive NA), matches flagged by validation 5 and the
#   reference fraction of `reference` (with a warning if missing, NaN or 0: the "more than double" threshold stops making sense).
# INPUT -> OUTPUT: table of instants, rests with `attach_peak`, output of `offside_check` -> dict (and list `warnings`).
def exclusion_summary(table: pd.DataFrame, rests: pd.DataFrame, check: pd.DataFrame, reference: int = REFERENCE_MATCH) -> dict:
    unseen = {mode: table[f"{mode}_unobserved"].fillna(0).to_numpy(int) > 0 if f"{mode}_unobserved" in table else np.zeros(len(table), bool) for mode in MODES}
    excluded = unseen["walk"] | unseen["run"]
    rest = table["is_rest"].astype(bool).to_numpy()
    nan_v = {"walk": int((~np.isfinite(table["walk_v"].to_numpy(float)) & ~unseen["walk"]).sum()), "run": int((~np.isfinite(table["run_v"].to_numpy(float)) & ~unseen["run"] & rest).sum())}
    ref = check.loc[check["match_id"] == reference]
    fractions = {label: float(ref[f"offside, {label}"].iloc[0]) if len(ref) else float("nan") for label in ("rest", "run")}
    warnings = [f"reference fraction of {reference} when attacking ({label}) is {'NaN' if np.isnan(f) else '0'}: the \"more than double\" threshold is not reliable" for label, f in fractions.items() if not f > 0]
    return {
        "instants without an observed world (excluded)": int(excluded.sum()), "at rest": int((excluded & rest).sum()), "outside rest": int((excluded & ~rest).sum()),
        "instants": len(table), "NaN in walk_v (unmarked)": nan_v["walk"], "NaN in run_v (unmarked, rests only)": nan_v["run"],
        "rests with a peak and no signal (walk_signal_m NaN)": int((rests["peak_frame"].notna() & rests["inconclusive"].isna()).sum()),
        "reference 1874553, offside when attacking (rest, run)": [None if np.isnan(f) else f for f in fractions.values()],
        "matches with more than double the fraction of 1874553 when attacking": [int(m) for m in check.loc[check["more than double 1874553"].fillna(False).astype(bool), "match_id"]],
        "matches with NaN when attacking": [int(m) for m in check.loc[~check["no NaN"], "match_id"]],
        "matches without attacking rests": [int(m) for m in check.loc[check["no attacking rests"], "match_id"]], "warnings": warnings,
    }  # fmt: skip


# --- choice test: the two samples ---------------------------------------------------------------------------------------------


# WHAT IT DOES: the matches of each reading of the choice test: "18" (main, without 1874553 and 1886347, as in the earlier analysis) and "20" (sensitivity).
def h5b_matches(sample: str, match_ids) -> list[int]:
    if sample not in ("18", "20"):
        raise ValueError("the choice-test sample is '18' (main) or '20' (sensitivity)")
    return [int(m) for m in match_ids if sample == "20" or int(m) not in H5B_EXCLUDED]


# NOTE: standardises with ALL rows (and not only the training rows of each fold): it only scales V and xT by a factor common to all folds
#   and never uses the chosen action, so no information passes from the test outcome to the fit.
def scaled(m: np.ndarray) -> np.ndarray:
    centred = m - m.mean(axis=1, keepdims=True)
    return centred / (float(centred.std()) or 1.0)


def format_interval(x) -> str:
    return f"{x[0]:+.4f} [{x[1]:+.4f}; {x[2]:+.4f}]"


# WHAT IT DOES: the out-of-sample log-likelihood (block folds) of each model, in each state, and the β of V (full fit).
# INPUT -> OUTPUT: `data` {source: {v, e, i, x, observed}} only with the chosen rows, fold of each row -> ({(source, model): ll per row}, {(source, model): β of V}).
def h5b_fit(data: dict, fold: np.ndarray, folds: int) -> tuple[dict, dict]:
    ll, beta = {}, {}
    for s in SOURCES:
        x = {"V": scaled(data[s]["v"]), "E": data[s]["e"], "I": -data[s]["i"], "X": scaled(data[s]["x"])}
        chosen = data[s]["observed"]
        for attrs in H5B_MODELS:
            m = np.stack([x[a] for a in attrs], axis=2)
            full = fit_logit(m, chosen)
            out = np.zeros(len(chosen))
            for k in range(folds):
                out[fold == k] = log_likelihood(m[fold == k], chosen[fold == k], fit_logit(m[fold != k], chosen[fold != k], start=full))
            ll[(s, attrs)], beta[(s, attrs)] = out, float(full[0]) if attrs[0] == "V" else np.nan
    return ll, beta


# WHAT IT DOES: the gain of V per row WITHIN each state: ll(with V) − ll(without V), for each comparison of `H5B_GAINS`.
def h5b_gains(ll: dict) -> dict:
    return {s: {label: ll[(s, with_v)] - ll[(s, without)] for label, with_v, without in H5B_GAINS} for s in SOURCES}


# WHAT IT DOES: the difference of the V GAIN between states: (causal gain) − (stored gain), row by row. It is NOT the difference of the total
#   likelihoods (that mixes the loss of the E + I baseline, which changes with the state, with the V gain).
def h5b_paired(gains: dict) -> dict:
    return {label: gains["causal"][label] - gains["stored"][label] for label, _, _ in H5B_GAINS}


# WHAT IT DOES: one cell (sample × moment × h): fits, computes gains and pairing. None if there are fewer than `min_rows` rows.
# PARAMETERS: `mask` candidate rows (moment and sample); only rows with everything finite in both states enter.
def h5b_cell(data: dict, mask: np.ndarray, blocks_all: np.ndarray, folds: int, min_rows: int = H5B_MIN_ROWS) -> dict | None:
    ok = np.asarray(mask, bool).copy()
    for s in SOURCES:
        ok &= np.all([np.isfinite(data[s][k][:, :N_ACTIONS]).all(axis=1) for k in ("v", "e", "i", "x")], axis=0)
    rows = np.flatnonzero(ok)
    if len(rows) < min_rows:
        return None
    blocks = blocks_all[rows]
    fold = np.unique(blocks, return_inverse=True)[1] % folds
    chosen = {s: {k: data[s][k][rows, :N_ACTIONS].astype(float) for k in ("v", "e", "i", "x")} | {"observed": data[s]["observed"][rows].astype(int)} for s in SOURCES}
    ll, beta = h5b_fit(chosen, fold, folds)
    gains = h5b_gains(ll)
    return {"n": len(rows), "beta": beta, "gains": gains, "paired": h5b_paired(gains), "blocks": blocks}


# WHAT IT DOES: the choice-test tables for the requested samples ("18" main and/or "20" sensitivity): V gains per state and the
#   difference of the GAINS (causal − stored) with CI by block bootstrap. Loads the arrays once per h.
# PARAMETERS: `meta` (match_id, period, frame, moment per row); `load(h)` -> {source: {v, e, i, x, observed}} with all rows;
#   `ci(diff, blocks)` -> (mean, low, high); `block_frames` the block size in frames.
# OUTPUT: (gains, paired) as DataFrames (empty if no cell has enough rows).
def h5b_tables(meta: pd.DataFrame, load, samples: tuple, ci, folds: int, block_frames: int, horizons: tuple = H5B_HORIZONS, min_rows: int = H5B_MIN_ROWS) -> tuple[pd.DataFrame, pd.DataFrame]:
    have = sorted({int(m) for m in meta["match_id"].unique()})
    blocks_all = meta["match_id"].to_numpy(np.int64) * 10_000 + meta["period"].to_numpy(np.int64) * 1000 + meta["frame"].to_numpy(np.int64) // block_frames
    moment_of = meta["moment"].to_numpy(str)
    cells = {}
    for h in horizons:
        data = load(h)
        for sample in samples:
            in_sample = meta["match_id"].isin(h5b_matches(sample, have)).to_numpy()
            for moment in MOMENTS:
                cells[(sample, moment, h)] = h5b_cell(data, (moment_of == moment) & in_sample, blocks_all, folds, min_rows)
    gains, paired = [], []

    def interval_item(label: str, diff: np.ndarray, blocks: np.ndarray) -> dict:
        g = ci(diff, blocks)
        return {label: format_interval(g), f"{label}|mean": g[0], f"{label}|low": g[1], f"{label}|high": g[2]}

    for sample in samples:
        for moment in MOMENTS:
            for h in horizons:
                cell = cells[(sample, moment, h)]
                if cell is None:
                    continue
                for s in SOURCES:
                    item = {"sample": H5B_LABELS[sample], "moment": moment, "h": h, "state": SOURCES[s], "n": cell["n"], "β de V": cell["beta"][(s, ("V", "E", "I"))]}
                    for label, _, _ in H5B_GAINS:
                        item |= interval_item(label, cell["gains"][s][label], cell["blocks"])
                    gains.append(item)
                item = {"sample": H5B_LABELS[sample], "moment": moment, "h": h, "comparison": "gain of causal V − gain of recorded (non-causal) V", "n": cell["n"]}
                for label, _, _ in H5B_GAINS:
                    item |= interval_item(label, cell["paired"][label], cell["blocks"])
                paired.append(item)
    return pd.DataFrame(gains), pd.DataFrame(paired)


# --- prep: the 20 matches --------------------------------------------------------------------------------------------------------------


# WHAT IT DOES: the official `prep` stage requires the 20 matches (the estimator and damping of each match come from the other 19); `smoke` accepts fewer.
def require_prep_matches(matches, smoke: bool = False) -> None:
    got = {int(m) for m in matches}
    if not smoke and got != {int(m) for m in ALL_MATCHES}:
        raise ValueError(f"the prep covers {len(got)} matches and the official run requires all {len(ALL_MATCHES)}; fewer are only accepted in smoke mode (`--smoke`)")


# WHAT IT DOES: the name of the prep file: the smoke one never overwrites the official one.
def prep_filename(smoke: bool = False) -> str:
    return PREP_SMOKE_FILE if smoke else PREP_FILE


# WHAT IT DOES: the origin of a prep (file and matches it covers), saved next to each per-match part.
def prep_origin(file: str, matches) -> dict:
    return {"file": file, "matches": sorted(int(m) for m in matches)}


# WHAT IT DOES: is it the origin of the official run? Only the `prep.json` of d27 with the 20 matches (neither the smoke one, nor the earlier trial's, nor an incomplete one).
def is_official_origin(origin: dict | None) -> bool:
    return bool(origin) and origin.get("file") == PREP_FILE and {int(m) for m in origin.get("matches", [])} == {int(m) for m in ALL_MATCHES}


# WHAT IT DOES: validates the origin of an already saved part. Without a recorded origin, it fails. In the official run (`smoke` false) it refuses origins that
#   are not the official prep (smoke or the earlier trial's). With `expected` (the origin of the prep in use), it refuses parts of another origin (`--resume`).
def require_origin(origin: dict | None, expected: dict | None = None, smoke: bool = False) -> None:
    if not origin:
        raise ValueError("the part has no recorded prep origin (saved before this check): delete it and recompute")
    if not smoke and not is_official_origin(origin):
        raise ValueError(f"the part comes from the prep «{origin.get('file')}» ({len(origin.get('matches', []))} matches) and the official run only accepts d27/prep.json with all {len(ALL_MATCHES)} matches (smoke and earlier-trial preps are refused)")
    if expected is not None and prep_origin(origin.get("file", ""), origin.get("matches", [])) != prep_origin(expected["file"], expected["matches"]):
        raise ValueError(f"the part comes from the prep «{origin.get('file')}» ({len(origin.get('matches', []))} matches) and the prep in use is «{expected['file']}» ({len(expected['matches'])} matches): it cannot be reused with `--resume`")


# WHAT IT DOES: chooses the prep of ONE match and returns (content, origin, type "d27" or "d25"). It never silently falls back to another prep:
#   - official: only `out/prep.json`, with the 20 matches. The `prep` stage of the 20 matches runs BEFORE any other (1874553 uses it like the others).
#   - smoke: only `out/prep_smoke.json` (the smoke folder is never the official one); without it, only 1874553 may use the earlier trial's prep (explicit case;
#     the origin stays "d25/prep.json" and the official run refuses it).
#   - `d25=True` (only the reproduction of the earlier configuration): 1874553 may use the earlier trial's prep if there is no complete d27 one.
# PARAMETERS: `out` output folder; `old` the d25/prep.json. Raises ValueError if there is no legitimate prep.
def locate_prep(out: Path, old: Path, mid: int, smoke: bool = False, d25: bool = False) -> tuple[dict, dict, str]:
    name = prep_filename(smoke)
    own = Path(out) / name
    if own.exists():
        info = json.loads(own.read_text())
        covered = sorted(int(m) for m in info["matches"])
        if not smoke and set(covered) != {int(m) for m in ALL_MATCHES}:
            raise ValueError(f"{own} covers {len(covered)} matches and the official run requires all {len(ALL_MATCHES)}: redo the `prep` stage with `--all-matches` (only with approval) or use `--smoke`")
        if str(mid) in info["damping_stored"] and len(covered) > 1:
            return info, prep_origin(name, covered), "d27"
    if mid == REFERENCE_MATCH and Path(old).exists() and (d25 or smoke):
        info = json.loads(Path(old).read_text())
        covered = sorted(int(m) for m in info["damping"])
        if not smoke and set(covered) != {int(m) for m in ALL_MATCHES}:
            raise ValueError(f"{old} does not cover all {len(ALL_MATCHES)} matches")
        return info, prep_origin("d25/prep.json", covered), "d25"
    raise ValueError(f"missing prep for match {mid} in {own}: run the `prep` stage first (all matches){' (or, in smoke mode, `prep --smoke` with the requested matches)' if smoke else ''}")


# WHAT IT DOES: the output folder. In smoke mode, by default `d27/smoke` (nothing from smoke stays in the official folders) and never the official folder, nor
#   the smoke one in the official run.
def output_folder(processed: Path, out: Path | None, smoke: bool) -> Path:
    official = Path(processed) / "d27"
    folder = Path(out) if out else (official / "smoke" if smoke else official)
    if smoke and folder.resolve() == official.resolve():
        raise ValueError(f"`--smoke` cannot write in the official folder {official}: use the default ({official / 'smoke'}) or another `--out`")
    if not smoke and folder.resolve() == (official / "smoke").resolve():
        raise ValueError(f"the official run cannot use the smoke folder {folder}")
    return folder


# WHAT IT DOES: the `--bench` folder (timing measurement, no scientific value): always `d27/smoke`, with or without `--smoke`; never the official one.
def bench_folder(processed: Path) -> Path:
    return Path(processed) / "d27" / "smoke"


# --- reproduction of the earlier configuration -----------------------------------------------------------------------------------------------


# WHAT IT DOES: compares a column of the earlier run with that of the new pipeline at the same instants: largest difference (only where both are finite; NaN if
#   there is no comparable pair), NaN on only one side and number of pairs compared.
def compare_column(a, b) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    both = np.isfinite(a) & np.isfinite(b)
    return {"largest difference": float(np.max(np.abs(a[both] - b[both]))) if both.any() else float("nan"), "NaN on only one side": int((np.isnan(a) != np.isnan(b)).sum()), "compared": int(both.sum())}


# WHAT IT DOES: the `passes` rule of the reproduction. It requires: columns and modes compared; in each column, a FINITE difference < tolerance (NaN, that
#   is, no comparable pairs, is a failure), no asymmetric NaN and with pairs; 0 differences in action switches (walk and run) and compared rows
#   > 0 in each mode; no row of the earlier run missing; complete run (not sampled).
# PARAMETERS: `columns` {name: compare_column}; `switches` {mode: number of differing action switches}; `compared` {mode: rows compared}.
def repro_passes(columns: dict, switches: dict, compared: dict, missing: int, complete: bool, tolerance: float = 1e-6) -> bool:
    if not columns or not switches or not compared or not complete or missing != 0:
        return False
    cols = all(np.isfinite(c["largest difference"]) and c["largest difference"] < tolerance and c["NaN on only one side"] == 0 and c["compared"] > 0 for c in columns.values())
    return bool(cols and all(n == 0 for n in switches.values()) and all(n > 0 for n in compared.values()))


# --- equality of the new prep and the earlier one ---------------------------------------------------------------------------------------------


# WHAT IT DOES: compares the estimator and the damping of a match coming from two sources (d25/prep.json and d27/prep.json).
# INPUT -> OUTPUT: (window, degree, {(source, h): (k, m)}) of each source -> dict with `same estimator` and the largest difference of (k, m).
def prep_difference(a: tuple, b: tuple) -> dict:
    keys = set(a[2]) & set(b[2])
    worst = max((abs(x - y) for key in keys for x, y in zip(a[2][key], b[2][key])), default=float("nan"))
    return {"same estimator": bool(a[:2] == b[:2]), "dampings compared": len(keys), "largest difference (k, m)": float(worst), "only in one of the sources": sorted(str(k) for k in set(a[2]) ^ set(b[2]))}


# --- step sensitivity --------------------------------------------------------------------------------------------------------------------


def cohen_kappa(a, b) -> float:
    a, b = np.asarray(a, object), np.asarray(b, object)
    observed = float((a == b).mean())
    chance = sum(float((a == label).mean()) * float((b == label).mean()) for label in set(a) | set(b))
    if chance >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - chance) / (1.0 - chance)


# WHAT IT DOES: the matches of the step sensitivity: a draw with seed 27 among the given matches, without repetition.
def sensitivity_matches(match_ids, n: int = SENSITIVITY_MATCHES, seed: int = SENSITIVITY_SEED) -> list[int]:
    return sorted(int(m) for m in np.random.default_rng(seed).choice(np.asarray(list(match_ids)), n, replace=False))


# WHAT IT DOES: compares the classes and the CO with the 0.3 s step (`main`, with δ) and the 0.1 s one (`fine`), only at rest instants
#   where both have CO. The δ are NOT recomputed. Passes if κ >= 0.8 and the median of |ΔCO| <= 10% of the median of δ.
# INPUT -> OUTPUT: `main` (table with co_walk, delta, tercile, moment...) and `fine` (REST_KEYS + frame and co_walk) -> dict.
def step_sensitivity(main: pd.DataFrame, fine: pd.DataFrame) -> dict:
    keys = [*PLAYER_KEYS, "frame"]
    t = main.loc[main["is_rest"].astype(bool)].merge(fine[[*keys, "co_walk"]].rename(columns={"co_walk": "co_walk_fine"}), on=keys, how="inner")
    both = t["co_walk"].notna() & t["co_walk_fine"].notna() & t["delta"].notna()
    t = t.loc[both].reset_index(drop=True)
    coarse = classify_reposition(t)
    fine_class = classify_reposition(t.assign(co_walk=t["co_walk_fine"]))
    joined = coarse[REST_KEYS + ["class"]].merge(fine_class[REST_KEYS + ["class"]], on=REST_KEYS, suffixes=("", "_fine"))
    joined = joined[joined["class"].notna() & joined["class_fine"].notna()]
    kappa = cohen_kappa(joined["class"].astype(str), joined["class_fine"].astype(str)) if len(joined) else float("nan")
    ratio = float(np.median(np.abs(t["co_walk_fine"] - t["co_walk"])) / np.median(t["delta"])) if len(t) else float("nan")
    return {
        "instants": len(t), "rests classified in both": len(joined), "kappa": kappa, "median |ΔCO|": float(np.median(np.abs(t["co_walk_fine"] - t["co_walk"]))) if len(t) else float("nan"),
        "median δ": float(np.median(t["delta"])) if len(t) else float("nan"), "ratio": ratio, "reposition (0.3 s)": float((joined["class"] == CLASSES[1]).mean()) if len(joined) else float("nan"),
        "reposition (0.1 s)": float((joined["class_fine"] == CLASSES[1]).mean()) if len(joined) else float("nan"),
        "passes": bool(kappa >= KAPPA_MIN and ratio <= RATIO_MAX),
    }  # fmt: skip

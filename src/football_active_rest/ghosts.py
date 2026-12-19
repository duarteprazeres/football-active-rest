"""Ghosts and the verdict of a rest for ONE match, with the adopted space model and the packaged defaults.

A user with the processed tracking of a single match (the table written by ``process_match``) can classify a rest and get the
suggestions that ``plot_rest_clip`` / ``animate_rest_clip`` draw, without the 20-match league the parameters were calibrated on.

The engine is the one of the study, called as it is: causal replanning every 0.3 s (0.3 s delay, 1.0 s look-ahead), defence
``compact_half_d33`` and attacking offside rule ``dynamic_d33`` (``space_d34``); the player's physical profile, the damping of the
other players, the xT surface and the reposition thresholds (recomputed with the adopted model) come from ``load_defaults()``. ``rest_ghosts`` warns
if ``defaults.json`` ever carries the marker ``PENDING_RECALIBRATION`` again (thresholds not yet recomputed).

Two public functions: ``prepare_match`` (builds the match once; reuse it for many rests) and ``rest_ghosts``.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from football_active_rest.config import DEFAULT_PITCH_LENGTH_M, DEFAULT_PITCH_WIDTH_M, MIN_CONF, SPACE_CHOICE_STEP_FRAMES
from football_active_rest.defaults import default_threat_surface, load_defaults
from football_active_rest.instants import candidate_instants
from football_active_rest.passing import XThreat
from football_active_rest.space_d27 import MODES, MatchContext, attach_peak, readings_d27, run_reading
from football_active_rest.space_d32 import RealWorldD32
from football_active_rest.space_d34 import ATTACK_OFFSIDE, DEF_VARIANT, replan_group, score_group
from football_active_rest.space_mpc import MPCConfig, follow
from football_active_rest.space_readings import REST_KEYS, classify_reposition, with_thresholds
from football_active_rest.space_value import HORIZON_FRAMES, factual_path

__all__ = ["MatchModel", "prepare_match", "rest_ghosts"]

FOCUS = ("verdict", "run")
#: Columns of the processed tracking that the engine reads (``process_match`` writes them all).
REQUIRED_COLUMNS = (
    "match_id", "frame", "period", "player_id", "team", "role", "position_group", "x", "y", "vx", "vy", "speed", "conf", "is_detected",
    "valid", "ball_x", "ball_y", "possession_team", "moment", "on_ball",
)  # fmt: skip
_MARGIN_FRAMES = 15  # context around the rest when picking its instants (the checks are local, +-5 frames)
_PENDING_MARKER = "PENDING_RECALIBRATION"


# What it is: everything one match needs to be replanned: the tracking context, the real world used to score the ghosts, the replanning
#   configuration and the defaults it was built with. Build it with ``prepare_match`` and pass it to ``rest_ghosts(model=...)``.
@dataclass
class MatchModel:
    context: MatchContext
    real_world: RealWorldD32
    config: MPCConfig
    defaults: dict
    match_id: int
    worlds: dict = field(default_factory=lambda: {True: {}, False: {}})  # cache of observed worlds, by attacking / defending


def _check_model(defaults: dict) -> None:
    model = defaults["model"]
    if (model["defence_variant"], model["attack_offside"]) != (DEF_VARIANT, ATTACK_OFFSIDE):
        raise ValueError(f"the defaults describe the model {model['defence_variant']}/{model['attack_offside']}, the engine is {DEF_VARIANT}/{ATTACK_OFFSIDE}")


def _check_frames(frames: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in frames.columns]
    if missing:
        raise ValueError(f"frames lacks the column(s) {missing}: use the table written by process_match (processed tracking of one match)")
    if frames["match_id"].nunique() != 1:
        raise ValueError("frames must hold a single match")


# What it does: a table (player_id, v_max, a0, d_max) with the median physical profile of each player's position group.
def _default_profiles(frames: pd.DataFrame, defaults: dict) -> pd.DataFrame:
    by_position = defaults["physical_profile"]["by_position"]
    group = frames.dropna(subset=["position_group"]).drop_duplicates("player_id").set_index("player_id")["position_group"].astype(str)
    rows = [{"player_id": int(p), **by_position[g]} for p, g in group.items() if g in by_position]
    return pd.DataFrame(rows, columns=["player_id", "v_max", "a0", "d_max"])


def prepare_match(frames: pd.DataFrame, pitch: tuple | None = None, profiles: pd.DataFrame | None = None, defaults: dict | None = None) -> MatchModel:
    """Build the model of one match (the slow part: causal velocities and the tracking indices; a few seconds).

    Parameters
    ----------
    frames
        The processed tracking of ONE match, as written by ``process_match`` (columns in ``REQUIRED_COLUMNS``; home attacks towards +x).
    pitch
        ``(length, width)`` in metres; the study's pitch by default.
    profiles
        Optional table ``player_id, v_max, a0, d_max``. By default every outfield player gets the median profile of the position group.
    defaults
        Optional replacement for ``load_defaults()``.
    """
    defaults = load_defaults() if defaults is None else defaults
    _check_model(defaults)
    _check_frames(frames)
    length, width = pitch or (DEFAULT_PITCH_LENGTH_M, DEFAULT_PITCH_WIDTH_M)
    cfg = MPCConfig(**defaults["model"]["replan"])
    damping = defaults["damping"]
    k_m = (float(damping["k_s"]), float(damping["m"]))
    profiles = _default_profiles(frames, defaults) if profiles is None else profiles
    context = MatchContext.build(
        frames, profiles, float(length), float(width), int(damping["estimator_window"]), int(damping["estimator_order"]),
        {("causal", cfg.predict_s): k_m}, XThreat(default_threat_surface()),
    )  # fmt: skip
    return MatchModel(context, RealWorldD32(context.builders["stored"], context.grid), cfg, defaults, int(frames["match_id"].iloc[0]))


def _rest_info(rest) -> dict:
    if isinstance(rest, pd.DataFrame):
        if len(rest) != 1:
            raise ValueError(f"expected a single rest, got a table with {len(rest)} rows")
        rest = rest.iloc[0]
    row = dict(rest)
    start = row["rest_start"] if "rest_start" in row else row.get("start")
    for name, value in (("player_id", row.get("player_id")), ("period", row.get("period")), ("start (or rest_start)", start)):
        if value is None or pd.isna(value):
            raise ValueError(f"the rest lacks {name!r}")
    if "end" in row and pd.notna(row["end"]):
        end = int(row["end"])
    elif "n_frames" in row and pd.notna(row["n_frames"]):
        end = int(start) + int(row["n_frames"]) - 1
    else:
        raise ValueError("the rest needs 'end' (last frame) or 'n_frames'")
    return {**row, "player_id": int(row["player_id"]), "period": int(row["period"]), "start": int(start), "end": end}


# What it does: the instants of the rest (one per second inside it, as in the study) with the measures of the ghosts and of
#   what the player did. Same selection rules as ``compute_space_instants``; NaN measures where the world was not observed.
def _score_instants(model: MatchModel, frames: pd.DataFrame, info: dict) -> pd.DataFrame:
    ctx, pid, period, start, end = model.context, info["player_id"], info["period"], info["start"], info["end"]
    near = frames[(frames["period"] == period) & (frames["frame"] >= start - _MARGIN_FRAMES) & (frames["frame"] <= end + HORIZON_FRAMES + _MARGIN_FRAMES)]
    one = pd.DataFrame([{"player_id": pid, "period": period, "start": start, "n_frames": end - start + 1}])
    table, _ = candidate_instants(near, one, horizon_frames=HORIZON_FRAMES, choice_step=SPACE_CHOICE_STEP_FRAMES, end_conf=MIN_CONF, also=pd.DataFrame({"player_id": [], "frame": []}))
    table = table[table["is_rest"] & table["grid"] & (table["player_id"] == pid) & (table["rest_start"] == start)]
    stored, rows = ctx.builders["stored"], []
    for (frame, team, moment), group in table.groupby(["frame", "team", "moment"], sort=True):
        attacking = moment.startswith("off")
        sign = 1.0 if team == "home" else -1.0
        scored = score_group(ctx, model.real_world, int(frame), team, attacking, [(pid, period)], MODES, model.config, model.worlds[attacking], DEF_VARIANT, ATTACK_OFFSIDE)[0]
        row = group.iloc[0]
        st = stored.state(int(frame), team)
        energy = factual_path(ctx.arrays["stored"], ctx.row_of[(pid, period, int(frame))], sign)[2]
        attack_sign = 1.0 if attacking else -1.0
        rows.append({
            "match_id": model.match_id, "frame": int(frame), "period": period, "player_id": pid, "team": team, "moment": moment,
            "position_group": row["position_group"], "is_rest": True, "rest_start": start,
            "factual_eligible": bool(row["factual_eligible"] and np.isfinite(energy)),
            "ball_xt": float(ctx.xt.value(attack_sign * st.ball_x, attack_sign * st.ball_y)) if np.isfinite(st.ball_x) else np.nan, **scored,
        })  # fmt: skip
    return pd.DataFrame(rows)


# What it does: the tercile and δ of each instant from the packaged thresholds (the same for every match: no leave-one-out).
def _thresholds(defaults: dict, match_id: int) -> pd.DataFrame:
    rows = []
    for moment, block in defaults["reposition_thresholds"]["by_moment"].items():
        edge1, edge2 = block["tercile_edges"]
        rows += [{"moment": moment, "match_id": match_id, "tercile": k, "edge1": edge1, "edge2": edge2, "delta": d} for k, d in enumerate(block["delta"])]
    return pd.DataFrame(rows)


def _classify(model: MatchModel, table: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    table = readings_d27(table)
    table = with_thresholds(table, _thresholds(model.defaults, model.match_id))
    rests = classify_reposition(table).merge(run_reading(table), on=REST_KEYS, how="left")
    rests = attach_peak(rests, table)
    return table, rests.iloc[0]


# What it does: the rest as one dict ready for ``select_clips`` / ``plot_rest_clip``, with English class labels.
def _rest_row(info: dict, found: pd.Series, match_id: int) -> dict:
    label = found["class"]
    keep = ("team", "position_group", "moment_onset", "crosses_moment", "duration", "frac_detected", "mean_conf")
    row = {"match_id": match_id, "player_id": info["player_id"], "period": info["period"], "rest_start": info["start"], **{k: info[k] for k in keep if k in info}}
    for column in ("n_instants", "excess", "co_walk_rep", "delta_rep", "peak_frame", "peak_moment", "peak_tercile", "best_walk", "run_dv", "run_de", "run_ratio", "run_frame", "peak_signal_m", "peak_empty", "peak_away", "peak_overlap"):
        row[column] = found[column]
    row["inconclusive"] = None if pd.isna(found["inconclusive"]) else bool(found["inconclusive"])
    row["class"] = None if pd.isna(label) else str(label)
    return row


def _warn_pending(defaults: dict) -> None:
    if _PENDING_MARKER in defaults["reposition_thresholds"]:
        warnings.warn(
            "the reposition thresholds (delta by moment and tercile) are still pending for the adopted model (marker PENDING_RECALIBRATION in defaults.json): "
            "the verdicts use values not recomputed with it", UserWarning, stacklevel=3,
        )  # fmt: skip


def rest_ghosts(frames: pd.DataFrame, rest, model: MatchModel | None = None, focus: str = "verdict", pitch: tuple | None = None, profiles: pd.DataFrame | None = None) -> dict:
    """Classify one rest and compute the ghosts to draw it, from the tracking of one match.

    Parameters
    ----------
    frames
        Processed tracking of ONE match (``process_match``); see ``prepare_match``.
    rest
        One rest: a row of the table of rest periods (``player_id``, ``period``, ``start`` or ``rest_start``, ``end`` or ``n_frames``;
        ``team``, ``moment_onset``, ``duration``, ``frac_detected``, ``mean_conf`` are passed through when present).
    model
        The result of ``prepare_match`` (build it once and reuse it for many rests); by default it is built here.
    focus
        ``"verdict"`` (default): the ghosts at the peak of the verdict. ``"run"``: at the best moment to set off (``category`` becomes
        ``run_opportunity``).
    pitch, profiles
        Only used when ``model`` is not given (see ``prepare_match``).

    Returns
    -------
    dict with
    ``rest``    the rest as a dict for ``plot_rest_clip`` (``class`` is ``"well_positioned"`` / ``"reposition"`` / ``None`` when no instant
                was usable; ``excess``, ``peak_frame``, ``inconclusive``, ``run_dv``, ``category`` and ``clip_frame`` filled in);
    ``ghosts``  ``{"pause", "run", "chaser"}``, each an array of shape (31, 2) in the player team's view, one point every 0.1 s from
                ``clip_frame``; only what beats what the player did is included (the pause when its value is above the real one, the
                run when it is above both), and ``chaser`` only when attacking and the highlighted ghost is marked;
    ``instants`` the table of the rest's instants with the readings (``co_walk``, ``delta``, ``tercile``, ...).
    Without a verdict (or without a run opportunity, with ``focus="run"``) ``ghosts`` is empty.
    """
    if focus not in FOCUS:
        raise ValueError(f"focus must be one of {FOCUS}, got {focus!r}")
    defaults = load_defaults() if model is None else model.defaults
    _warn_pending(defaults)
    model = prepare_match(frames, pitch, profiles, defaults) if model is None else model
    info = _rest_info(rest)
    scored = _score_instants(model, frames, info)
    if scored.empty:
        found = pd.Series({c: np.nan for c in ("class", "n_instants", "excess", "co_walk_rep", "delta_rep", "peak_frame", "peak_moment", "peak_tercile", "best_walk", "run_dv", "run_de", "run_ratio", "run_frame", "peak_signal_m", "inconclusive", "peak_empty", "peak_away", "peak_overlap")})
        return {"rest": _rest_row(info, found, model.match_id), "ghosts": {}, "instants": scored}
    table, found = _classify(model, scored)
    row = _rest_row(info, found, model.match_id)
    wanted = found["run_frame"] if focus == "run" else found["peak_frame"]
    row["category"] = "run_opportunity" if focus == "run" else ("reposition" if row["class"] == "reposition" else "well_positioned")
    if row["class"] is None or pd.isna(wanted) or (focus == "run" and not found["run_dv"] > 0):
        return {"rest": row, "ghosts": {}, "instants": table}
    frame = int(wanted)
    row["clip_frame"] = frame
    return {"rest": row, "ghosts": _ghosts_at(model, table[table["frame"] == frame].iloc[0], info, focus), "instants": table}


# What it does: the ghosts of one instant (replanned again with the same engine and checked against the measures of the instant).
def _ghosts_at(model: MatchModel, at: pd.Series, info: dict, focus: str) -> dict:
    ctx, pid, period, frame, team = model.context, info["player_id"], info["period"], int(at["frame"]), str(at["team"])
    attacking = str(at["moment"]).startswith("off")
    walk, fact, run = float(at["walk_v"]), float(at["fact_v"]), float(at["run_v"])
    shown = {"walk": bool(walk > fact), "run": bool(run > np.fmax(walk, fact))}  # NaN compares false: not shown
    modes = tuple(m for m in MODES if shown[m])
    if not modes:
        return {}
    planned = replan_group(ctx.builders["causal"], frame, team, [(pid, m) for m in modes], attacking, ctx.damping[("causal", model.config.predict_s)], ctx.grid, model.config, model.worlds[attacking], ctx.first_frame[period])
    ghosts, kept = {}, {}
    for mode, g in zip(modes, planned):
        if g["unobserved"]:
            continue
        if not (np.isclose(g["pos"][-1, 0], at[f"{mode}_end_x"], atol=1e-6) and np.isclose(g["pos"][-1, 1], at[f"{mode}_end_y"], atol=1e-6)):
            raise RuntimeError(f"the {mode} ghost does not reproduce the measures of the instant (frame {frame})")
        ghosts["pause" if mode == "walk" else "run"] = np.asarray(g["pos"], float)
        kept[mode] = g
    main = "run" if focus == "run" and "run" in kept else ("walk" if "walk" in kept else next(iter(kept), None))
    if attacking and main is not None and kept[main]["marker"] is not None:
        start = ctx.builders["stored"].state(frame, team)
        marker, offset = kept[main]["marker"]
        ghosts["chaser"] = np.asarray(follow(start, int(np.flatnonzero(start.pid == marker)[0]), offset, kept[main]["pos"], kept[main]["vel"])[0], float)
    return ghosts

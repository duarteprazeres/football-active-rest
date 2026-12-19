"""Phase 3b: the final space model for the 20 matches (`compact_half_d33` defence + `dynamic_d33` attack), in the `space_d27` configuration.

NOTE (what changes and what does not): the configuration is that of `space_d27` (h = 3 s, causal replanning at 0.3 s, delay 0.3 s, prediction
1.0 s, same instants, same samples and seeds). Only the value changes: `def_variant = "compact_half_d33"` and
`attack_offside = "dynamic_d33"` (`space_d32`). Both modes are ALWAYS passed explicitly (the defaults of `space_d32` are those of an earlier trial).
This module does not change `space_d27`, `space_d32` or `space_mpc`: the `space_d27` path stays as it is.

NOTE (the shared world): `SpaceWorldD32` does not depend on the variant (only on the state, the damping and the prediction horizon; the variants
only change `evaluate_d32`), so a process's world cache serves any variant. Each process handles a single match (a single damping).

NOTE (the ruler for what the player did): when attacking, the real path and the rest ghost are evaluated with the rest rule (`allow_in_behind=False`: gate
at the destination, as in `space_d27`); only the run ghost uses the dynamic gate. This way `co_walk` (rest minus what he did) compares the two
on the same `space_d27` ruler and the gain of the dynamic offside only enters `dv_run`. It was the convention of the earlier highlighted plays. The 26th value
of the choice test (what he did) uses the same rest rule and does NOT enter the choice test (only the 25 actions).

NOTE (causality): same as `space_d27`: the planner only reads frames <= t_k - delay within the period; the real world is only evaluated after the match.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from football_active_rest.config import FRAME_RATE_HZ
from football_active_rest.energy import path_energy
from football_active_rest.simulate import WALK, observed_action
from football_active_rest.space_d27 import CONFIG, MODES, MatchContext, path_measures
from football_active_rest.space_d32 import RealWorldD32, SpaceWorldD32, replan_many_d32
from football_active_rest.space_mpc import MPCConfig
from football_active_rest.space_value import candidate_paths, factual_path

DEF_VARIANT = "compact_half_d33"
ATTACK_OFFSIDE = "dynamic_d33"
OFFICIAL_FOLDER = "d34"
FROZEN_FOLDERS = ("d27", "d32", "d33")  # nothing is ever written in these folders


# WHAT IT DOES: the causal replanning of several requests of the same team with the final model, with both modes EXPLICIT.
# PARAMETERS: like `replan_many` (`space_d27`), without `transition`/`defence` (`space_d32` does not accept them; with "d22"/"static" it reproduces `space_d27`);
#   `def_variant`/`attack_offside` only change in the parity tests.
def replan_group(
    builder, frame: int, team: str, requests: list, attacking: bool, damping: tuple, grid, config: MPCConfig = CONFIG,
    worlds: dict | None = None, period_start: int | None = None, def_variant: str = DEF_VARIANT, attack_offside: str = ATTACK_OFFSIDE,
) -> list:  # fmt: skip
    return replan_many_d32(builder, frame, team, requests, attacking, damping, grid, config, def_variant=def_variant, attack_offside=attack_offside, worlds=worlds, period_start=period_start)


# WHAT IT DOES: the same as `space_d27.score_group` (rest and run ghosts and what the player did, on the same ruler of the real world),
#   but with the final model: `rw` is the match's `RealWorldD32`. The outputs have the same column names as those of `space_d27`.
# PARAMETERS: `rows` [(player_id, period)]; `modes` subset of ("walk", "run"); `worlds` keeps worlds between calls.
def score_group(
    ctx: MatchContext, rw: RealWorldD32, frame: int, team: str, attacking: bool, rows: list, modes: tuple = MODES, config: MPCConfig = CONFIG,
    worlds: dict | None = None, def_variant: str = DEF_VARIANT, attack_offside: str = ATTACK_OFFSIDE,
) -> list:  # fmt: skip
    requests = [(pid, mode) for pid, _ in rows for mode in modes]
    start = ctx.first_frame[int(rows[0][1])]
    ghosts = replan_group(ctx.builders["causal"], frame, team, requests, attacking, ctx.damping[("causal", config.predict_s)], ctx.grid, config, worlds, start, def_variant, attack_offside)
    ruler = attack_offside if attacking else def_variant
    out = []
    for n, (pid, period) in enumerate(rows):
        mine = ghosts[n * len(modes) : (n + 1) * len(modes)]
        real_pos, real_vel = ctx.real_path(frame, team, pid, period)
        paths = [(real_pos, real_vel, None, False), *[(g["pos"], g["vel"], g["marker"], mode == "run") for mode, g in zip(modes, mine)]]
        along = rw.along_many(frame, team, pid, paths, attacking, def_rulers=(ruler,), attack_rulers=(ruler,))
        along = [{**a, "off" if attacking else "d22": a[ruler]} for a in along]  # `path_measures` reads "off" (attack) or "d22" (defence)
        row = {f"fact_{k}": v for k, v in path_measures(ctx, frame, team, pid, real_pos, real_vel, along[0], attacking).items()}
        for mode, g, a in zip(modes, mine, along[1:]):
            measures = path_measures(ctx, frame, team, pid, g["pos"], g["vel"], a, attacking)
            row |= {f"{mode}_{k}": (np.nan if g["unobserved"] else v) for k, v in measures.items()}
            row |= {f"{mode}_switches": int(np.sum(np.diff(g["actions"]) != 0)), f"{mode}_fallback": int(g["fallback"]), f"{mode}_unobserved": int(g["unobserved"]), f"{mode}_action0": int(g["actions"][0])}
        out.append(row)
    return out


# WHAT IT DOES: the same as `space_d27.choice_features` (V of the 25 actions and of what the player did, energy, distance to inertia, threat
#   placebo at the destination and observed action) with the final model's value. `source` "causal" or "stored".
# NOTE (the placebo): `x` is the same as in `space_d27` (threat at the destination with the static gate when attacking), so that the gain "V over xT + E + I"
#   changes only because of V (as in the earlier choice test). The world is `SpaceWorldD32` with `horizon_s = h`, as in that test.
# PARAMETERS: `worlds` (optional) keeps worlds per (source, h, frame, team).
def choice_features(
    ctx: MatchContext, frame: int, team: str, pid: int, period: int, attacking: bool, h: float, source: str, worlds: dict | None = None,
    def_variant: str = DEF_VARIANT, attack_offside: str = ATTACK_OFFSIDE,
) -> dict:  # fmt: skip
    st = ctx.builders[source].state(frame, team)
    i = st.index_of(pid)
    kinds, pos, vel = candidate_paths(st, i, h)
    real_pos, real_vel, _ = factual_path(ctx.arrays[source], ctx.row_of[(pid, period, frame)], 1.0 if team == "home" else -1.0, int(round(h * FRAME_RATE_HZ)))
    k, m = ctx.damping[(source, h)]
    key = (source, h, frame, team)
    worlds = {} if worlds is None else worlds
    if key not in worlds:
        if len(worlds) > 200:
            worlds.clear()
        worlds[key] = SpaceWorldD32(st, ctx.grid, k, m, horizon_s=h)
    world = worlds[key]
    all_pos, all_vel = np.concatenate([pos, real_pos[None]]), np.concatenate([vel, real_vel[None]])
    all_kinds = np.concatenate([kinds, [WALK]])  # what he did: rest rule
    out = world.evaluate_d32(i, attacking, all_pos, all_vel, kinds=all_kinds, def_variant=def_variant, attack_offside=attack_offside)
    end = all_pos[:, -1]
    if attacking:
        spot = np.asarray(ctx.grid.xt.value(end[:, 0], end[:, 1])) * world.offside_gate(end[:, 0])
    else:
        spot = np.asarray(ctx.grid.xt.value(-end[:, 0], -end[:, 1]))
    drift = np.array([st.x[i], st.y[i]]) + k * np.nan_to_num([st.vx[i], st.vy[i]])
    return {
        "v": out["v"], "e": np.r_[path_energy(np.hypot(vel[..., 0], vel[..., 1]))[0], 0.0], "i": np.hypot(end[:, 0] - drift[0], end[:, 1] - drift[1]),
        "x": spot, "observed": observed_action(pos[:, -1, 0], pos[:, -1, 1], real_pos[-1, 0], real_pos[-1, 1]),
    }  # fmt: skip


# WHAT IT DOES: the output folder of the final run. By default `d34`; in smoke mode `d34/smoke`. NEVER writes in `d27`, `d32` or `d33` (nor inside them),
#   smoke mode never uses the official folder and the official run never uses the smoke one.
def output_folder(processed: Path, out: Path | None, smoke: bool) -> Path:
    official = Path(processed) / OFFICIAL_FOLDER
    folder = Path(out) if out else (official / "smoke" if smoke else official)
    resolved = folder.resolve()
    for name in FROZEN_FOLDERS:
        frozen = (Path(processed) / name).resolve()
        if resolved == frozen or frozen in resolved.parents:
            raise ValueError(f"the final run does not write in {frozen} (frozen artefact)")
    if smoke and resolved == official.resolve():
        raise ValueError(f"`--smoke` cannot write in the official folder {official}: use the default ({official / 'smoke'}) or another `--out`")
    if not smoke and resolved == (official / "smoke").resolve():
        raise ValueError(f"the official run cannot use the smoke folder {folder}")
    return folder

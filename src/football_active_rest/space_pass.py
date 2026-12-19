"""Phase 3b: is there a pass for the suggested run? Informative: it changes neither V nor any class.

NOTE (the idea): V says how much threatening space the team would come to control. A coach also wants to know whether the carrier
has time to play and whether the ball gets there, or whether the run only serves to drag the marker.

NOTE (the world): P(pass) is evaluated in the world projected at the end of the window (origin and opponents advanced, marker where he
ends up chasing, player at the run's destination), with the Phase 2 pass model. The pressure on the carrier is the current one (t).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from football_active_rest.geometry import arrival_times
from football_active_rest.passing import PassModel, XThreat, compute_options
from football_active_rest.space_value import SpaceWorld, candidate_paths

PASS_VIABLE = 0.5
PRESSED_S = 1.5  # the carrier is under pressure if the fastest opponent reaches him in less than this
OFFSIDE_MARGIN_M = 0.5
LABELS = ("no_carrier", "offside", "viable_pass", "drag", "no_clear_pass")


# WHAT IT DOES: how many metres a destination is beyond the offside line (0 if it is not in an offside position).
def beyond_line(world: SpaceWorld, x: float) -> float:
    if x <= max(0.0, world.st.ball_x):
        return 0.0
    over = float(x - world.offside_line)
    return over if over > OFFSIDE_MARGIN_M else 0.0


# WHAT IT DOES: the time (s) the fastest opponent takes to reach the pass origin at t, and who the origin is (-1 if there is none,
#   if it is the player himself or if he is not on his team).
def carrier(world: SpaceWorld, i: int) -> tuple[int, float]:
    st = world.st
    src = int(st.pass_source)
    if src < 0 or src == i or not st.own[src] or not np.isfinite(st.ball_x):
        return -1, float("nan")
    opponents = st.team(False)
    return src, float(arrival_times(st, [st.x[src]], [st.y[src]])[opponents, 0].min())


# WHAT IT DOES: P(pass) from the origin to player `i` placed at the end of a path, in the projected world.
# INPUT -> OUTPUT: world, index, origin, destination (2,), final velocity (2,), marker (index or -1) and his final state
#   -> probability (NaN if the player is not an option).
def pass_to(world: SpaceWorld, i: int, source: int, end, end_vel, marker: int, marker_end, marker_vel, xt: XThreat, model: PassModel) -> float:
    st = world.st
    x, y, vx, vy = world.x.copy(), world.y.copy(), world.vx.copy(), world.vy.copy()
    x[i], y[i], vx[i], vy[i] = end[0], end[1], end_vel[0], end_vel[1]
    if marker >= 0:
        x[marker], y[marker], vx[marker], vy[marker] = marker_end[0], marker_end[1], marker_vel[0], marker_vel[1]
    later = replace(st, x=x, y=y, vx=vx, vy=vy, ball_x=float(x[source]), ball_y=float(y[source])).with_carrier(source)
    options = compute_options(later, xt, model)
    if options is None:
        return float("nan")
    hit = np.flatnonzero(options.idx == i)
    return float(options.p[hit[0]]) if len(hit) else float("nan")


# WHAT IT DOES: the label of a run, in a fixed priority order.
def run_label(source: int, beyond: float, p: float, drag: float, dv: float) -> str:
    if source < 0 or not np.isfinite(p):
        return LABELS[0]
    if beyond > 0:
        return LABELS[1]
    if p >= PASS_VIABLE:
        return LABELS[2]
    if dv > 0 and drag >= 0.5 * dv:
        return LABELS[3]
    return LABELS[4]


# WHAT IT DOES: the pass context of a run path against a rest one, both already evaluated in the frame's world.
# PARAMETERS: `pos`, `vel` (2, T, 2): the run first, the way of resting after.
# OUTPUT: dict: p, carrier_s, source, beyond, drag (part of ΔV that comes from the marker), dv, label.
def run_context(world: SpaceWorld, i: int, pos: np.ndarray, vel: np.ndarray, xt: XThreat, model: PassModel) -> dict:
    out = world.evaluate(i, True, pos, vel)
    source, seconds = carrier(world, i)
    beyond = beyond_line(world, float(pos[0, -1, 0]))
    j = out["marker"]
    p = float("nan")
    if source >= 0:
        marker_end, marker_vel = (out["marker_end"][0], out["marker_vel"][0]) if j >= 0 else (None, None)
        p = pass_to(world, i, source, pos[0, -1], vel[0, -1], j, marker_end, marker_vel, xt, model)
    dv, drag = float(out["v"][0] - out["v"][1]), float(out["drag"][0] - out["drag"][1])
    return {"p": p, "carrier_s": seconds, "source": source, "beyond": beyond, "drag": drag, "dv": dv, "label": run_label(source, beyond, p, drag, dv)}


# WHAT IT DOES: the same for two actions of the grid (the best run and the best way of resting of an instant).
def grid_run_context(world: SpaceWorld, i: int, run_action: int, walk_action: int, xt: XThreat, model: PassModel) -> dict:
    _, pos, vel = candidate_paths(world.st, i)
    return run_context(world, i, pos[[run_action, walk_action]], vel[[run_action, walk_action]], xt, model)

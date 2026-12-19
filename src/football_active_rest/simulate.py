"""Phase 3: the movements a player could have made in the next 2 s, with HIS OWN physical profile.

NOTE (the trajectory, in closed form): point mass. If the action is not what the player is already doing, he keeps his
velocity during the reaction time. Then, IN THE requested DIRECTION, the opposing component is cancelled by braking (`d_max`) and only
then does he accelerate with `dv/dt = a0 (1 - v / v_max)` up to the target speed (or brake down to it): it is the same calculation as
`time_to_reach` integrated over time. The PERPENDICULAR component decays by braking at the same time: inertia pushes the
player sideways but does not delay the advance. (Braking it first, before accelerating, failed on physical realism:
86% of real runs covered; earlier configuration.) "Stay" brakes all velocity.

ACTIONS (25 in the simplified version): stay; walk, run (60% of v_max) and sprint in `n_directions` directions, measured
from the direction of the opponent's goal (0° = straight ahead), to be comparable across players.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from football_active_rest.config import (
    HORIZON_S,
    N_DIRECTIONS,
    PATH_TIMES_S,
    REACTION_TIME_S,
    REST_SPEED_KMH,
    RUN_FRACTION,
    SAME_DIRECTION_DEG,
    SIM_DT_S,
    SPRINT_CLASS_FRACTION,
    STILL_SPEED_MS,
    WALK_CLASS_SPEED_MS,
)
from football_active_rest.energy import path_energy
from football_active_rest.geometry import FrameState

STAY, WALK, RUN, SPRINT = 0, 1, 2, 3
KIND_NAMES = ("stay", "walk", "run", "sprint")


# WHAT IT DOES: the actions as (kind, angle in degrees relative to the opponent's goal); the first is stay.
def action_set(n_directions: int = N_DIRECTIONS) -> tuple[np.ndarray, np.ndarray]:
    angles = np.arange(n_directions) * 360.0 / n_directions
    kinds = np.r_[STAY, np.repeat([WALK, RUN, SPRINT], n_directions)]
    return kinds.astype(int), np.r_[0.0, np.tile(angles, 3)]


# WHAT IT DOES: position (displacement) and velocity at times `t` for several actions from the same initial velocity.
# PARAMETERS: `v0` (2,) or (K, 2); `direction` (K, 2) unit; `target` (K,) target speed; `sprint` (K,) bool (no target
#   below v_max); `stay` (K,) bool; `reaction` (K,) s; profile `a0`, `v_max`, `d_max` scalars or (K,).
# OUTPUT: (displacement (K, T, 2), velocity (K, T, 2)).
def trajectories(t, v0, direction, target, sprint, stay, reaction, a0, v_max, d_max):
    t = np.asarray(t, float)[None, :]  # (1, T)
    d = np.asarray(direction, float)
    k = len(d)
    v0 = np.broadcast_to(np.asarray(v0, float), (k, 2))
    a0, vm, dm = (np.broadcast_to(np.asarray(x, float), (k,))[:, None] for x in (a0, v_max, d_max))
    stay = np.asarray(stay, bool)[:, None]
    tau = np.asarray(reaction, float)[:, None]
    u0 = (v0 * d).sum(axis=1)[:, None]
    pos = np.where(stay, 0.0, np.maximum(u0, 0.0))  # velocity that already serves the direction
    bad = np.where(stay, v0, np.minimum(u0, 0.0) * d)  # what is braked before accelerating: the opposing component (stay: all of it)
    side = np.where(stay, 0.0, v0 - u0 * d)  # the perpendicular component is braked in parallel
    goal = np.where(stay, 0.0, np.where(np.asarray(sprint, bool)[:, None], np.maximum(vm, pos), np.asarray(target, float)[:, None]))

    te = np.clip(t - tau, 0.0, None)
    tb = np.hypot(bad[:, 0], bad[:, 1])[:, None] / dm
    tbe = np.minimum(te, tb)
    safe_tb = np.where(tb > 0, tb, 1.0)
    bad_left = np.where(tb > 0, 1.0 - tbe / safe_tb, 0.0)
    bad_run = np.where(tb > 0, tbe - tbe**2 / (2.0 * safe_tb), 0.0)
    t2 = te - tbe

    rate = a0 / vm
    up = pos < goal  # accelerate up to the target
    reachable = up & (goal < vm)
    ratio = np.where(reachable, (vm - goal) / np.where(reachable, vm - pos, 1.0), 1.0)
    t_hit_up = np.where(reachable, -np.log(np.where(reachable, ratio, 1.0)) / rate, np.inf)
    ta = np.minimum(t2, t_hit_up)
    u_up = vm - (vm - pos) * np.exp(-rate * ta)
    x_up = vm * ta - (vm - pos) * (1.0 - np.exp(-rate * ta)) / rate + goal * (t2 - ta)
    down = pos > goal  # brake down to the target
    td = np.minimum(t2, np.where(down, (pos - goal) / dm, 0.0))
    u_down = pos - dm * td
    x_down = pos * td - 0.5 * dm * td**2 + goal * (t2 - td)
    u = np.where(up, np.where(t2 > t_hit_up, goal, u_up), np.where(down, np.where(t2 > td, goal, u_down), pos))
    x = np.where(up, x_up, np.where(down, x_down, pos * t2))

    ts = np.hypot(side[:, 0], side[:, 1])[:, None] / dm
    tse = np.minimum(te, ts)
    safe_ts = np.where(ts > 0, ts, 1.0)
    side_left = np.where(ts > 0, 1.0 - tse / safe_ts, 0.0)
    side_run = np.where(ts > 0, tse - tse**2 / (2.0 * safe_ts), 0.0)

    waiting = np.minimum(t, tau)
    along = pos * tbe + x
    disp = v0[:, None, :] * waiting[..., None] + bad[:, None, :] * bad_run[..., None] + side[:, None, :] * side_run[..., None] + d[:, None, :] * along[..., None]
    after = bad[:, None, :] * bad_left[..., None] + side[:, None, :] * side_left[..., None] + d[:, None, :] * u[..., None]
    vel = np.where((te > 0)[..., None], after, v0[:, None, :])
    return disp, vel


# WHAT IT DOES: the reaction time of each action: 0 if it is what the player is already doing (same intensity class and, when
#   moving, direction within SAME_DIRECTION_DEG), otherwise `reaction`.
def reaction_times(v0, v_max: float, kinds: np.ndarray, direction: np.ndarray, reaction: float = REACTION_TIME_S) -> np.ndarray:
    speed = float(np.hypot(v0[0], v0[1]))
    if speed < STILL_SPEED_MS:
        now = STAY
    elif speed < WALK_CLASS_SPEED_MS:
        now = WALK
    elif speed < SPRINT_CLASS_FRACTION * v_max:
        now = RUN
    else:
        now = SPRINT
    aligned = np.ones(len(kinds), bool)
    if now != STAY:
        cos = (direction @ np.asarray(v0, float)) / speed
        aligned = cos > np.cos(np.deg2rad(SAME_DIRECTION_DEG))
    return np.where((kinds == now) & aligned, 0.0, reaction)


# WHAT IT IS: a player's alternatives at an instant, from his team's perspective.
#   x, y, vx, vy: state at the end of the horizon (position clipped to the pitch); path: positions at PATH_TIMES_S;
#   energy / walk_energy: J/kg of the path (the second is the part done at rest speed); clipped: steps with clipped ES.
@dataclass
class Moves:
    kind: np.ndarray
    angle: np.ndarray
    x: np.ndarray
    y: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    path: np.ndarray  # (K, len(PATH_TIMES_S), 2)
    energy: np.ndarray
    walk_energy: np.ndarray
    clipped: np.ndarray
    reaction: np.ndarray

    @property
    def is_rest(self) -> np.ndarray:  # actions compatible with staying at rest: stay and walk
        return self.kind <= WALK


# WHAT IT DOES: simulates the actions of player `i` of state `state` over `horizon` seconds, with his profile.
# INPUT -> OUTPUT: FrameState, index -> Moves.
def simulate_moves(
    state: FrameState, i: int, horizon: float = HORIZON_S, n_directions: int = N_DIRECTIONS,
    walk_ms: float = REST_SPEED_KMH / 3.6, dt: float = SIM_DT_S, reaction: float = REACTION_TIME_S,
) -> Moves:  # fmt: skip
    kinds, angles = action_set(n_directions)
    p0 = np.array([state.x[i], state.y[i]])
    v0 = np.array([state.vx[i], state.vy[i]])
    forward = np.arctan2(-p0[1], state.length / 2 - p0[0])
    theta = forward + np.deg2rad(angles)
    d = np.column_stack([np.cos(theta), np.sin(theta)])
    vm = float(state.v_max[i])
    target = np.select([kinds == WALK, kinds == RUN, kinds == SPRINT], [walk_ms, RUN_FRACTION * vm, vm], 0.0)
    wait = reaction_times(v0, vm, kinds, d, reaction)
    t = np.linspace(0.0, horizon, int(round(horizon / dt)) + 1)
    disp, vel = trajectories(t, v0, d, target, kinds == SPRINT, kinds == STAY, wait, state.a0[i], vm, state.d_max[i])
    pos = p0 + disp
    pos[..., 0] = np.clip(pos[..., 0], -state.length / 2, state.length / 2)
    pos[..., 1] = np.clip(pos[..., 1], -state.width / 2, state.width / 2)
    energy, walk_energy, clipped = path_energy(np.hypot(vel[..., 0], vel[..., 1]), dt)
    marks = [int(round(s / horizon * (len(t) - 1))) for s in PATH_TIMES_S if s <= horizon + 1e-9]
    return Moves(kinds, angles, pos[:, -1, 0], pos[:, -1, 1], vel[:, -1, 0], vel[:, -1, 1], pos[:, marks, :], energy, walk_energy, clipped, wait)


# WHAT IT DOES: the observed action: the candidate whose destination is closest to the actual position at the end of the horizon.
def observed_action(x: np.ndarray, y: np.ndarray, actual_x: float, actual_y: float) -> int:
    return int(np.argmin((x - actual_x) ** 2 + (y - actual_y) ** 2))

"""Trial: the ghost that replans step by step, and the evaluation after the match.

NOTE (causality): at step t_k the planner reads the world at frame t_k - delay (the reaction) of a `FrameBuilder` with
causal velocities, projects the others a short time ahead, chooses the best alternative and executes only the next step.
No frame later than the observed one is read. The role (attacking or defending) and the marker are those of t.

NOTE (the evaluation): it is done AFTER the match, in the real world of each instant, without projection, for the ghost and for what the
player did. The real teammates reacted to the real player, not to the ghost: this is a bias that is stated openly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from football_active_rest.config import FRAME_RATE_HZ, REST_SPEED_KMH, RUN_FRACTION, SIM_DT_S, SPACE_HORIZON_S
from football_active_rest.geometry import FrameBuilder, FrameState
from football_active_rest.simulate import RUN, SPRINT, STAY, WALK, action_set, trajectories
from football_active_rest.space_value import SpaceWorld, ThreatGrid, chase, clip_to_pitch, line_allowed

MODES = ("walk", "run")
WORLD_CACHE = 64  # observed worlds kept between calls


# NOTE: the defaults are the final configuration: step 0.3 s, delay 0.3 s, prediction 1.0 s, 3 s window.
@dataclass(frozen=True)
class MPCConfig:
    step_s: float = 0.3
    delay_s: float = 0.3
    look_s: float = 1.0
    window_s: float = SPACE_HORIZON_S

    @property
    def predict_s(self) -> float:  # how far the others are projected from what was observed
        return self.delay_s + self.look_s


# WHAT IT DOES: the 25 actions from any state (p, v) of the player, WITHOUT additional reaction time (the delay is in the
#   information). Walking is at 6 km/h; running and sprinting as in the earlier candidate-path set.
# INPUT -> OUTPUT: state (profile and pitch), index, p (2,), v (2,), horizon -> (kinds (25,), positions (25, T, 2), velocities).
def lookahead_paths(state: FrameState, i: int, p: np.ndarray, v: np.ndarray, horizon: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kinds, angles = action_set()
    theta = np.arctan2(-p[1], state.length / 2 - p[0]) + np.deg2rad(angles)
    direction = np.column_stack([np.cos(theta), np.sin(theta)])
    vm = float(state.v_max[i])
    target = np.select([kinds == WALK, kinds == RUN, kinds == SPRINT], [REST_SPEED_KMH / 3.6, RUN_FRACTION * vm, vm], 0.0)
    t = np.linspace(0.0, horizon, int(round(horizon / SIM_DT_S)) + 1)
    disp, vel = trajectories(t, v, direction, target, kinds == SPRINT, kinds == STAY, np.zeros(len(kinds)), state.a0[i], vm, state.d_max[i])
    return kinds, clip_to_pitch(p + disp, state), vel


# WHAT IT DOES: the marker of `i` at t (assigned and at 12 m or less) and the distance he will keep, or None.
def marker_at(world: SpaceWorld, i: int) -> tuple[int, np.ndarray] | None:
    j = world.marker(i)
    if j < 0:
        return None
    st = world.st
    return int(st.pid[j]), np.array([st.x[j] - st.x[i], st.y[j] - st.y[i]])


# WHAT IT DOES: where the marker is at each sample of the path (position and velocity), chasing from t.
# INPUT -> OUTPUT: state at t, j, offset, path (T, 2) and velocities -> (q (T, 2), qv (T, 2)).
def follow(state0: FrameState, j: int, offset: np.ndarray, pos: np.ndarray, vel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    trace: list = []
    chase(state0, j, offset, pos[None], vel[None], trace=trace)
    q = np.stack(trace, axis=0)[:, 0]
    qv = np.diff(q, axis=0, prepend=q[:1]) / SIM_DT_S
    qv[0] = np.nan_to_num([state0.vx[j], state0.vy[j]])
    return q, qv


# WHAT IT DOES: the most recent observed frame in [wanted - 10, wanted], without leaving the period (`first` = first frame of the period).
# OUTPUT: the frame, or None if there is none (start of period or tracking failure). A frame later than `wanted` is NEVER read
#   (no falling back to the current frame, which would be a 0.3 s leak).
def _observed(builder: FrameBuilder, wanted: int, first: int | None = None) -> int | None:
    low = wanted - 10 if first is None else max(wanted - 10, first)
    for frame in range(wanted, low - 1, -1):
        if builder.has_frame(frame):
            return frame
    return None


# WHAT IT DOES: the path replanned step by step of ONE player from frame `frame0`.
# PARAMETERS: `mode` "walk" (stay and walk) or "run" (run and sprint); `damping` (k, m) for the horizon
#   `config.predict_s`; `transition` the T model for that horizon (only in the "ball" modes).
#   `defence` is the value used when defending ("ball" is the ball-transition value; "attackers" is the attacker-based one; "floor" the floor-based one, with `floor_s`).
#   `options` keeps, per step, the ends of the alternatives, their values (-inf if forbidden), the chosen one and the line used.
# OUTPUT: dict: pos, vel (31, 2); kinds and actions chosen per step; marker (id, offset) or None; fallback (steps in which
#   no alternative met the line rule); unobserved (steps without an observed frame, action -1: the instant is excluded);
#   last_read (the most recent frame read by each step, -1 in steps without a frame).
def replan(
    builder: FrameBuilder, frame0: int, team: str, player_id: int, mode: str, attacking: bool, damping: tuple[float, float],
    grid: ThreatGrid, transition=None, config: MPCConfig = MPCConfig(), defence: str = "ball", floor_s: float | None = None,
    period_start: int | None = None,
) -> dict:  # fmt: skip
    return replan_many(builder, frame0, team, [(player_id, mode)], attacking, damping, grid, transition, config, defence, floor_s, None, period_start)[0]


# WHAT IT DOES: the replanning of SEVERAL requests (player, mode) of the same team from the same frame, in joint steps:
#   the observed world of each step is built only once, and when defending a player's modes are evaluated in a single call.
#   It gives the same as `replan` request by request.
# PARAMETERS: `worlds` (optional) keeps worlds between calls; it can only be shared with the same builder, damping,
#   grid, value and transition. `period_start` is the first frame of the period of `frame0`: reading the world does not cross it
#   (without it, the frame is only required to exist).
# NOTE: if at a step there is no observed frame in [t_k - delay - 10, t_k - delay] within the period, the current frame is NOT read: the
#   step does not plan (the ghost continues with the velocity it had), counts in `unobserved` and the instant must be excluded.
def replan_many(
    builder: FrameBuilder, frame0: int, team: str, requests: list, attacking: bool, damping: tuple[float, float],
    grid: ThreatGrid, transition=None, config: MPCConfig = MPCConfig(), defence: str = "ball", floor_s: float | None = None,
    worlds: dict | None = None, period_start: int | None = None,
) -> list:  # fmt: skip
    if any(mode not in MODES for _, mode in requests):
        raise ValueError(f"modes must be in {MODES}")
    worlds = {} if worlds is None else worlds

    def world_at(frame: int) -> SpaceWorld:
        key = (frame, team, attacking)
        if key not in worlds:
            if len(worlds) >= WORLD_CACHE:
                worlds.clear()
            worlds[key] = SpaceWorld(builder.state(frame, team), grid, *damping, transition=transition, defence="attackers" if attacking else defence, floor_s=floor_s)
        return worlds[key]

    start = builder.state(frame0, team)
    marking = SpaceWorld(start, grid, 0.0, 1.0) if attacking else None
    per_step = int(round(config.step_s / SIM_DT_S))
    steps = int(round(config.window_s / config.step_s))
    delay = int(round(config.delay_s * FRAME_RATE_HZ))
    total = int(round(config.window_s / SIM_DT_S)) + 1
    ghosts = []
    for player_id, mode in requests:
        i0 = start.index_of(player_id)
        p, v = np.array([start.x[i0], start.y[i0]]), np.nan_to_num(np.array([start.vx[i0], start.vy[i0]]))
        marker = marker_at(marking, i0) if attacking else None
        ghosts.append({"player": player_id, "mode": mode, "p": p, "v": v, "pos": [p], "vel": [v], "marker": marker, "actions": [], "kinds": [], "fallback": 0, "unobserved": 0, "last_read": [], "options": []})

    for step in range(steps):
        now = frame0 + step * per_step
        seen = _observed(builder, now - delay, period_start)
        if seen is None:  # marked instant: the ghost does not see the world at this step
            for ghost in ghosts:
                ghost["unobserved"] += 1
                ghost["pos"].extend(ghost["p"] + ghost["v"] * SIM_DT_S * k for k in range(1, per_step + 1))
                ghost["vel"].extend([ghost["v"]] * per_step)
                ghost["p"] = ghost["p"] + ghost["v"] * SIM_DT_S * per_step
                ghost["actions"].append(-1)
                ghost["kinds"].append(-1)
                ghost["last_read"].append(-1)
                ghost["options"].append({"ends": np.empty((0, 2)), "values": np.empty(0), "best": 0, "line": float("nan")})
            continue
        world = world_at(seen)
        st = world.st
        by_player: dict = {}
        for ghost in ghosts:
            by_player.setdefault(ghost["player"], []).append(ghost)
        for player_id, mine in by_player.items():
            i = st.index_of(player_id)
            options = []
            for ghost in mine:
                kinds, paths, speeds = lookahead_paths(st, i, ghost["p"], ghost["v"], config.look_s)
                use = np.flatnonzero(kinds <= WALK if ghost["mode"] == "walk" else kinds > WALK)
                options.append((kinds, paths, speeds, use))
            if not attacking:  # no marker: everything belonging to the player in a single evaluation
                together = np.concatenate([paths[use] for _, paths, _, use in options])
                value = world.evaluate(i, False, together, np.concatenate([speeds[use] for _, _, speeds, use in options]), with_marker=False)["v"]
                drop = world.line_drop(i, together[:, -1, 0])
                cuts = np.cumsum([len(use) for *_, use in options])[:-1]
                values, drops = np.split(value, cuts), np.split(drop, cuts)
            else:
                values, drops = [], [None] * len(mine)
                for ghost, (_, paths, speeds, use) in zip(mine, options):
                    follower = None
                    marker = ghost["marker"]
                    if marker is not None and marker[0] in st.pid:
                        j, j0 = int(np.flatnonzero(st.pid == marker[0])[0]), int(np.flatnonzero(start.pid == marker[0])[0])
                        done = np.stack(ghost["pos"]), np.stack(ghost["vel"])
                        lead = [np.concatenate([a, np.repeat(a[-1:], total - len(a), axis=0)]) for a in done]
                        q, qv = follow(start, j0, marker[1], *lead)
                        follower = (j, marker[1], q[len(done[0]) - 1], qv[len(done[0]) - 1])
                    values.append(world.evaluate(i, True, paths[use], speeds[use], with_marker=False, follower=follower)["v"])
            line = world.mates_limit(i) if not attacking else float(np.nanmax([world.offside_line, st.ball_x, 0.0]))
            for ghost, (kinds, paths, speeds, use), value, drop in zip(mine, options, values, drops):
                if not attacking:
                    ghost["fallback"] += int(drop.min() > 0.5)
                    value = np.where(line_allowed(drop), value, -np.inf)
                at = int(np.argmax(value))
                best = int(use[at])
                ghost["options"].append({"ends": paths[use, -1], "values": value, "best": at, "line": line})  # for the animations
                ghost["pos"].extend(paths[best, 1 : per_step + 1])
                ghost["vel"].extend(speeds[best, 1 : per_step + 1])
                ghost["p"], ghost["v"] = paths[best, per_step], speeds[best, per_step]
                ghost["actions"].append(best)
                ghost["kinds"].append(int(kinds[best]))
                ghost["last_read"].append(seen)
    keep = ("marker", "actions", "kinds", "fallback", "unobserved", "last_read", "options")
    return [{"pos": np.stack(g["pos"]), "vel": np.stack(g["vel"]), **{k: g[k] for k in keep}} for g in ghosts]


# --- evaluation after the match -----------------------------------------------------------------------------------------


# WHAT IT IS: the real world of each frame (without projection), reused between instants.
class RealWorld:
    def __init__(self, builder: FrameBuilder, grid: ThreatGrid, transition):
        self.builder, self.grid, self.transition = builder, grid, transition
        self._cache: dict = {}

    def at(self, frame: int, team: str) -> SpaceWorld:
        key = (frame, team)
        if key not in self._cache:
            if len(self._cache) > 4000:
                self._cache.clear()
            defence = "ball" if self.transition is not None else "attackers"
            self._cache[key] = SpaceWorld(self.builder.state(frame, team), self.grid, 0.0, 1.0, transition=self.transition, defence=defence)
        return self._cache[key]

    # WHAT IT DOES: the rulers along a path, at frames frame0 + 1 ... frame0 + T - 1.
    # PARAMETERS: `marker` (id, offset) for a simulated path when attacking: the marker chases it; None = real world intact.
    # OUTPUT: dict of arrays (T - 1,): when defending `ball` and `d22` (values) and `behind` (m behind the real teammates' line);
    #   when attacking `off` (V) and `offside` (m beyond the real line); in both, `mate` and `foe` (distance to the nearest).
    def along(self, frame0: int, team: str, player_id: int, pos: np.ndarray, vel: np.ndarray, attacking: bool, marker=None) -> dict:
        return self.along_many(frame0, team, player_id, [(pos, vel, marker)], attacking)[0]

    # WHAT IT DOES: the same for several paths of the SAME player, in one pass over the frames. `rulers` limits the rulers when
    #   defending (the "ball" one needs a transition).
    def along_many(self, frame0: int, team: str, player_id: int, paths: list, attacking: bool, rulers: tuple = ("ball", "d22")) -> list:
        names = ("off", "offside", "mate", "foe") if attacking else (*rulers, "behind", "mate", "foe")
        length = len(paths[0][0])
        out = [{n: np.full(length - 1, np.nan) for n in names} for _ in paths]
        traces = []
        for pos, vel, marker in paths:
            trace = None
            if attacking and marker is not None:
                start = self.builder.state(frame0, team)
                trace = follow(start, int(np.flatnonzero(start.pid == marker[0])[0]), marker[1], pos, vel)
            traces.append(trace)
        stack_p, stack_v = np.stack([p for p, _, _ in paths]), np.stack([v for _, v, _ in paths])  # (K, T, 2)
        for s in range(1, length):
            frame = frame0 + s
            if not self.builder.has_frame(frame):
                continue
            world = self.at(frame, team)
            st = world.st
            if player_id not in st.pid:
                continue
            i = st.index_of(player_id)
            p, v = stack_p[:, s], stack_v[:, s]
            others = np.arange(st.n) != i
            distance = np.hypot(st.x[None, :] - p[:, :1], st.y[None, :] - p[:, 1:])
            mate, foe = distance[:, st.own & others].min(axis=1), distance[:, ~st.own].min(axis=1)
            one_p, one_v = p[:, None, :], v[:, None, :]
            if attacking:
                limit = float(np.nanmax([world.offside_line, st.ball_x, 0.0]))
                for k, (pos, vel, marker) in enumerate(paths):
                    follower = None
                    if traces[k] is not None and marker[0] in st.pid:
                        j = int(np.flatnonzero(st.pid == marker[0])[0])
                        follower = (j, marker[1], traces[k][0][s], traces[k][1][s])
                    out[k]["off"][s - 1] = world.evaluate(i, True, one_p[k : k + 1], one_v[k : k + 1], with_marker=False, follower=follower)["v"][0]
                    out[k]["offside"][s - 1] = max(float(p[k, 0]) - limit, 0.0)
            else:
                usual = world.defence
                for ruler in rulers:
                    world.defence = {"ball": "ball", "d22": "attackers"}[ruler]
                    values = world.evaluate(i, False, one_p, one_v)["v"]
                    for k in range(len(paths)):
                        out[k][ruler][s - 1] = values[k]
                world.defence = usual
                behind = world.line_drop(i, p[:, 0])
                for k in range(len(paths)):
                    out[k]["behind"][s - 1] = behind[k]
            for k in range(len(paths)):
                out[k]["mate"][s - 1], out[k]["foe"][s - 1] = mate[k], foe[k]
        return out

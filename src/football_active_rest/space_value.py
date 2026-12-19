"""Phase 3b: threat-weighted controlled space, in a world that advances 3 s.

NOTE: this is NOT the VR (frozen at tag v0.2-vr-frozen) nor a goal probability. It is a different question: if the player
went there, how much space, weighted by threat, would his team come to control?

NOTE (world C): the others advance with damped velocity, p + k v, with k and m estimated on other matches; when attacking, the
opponent marking the player chases his trajectory. Nothing uses the future of the others. What the player did (factual)
is evaluated in the same world: the marker chases the real path as he chases the simulated ones.

NOTE (the value): sum(team control x threat) x cell area. The "without the player" term of a marginal gain is the same
for all actions and cancels out in the logit and in the CO, so it is not computed, except where offside requires it: a player
in an offside position does not count, but the marker he dragged away stays far from the place he left.

NOTE (the offside line): it is that of the PROJECTED opponents, without the marker moved. If the gate counted the
dragged marker, the run he chases would never end up offside.

NOTE (when defending): the value is the conceded danger with a negative sign, and it counts the OWN team's offside line,
formed with the player where the alternative puts him: an opponent in an offside position does not count in the control
("attackers", the default). `defence` keeps the trial variants: "field" is the original one (whole pitch) and "cells" gives zero
value to the space behind the line. In addition, only alternatives that do not drop the offside line more than 0.5 m relative to the
teammates' line are SUGGESTED (`permitted_actions`); what the player did is not restricted.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from football_active_rest.action_values import reach_time
from football_active_rest.config import (
    BALL_SPEED_MS,
    CHASE_GAIN_S,
    DECISION_STEP_FRAMES,
    ES_LIMIT,
    FRAME_RATE_HZ,
    GRAVITY_MS2,
    LINE_DROP_MARGIN_M,
    LINE_PLAYER_MARGIN_M,
    MARKER_MAX_DIST_M,
    MIN_CONF,
    OFFSIDE_GATE_SIGMA_M,
    PASS_PREP_S,
    PC_CELL_M,
    PC_TAU_S,
    REACTION_TIME_S,
    REST_SPEED_KMH,
    RUN_FRACTION,
    SIM_DT_S,
    SPACE_CHOICE_STEP_FRAMES,
    SPACE_HORIZON_S,
    TERRAIN_KT,
)
from football_active_rest.energy import energy_cost_per_metre, path_energy
from football_active_rest.geometry import FrameBuilder, FrameState, arrival_times, marking_assignment
from football_active_rest.instants import candidate_instants
from football_active_rest.passing import XThreat
from football_active_rest.simulate import RUN, SPRINT, WALK, action_set, observed_action, reaction_times, trajectories


# WHAT IT DOES: energy (J/kg) of paths given by the velocity VECTOR: that of `path_energy` (tangential acceleration) plus the
#   cost of a slope equivalent to the normal acceleration (changing direction). In a straight line it equals `path_energy`.
# NOTE: a variant of the Phase 3b test. The di Prampero model is for straight-line running; adding the normal term is a
#   modelling option with no source to validate it.
# INPUT -> OUTPUT: equally spaced velocities (..., T, 2) -> energy (...).
def turning_energy(vel, dt: float = SIM_DT_S):
    vel = np.asarray(vel, float)
    speed = np.hypot(vel[..., 0], vel[..., 1])
    delta = vel[..., 1:, :] - vel[..., :-1, :]
    total2 = (delta[..., 0] ** 2 + delta[..., 1] ** 2) / dt**2
    tangential = (speed[..., 1:] - speed[..., :-1]) / dt
    normal = np.sqrt(np.maximum(total2 - tangential**2, 0.0))
    es = np.minimum(normal / GRAVITY_MS2, ES_LIMIT)
    mean = 0.5 * (speed[..., 1:] + speed[..., :-1])
    extra = (energy_cost_per_metre(es, TERRAIN_KT) - energy_cost_per_metre(0.0, TERRAIN_KT)) * mean * dt
    return path_energy(speed, dt)[0] + extra.sum(axis=-1)


# "ball", "ball_t" and "ball_n" are from the ball-transition trial: the attacker in an offside position still does not count and, in addition, the threat
#   is weighted by the ball transition (T) and/or the ball enters the control as a third competitor (n0).
BALL_MODES = ("ball", "ball_t", "ball_n")
# "floor" is the floor trial: like "attackers", with a constant floor c0 = exp(-t0 / tau) in the denominator, so that where no
#   opponent arrives in a time comparable to t0 the danger tends to zero.
DEFENCE_MODES = ("field", "cells", "attackers", *BALL_MODES, "floor")
DEFENCE_DEFAULT = "attackers"
HORIZON_FRAMES = int(round(SPACE_HORIZON_S * FRAME_RATE_HZ))
N_ACTIONS = 25
# V in world C; V in world C0; placebo; energy; distance to inertia; to the ball; and, only when defending (zero when attacking): drop of the
#   offside line relative to the projected line of the teammates, the same relative to the real line at t + 3 s, and opponents onside.
VECTORS = ("v", "n", "x", "e", "i", "b", "d", "dr", "o")
SPACE_ID_COLUMNS = (
    "match_id", "frame", "period", "player_id", "team", "moment", "position_group", "is_rest", "rest_start", "inside_rest",
    "in_choice", "grid", "is_obr", "context_conf", "factual_eligible", "observed", "real_dir", "residual", "marked", "ball_xt",
    "line_player", "opp_carrier_s", "mates_limit", "mates_limit_real",
)  # fmt: skip


# WHAT IT DOES: the alternatives that meet the line rule: drop up to `margin`. If none in the set meets it (the
#   player already starts far behind), those with a drop up to the minimum possible + `margin` remain.
# INPUT -> OUTPUT: drops (..., K) -> bool (..., K), with at least one True in each row.
def line_allowed(drop, margin: float = LINE_DROP_MARGIN_M) -> np.ndarray:
    drop = np.asarray(drop, float)
    least = drop.min(axis=-1, keepdims=True)
    return drop <= np.where(least <= margin, margin, least + margin)


# WHAT IT DOES: the 25 actions allowed by the line rule, applied separately to the ways of resting and to the runs.
# INPUT -> OUTPUT: drops (..., 25) -> bool (..., 25). When attacking the drops are zero and everything is allowed.
def permitted_actions(drop) -> np.ndarray:
    drop = np.asarray(drop, float)
    kinds = action_set()[0]
    out = np.zeros(drop.shape, bool)
    for cols in (np.flatnonzero(kinds <= WALK), np.flatnonzero(kinds > WALK)):
        out[..., cols] = line_allowed(drop[..., cols])
    return out


# WHAT IT DOES: the same for any set of paths (the flood): within `subset`, those that meet the rule.
# INPUT -> OUTPUT: world, index, whether the team attacks, paths (K, T, 2), mask (K,) -> bool (K,).
def permitted_paths(world, i: int, attacking: bool, pos: np.ndarray, subset: np.ndarray) -> np.ndarray:
    out = np.array(subset, bool)
    if not attacking and out.any():
        out[out] = line_allowed(world.line_drop(i, pos[out, -1, 0]))
    return out


# --- damping ------------------------------------------------------------------------------------------------------------


# WHAT IT DOES: the sums of ONE match for the least squares dp(h) = k v and v(t+h) = m v (outfield players, one per second,
#   detected and valid at both ends).
# INPUT -> OUTPUT: frames of a match -> (sum dp.v, sum v(t+h).v, sum v.v).
def damping_sums(frames: pd.DataFrame, horizon_frames: int = HORIZON_FRAMES) -> tuple[float, float, float]:
    f = frames[frames["role"].astype(str) != "GK"].sort_values(["player_id", "period", "frame"], kind="stable")
    key = f["player_id"].to_numpy(np.int64) * 10 + f["period"].to_numpy(np.int64)
    frame = f["frame"].to_numpy(np.int64)
    p = f[["x", "y"]].to_numpy(float)
    v = f[["vx", "vy"]].to_numpy(float)
    good = f["is_detected"].to_numpy(bool) & f["valid"].to_numpy(bool)
    r = np.flatnonzero(good & (frame % DECISION_STEP_FRAMES == 0))
    r = r[r + horizon_frames < len(f)]
    e = r + horizon_frames
    ok = (key[e] == key[r]) & (frame[e] - frame[r] == horizon_frames) & good[e]
    r, e = r[ok], e[ok]
    return float(((p[e] - p[r]) * v[r]).sum()), float((v[e] * v[r]).sum()), float((v[r] ** 2).sum())


# WHAT IT DOES: k (s) and m for match `match_id`, with the sums of all the OTHER matches.
def damping_for(sums: dict[int, tuple[float, float, float]], match_id: int) -> tuple[float, float]:
    rest = np.array([s for m, s in sums.items() if m != match_id])
    if len(rest) == 0:
        raise ValueError("damping needs at least one other match")
    k, m, den = rest.sum(axis=0)
    return float(k / den), float(m / den)


# --- trajectories, marker and control ---------------------------------------------------------------------------------------


# WHAT IT DOES: the full paths of the actions of player `i`: the same as `simulate_moves`, with all the samples.
# INPUT -> OUTPUT: state, index -> (kinds (K,), positions (K, T, 2) clipped to the pitch, velocities (K, T, 2)).
def candidate_paths(state: FrameState, i: int, horizon: float = SPACE_HORIZON_S) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    kinds, angles = action_set()
    p0 = np.array([state.x[i], state.y[i]])
    v0 = np.array([state.vx[i], state.vy[i]])
    theta = np.arctan2(-p0[1], state.length / 2 - p0[0]) + np.deg2rad(angles)
    d = np.column_stack([np.cos(theta), np.sin(theta)])
    vm = float(state.v_max[i])
    target = np.select([kinds == WALK, kinds == RUN, kinds == SPRINT], [REST_SPEED_KMH / 3.6, RUN_FRACTION * vm, vm], 0.0)
    wait = reaction_times(v0, vm, kinds, d, REACTION_TIME_S)
    t = np.linspace(0.0, horizon, int(round(horizon / SIM_DT_S)) + 1)
    disp, vel = trajectories(t, v0, d, target, kinds == SPRINT, kinds == 0, wait, state.a0[i], vm, state.d_max[i])
    return kinds, clip_to_pitch(p0 + disp, state), vel


def clip_to_pitch(pos: np.ndarray, state: FrameState) -> np.ndarray:
    out = np.array(pos, float)
    out[..., 0] = np.clip(out[..., 0], -state.length / 2, state.length / 2)
    out[..., 1] = np.clip(out[..., 1], -state.width / 2, state.width / 2)
    return out


# WHAT IT DOES: the final state of marker `j` for each player path: he continues with his velocity during the reaction
#   time; then copies the player's velocity (with the same delay) and corrects the initial distance, without exceeding his
#   v_max, a0 (1 - v / v_max) when accelerating and d_max when braking.
# INPUT -> OUTPUT: state, j, initial marker - player distance (2,), paths (K, T, 2) -> position and velocity (K, 2).
#   With a list in `trace` it also stores the position at each step (for the animations).
def chase(state: FrameState, j: int, offset: np.ndarray, lead_pos: np.ndarray, lead_vel: np.ndarray, dt: float = SIM_DT_S, trace: list | None = None):
    k, steps = lead_pos.shape[:2]
    lag = int(round(REACTION_TIME_S / dt))
    q = np.tile([state.x[j], state.y[j]], (k, 1)).astype(float)
    v = np.tile(np.nan_to_num([state.vx[j], state.vy[j]]), (k, 1))
    vm, a0, dm = float(state.v_max[j]), float(state.a0[j]), float(state.d_max[j])
    if trace is not None:
        trace.append(q.copy())
    for s in range(1, steps):
        if s > lag:
            want = lead_vel[:, s - lag] + (lead_pos[:, s - lag] + offset - q) / CHASE_GAIN_S
            speed = np.hypot(want[:, 0], want[:, 1])
            want = want * np.minimum(1.0, vm / np.maximum(speed, 1e-9))[:, None]
            dv = want - v
            now = np.hypot(v[:, 0], v[:, 1])
            limit = np.where((dv * v).sum(axis=1) >= 0, a0 * np.clip(1.0 - now / vm, 0.0, 1.0), dm) * dt
            size = np.hypot(dv[:, 0], dv[:, 1])
            v = v + dv * np.minimum(1.0, limit / np.maximum(size, 1e-9))[:, None]
        q = q + v * dt
        if trace is not None:
            trace.append(clip_to_pitch(q, state))
    return clip_to_pitch(q, state), v


def _influence(x, y, vx, vy, a0, v_max, d_max, cx, cy) -> np.ndarray:
    dx, dy = cx - (x + vx * REACTION_TIME_S), cy - (y + vy * REACTION_TIME_S)
    dist = np.hypot(dx, dy)
    v_par = (vx * dx + vy * dy) / np.where(dist > 1e-9, dist, 1.0)
    return np.exp(-(REACTION_TIME_S + reach_time(dist, v_par, a0, v_max, d_max)) / PC_TAU_S)


# WHAT IT IS: the grid of a pitch and the threat at each cell, from both perspectives.
class ThreatGrid:
    def __init__(self, length: float, width: float, xt: XThreat, cell: float = PC_CELL_M):
        gx = np.arange(-length / 2 + cell / 2, length / 2, cell)
        gy = np.arange(-width / 2 + cell / 2, width / 2, cell)
        gxx, gyy = np.meshgrid(gx, gy, indexing="ij")
        self.cx, self.cy, self.area, self.shape = gxx.ravel(), gyy.ravel(), cell * cell, gxx.shape
        self.attack = np.asarray(xt.value(self.cx, self.cy))  # our threat (we attack +x)
        self.defend = np.asarray(xt.value(-self.cx, -self.cy))  # the opponent's threat
        self.xt = xt


# WHAT IT DOES: the world of ONE frame, from a team's perspective, at the end of the horizon: the others advanced by damped
#   velocity and the influence sums, computed once for all players of that frame.
class SpaceWorld:
    def __init__(self, state: FrameState, grid: ThreatGrid, k: float, m: float, defence: str = DEFENCE_DEFAULT, transition=None, floor_s: float | None = None):
        if defence not in DEFENCE_MODES:
            raise ValueError(f"unknown defence mode {defence!r}")
        if defence in ("ball", "ball_t") and transition is None:
            raise ValueError(f"defence mode {defence!r} needs a ball transition model")
        if defence == "floor" and floor_s is None:
            raise ValueError("defence mode 'floor' needs floor_s (t0, seconds)")
        self.st, self.grid, self.defence, self.transition, self.floor_s = state, grid, defence, transition, floor_s
        self._ball = {}
        vx, vy = np.nan_to_num(state.vx), np.nan_to_num(state.vy)
        self.x = np.clip(state.x + k * vx, -state.length / 2, state.length / 2)
        self.y = np.clip(state.y + k * vy, -state.width / 2, state.width / 2)
        self.vx, self.vy = m * vx, m * vy
        self.influence = _influence(
            self.x[:, None], self.y[:, None], self.vx[:, None], self.vy[:, None],
            state.a0[:, None], state.v_max[:, None], state.d_max[:, None], grid.cx[None, :], grid.cy[None, :],
        )  # fmt: skip
        self.own_sum = self.influence[state.own].sum(axis=0)
        self.opp_sum = self.influence[~state.own].sum(axis=0)
        self.defenders = np.flatnonzero(~state.own)
        self._assign = None

    # WHAT IT DOES: the opponent chasing player `i` (assigned at t and close enough), or -1.
    def marker(self, i: int) -> int:
        if self._assign is None:
            self._assign = marking_assignment(self.st)
        j = int(self._assign[i])
        near = j >= 0 and np.hypot(self.st.x[j] - self.st.x[i], self.st.y[j] - self.st.y[i]) <= MARKER_MAX_DIST_M
        return j if near else -1

    # WHAT IT DOES: the offside line of the projected world: the second-deepest opponent, goalkeeper included, without
    #   the marker moved by any alternative.
    @property
    def offside_line(self) -> float:
        return float(np.sort(self.x[self.defenders])[-2])

    # WHAT IT DOES: the offside gate of each destination.
    def offside_gate(self, x: np.ndarray) -> np.ndarray:
        soft = 1.0 / (1.0 + np.exp(np.clip((x - self.offside_line) / OFFSIDE_GATE_SIGMA_M, -50, 50)))
        return np.where((x <= 0) | (x <= self.st.ball_x), 1.0, soft)

    # WHAT IT DOES: the OWN team's offside line when defending, with player `i` at each `x`: the second-deepest
    #   position, goalkeeper included. With s0 <= s1 the two deepest teammates without him, it is x clipped to [s0, s1].
    def own_line(self, i: int, x) -> np.ndarray:
        mates = np.flatnonzero(self.st.own)
        s0, s1 = np.sort(self.x[mates[mates != i]])[:2]
        return np.clip(np.asarray(x, float), s0, s1)

    # WHAT IT DOES: how far back an opponent may be onside (minimum x): the line, never beyond the halfway line or the ball (at t).
    def offside_limit(self, line) -> np.ndarray:
        ball = self.st.ball_x if np.isfinite(self.st.ball_x) else np.inf
        return np.minimum(np.asarray(line, float), min(ball, 0.0))

    # WHAT IT DOES: how many metres each destination `x` of player `i` drops the offside line relative to the teammates' line without him. Zero
    #   when what limits the offside line is the ball or the halfway line.
    def line_drop(self, i: int, x) -> np.ndarray:
        mates = np.flatnonzero(self.st.own)
        second = np.sort(self.x[mates[mates != i]])[1]
        return np.maximum(self.offside_limit(second) - self.offside_limit(self.own_line(i, x)), 0.0)

    # WHAT IT DOES: how far back the opponent may be onside with the line formed only by `i`'s teammates (projected or, with
    #   `later`, observed at t + 3 s; the ball is that of t). NaN if two teammates are missing.
    def mates_limit(self, i: int, later: FrameState | None = None) -> float:
        if later is None:
            xs = self.x[self.st.own & (np.arange(self.st.n) != i)]
        else:
            here = {int(p) for p in self.st.pid[self.st.own]} - {int(self.st.pid[i])}
            xs = later.x[np.array([int(p) in here for p in later.pid])]
        return float(self.offside_limit(np.sort(xs)[1])) if len(xs) >= 2 else float("nan")

    # WHAT IT DOES: the same drop against the line of the teammates OBSERVED in state `later` (t + 3 s), with the ball at t. It is only a
    #   signal for after the match: it does not enter V, δ or the classes. NaN if two teammates are missing.
    def real_drop(self, i: int, x, later: FrameState) -> np.ndarray:
        here = {int(p) for p in self.st.pid[self.st.own]} - {int(self.st.pid[i])}
        seen = np.array([int(p) in here for p in later.pid])
        x = np.asarray(x, float)
        if seen.sum() < 2:
            return np.full(x.shape, np.nan)
        s0, s1 = np.sort(later.x[seen])[:2]
        return np.maximum(self.offside_limit(s1) - self.offside_limit(np.clip(x, s0, s1)), 0.0)

    # WHAT IT DOES: how many opponents stay onside (gate > 0.5) with player `i` at each `x`.
    def opponents_onside(self, i: int, x) -> np.ndarray:
        return (self.opponent_gate(self.own_line(i, x), self.x[self.defenders]) > 0.5).sum(axis=1)

    # WHAT IT DOES: the time (s) the fastest teammate takes, at t, to reach the opposing pass origin (NaN if there is none).
    def opponent_carrier_s(self) -> float:
        src = int(self.st.pass_source)
        if src < 0 or self.st.own[src]:
            return float("nan")
        return float(arrival_times(self.st, [self.st.x[src]], [self.st.y[src]])[self.st.own, 0].min())

    # WHAT IT DOES: the opponent's gate (who attacks -x): 1 onside, 0 offside, smooth at the line. It is the mirror of
    #   `offside_gate`: in his own half or behind the ball he is always onside.
    # INPUT -> OUTPUT: rows (K,), x (M,) -> (K, M).
    def opponent_gate(self, line, x) -> np.ndarray:
        line, x = np.atleast_1d(np.asarray(line, float))[:, None], np.asarray(x, float)[None, :]
        soft = 1.0 / (1.0 + np.exp(np.clip((line - x) / OFFSIDE_GATE_SIGMA_M, -50, 50)))
        ball = self.st.ball_x if np.isfinite(self.st.ball_x) else np.inf
        return np.where((x >= 0) | (x >= ball), 1.0, soft)

    # WHAT IT DOES: the weight of each cell and the neutral term of the ball-transition modes, with the ball at t.
    def ball_terms(self, mode: str) -> tuple[np.ndarray, np.ndarray]:
        if mode not in self._ball:
            grid, bx, by = self.grid, self.st.ball_x, self.st.ball_y
            if not (np.isfinite(bx) and np.isfinite(by)):
                raise ValueError("the ball-aware defence value needs the ball position")
            weight = self.transition.density(bx, by, grid.cx, grid.cy) if mode in ("ball", "ball_t") else np.full(len(grid.cx), float(grid.area))
            neutral = np.zeros(len(grid.cx))
            if mode in ("ball", "ball_n"):
                neutral = np.exp(-(PASS_PREP_S + np.hypot(grid.cx - bx, grid.cy - by) / BALL_SPEED_MS) / PC_TAU_S)
            self._ball[mode] = (weight, neutral)
        return self._ball[mode]

    # WHAT IT DOES: the value when defending of each alternative (the "cells", "attackers" and ball variants).
    # INPUT -> OUTPUT: index, final x (K,), own influence without the player (1, cells) and his (K, cells) -> V (K,).
    def _defence_value(self, i: int, x: np.ndarray, own_without: np.ndarray, me: np.ndarray) -> np.ndarray:
        grid, own = self.grid, own_without + me
        if self.defence == "field":
            return ((own / (own + self.opp_sum + 1e-30)) @ grid.defend) * grid.area
        line = self.own_line(i, x)
        if self.defence in BALL_MODES:
            weight, neutral = self.ball_terms(self.defence)
            opponents = self.opponent_gate(line, self.x[self.defenders]) @ self.influence[self.defenders]
            return -(opponents / (own + opponents + neutral + 1e-30)) @ (weight * grid.defend)
        if self.defence == "floor":
            opponents = self.opponent_gate(line, self.x[self.defenders]) @ self.influence[self.defenders]
            return -((opponents / (own + opponents + np.exp(-self.floor_s / PC_TAU_S))) @ grid.defend) * grid.area
        if self.defence == "cells":
            conceded = (1.0 - own / (own + self.opp_sum + 1e-30)) * self.opponent_gate(line, grid.cx)
        else:
            opponents = self.opponent_gate(line, self.x[self.defenders]) @ self.influence[self.defenders]
            conceded = 1.0 - own / (own + opponents + 1e-30)
        return -(conceded @ grid.defend) * grid.area

    # WHAT IT DOES: the value of each alternative of player `i`.
    # INPUT -> OUTPUT: index, whether the team attacks, paths (K, T, 2) and velocities -> dict: `v` (world C), `n` (world C0,
    #   without marker), `x` (placebo: threat at the destination), `drag` (part of V that comes from the team's control WITHOUT the player because the
    #   marker moved; only when attacking), the player's `influence` (K, cells), `marked`, `marker_end`, `marker_vel`.
    #   `follower` imposes the marker, the distance to keep and the state he starts from: (j, offset (2,), q (2,), qv (2,)).
    def evaluate(self, i: int, attacking: bool, pos: np.ndarray, vel: np.ndarray, with_marker: bool = True, follower: tuple | None = None) -> dict:
        st, grid = self.st, self.grid
        end, end_v = pos[:, -1], vel[:, -1]
        k = len(end)
        me = _influence(end[:, 0:1], end[:, 1:2], end_v[:, 0:1], end_v[:, 1:2], st.a0[i], st.v_max[i], st.d_max[i], grid.cx[None, :], grid.cy[None, :])
        own_without = np.clip(self.own_sum - self.influence[i], 0.0, None)[None, :]
        opp_plain = np.broadcast_to(self.opp_sum, (k, len(grid.cx)))
        if follower is None:
            j = self.marker(i) if (attacking and with_marker) else -1
            offset, start = (np.array([st.x[j] - st.x[i], st.y[j] - st.y[i]]), st) if j >= 0 else (None, st)
        else:
            j, offset, q0, qv0 = follower
            start = st.moved(j, q0[0], q0[1], qv0[0], qv0[1])
            j = j if attacking else -1
        opp, q, qv = opp_plain, None, None
        if j >= 0:
            q, qv = chase(start, j, offset, pos, vel)
            theirs = _influence(q[:, 0:1], q[:, 1:2], qv[:, 0:1], qv[:, 1:2], st.a0[j], st.v_max[j], st.d_max[j], grid.cx[None, :], grid.cy[None, :])
            opp = np.clip(self.opp_sum - self.influence[j], 0.0, None) + theirs

        gate = self.offside_gate(end[:, 0]) if attacking else np.ones(k)

        def value(opponents):
            if not attacking:
                return self._defence_value(i, end[:, 0], own_without, me)
            with_me = (own_without + me) / (own_without + me + opponents + 1e-30)
            without = own_without / (own_without + opponents + 1e-30)
            return ((without + gate[:, None] * (with_me - without)) @ grid.attack) * grid.area

        v = value(opp)
        n = value(opp_plain) if j >= 0 else v
        drag = np.zeros(k)
        if attacking and j >= 0:
            moved = own_without / (own_without + opp + 1e-30) - own_without / (own_without + opp_plain + 1e-30)
            drag = (moved @ grid.attack) * grid.area
        if attacking:
            spot = np.asarray(grid.xt.value(end[:, 0], end[:, 1])) * gate
        else:
            spot = np.asarray(grid.xt.value(-end[:, 0], -end[:, 1]))
        return {"v": v, "n": n, "x": spot, "drag": drag, "influence": me, "marked": j >= 0, "marker_end": q, "marker_vel": qv, "marker": j}


# --- the instants of a match ---------------------------------------------------------------------------------------------


# WHAT IT DOES: what the player did from t to t + 3 s (from his team's perspective): path, velocities and energy. The energy
#   is NaN if the velocity is not finite over the 31 frames.
def factual_path(arrays: dict, row: int, sign: float, horizon_frames: int = HORIZON_FRAMES):
    span = slice(row, row + horizon_frames + 1)
    pos = sign * np.column_stack([arrays["x"][span], arrays["y"][span]])
    vel = sign * np.nan_to_num(np.column_stack([arrays["vx"][span], arrays["vy"][span]]))
    if arrays["conf"][row + horizon_frames] < MIN_CONF:
        vel[-1] = 0.0
    speed = arrays["speed"][span]
    energy = float(path_energy(speed)[0]) if np.isfinite(speed).all() else np.nan
    return pos, vel, energy


# WHAT IT DOES: computes the instants of ONE match in the original definition.
# PARAMETERS: `k`, `m` the damping estimated on the other matches; `runs` (frame, player_id) the start of the
#   off_ball_run runs; `limit` (tests and trials) uses only the first candidate instants.
# OUTPUT: one row per instant: SPACE_ID_COLUMNS, `v0..v24`/`vf`, `n..`, `x..`, `e..`/`ef`, `i..` (distance to the destination
#   by inertia, m)/`if`, `b..` (distance to the ball at t).
def compute_space_instants(
    builder: FrameBuilder, frames: pd.DataFrame, rest: pd.DataFrame, xt: XThreat, k: float, m: float,
    runs: pd.DataFrame | None = None, limit: int | None = None,
) -> pd.DataFrame:  # fmt: skip
    runs = runs if runs is not None else pd.DataFrame({"frame": [], "player_id": []}, dtype=np.int64)
    table, f = candidate_instants(frames, rest, horizon_frames=HORIZON_FRAMES, choice_step=SPACE_CHOICE_STEP_FRAMES, end_conf=MIN_CONF, also=runs)
    started = pd.MultiIndex.from_arrays([runs["player_id"], runs["frame"]])
    table["is_obr"] = pd.MultiIndex.from_arrays([table["player_id"], table["frame"]]).isin(started) & table["moment"].str.startswith("off").to_numpy()
    table = table[table["grid"] | table["is_obr"]]
    if limit is not None:
        table = table.iloc[:limit]
    last = {(r.player_id, r.period, r.start): r.end for r in rest.itertuples(index=False)}
    arrays = {c: f[c].to_numpy(float) for c in ("x", "y", "vx", "vy", "speed", "conf", "ball_x", "ball_y")}
    match_id = int(f["match_id"].iloc[0])
    grid = ThreatGrid(builder.length, builder.width, xt)
    heads, blocks = [], []

    for (frame, team), group in table.groupby(["frame", "team"], sort=True):
        st = builder.state(int(frame), team)
        sign = 1.0 if team == "home" else -1.0
        world, later = None, None
        for r in group.itertuples(index=False):
            i = st.index_of(int(r.player_id))
            kinds, pos, vel = candidate_paths(st, i)
            real_pos, real_vel, real_energy = factual_path(arrays, r.row, sign)
            observed = observed_action(pos[:, -1, 0], pos[:, -1, 1], real_pos[-1, 0], real_pos[-1, 1])
            resting = bool(r.is_rest and r.grid)
            running = bool(r.grid and not r.is_rest and kinds[observed] >= RUN)
            if not (resting or r.in_choice or running or r.is_obr):
                continue
            world = world if world is not None else SpaceWorld(st, grid, k, m)
            attacking = r.moment.startswith("off")
            all_pos = np.concatenate([pos, real_pos[None]])
            all_vel = np.concatenate([vel, real_vel[None]])
            out = world.evaluate(i, attacking, all_pos, all_vel)
            end = all_pos[:, -1]
            if attacking:
                drop, drop_real, onside = (np.zeros(len(end)) for _ in range(3))
                line_player, carrier_s, limits = False, float("nan"), (float("nan"), float("nan"))
            else:
                if later is None:
                    later = builder.state(int(frame) + HORIZON_FRAMES, team)
                drop, drop_real = world.line_drop(i, end[:, 0]), world.real_drop(i, end[:, 0], later)
                onside = world.opponents_onside(i, end[:, 0])
                mates = np.flatnonzero(st.own & (np.arange(st.n) != i))
                line_player = bool(st.x[i] <= np.sort(st.x[mates])[1] + LINE_PLAYER_MARGIN_M)
                carrier_s = world.opponent_carrier_s()
                limits = (world.mates_limit(i), world.mates_limit(i, later))
            drift = np.array([st.x[i], st.y[i]]) + k * np.nan_to_num([st.vx[i], st.vy[i]])
            values = {
                "v": out["v"], "n": out["n"], "x": out["x"], "e": np.r_[path_energy(np.hypot(vel[..., 0], vel[..., 1]))[0], real_energy],
                "i": np.hypot(end[:, 0] - drift[0], end[:, 1] - drift[1]), "b": np.hypot(end[:, 0] - st.ball_x, end[:, 1] - st.ball_y),
                "d": drop, "dr": drop_real, "o": onside,
            }  # fmt: skip
            blocks.append(np.concatenate([values[name] for name in VECTORS]).astype(np.float32))
            sprints = np.flatnonzero(kinds == SPRINT)  # the sprint direction closest to the real displacement
            move = real_pos[-1] - real_pos[0]
            theta = np.arctan2(-st.y[i], st.length / 2 - st.x[i]) + np.deg2rad(action_set()[1][sprints])
            real_dir = int(sprints[np.argmax(np.cos(theta) * move[0] + np.sin(theta) * move[1])])
            rest_start = int(r.rest_start)
            end_frame = last.get((int(r.player_id), int(r.period), rest_start), -1)
            attack_sign = 1.0 if attacking else -1.0
            heads.append({
                "match_id": match_id, "frame": int(frame), "period": int(r.period), "player_id": int(r.player_id), "team": team,
                "moment": r.moment, "position_group": r.position_group, "is_rest": resting, "rest_start": rest_start if resting else -1,
                "inside_rest": bool(resting and int(frame) + HORIZON_FRAMES <= end_frame + 1), "in_choice": bool(r.in_choice),
                "grid": bool(r.grid), "is_obr": bool(r.is_obr), "context_conf": float(r.context_conf),
                "factual_eligible": bool(r.factual_eligible and np.isfinite(real_energy)), "observed": int(observed), "real_dir": real_dir,
                "residual": float(np.hypot(*(pos[observed, -1] - real_pos[-1]))), "marked": bool(out["marked"]),
                "ball_xt": float(xt.value(attack_sign * st.ball_x, attack_sign * st.ball_y)) if np.isfinite(st.ball_x) else np.nan,
                "line_player": line_player, "opp_carrier_s": carrier_s, "mates_limit": limits[0], "mates_limit_real": limits[1],
            })  # fmt: skip

    if not heads:
        return pd.DataFrame(columns=list(SPACE_ID_COLUMNS))
    names = [f"{p}{a}" for p in VECTORS for a in (*range(N_ACTIONS), "f")]
    wide = pd.DataFrame(np.stack(blocks), columns=names)
    return pd.concat([pd.DataFrame(heads), wide], axis=1)[[*SPACE_ID_COLUMNS, *names]]

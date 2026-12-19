"""Shared pieces of the value model (1/2): frame state, arrival times, pitch control, offside and local pressure.

NOTE (perspective): the stored tracking has the home team attacking +x and the away team attacking -x. All functions
work on a `FrameState` already rotated to the perspective of ONE team ("own"), which always attacks +x; the pitch is
centred on the origin and the opposing goal is at (+length/2, 0). To see the game from the other side use `flipped()`.

NOTE (pure): nothing here reads files or knows whether the player is resting. A `FrameState` describes positions and
velocities of 22 players and the ball; the opportunity-cost model evaluates a simulated destination by swapping the kinematics of one player
(`moved`) and calling exactly the same functions.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from football_active_rest.ball import ball_states
from football_active_rest.config import (
    BALL_STATES,
    DEFAULT_PITCH_LENGTH_M,
    DEFAULT_PITCH_WIDTH_M,
    GK_A0_MS2,
    GK_D_MAX_MS2,
    GK_V_MAX_MS,
    MIN_CONF,
    PC_CELL_M,
    PC_TAU_S,
    PRESSURE_TAU_S,
    REACTION_TIME_S,
)

# --- arrival times -----------------------------------------------------------------------------------------------

# WHAT IT DOES: table of the relation u(tau) = tau - 1 + exp(-tau), the normalised form of x(t) = (v²/a0)(tau - 1 + e^-tau)
#   with tau = a0 t / v. It is monotonic, so distance -> time is inverted by interpolation, without solving equations.
_TAU_GRID = np.linspace(0.0, 60.0, 60001)
_U_GRID = _TAU_GRID - 1.0 + np.exp(-_TAU_GRID)


# WHAT IT DOES: time (s) to cover `distance` in a straight line, from rest, with acceleration a0 (1 - v / v_max).
# WHY: arrival time of each player at each point (pitch control, pass interception, cover time).
#   It is the exact inverse of `player_profile.distance_after` with v0 = 0 (tested).
# INPUT -> OUTPUT: distance (m), a0 (m/s²), v_max (m/s), scalars or arrays with broadcasting -> time (s).
def time_to_cover(distance, a0, v_max):
    d = np.maximum(np.asarray(distance, dtype=float), 0.0)
    a0 = np.asarray(a0, dtype=float)
    vm = np.asarray(v_max, dtype=float)
    u = d * a0 / vm**2
    tau = np.where(u > _U_GRID[-1], u + 1.0, np.interp(u, _U_GRID, _TAU_GRID))  # outside the table e^-tau ~ 0
    return (tau * vm / a0)[()]


# WHAT IT DOES: time (s) to reach a point `distance` metres away in a straight line, where the player has an initial speed with
#   component `v_par` TOWARDS the point (negative = moving away), with his profile (a0, v_max, braking d_max).
# HOW: going towards it (v_par >= 0) the player continues the same acceleration trajectory: starting with speed v0 is equivalent to having
#   started from rest and already being at the instant t0 where the speed is v0, so the time is that of covering
#   `distance + x0` from rest, minus t0 (exact, with the same table). Going away (v_par < 0) he first has to brake:
#   it takes |v_par| / d_max and covers v_par² / (2 d_max) backwards; then he starts from rest and has to cover the distance plus
#   that backward run. It is continuous at v_par = 0. The perpendicular velocity component is ignored (approximation).
# INPUT -> OUTPUT: distance (m), v_par (m/s), a0, v_max, d_max -> time (s); scalars or arrays with broadcasting.
def time_to_reach(distance, v_par, a0, v_max, d_max):
    d = np.maximum(np.asarray(distance, dtype=float), 0.0)
    v = np.asarray(v_par, dtype=float)
    a0, vm, dm = (np.asarray(x, dtype=float) for x in (a0, v_max, d_max))
    k = a0 / vm
    v_fwd = np.clip(v, 0.0, 0.999 * vm)
    t0 = -np.log1p(-v_fwd / vm) / k  # v = vm (1 - e^(-k t0))
    x0 = vm * (t0 - (1.0 - np.exp(-k * t0)) / k)  # distance covered from rest until t0
    t_fwd = time_to_cover(d + x0, a0, vm) - t0
    v_back = np.maximum(-v, 0.0)
    t_back = v_back / dm + time_to_cover(d + v_back**2 / (2.0 * dm), a0, vm)
    return np.where(d > 1e-9, np.where(v >= 0, t_fwd, t_back), 0.0)[()]


# --- state of a frame --------------------------------------------------------------------------------------------


@dataclass
class FrameState:
    """Positions, velocities and profiles of the players of a frame, from the perspective of `own` (attacks +x), plus the ball."""

    pid: np.ndarray
    own: np.ndarray  # True: team of interest
    is_gk: np.ndarray
    x: np.ndarray
    y: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    v_max: np.ndarray
    a0: np.ndarray
    d_max: np.ndarray
    conf: np.ndarray
    role: np.ndarray
    group: np.ndarray  # position group ('GK' for goalkeepers)
    ball_x: float
    ball_y: float
    carrier: int  # index of the ball carrier (the closest to it in the team that has it), or -1
    possession_own: bool | None  # True if the `own` team has the ball; None if unknown
    length: float = DEFAULT_PITCH_LENGTH_M
    width: float = DEFAULT_PITCH_WIDTH_M
    frame: int = -1
    passer: int | None = None  # origin of the passing lanes: None = the carrier; -1 = no origin (loose ball)
    ball_state: str | None = None  # 'controlled', 'in_flight', 'loose'; None = no information (treated as controlled)

    # WHAT IT DOES: index of the player the passing lanes start from (the last one to control the ball, if it is in flight), or -1.
    @property
    def pass_source(self) -> int:
        return self.carrier if self.passer is None else self.passer

    # WHAT IT DOES: index of the player who HAS the ball (only with the ball controlled), or -1.
    @property
    def holder(self) -> int:
        return self.carrier if self.ball_state in (None, "controlled") else -1

    # WHAT IT DOES: copy in which player `c` is the carrier with the ball controlled (event instants, which say who has it).
    def with_carrier(self, c: int) -> FrameState:
        return replace(self, carrier=int(c), possession_own=bool(self.own[c]), passer=None, ball_state=None)

    @property
    def n(self) -> int:
        return len(self.pid)

    # WHAT IT DOES: indices of the outfield players of the `own` team (own=True) or of the opposing team (own=False).
    def outfield(self, own: bool = True) -> np.ndarray:
        return np.flatnonzero((self.own == own) & ~self.is_gk)

    # WHAT IT DOES: indices of all the players (goalkeepers included) of a team.
    def team(self, own: bool = True) -> np.ndarray:
        return np.flatnonzero(self.own == own)

    def index_of(self, player_id: int) -> int:
        hit = np.flatnonzero(self.pid == player_id)
        if len(hit) == 0:
            raise KeyError(f"player {player_id} not in frame {self.frame}")
        return int(hit[0])

    # WHAT IT DOES: the same frame seen from the other team (rotates 180°: negates x, y and velocities, and swaps `own`).
    def flipped(self) -> FrameState:
        return replace(
            self, own=~self.own, x=-self.x, y=-self.y, vx=-self.vx, vy=-self.vy, ball_x=-self.ball_x, ball_y=-self.ball_y,
            possession_own=None if self.possession_own is None else not self.possession_own,
        )  # fmt: skip

    # WHAT IT DOES: copy in which player `i` has other kinematics (simulated destination of the opportunity-cost model).
    def moved(self, i: int, x: float, y: float, vx: float = 0.0, vy: float = 0.0) -> FrameState:
        nx, ny, nvx, nvy = self.x.copy(), self.y.copy(), self.vx.copy(), self.vy.copy()
        nx[i], ny[i], nvx[i], nvy[i] = x, y, vx, vy
        return replace(self, x=nx, y=ny, vx=nvx, vy=nvy)

    # WHAT IT DOES: copy without the given players (for the "with and without the player" tests).
    def without(self, drop) -> FrameState:
        keep = np.ones(self.n, dtype=bool)
        keep[list(drop)] = False
        new_index = np.cumsum(keep) - 1
        fields = {k: getattr(self, k)[keep] for k in ("pid", "own", "is_gk", "x", "y", "vx", "vy", "v_max", "a0", "d_max", "conf", "role", "group")}
        remap = lambda c: int(new_index[c]) if c >= 0 and keep[c] else -1
        passer = None if self.passer is None else remap(self.passer)
        return replace(self, carrier=remap(self.carrier), passer=passer, **fields)


# WHAT IT DOES: builds the `FrameState` of any frame of ONE match from the processed table (`frames.parquet`).
# WHY: avoids filtering the whole table at every frame: sorts once and slices by indices.
# HOW: kinematics with `conf < MIN_CONF` get speed 0 (the speed of an extrapolated player is not a
#   measurement); profiles come from `player_profile` (goalkeepers and players without a profile use the fixed values of config).
#   Who has the ball comes from the MOMENT (ball.py): carrier, pass origin and ball state. The preprocessing columns are used if
#   they exist; otherwise they are computed here. Only in frames with no team in an offensive moment (dead ball, contest, or table with no
#   moment) do we fall back on the tracking `possession_team`, and in its absence on the player closest to the ball.
# INPUT -> OUTPUT: frame table of one match + profiles (optional) -> object with `state(frame, team)`.
class FrameBuilder:
    def __init__(self, frames: pd.DataFrame, profiles: pd.DataFrame | None = None, length: float = DEFAULT_PITCH_LENGTH_M, width: float = DEFAULT_PITCH_WIDTH_M):
        if frames["match_id"].nunique() != 1:
            raise ValueError("FrameBuilder takes frames of a single match")
        d = frames.sort_values(["frame", "player_id"], kind="stable").reset_index(drop=True)
        self.length, self.width = float(length), float(width)
        self.frame = d["frame"].to_numpy(np.int64)
        self.pid = d["player_id"].to_numpy(np.int64)
        self.is_home = (d["team"].astype(str) == "home").to_numpy()
        self.role = d["role"].astype(str).to_numpy(object)
        self.is_gk = self.role == "GK"
        self.group = np.where(d["position_group"].isna(), "GK", d["position_group"].astype(object)).astype(object)
        self.x = d["x"].to_numpy(float)
        self.y = d["y"].to_numpy(float)
        self.conf = d["conf"].to_numpy(float)
        good = self.conf >= MIN_CONF
        self.vx = np.where(good, d["vx"].to_numpy(float), 0.0)
        self.vy = np.where(good, d["vy"].to_numpy(float), 0.0)
        self.ball_x = d["ball_x"].to_numpy(float)
        self.ball_y = d["ball_y"].to_numpy(float)
        poss = d["possession_team"].astype(object).map({"home": 1, "away": -1}).fillna(0)
        self.poss = poss.to_numpy(np.int8)
        self.moment = d["moment"].astype(object).to_numpy(object)
        self._ball_context(d)
        v_max = np.full(len(d), GK_V_MAX_MS)
        a0 = np.full(len(d), GK_A0_MS2)
        d_max = np.full(len(d), GK_D_MAX_MS2)
        if profiles is not None:
            prof = profiles.drop_duplicates("player_id").set_index("player_id")
            for arr, col in ((v_max, "v_max"), (a0, "a0"), (d_max, "d_max")):
                mapped = d["player_id"].map(prof[col]).to_numpy(float)
                arr[:] = np.where(np.isfinite(mapped) & ~self.is_gk, mapped, arr)
        self.v_max, self.a0, self.d_max = v_max, a0, d_max
        self.frames_u, self.starts = np.unique(self.frame, return_index=True)
        self.ends = np.r_[self.starts[1:], len(d)]
        self.n_rows = len(d)

    # WHAT IT DOES: per frame (in the order of `frames_u`), the carrier, the pass origin and the ball state according to the moment.
    def _ball_context(self, d: pd.DataFrame) -> None:
        starts = np.unique(self.frame, return_index=True)[1]
        table = d.iloc[starts] if {"ball_state", "carrier_id", "passer_id"} <= set(d.columns) else ball_states(d)
        state = table["ball_state"].astype(object).to_numpy(object)
        self.carrier_id = table["carrier_id"].fillna(-1).to_numpy(np.int64)
        self.passer_id = table["passer_id"].fillna(-1).to_numpy(np.int64)
        self.ball_state = np.array([s if s in BALL_STATES else None for s in state], dtype=object)

    def has_frame(self, frame: int) -> bool:
        k = np.searchsorted(self.frames_u, frame)
        return k < len(self.frames_u) and self.frames_u[k] == frame

    # WHAT IT DOES: state of frame `frame` from the perspective of team `team` ('home' or 'away').
    def state(self, frame: int, team: str) -> FrameState:
        k = np.searchsorted(self.frames_u, frame)
        if k >= len(self.frames_u) or self.frames_u[k] != frame:
            raise KeyError(f"frame {frame} not in match")
        s = slice(int(self.starts[k]), int(self.ends[k]))
        sign = 1.0 if team == "home" else -1.0
        own = self.is_home[s] == (team == "home")
        x, y = sign * self.x[s], sign * self.y[s]
        bx, by = sign * self.ball_x[s][0], sign * self.ball_y[s][0]
        code = int(self.poss[s][0])
        carrier, poss_own, passer, ball_state = -1, None, None, None
        if self.ball_state[k] is not None:  # the moment says who has the ball
            hit = np.flatnonzero(self.pid[s] == self.carrier_id[k])
            if len(hit):
                carrier, ball_state = int(hit[0]), str(self.ball_state[k])
                poss_own = bool(own[carrier])
                source = np.flatnonzero(self.pid[s] == self.passer_id[k])
                passer = int(source[0]) if len(source) else -1
        if ball_state is None and np.isfinite(bx) and np.isfinite(by):
            dist = np.hypot(x - bx, y - by)
            if code != 0:
                team_mask = (self.is_home[s] == (code == 1))
                cand = np.flatnonzero(team_mask)
                if len(cand):
                    carrier = int(cand[np.argmin(dist[cand])])
                    poss_own = bool(own[carrier])
            if carrier < 0:
                carrier = int(np.argmin(dist))
                poss_own = bool(own[carrier])
        return FrameState(
            pid=self.pid[s], own=own, is_gk=self.is_gk[s], x=x, y=y, vx=sign * self.vx[s], vy=sign * self.vy[s],
            v_max=self.v_max[s], a0=self.a0[s], d_max=self.d_max[s], conf=self.conf[s], role=self.role[s], group=self.group[s],
            ball_x=float(bx), ball_y=float(by), carrier=carrier, possession_own=poss_own,
            length=self.length, width=self.width, frame=int(frame), passer=passer, ball_state=ball_state,
        )  # fmt: skip


# --- arrivals, pitch control, lines and pressure -----------------------------------------------------------------


# WHAT IT DOES: time (s) each player takes to reach each point: reaction time + `time_to_reach` from the position
#   he would have after reacting (position + velocity x reaction), with the component of his velocity TOWARDS the point and
#   his profile (acceleration, maximum speed, braking). Someone running towards the point arrives sooner; someone moving away has to brake.
# NOTE: the perpendicular velocity component is ignored. Fixes the initial version, which always started from rest.
# INPUT -> OUTPUT: state and points (1-D arrays of x and y) -> matrix (players x points) of times.
def arrival_times(state: FrameState, px, py, reaction_time: float = REACTION_TIME_S) -> np.ndarray:
    px, py = np.asarray(px, float), np.asarray(py, float)
    ex = state.x + state.vx * reaction_time
    ey = state.y + state.vy * reaction_time
    dx, dy = px[None, :] - ex[:, None], py[None, :] - ey[:, None]
    dist = np.hypot(dx, dy)
    v_par = (state.vx[:, None] * dx + state.vy[:, None] * dy) / np.where(dist > 1e-9, dist, 1.0)
    return reaction_time + time_to_reach(dist, v_par, state.a0[:, None], state.v_max[:, None], state.d_max[:, None])


# WHAT IT DOES: pitch control with ADDITIVE per-player influences: I_j(c) = exp(-t_j(c) / tau) in each cell c; the control
#   of the `own` team is sum(I_own) / (sum(I_own) + sum(I_opp)).
# WHY: removing a player is subtracting his term from the sum: the "with and without the player" costs O(cells), not a new pitch
#   control. This is what makes the opportunity-cost model feasible (49 destinations x several factors).
# INPUT -> OUTPUT: state -> object with `cells`, `influence` (players x cells) and `control(...)`.
class PitchControl:
    def __init__(self, state: FrameState, cell: float = PC_CELL_M, tau: float = PC_TAU_S):
        half_l, half_w = state.length / 2, state.width / 2
        gx = np.arange(-half_l + cell / 2, half_l, cell)
        gy = np.arange(-half_w + cell / 2, half_w, cell)
        gxx, gyy = np.meshgrid(gx, gy, indexing="ij")
        self.cell = cell
        self.area = cell * cell
        self.cx, self.cy = gxx.ravel(), gyy.ravel()
        self.grid_shape = gxx.shape
        self.own = state.own
        self.influence = np.exp(-arrival_times(state, self.cx, self.cy) / tau)
        self._own_sum = self.influence[state.own].sum(axis=0)
        self._opp_sum = self.influence[~state.own].sum(axis=0)

    # WHAT IT DOES: control of each cell by the `own` team (0 to 1), optionally without some players (subtracts the terms).
    def control(self, drop=()) -> np.ndarray:
        o, p = self._own_sum.copy(), self._opp_sum.copy()
        for j in drop:
            if self.own[j]:
                o -= self.influence[j]
            else:
                p -= self.influence[j]
        return np.clip(o, 0.0, None) / (np.clip(o, 0.0, None) + np.clip(p, 0.0, None) + 1e-30)


# WHAT IT DOES: offside line of the team that ATTACKS (`own`): the second-deepest opponent, goalkeeper included.
# NOTE: SkillCorner's `last_defensive_line_x` is the last outfield defender (without the goalkeeper); it only differs from this one (0.3% of
#   events, measured over the 20 matches) when the goalkeeper is advanced. The offside rule uses this one.
# INPUT -> OUTPUT: state -> x of the line (perspective of `own`, which attacks +x).
def offside_line(state: FrameState) -> float:
    xs = np.sort(state.x[~state.own])
    return float(xs[-2]) if len(xs) >= 2 else float(xs[-1])


# WHAT IT DOES: x of the last outfield defender (without the goalkeeper) of the opposing team (`own=False`) or of the own team (`own=True`).
# NOTE: opponent -> the most advanced in +x; own -> the deepest (its goal is at -x).
def last_outfield_x(state: FrameState, own: bool) -> float:
    idx = state.outfield(own)
    return float(state.x[idx].min() if own else state.x[idx].max())


# WHAT IT DOES: offside line that the `own` team keeps when DEFENDING: the second-deepest, goalkeeper included.
def own_defensive_line(state: FrameState) -> float:
    xs = np.sort(state.x[state.own])
    return float(xs[1]) if len(xs) >= 2 else float(xs[0])


# WHAT IT DOES: local pressure on player `i`: exp(-t / tau), with t the time the fastest opponent takes to arrive.
# WHY: SkillCorner only gives the pressure on the CARRIER; here that of any player is measured, in any frame.
# INPUT -> OUTPUT: state and index -> pressure in (0, 1]; 1 = opponent right on top.
def local_pressure(state: FrameState, i: int, tau: float = PRESSURE_TAU_S) -> float:
    opp = state.team(own=False)
    t = arrival_times(state, [state.x[i]], [state.y[i]])[opp, 0].min()
    return float(np.exp(-t / tau))


# WHAT IT DOES: assigns each outfield player of `own` (attacker) to the outfield opponent who marks him, minimising the total
#   arrival time (Hungarian algorithm). It only gives the POSITIONAL ASSIGNMENT, it does not identify man-to-man marking.
# INPUT -> OUTPUT: state -> array (n,) with the index of the assigned opponent for each player of `own` (-1 for the rest).
def marking_assignment(state: FrameState) -> np.ndarray:
    att, dfd = state.outfield(True), state.outfield(False)
    out = np.full(state.n, -1, dtype=int)
    if len(att) == 0 or len(dfd) == 0:
        return out
    cost = arrival_times(state, state.x[att], state.y[att])[dfd]  # (defenders x attackers)
    rows, cols = linear_sum_assignment(cost.T)  # one defender per attacker
    out[att[rows]] = dfd[cols]
    return out

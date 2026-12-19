"""Trial: compact defence (interior corridor, control of opponents, compactness between teammates) and dynamic offside.

NOTE (scope and isolation): this module implements the pre-registered variants without
changing the defaults of the earlier attack gate and defence rule in `space_value.py`, `space_mpc.py` or `space_d27.py`.

NOTE (causality): the replanning (`replan_many_d32`) reads only frames <= t_k - delay within the period, with the
same causal-velocity builder as `space_d27`. The evaluation after the match (`RealWorldD32`) runs in the real world.
"""
from __future__ import annotations

import math

import numpy as np

from football_active_rest.action_values import reach_time
from football_active_rest.config import (
    BALL_SPEED_MS,
    FRAME_RATE_HZ,
    LINE_DROP_MARGIN_M,
    OFFSIDE_GATE_SIGMA_M,
    PASS_MARGIN_SIGMA_S,
    PASS_PREP_S,
    PC_TAU_S,
    REACTION_TIME_S,
    SIM_DT_S,
    SPACE_HORIZON_S,
)
from football_active_rest.geometry import FrameBuilder, FrameState
from football_active_rest.simulate import WALK
from football_active_rest.space_mpc import MODES, WORLD_CACHE, MPCConfig, _observed, follow, lookahead_paths, marker_at
from football_active_rest.space_value import SpaceWorld, ThreatGrid, _influence, chase, line_allowed

# --- constants pre-registered for this trial ---------------------------------------------------------------------------------

CORRIDOR_FLOOR = 0.15
CORRIDOR_SIGMA_M = 14.0
COMPACT_FLOOR_S = 2.5
COMPACT_C0 = float(math.exp(-COMPACT_FLOOR_S / PC_TAU_S))
OPP_AREA_M2 = float(math.pi * 5.0 * 5.0)
BLOCK_AREA_M2 = 100.0
BLOCK_XT_FLOOR = 0.03
BLOCK_OPT_1_M = 9.0
BLOCK_OPT_2_M = 13.0
BLOCK_GAP_SIGMA_M = 6.0
BLOCK_CROWD_SIGMA_M = 2.5
CARRIER_DRIVE_M = 4.0
PRESSURE_LIMIT_S = 1.5

# (w_opp, w_block, pressure_line, space_c0, guarded_opp_gate): d22 uses the formula and the fixed rule of the earlier defence model.
DEF_VARIANTS: dict[str, tuple[float, float, bool, float, bool]] = {
    "d22": (0.0, 0.0, False, 1e-30, False),
    # Original variants (kept for exact reproducibility)
    "interior": (0.0, 0.0, True, COMPACT_C0, False),
    "interior+opp": (1.0, 0.0, True, COMPACT_C0, False),
    "compact_half": (1.0, 0.5, True, COMPACT_C0, False),
    "compact": (1.0, 1.0, True, COMPACT_C0, False),
    # Corrective variants: fixed line of the earlier defence model; removal of the floor in V_space_in; guarded dynamic gate
    "compact_half_fix": (1.0, 0.5, False, COMPACT_C0, False),
    "interior_d33": (0.0, 0.0, False, 1e-30, True),
    "compact_q_d33": (1.0, 0.25, False, 1e-30, True),
    "compact_half_d33": (1.0, 0.5, False, 1e-30, True),
}
ATTACK_OFFSIDE_MODES = ("static", "dynamic", "dynamic_d33")


# --- pure geometry of the trial ----------------------------------------------------------------------------------------------


# WHAT IT DOES: weight of the interior corridor ball -> our goal (-L/2, 0): 1 on the segment, decays to CORRIDOR_FLOOR at the touchline.
# INPUT -> OUTPUT: px, py (arrays), ball_x, ball_y, pitch length -> weights in the same shape as px.
def corridor_weight(px, py, ball_x: float, ball_y: float, length: float) -> np.ndarray:
    px, py = np.asarray(px, float), np.asarray(py, float)
    bx, by = (float(ball_x), float(ball_y)) if (np.isfinite(ball_x) and np.isfinite(ball_y)) else (0.0, 0.0)
    gx, gy = -float(length) / 2.0, 0.0
    sx, sy = gx - bx, gy - by
    s2 = sx * sx + sy * sy
    if s2 > 1e-9:
        t = np.clip(((px - bx) * sx + (py - by) * sy) / s2, 0.0, 1.0)
    else:
        t = np.zeros_like(px)
    d2 = (px - (bx + t * sx)) ** 2 + (py - (by + t * sy)) ** 2
    return CORRIDOR_FLOOR + (1.0 - CORRIDOR_FLOOR) * np.exp(-0.5 * d2 / (CORRIDOR_SIGMA_M**2))


# WHAT IT DOES: pair function B(d; d_opt) in [0, 1]: maximal at compact distances, penalises overlap (< 4 m) and gaps (> d_opt),
#   and saturates at 0 for players very far from the block (e.g. an isolated forward up front).
def _pair_compactness(d: np.ndarray, d_opt: float) -> np.ndarray:
    gap = np.maximum(0.0, d - d_opt)
    no_gap = np.exp(-0.5 * (gap / BLOCK_GAP_SIGMA_M) ** 2)
    no_crowd = 1.0 - np.exp(-0.5 * (d / BLOCK_CROWD_SIGMA_M) ** 2)
    return no_gap * no_crowd


# WHAT IT DOES: compactness and balance index C(a) in [0, 1] of each destination (K, 2) relative to the outfield teammates (M, 2).
def compactness_score(end_pos: np.ndarray, mate_pos: np.ndarray) -> np.ndarray:
    k = len(end_pos)
    if len(mate_pos) == 0:
        return np.zeros(k, float)
    dist = np.hypot(end_pos[:, 0:1] - mate_pos[None, :, 0], end_pos[:, 1:2] - mate_pos[None, :, 1])  # (K, M)
    if dist.shape[1] == 1:
        return _pair_compactness(dist[:, 0], BLOCK_OPT_1_M)
    part = np.partition(dist, 1, axis=1)
    d1, d2 = np.minimum(part[:, 0], part[:, 1]), np.maximum(part[:, 0], part[:, 1])
    return 0.6 * _pair_compactness(d1, BLOCK_OPT_1_M) + 0.4 * _pair_compactness(d2, BLOCK_OPT_2_M)


# WHAT IT DOES: soft offside gate (1 = onside, 0 = offside) when attacking (+x) or defending (-x).
def soft_onside(x, line, ball_x: float, attacking: bool) -> np.ndarray:
    x = np.asarray(x, float)
    line = np.asarray(line, float)
    if attacking:
        soft = 1.0 / (1.0 + np.exp(np.clip((x - line) / OFFSIDE_GATE_SIGMA_M, -50.0, 50.0)))
        ball = ball_x if np.isfinite(ball_x) else -np.inf
        return np.where((x <= 0.0) | (x <= ball), 1.0, soft)
    soft = 1.0 / (1.0 + np.exp(np.clip((line - x) / OFFSIDE_GATE_SIGMA_M, -50.0, 50.0)))
    ball = ball_x if np.isfinite(ball_x) else np.inf
    return np.where((x >= 0.0) | (x >= ball), 1.0, soft)


# WHAT IT DOES: interpolates an array of paths `xs` (K, T) at the fractions `alpha` (K,) or (K, M) in [0, 1].
def _interp_along(xs: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    t = xs.shape[1]
    if t == 1:
        return np.broadcast_to(xs[:, :1], alpha.shape) if alpha.ndim == 2 else xs[:, 0]
    u = np.clip(alpha, 0.0, 1.0) * (t - 1)
    lo = np.floor(u).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    frac = u - lo
    if alpha.ndim == 1:
        rows = np.arange(len(xs))
        return xs[rows, lo] * (1.0 - frac) + xs[rows, hi] * frac
    rows = np.arange(len(xs))[:, None]
    return xs[rows, lo] * (1.0 - frac) + xs[rows, hi] * frac


# WHAT IT DOES: interception of a pass segment (bx, by) -> dst (M, 2) by players at (px, py, vx, vy) (N, ...) at the projection
#   closest to the segment (same physics as `lane_arrays`, but vectorised for N x M).
# INPUT -> OUTPUT: positions and velocities (N,), profiles (N,), ball origin, destinations (M, 2) -> probability q (N, M).
def _segment_intercept_prob(px, py, vx, vy, a0, v_max, d_max, bx: float, by: float, dst: np.ndarray) -> np.ndarray:
    px, py = np.asarray(px, float)[:, None], np.asarray(py, float)[:, None]
    vx, vy = np.asarray(vx, float)[:, None], np.asarray(vy, float)[:, None]
    a0, v_max, d_max = np.asarray(a0, float)[:, None], np.asarray(v_max, float)[:, None], np.asarray(d_max, float)[:, None]
    seg_x = dst[None, :, 0] - bx
    seg_y = dst[None, :, 1] - by
    seg_l2 = seg_x * seg_x + seg_y * seg_y
    seg_l = np.sqrt(seg_l2)
    s_foot = np.clip(((px - bx) * seg_x + (py - by) * seg_y) / np.where(seg_l2 > 1e-9, seg_l2, 1.0), 0.0, 1.0)
    fx = bx + s_foot * seg_x
    fy = by + s_foot * seg_y
    ex = px + vx * REACTION_TIME_S
    ey = py + vy * REACTION_TIME_S
    dx, dy = fx - ex, fy - ey
    dist = np.hypot(dx, dy)
    v_par = (vx * dx + vy * dy) / np.where(dist > 1e-9, dist, 1.0)
    t_def = REACTION_TIME_S + reach_time(dist, v_par, a0, v_max, d_max)
    t_ball = PASS_PREP_S + (s_foot * seg_l) / BALL_SPEED_MS
    margin = t_def - t_ball
    return 1.0 / (1.0 + np.exp(np.clip(margin / PASS_MARGIN_SIGMA_S, -50.0, 50.0)))


# WHAT IT DOES: defensive-line rule sensitive to the pressure on the ball.
#   With a pressed carrier (<= 1.5 s or unknown): the same as the fixed rule of the earlier defence model (`line_allowed`).
#   With a free carrier (> 1.5 s): it also allows alternatives with a drop > 0.5 m provided they do NOT increase the number of opponents
#   onside (`onside`) relative to the minimum among the alternatives that meet the fixed rule.
def pressure_allowed(
    drop, onside, carrier_s: float, margin: float = LINE_DROP_MARGIN_M, pressure_s: float = PRESSURE_LIMIT_S
) -> np.ndarray:
    drop = np.asarray(drop, float)
    onside = np.asarray(onside, float)
    base = line_allowed(drop, margin)
    if np.isfinite(carrier_s) and carrier_s > pressure_s and base.any():
        min_onside = float(onside[base].min())
        return base | (onside <= min_onside)
    return base


# --- the world of this trial ------------------------------------------------------------------------------------------------


# WHAT IT IS: extension of `SpaceWorld` with pre-computation of the quantities of this trial (interior-corridor weight, interception of the
#   opposing pass lanes, direct control of opponents, compactness and dynamic offside at the pass-release instant).
class SpaceWorldD32(SpaceWorld):
    def __init__(self, state: FrameState, grid: ThreatGrid, k: float, m: float, horizon_s: float = SPACE_HORIZON_S):
        super().__init__(state, grid, k, m, defence="attackers")
        self.horizon_s = float(horizon_s)
        self.w_in = corridor_weight(grid.cx, grid.cy, state.ball_x, state.ball_y, state.length)
        self.defend_weighted = grid.defend * self.w_in * grid.area
        self.own_idx = np.flatnonzero(state.own)
        self.own_outfield = np.flatnonzero(state.own & ~state.is_gk)
        self.opp_outfield = np.flatnonzero(~state.own & ~state.is_gk)
        self._precompute_defence()

    def _precompute_defence(self) -> None:
        st = self.st
        self.has_ball = bool(np.isfinite(st.ball_x) and np.isfinite(st.ball_y))
        bx, by = (float(st.ball_x), float(st.ball_y)) if self.has_ball else (0.0, 0.0)
        self.block_xt = max(float(self.grid.xt.value(-bx, -by)), BLOCK_XT_FLOOR) if self.has_ball else BLOCK_XT_FLOOR

        # Opponents (all, for dynamic offside over self.defenders)
        opp_all = self.defenders
        if self.has_ball and self.horizon_s > 1e-9 and len(opp_all):
            d_all = np.hypot(self.x[opp_all] - bx, self.y[opp_all] - by)
            t_flight_all = PASS_PREP_S + d_all / BALL_SPEED_MS
            t_rel_all = self.horizon_s - t_flight_all
            self.opp_all_alpha = np.clip(t_rel_all / self.horizon_s, 0.0, 1.0)
            self.opp_all_alpha_d33 = np.where(t_rel_all > REACTION_TIME_S, np.clip(t_rel_all / self.horizon_s, 0.0, 1.0), 1.0)
        else:
            self.opp_all_alpha = np.ones(len(opp_all), float)
            self.opp_all_alpha_d33 = np.ones(len(opp_all), float)
        self.opp_all_x_rel = st.x[opp_all] + self.opp_all_alpha * (self.x[opp_all] - st.x[opp_all])
        self.opp_all_x_rel_d33 = st.x[opp_all] + self.opp_all_alpha_d33 * (self.x[opp_all] - st.x[opp_all])
        self.opp_out_pos_in_all = np.searchsorted(opp_all, self.opp_outfield)

        # Outfield opponents for V_opp (pass lanes + direct control + carrier drive)
        opp = self.opp_outfield
        if len(opp) == 0:
            self.opp_pts = np.empty((0, 2), float)
            self.opp_xt = np.empty(0, float)
            self.opp_w_in = np.empty(0, float)
            self.opp_self_inf = np.empty(0, float)
            self.opp_own_inf = np.empty((len(self.own_idx), 0), float)
            self.opp_q_own = np.empty((len(self.own_idx), 0), float)
            self.opp_is_carrier = np.empty(0, bool)
            self.carrier_drv = None
            return

        self.opp_pts = np.column_stack([self.x[opp], self.y[opp]])
        self.opp_xt = np.asarray(self.grid.xt.value(-self.opp_pts[:, 0], -self.opp_pts[:, 1]), float)
        self.opp_w_in = corridor_weight(self.opp_pts[:, 0], self.opp_pts[:, 1], bx, by, st.length)
        self.opp_self_inf = _influence(
            self.x[opp], self.y[opp], self.vx[opp], self.vy[opp], st.a0[opp], st.v_max[opp], st.d_max[opp], self.x[opp], self.y[opp]
        )
        oi = self.own_idx
        self.opp_own_inf = _influence(
            self.x[oi, None], self.y[oi, None], self.vx[oi, None], self.vy[oi, None],
            st.a0[oi, None], st.v_max[oi, None], st.d_max[oi, None], self.opp_pts[None, :, 0], self.opp_pts[None, :, 1],
        )  # fmt: skip
        if self.has_ball:
            self.opp_q_own = _segment_intercept_prob(
                self.x[oi], self.y[oi], self.vx[oi], self.vy[oi], st.a0[oi], st.v_max[oi], st.d_max[oi], bx, by, self.opp_pts
            )
        else:
            self.opp_q_own = np.zeros((len(oi), len(opp)), float)

        c = int(st.holder)
        self.opp_is_carrier = opp == c
        self.carrier_drv = None
        if c >= 0 and not st.own[c] and not st.is_gk[c]:
            cx, cy = float(self.x[c]), float(self.y[c])
            gx, gy = -st.length / 2.0, 0.0
            ux, uy = gx - cx, gy - cy
            un = math.hypot(ux, uy)
            if un > 1e-9:
                dx_p = float(np.clip(cx + CARRIER_DRIVE_M * ux / un, -st.length / 2.0, st.length / 2.0))
                dy_p = float(np.clip(cy + CARRIER_DRIVE_M * uy / un, -st.width / 2.0, st.width / 2.0))
            else:
                dx_p, dy_p = cx, cy
            drv_xt = float(self.grid.xt.value(-dx_p, -dy_p))
            drv_w = float(corridor_weight(dx_p, dy_p, bx, by, st.length))
            drv_c_inf = float(_influence(cx, cy, self.vx[c], self.vy[c], st.a0[c], st.v_max[c], st.d_max[c], dx_p, dy_p))
            drv_own_inf = _influence(self.x[oi], self.y[oi], self.vx[oi], self.vy[oi], st.a0[oi], st.v_max[oi], st.d_max[oi], dx_p, dy_p)
            self.carrier_drv = (dx_p, dy_p, drv_xt * drv_w, drv_c_inf, drv_own_inf)

    # WHAT IT DOES: dynamic offside gate when ATTACKING: evaluated at the pass-release instant `t_rel` against the opposing line
    #   interpolated to `t_rel`. For rest actions (`kinds <= WALK`) it requires being onside at the destination too.
    def dynamic_attack_gate(self, pos: np.ndarray, kinds: np.ndarray | None = None) -> np.ndarray:
        st = self.st
        end = pos[:, -1]
        g_end = self.offside_gate(end[:, 0])
        if not (self.has_ball and self.horizon_s > 1e-9 and pos.shape[1] > 1):
            return g_end
        dist = np.hypot(end[:, 0] - st.ball_x, end[:, 1] - st.ball_y)
        t_flight = PASS_PREP_S + dist / BALL_SPEED_MS
        alpha = np.clip((self.horizon_s - t_flight) / self.horizon_s, 0.0, 1.0)  # (K,)
        pos_rel_x = _interp_along(pos[:, :, 0], alpha)
        # Opposing line (without the marker moved, as in the static gate) interpolated for each alpha[k]
        d_idx = self.defenders
        x_def = st.x[d_idx][None, :] + alpha[:, None] * (self.x[d_idx] - st.x[d_idx])[None, :]  # (K, D)
        line_rel = np.partition(x_def, x_def.shape[1] - 2, axis=1)[:, -2] if x_def.shape[1] >= 2 else x_def[:, -1]
        g_rel = soft_onside(pos_rel_x, line_rel, st.ball_x, attacking=True)
        if kinds is None:
            return g_rel
        return np.where(np.asarray(kinds) <= WALK, np.minimum(g_rel, g_end), g_rel)

    # WHAT IT DOES: dynamic offside gate when ATTACKING with a physical safeguard:
    #   - Rests (kinds <= WALK): g_end (identical to the static gate; rewards dropping back to stay onside).
    #   - Runs (kinds > WALK): uses g_rel only when t_rel > REACTION_TIME_S (the pass may be released after the reaction time
    #     and arrive within the horizon) AND the player does not start already offside (g_now >= 0.5); otherwise it uses g_end.
    def dynamic_attack_gate_d33(self, pos: np.ndarray, kinds: np.ndarray | None = None) -> np.ndarray:
        st = self.st
        end = pos[:, -1]
        g_end = self.offside_gate(end[:, 0])
        if not (self.has_ball and self.horizon_s > 1e-9 and pos.shape[1] > 1):
            return g_end
        dist = np.hypot(end[:, 0] - st.ball_x, end[:, 1] - st.ball_y)
        t_flight = PASS_PREP_S + dist / BALL_SPEED_MS
        t_rel = self.horizon_s - t_flight
        can_release = t_rel > REACTION_TIME_S
        alpha = np.clip(t_rel / self.horizon_s, 0.0, 1.0)  # (K,)
        pos_rel_x = _interp_along(pos[:, :, 0], alpha)
        d_idx = self.defenders
        x_def0 = st.x[d_idx]
        line_0 = float(np.partition(x_def0, len(x_def0) - 2)[-2]) if len(x_def0) >= 2 else float(x_def0[-1])
        g_now = soft_onside(pos[:, 0, 0], line_0, st.ball_x, attacking=True)
        x_def = x_def0[None, :] + alpha[:, None] * (self.x[d_idx] - x_def0)[None, :]  # (K, D)
        line_rel = np.partition(x_def, x_def.shape[1] - 2, axis=1)[:, -2] if x_def.shape[1] >= 2 else x_def[:, -1]
        g_rel = soft_onside(pos_rel_x, line_rel, st.ball_x, attacking=True)
        use_rel = can_release & (g_now >= 0.5)
        if kinds is not None:
            use_rel = use_rel & (np.asarray(kinds) > WALK)
        return np.where(use_rel, g_rel, g_end)

    # WHAT IT DOES: dynamic offside gate of each opponent `o` in `self.defenders`: evaluated at `t_rel(o)`
    #   against our line (interpolated teammates + the trajectory of player `i` at `t_rel(o)`).
    # OUTPUT: matrix (K, M_all) with 1 = opponent onside, 0 = offside.
    def dynamic_opponent_gate(self, i: int, pos: np.ndarray, guarded: bool = False) -> np.ndarray:
        st = self.st
        k = len(pos)
        m_all = len(self.defenders)
        if m_all == 0:
            return np.empty((k, 0), float)
        mates = self.own_idx[self.own_idx != i]
        if len(mates) < 2:
            return np.ones((k, m_all), float)
        alpha = self.opp_all_alpha_d33 if guarded else self.opp_all_alpha  # (M,)
        x_opp_rel = self.opp_all_x_rel_d33 if guarded else self.opp_all_x_rel
        # Teammates interpolated for each alpha[o]: (M, n_mates)
        xm = st.x[mates][None, :] + alpha[:, None] * (self.x[mates] - st.x[mates])[None, :]
        part = np.partition(xm, 1, axis=1)
        s0, s1 = np.minimum(part[:, 0], part[:, 1]), np.maximum(part[:, 0], part[:, 1])  # (M,)
        x_i_rel = _interp_along(pos[:, :, 0], np.broadcast_to(alpha[None, :], (k, m_all)))  # (K, M)
        line_rel = np.clip(x_i_rel, s0[None, :], s1[None, :])  # (K, M)
        return soft_onside(x_opp_rel[None, :], line_rel, st.ball_x, attacking=False)

    # WHAT IT DOES: V_opp term (control of the actions and pass lanes of the opponents onside + carrier drive).
    def _opponent_action_value(self, i: int, end: np.ndarray, end_v: np.ndarray, opp_gate_all: np.ndarray) -> np.ndarray:
        st = self.st
        k = len(end)
        opp = self.opp_outfield
        if len(opp) == 0:
            return np.zeros(k, float)
        pos_i_in_own = int(np.flatnonzero(self.own_idx == i)[0])
        other_own = np.arange(len(self.own_idx)) != pos_i_in_own
        own_inf_without = self.opp_own_inf[other_own].sum(axis=0)[None, :]  # (1, M_out)
        me_at_opp = _influence(
            end[:, 0:1], end[:, 1:2], end_v[:, 0:1], end_v[:, 1:2],
            st.a0[i], st.v_max[i], st.d_max[i], self.opp_pts[None, :, 0], self.opp_pts[None, :, 1],
        )  # (K, M_out)
        u_free = self.opp_self_inf[None, :] / (own_inf_without + me_at_opp + self.opp_self_inf[None, :] + COMPACT_C0)

        if self.has_ball:
            p_clean_without = np.prod(1.0 - self.opp_q_own[other_own], axis=0)[None, :]  # (1, M_out)
            q_i = _segment_intercept_prob(
                end[:, 0], end[:, 1], end_v[:, 0], end_v[:, 1],
                np.full(k, st.a0[i]), np.full(k, st.v_max[i]), np.full(k, st.d_max[i]),
                float(st.ball_x), float(st.ball_y), self.opp_pts,
            )  # (K, M_out)
            p_clean = p_clean_without * (1.0 - q_i)
        else:
            p_clean = np.ones((k, len(opp)), float)

        gate_out = opp_gate_all[:, self.opp_out_pos_in_all]  # (K, M_out)
        danger = gate_out * (self.opp_xt * self.opp_w_in)[None, :] * p_clean * u_free
        if self.opp_is_carrier.any():
            danger[:, self.opp_is_carrier] = 0.0
        total = danger.sum(axis=1)

        if self.carrier_drv is not None:
            dx_p, dy_p, weight_drv, drv_c_inf, drv_own_inf = self.carrier_drv
            own_drv_without = float(drv_own_inf[other_own].sum())
            me_at_drv = _influence(end[:, 0], end[:, 1], end_v[:, 0], end_v[:, 1], st.a0[i], st.v_max[i], st.d_max[i], dx_p, dy_p)
            u_drv = drv_c_inf / (own_drv_without + me_at_drv + drv_c_inf + COMPACT_C0)
            total = total + weight_drv * u_drv

        return -OPP_AREA_M2 * total

    # WHAT IT DOES: V_block term (compactness and balance of the block between outfield teammates).
    def _block_compactness_value(self, i: int, end: np.ndarray) -> np.ndarray:
        mates = self.own_outfield[self.own_outfield != i]
        mate_pos = np.column_stack([self.x[mates], self.y[mates]]) if len(mates) else np.empty((0, 2), float)
        return BLOCK_AREA_M2 * self.block_xt * compactness_score(end, mate_pos)

    # WHAT IT DOES: evaluates a set of paths `(pos, vel)` (K, T, 2) according to the rules of this trial (or the static gate and fixed line rule as a base).
    # OUTPUT: dict with `v`, `v_space`, `v_opp`, `v_block`, `onside` (when defending), `gate` (when attacking), `x`, `marked`, `marker`.
    def evaluate_d32(
        self, i: int, attacking: bool, pos: np.ndarray, vel: np.ndarray, kinds: np.ndarray | None = None,
        def_variant: str = "compact", attack_offside: str = "dynamic", with_marker: bool = True, follower: tuple | None = None,
    ) -> dict:  # fmt: skip
        if def_variant not in DEF_VARIANTS:
            raise ValueError(f"unknown defence variant {def_variant!r}")
        if attack_offside not in ATTACK_OFFSIDE_MODES:
            raise ValueError(f"unknown attack_offside {attack_offside!r}")
        if not attacking and def_variant == "d22":
            base = self.evaluate(i, False, pos, vel, with_marker=False)
            base["onside"] = self.opponents_onside(i, pos[:, -1, 0])
            return base
        if attacking and attack_offside == "static":
            return self.evaluate(i, True, pos, vel, with_marker=with_marker, follower=follower)

        st, grid = self.st, self.grid
        end, end_v = pos[:, -1], vel[:, -1]
        k = len(end)
        me = _influence(end[:, 0:1], end[:, 1:2], end_v[:, 0:1], end_v[:, 1:2], st.a0[i], st.v_max[i], st.d_max[i], grid.cx[None, :], grid.cy[None, :])
        own_without = np.clip(self.own_sum - self.influence[i], 0.0, None)[None, :]

        if attacking:
            if follower is None:
                j = self.marker(i) if with_marker else -1
                offset, start = (np.array([st.x[j] - st.x[i], st.y[j] - st.y[i]]), st) if j >= 0 else (None, st)
            else:
                j, offset, q0, qv0 = follower
                start = st.moved(j, q0[0], q0[1], qv0[0], qv0[1])
            opp = np.broadcast_to(self.opp_sum, (k, len(grid.cx)))
            if j >= 0:
                q, qv = chase(start, j, offset, pos, vel)
                theirs = _influence(q[:, 0:1], q[:, 1:2], qv[:, 0:1], qv[:, 1:2], st.a0[j], st.v_max[j], st.d_max[j], grid.cx[None, :], grid.cy[None, :])
                opp = np.clip(self.opp_sum - self.influence[j], 0.0, None) + theirs
            gate = self.dynamic_attack_gate_d33(pos, kinds) if attack_offside == "dynamic_d33" else self.dynamic_attack_gate(pos, kinds)
            with_me = (own_without + me) / (own_without + me + opp + 1e-30)
            without = own_without / (own_without + opp + 1e-30)
            v = ((without + gate[:, None] * (with_me - without)) @ grid.attack) * grid.area
            spot = np.asarray(grid.xt.value(end[:, 0], end[:, 1])) * gate
            return {"v": v, "gate": gate, "x": spot, "marked": j >= 0, "marker": j}

        # When defending (original and corrective variants)
        w_opp, w_block, _, space_c0, guarded_opp = DEF_VARIANTS[def_variant]
        opp_gate = self.dynamic_opponent_gate(i, pos, guarded=guarded_opp)  # (K, M_all)
        opponents = opp_gate @ self.influence[self.defenders]  # (K, cells)
        own = own_without + me
        v_space = -((opponents / (own + opponents + space_c0)) @ self.defend_weighted)
        v_opp = self._opponent_action_value(i, end, end_v, opp_gate) if w_opp > 0.0 else np.zeros(k, float)
        v_block = self._block_compactness_value(i, end) if w_block > 0.0 else np.zeros(k, float)
        v = v_space + w_opp * v_opp + w_block * v_block
        spot = np.asarray(grid.xt.value(-end[:, 0], -end[:, 1]))
        return {
            "v": v, "v_space": v_space, "v_opp": v_opp, "v_block": v_block,
            "onside": (opp_gate > 0.5).sum(axis=1), "x": spot,
        }


# --- causal replanning of this trial -------------------------------------------------------------------------------------------


def replan_d32(
    builder: FrameBuilder, frame0: int, team: str, player_id: int, mode: str, attacking: bool, damping: tuple[float, float],
    grid: ThreatGrid, config: MPCConfig = MPCConfig(), def_variant: str = "compact", attack_offside: str = "dynamic",
    period_start: int | None = None,
) -> dict:  # fmt: skip
    return replan_many_d32(
        builder, frame0, team, [(player_id, mode)], attacking, damping, grid, config, def_variant, attack_offside, None, period_start
    )[0]


# WHAT IT DOES: step-by-step causal replanning (0.3 s, delay 0.3 s, prediction 1.0 s) with this trial's engine.
#   No reading of frames after `now - delay` nor outside the period.
def replan_many_d32(
    builder: FrameBuilder, frame0: int, team: str, requests: list, attacking: bool, damping: tuple[float, float],
    grid: ThreatGrid, config: MPCConfig = MPCConfig(), def_variant: str = "compact", attack_offside: str = "dynamic",
    worlds: dict | None = None, period_start: int | None = None,
) -> list:  # fmt: skip
    if any(mode not in MODES for _, mode in requests):
        raise ValueError(f"modes must be in {MODES}")
    if def_variant not in DEF_VARIANTS:
        raise ValueError(f"unknown defence variant {def_variant!r}")
    worlds = {} if worlds is None else worlds
    use_pressure_line = DEF_VARIANTS[def_variant][2]

    def world_at(frame: int) -> SpaceWorldD32:
        key = (frame, team)
        if key not in worlds:
            if len(worlds) >= WORLD_CACHE:
                worlds.clear()
            worlds[key] = SpaceWorldD32(builder.state(frame, team), grid, *damping, horizon_s=config.look_s)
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
        ghosts.append({
            "player": player_id, "mode": mode, "p": p, "v": v, "pos": [p], "vel": [v],
            "marker": marker, "actions": [], "kinds": [], "fallback": 0, "unobserved": 0, "last_read": [], "options": [],
        })  # fmt: skip

    for step in range(steps):
        now = frame0 + step * per_step
        seen = _observed(builder, now - delay, period_start)
        if seen is None:
            for ghost in ghosts:
                ghost["unobserved"] += 1
                ghost["pos"].extend(ghost["p"] + ghost["v"] * SIM_DT_S * s for s in range(1, per_step + 1))
                ghost["vel"].extend([ghost["v"]] * per_step)
                ghost["p"] = ghost["p"] + ghost["v"] * SIM_DT_S * per_step
                ghost["actions"].append(-1)
                ghost["kinds"].append(-1)
                ghost["last_read"].append(-1)
                ghost["options"].append({"ends": np.empty((0, 2)), "values": np.empty(0), "best": 0, "line": float("nan")})
            continue

        world = world_at(seen)
        st = world.st
        carrier_s = world.opponent_carrier_s() if (not attacking and use_pressure_line) else float("nan")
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

            if not attacking:
                together = np.concatenate([paths[use] for _, paths, _, use in options])
                together_v = np.concatenate([speeds[use] for _, _, speeds, use in options])
                ev = world.evaluate_d32(i, False, together, together_v, def_variant=def_variant)
                drop = world.line_drop(i, together[:, -1, 0])
                cuts = np.cumsum([len(use) for *_, use in options])[:-1]
                values, drops, onsides = np.split(ev["v"], cuts), np.split(drop, cuts), np.split(ev["onside"], cuts)
            else:
                values, drops, onsides = [], [None] * len(mine), [None] * len(mine)
                for ghost, (kinds, paths, speeds, use) in zip(mine, options):
                    follower = None
                    marker = ghost["marker"]
                    if marker is not None and marker[0] in st.pid:
                        j = int(np.flatnonzero(st.pid == marker[0])[0])
                        j0 = int(np.flatnonzero(start.pid == marker[0])[0])
                        done = np.stack(ghost["pos"]), np.stack(ghost["vel"])
                        lead = [np.concatenate([a, np.repeat(a[-1:], total - len(a), axis=0)]) for a in done]
                        q, qv = follow(start, j0, marker[1], *lead)
                        follower = (j, marker[1], q[len(done[0]) - 1], qv[len(done[0]) - 1])
                    ev = world.evaluate_d32(i, True, paths[use], speeds[use], kinds=kinds[use], attack_offside=attack_offside, with_marker=False, follower=follower)
                    values.append(ev["v"])

            line = world.mates_limit(i) if not attacking else float(np.nanmax([world.offside_line, st.ball_x, 0.0]))
            for ghost, (kinds, paths, speeds, use), value, drop, onside in zip(mine, options, values, drops, onsides):
                if not attacking:
                    if use_pressure_line:
                        allowed = pressure_allowed(drop, onside, carrier_s)
                    else:
                        allowed = line_allowed(drop)
                    ghost["fallback"] += int(drop.min() > LINE_DROP_MARGIN_M and not (use_pressure_line and np.isfinite(carrier_s) and carrier_s > PRESSURE_LIMIT_S))
                    value = np.where(allowed, value, -np.inf)
                at = int(np.argmax(value))
                best = int(use[at])
                ghost["options"].append({"ends": paths[use, -1], "values": value, "best": at, "line": line})
                ghost["pos"].extend(paths[best, 1 : per_step + 1])
                ghost["vel"].extend(speeds[best, 1 : per_step + 1])
                ghost["p"], ghost["v"] = paths[best, per_step], speeds[best, per_step]
                ghost["actions"].append(best)
                ghost["kinds"].append(int(kinds[best]))
                ghost["last_read"].append(seen)

    keep = ("marker", "actions", "kinds", "fallback", "unobserved", "last_read", "options")
    return [{"pos": np.stack(g["pos"]), "vel": np.stack(g["vel"]), **{k: g[k] for k in keep}} for g in ghosts]


# --- evaluation in the real world (after the match) ---------------------------------------------------------------------------


# WHAT IT IS: real world per frame to evaluate paths according to the rulers of this trial (and the static gate / fixed line rule).
class RealWorldD32:
    def __init__(self, builder: FrameBuilder, grid: ThreatGrid):
        self.builder, self.grid = builder, grid
        self._cache: dict = {}

    def at(self, frame: int, team: str) -> SpaceWorldD32:
        key = (frame, team)
        if key not in self._cache:
            if len(self._cache) > 4000:
                self._cache.clear()
            self._cache[key] = SpaceWorldD32(self.builder.state(frame, team), self.grid, 0.0, 1.0, horizon_s=0.0)
        return self._cache[key]

    # WHAT IT DOES: evaluates several paths `(pos, vel, marker, allow_in_behind)` of the SAME player along the window (frame0+1..).
    #   When defending, computes the requested variants in `def_rulers` (with dynamic offside over the real world when available).
    #   When attacking, computes `static` (static gate) and/or `dynamic` (gate at the pass-release frame `s_rel` when `allow_in_behind=True`).
    def along_many(
        self, frame0: int, team: str, player_id: int, paths: list, attacking: bool,
        def_rulers: tuple = ("d22", "compact"), attack_rulers: tuple = ("static", "dynamic"),
    ) -> list:  # fmt: skip
        rulers = attack_rulers if attacking else def_rulers
        names = (*rulers, "offside" if attacking else "behind", "mate", "foe")
        length = len(paths[0][0])
        out = [{n: np.full(length - 1, np.nan) for n in names} for _ in paths]

        traces = []
        for pos, vel, marker, _ in paths:
            trace = None
            if attacking and marker is not None:
                start = self.builder.state(frame0, team)
                trace = follow(start, int(np.flatnonzero(start.pid == marker[0])[0]), marker[1], pos, vel)
            traces.append(trace)

        stack_p = np.stack([p for p, _, _, _ in paths])  # (K, T, 2)
        stack_v = np.stack([v for _, v, _, _ in paths])
        allow_behind = [bool(ab) for _, _, _, ab in paths]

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
                for k, (pos, vel, marker, _) in enumerate(paths):
                    follower = None
                    if traces[k] is not None and marker[0] in st.pid:
                        j = int(np.flatnonzero(st.pid == marker[0])[0])
                        follower = (j, marker[1], traces[k][0][s], traces[k][1][s])
                    if "static" in rulers:
                        out[k]["static"][s - 1] = world.evaluate_d32(
                            i, True, one_p[k : k + 1], one_v[k : k + 1], attack_offside="static", with_marker=False, follower=follower
                        )["v"][0]
                    if "dynamic" in rulers:
                        if allow_behind[k] and world.has_ball:
                            flight_frames = int(round((PASS_PREP_S + math.hypot(p[k, 0] - st.ball_x, p[k, 1] - st.ball_y) / BALL_SPEED_MS) * FRAME_RATE_HZ))
                            s_rel = max(0, s - flight_frames)
                            f_rel = frame0 + s_rel
                            if self.builder.has_frame(f_rel):
                                w_rel = self.at(f_rel, team)
                                g_rel = float(soft_onside(stack_p[k, s_rel, 0], w_rel.offside_line, w_rel.st.ball_x, attacking=True))
                            else:
                                g_rel = float(world.offside_gate(p[k : k + 1, 0])[0])
                        else:
                            g_rel = float(world.offside_gate(p[k : k + 1, 0])[0])
                        out[k]["dynamic"][s - 1] = _attack_value_with_gate(world, i, p[k : k + 1], v[k : k + 1], g_rel, follower)
                    if "dynamic_d33" in rulers:
                        if allow_behind[k] and world.has_ball:
                            flight_frames = int(round((PASS_PREP_S + math.hypot(p[k, 0] - st.ball_x, p[k, 1] - st.ball_y) / BALL_SPEED_MS) * FRAME_RATE_HZ))
                            s_rel = s - flight_frames
                            f_rel = frame0 + s_rel
                            if s_rel >= 0 and self.builder.has_frame(f_rel):
                                w_rel = self.at(f_rel, team)
                                g_rel = float(soft_onside(stack_p[k, s_rel, 0], w_rel.offside_line, w_rel.st.ball_x, attacking=True))
                            else:
                                g_rel = float(world.offside_gate(p[k : k + 1, 0])[0])
                        else:
                            g_rel = float(world.offside_gate(p[k : k + 1, 0])[0])
                        out[k]["dynamic_d33"][s - 1] = _attack_value_with_gate(world, i, p[k : k + 1], v[k : k + 1], g_rel, follower)
                    out[k]["offside"][s - 1] = max(float(p[k, 0]) - limit, 0.0)
            else:
                need_d32_gate = any(r != "d22" and not DEF_VARIANTS[r][4] for r in rulers)
                need_d33_gate = any(r != "d22" and DEF_VARIANTS[r][4] for r in rulers)
                opp_gate_d32 = _real_dynamic_opp_gate(self, frame0, frame, team, i, stack_p, s, world, guarded=False) if need_d32_gate else None
                opp_gate_d33 = _real_dynamic_opp_gate(self, frame0, frame, team, i, stack_p, s, world, guarded=True) if need_d33_gate else None
                for ruler in rulers:
                    if ruler == "d22":
                        vals = world.evaluate_d32(i, False, one_p, one_v, def_variant="d22")["v"]
                    else:
                        og = opp_gate_d33 if DEF_VARIANTS[ruler][4] else opp_gate_d32
                        vals = _defence_value_with_gate(world, i, p, v, og, ruler)
                    for k in range(len(paths)):
                        out[k][ruler][s - 1] = vals[k]
                behind = world.line_drop(i, p[:, 0])
                for k in range(len(paths)):
                    out[k]["behind"][s - 1] = behind[k]

            for k in range(len(paths)):
                out[k]["mate"][s - 1], out[k]["foe"][s - 1] = mate[k], foe[k]
        return out


# WHAT IT DOES: offensive value of ONE path with an offside gate already computed (used in RealWorldD32).
def _attack_value_with_gate(world: SpaceWorldD32, i: int, end: np.ndarray, end_v: np.ndarray, gate: float, follower) -> float:
    st, grid = world.st, world.grid
    me = _influence(end[:, 0:1], end[:, 1:2], end_v[:, 0:1], end_v[:, 1:2], st.a0[i], st.v_max[i], st.d_max[i], grid.cx[None, :], grid.cy[None, :])
    own_without = np.clip(world.own_sum - world.influence[i], 0.0, None)[None, :]
    opp = world.opp_sum[None, :]
    if follower is not None:
        j, _, q0, qv0 = follower
        theirs = _influence(q0[0], q0[1], qv0[0], qv0[1], st.a0[j], st.v_max[j], st.d_max[j], grid.cx[None, :], grid.cy[None, :])
        opp = np.clip(world.opp_sum - world.influence[j], 0.0, None)[None, :] + theirs
    with_me = (own_without + me) / (own_without + me + opp + 1e-30)
    without = own_without / (own_without + opp + 1e-30)
    return float((((without + gate * (with_me - without)) @ grid.attack) * grid.area)[0])


# WHAT IT DOES: real dynamic offside gate of each opponent `o` at frame `frame`: (using the real release frame `f_rel`).
def _real_dynamic_opp_gate(
    rw: RealWorldD32, frame0: int, frame: int, team: str, i: int, stack_p: np.ndarray, s: int, world: SpaceWorldD32, guarded: bool = False
) -> np.ndarray:
    st = world.st
    k = len(stack_p)
    opp_all = world.defenders
    m_all = len(opp_all)
    if m_all == 0:
        return np.empty((k, 0), float)
    if not world.has_ball:
        return world.opponent_gate(world.own_line(i, stack_p[:, s, 0]), st.x[opp_all])
    bx, by = float(st.ball_x), float(st.ball_y)
    d_all = np.hypot(st.x[opp_all] - bx, st.y[opp_all] - by)
    flights = np.rint((PASS_PREP_S + d_all / BALL_SPEED_MS) * FRAME_RATE_HZ).astype(int)
    gate = np.ones((k, m_all), float)
    pid_i = int(st.pid[i])
    for idx_o, o in enumerate(opp_all):
        raw_s_rel = s - int(flights[idx_o])
        if guarded and raw_s_rel < 0:
            gate[:, idx_o] = soft_onside(st.x[o], world.own_line(i, stack_p[:, s, 0]), bx, attacking=False)
            continue
        s_rel = max(0, raw_s_rel)
        f_rel = frame0 + s_rel
        pid_o = int(st.pid[o])
        if not rw.builder.has_frame(f_rel):
            gate[:, idx_o] = soft_onside(st.x[o], world.own_line(i, stack_p[:, s, 0]), bx, attacking=False)
            continue
        w_rel = rw.at(f_rel, team)
        st_rel = w_rel.st
        hit_o = np.flatnonzero(st_rel.pid == pid_o)
        if len(hit_o) == 0:
            gate[:, idx_o] = soft_onside(st.x[o], world.own_line(i, stack_p[:, s, 0]), bx, attacking=False)
            continue
        x_o = float(st_rel.x[int(hit_o[0])])
        mates_rel = st_rel.x[st_rel.own & (st_rel.pid != pid_i)]
        if len(mates_rel) < 2:
            continue
        s0, s1 = np.sort(mates_rel)[:2]
        line_rel = np.clip(stack_p[:, s_rel, 0], s0, s1)
        gate[:, idx_o] = soft_onside(x_o, line_rel, st_rel.ball_x, attacking=False)
    return gate


# WHAT IT DOES: defensive value of a variant at a real frame given `opp_gate` (K, M_all).
def _defence_value_with_gate(world: SpaceWorldD32, i: int, end: np.ndarray, end_v: np.ndarray, opp_gate: np.ndarray, ruler: str) -> np.ndarray:
    st, grid = world.st, world.grid
    w_opp, w_block, _, space_c0, _ = DEF_VARIANTS[ruler]
    me = _influence(end[:, 0:1], end[:, 1:2], end_v[:, 0:1], end_v[:, 1:2], st.a0[i], st.v_max[i], st.d_max[i], grid.cx[None, :], grid.cy[None, :])
    own_without = np.clip(world.own_sum - world.influence[i], 0.0, None)[None, :]
    opponents = opp_gate @ world.influence[world.defenders]
    own = own_without + me
    v_space = -((opponents / (own + opponents + space_c0)) @ world.defend_weighted)
    v_opp = world._opponent_action_value(i, end, end_v, opp_gate) if w_opp > 0.0 else 0.0
    v_block = world._block_compactness_value(i, end) if w_block > 0.0 else 0.0
    return v_space + w_opp * v_opp + w_block * v_block

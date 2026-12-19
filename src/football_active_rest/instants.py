"""Phase 3: the decision instants of a match and, for each, the value and energy of each alternative and of what happened.

NOTE (symmetry rule): the factual and the alternatives are evaluated in the SAME world frozen at t: the other 21 players
and the ball stay where they were; only the analysed player changes. The simulated and factual energy use the same quadrature.

WHICH INSTANTS: outfield player, detected and with confidence >= 0.5 at t, without the ball, in one of the 4 moments, present in
frames t..t+20. Three uses (pre-registered rule):
  * rest: one per second inside each rest;
  * choice: one every 2 s per player, at rest or not, with at least 70% of the context (25 m) detected;
  * run: one per second outside rest, when the observed action is run or sprint.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from football_active_rest.action_values import Candidates, evaluate, path_window, prime_context
from football_active_rest.config import (
    CHOICE_STEP_FRAMES,
    CONTEXT_CONF_MIN,
    CONTEXT_RADIUS_M,
    DECISION_STEP_FRAMES,
    FRAME_RATE_HZ,
    HORIZON_S,
    MIN_CONF,
    MOMENTS,
    PATH_TIMES_S,
    SUSPENDED_FACTORS,
)
from football_active_rest.energy import path_energy
from football_active_rest.factors import FrameContext, factors_for
from football_active_rest.geometry import FrameBuilder
from football_active_rest.player_profile import eligible_frames
from football_active_rest.reference import FactorReference, norm_group
from football_active_rest.rest_value import score
from football_active_rest.simulate import RUN, Moves, observed_action, simulate_moves

N_ACTIONS = 25
HORIZON_FRAMES = int(round(HORIZON_S * FRAME_RATE_HZ))
PATH_FRAMES = tuple(int(round(s * FRAME_RATE_HZ)) for s in PATH_TIMES_S)
# The path factor enters the pass-lane family and is normalised with the scale of the indicated factor.
PATH_FAMILY = {"off_org": ("A", "atk_A1_option_value"), "off_trans": ("exit", "otr_O1_first_exit")}
ID_COLUMNS = (
    "match_id", "frame", "period", "player_id", "team", "moment", "position_group", "is_rest", "rest_start", "in_choice",
    "context_conf", "factual_eligible", "observed", "p_loss", "ball_xt",
)  # fmt: skip


# WHAT IT DOES: the candidate instants of ONE match, with what is known about them without simulating anything.
# PARAMETERS: the defaults are those of Phase 3. Phase 3b uses `horizon_frames` = 30, `choice_step` = 30 and
#   `end_conf` (minimum confidence also at the end of the window). `also` (player_id, frame) adds, with `grid` = False, instants
#   off the 1-per-second grid that meet the same conditions.
# INPUT -> OUTPUT: Phase 1 frames and rests of one match -> one row per (player, frame) with `row` (position in the sorted
#   `frames` table), `is_rest`, `rest_start`, `context_conf`, `factual_eligible`; and the sorted table.
def candidate_instants(
    frames: pd.DataFrame, rest: pd.DataFrame, horizon_frames: int = HORIZON_FRAMES, choice_step: int = CHOICE_STEP_FRAMES,
    end_conf: float | None = None, also: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    f = frames.sort_values(["player_id", "period", "frame"], kind="stable").reset_index(drop=True)
    n = len(f)
    rows = np.arange(n)
    key = np.column_stack([f["player_id"].to_numpy(np.int64), f["period"].to_numpy(np.int64)])
    frame = f["frame"].to_numpy(np.int64)
    end = np.minimum(rows + horizon_frames, n - 1)
    continuous = (rows + horizon_frames < n) & (key[end] == key).all(axis=1) & (frame[end] - frame == horizon_frames)
    eligible = np.r_[0, np.cumsum(eligible_frames(f).to_numpy(np.int64))]
    full = np.zeros(n, bool)
    ok = rows + horizon_frames < n
    full[ok] = (eligible[rows[ok] + horizon_frames + 1] - eligible[rows[ok]]) == horizon_frames + 1
    full &= continuous

    usable = (
        continuous & f["position_group"].notna().to_numpy() & (f["conf"].to_numpy(float) >= MIN_CONF) & f["is_detected"].to_numpy(bool)
        & ~f["on_ball"].to_numpy(bool) & f["moment"].isin(MOMENTS).to_numpy()
    )  # fmt: skip
    if end_conf is not None:
        usable &= f["conf"].to_numpy(float)[end] >= end_conf
    base = usable & (frame % DECISION_STEP_FRAMES == 0)

    in_rest = np.zeros(n, bool)
    rest_start = np.full(n, -1, np.int64)
    look = pd.Series(rows, index=pd.MultiIndex.from_arrays([f["player_id"], f["period"], f["frame"]]))
    if len(rest):
        first = look.reindex(pd.MultiIndex.from_arrays([rest["player_id"], rest["period"], rest["start"]])).to_numpy()
        for a, count, start in zip(first, rest["n_frames"].to_numpy(), rest["start"].to_numpy()):
            if np.isfinite(a):
                in_rest[int(a) : int(a) + int(count)] = True
                rest_start[int(a) : int(a) + int(count)] = start

    picked = np.flatnonzero(base)
    on_grid = np.ones(len(picked), bool)
    if also is not None and len(also):
        wanted = pd.MultiIndex.from_arrays([also["player_id"], also["frame"]])
        more = np.flatnonzero(usable & pd.MultiIndex.from_arrays([f["player_id"], f["frame"]]).isin(wanted))
        picked = np.r_[picked, more]
        on_grid = np.r_[on_grid, np.zeros(len(more), bool)]
    out = pd.DataFrame({
        "row": picked, "frame": frame[picked], "player_id": key[picked, 0], "team": f["team"].astype(str).to_numpy()[picked],
        "period": key[picked, 1], "moment": f["moment"].astype(str).to_numpy()[picked],
        "position_group": f["position_group"].astype(str).to_numpy()[picked], "is_rest": in_rest[picked],
        "rest_start": rest_start[picked], "factual_eligible": full[picked],
    })  # fmt: skip
    out["context_conf"] = _context_conf(f, picked)
    out["in_choice"] = on_grid & (out["frame"] % choice_step == 0) & (out["context_conf"] >= CONTEXT_CONF_MIN)
    if also is not None:
        out["grid"] = on_grid
    return out, f


# WHAT IT DOES: fraction of the other players within CONTEXT_RADIUS_M that the camera saw in that frame (1 if there are none).
def _context_conf(f: pd.DataFrame, picked: np.ndarray) -> np.ndarray:
    frame = f["frame"].to_numpy(np.int64)
    order = np.argsort(frame, kind="stable")
    sorted_frames = frame[order]
    x, y = f["x"].to_numpy(float), f["y"].to_numpy(float)
    seen = f["is_detected"].to_numpy(bool)
    low = np.searchsorted(sorted_frames, frame[picked], side="left")
    high = np.searchsorted(sorted_frames, frame[picked], side="right")
    out = np.ones(len(picked))
    for k, (row, a, b) in enumerate(zip(picked, low, high)):
        others = order[a:b]
        near = (np.hypot(x[others] - x[row], y[others] - y[row]) <= CONTEXT_RADIUS_M) & (others != row)
        if near.any():
            out[k] = seen[others][near].mean()
    return out


# WHAT IT DOES: the raw rows of an instant: the 25 actions and the factual (the last), with the path window.
def instant_rows(ctx: FrameContext, i: int, moment: str, moves: Moves, factual: tuple, factual_path: np.ndarray) -> dict:
    fx, fy, fvx, fvy = factual
    c = Candidates(ctx, i, np.r_[moves.x, fx], np.r_[moves.y, fy], np.r_[moves.vx, fvx], np.r_[moves.vy, fvy])
    out = {}
    for name, (raw, w) in evaluate(c, moment).items():
        out[f"raw__{name}"], out[f"w__{name}"] = raw, w
    out["path_value"], out["path_w"] = path_window(ctx, i, np.concatenate([moves.path, factual_path[None, :, :]]))
    return out


# WHAT IT DOES: the value V of each row: the VR frozen in the state of that row, plus the pass window of the path as one more
#   factor of the pass-lane family (pre-registered rule).
# INPUT -> OUTPUT: raw values (columns of `compute_raw` plus path_value, path_w) and reference -> `score` table with `V`.
def score_actions(raw: pd.DataFrame, reference: FactorReference) -> pd.DataFrame:
    out = score(raw, reference)
    v = out["VR"].to_numpy(float).copy()
    moments = raw["moment"].to_numpy()
    groups = raw["position_group"].to_numpy()
    for moment, (family, like) in PATH_FAMILY.items():
        names = [f.name for f in factors_for(moment) if f.family == family and f.name not in SUSPENDED_FACTORS]
        for group in pd.unique(groups[moments == moment]):
            rows = np.flatnonzero((moments == moment) & (groups == group) & (raw["path_w"].to_numpy(float) > 0))
            if len(rows) == 0:
                continue
            cell = norm_group(group, moment)
            z = np.asarray(reference.z(like, cell, moment, raw["path_value"].to_numpy(float)[rows]))
            use = np.isfinite(z)
            rows, z = rows[use], z[use]
            total = sum(out[f"c__{n}"].to_numpy(float)[rows] for n in names)
            weight = sum(np.where(np.isfinite(out[f"z__{n}"].to_numpy(float)[rows]), out[f"w__{n}"].to_numpy(float)[rows], 0.0) for n in names)
            sd = reference.family_sd(family, cell, moment)
            old = out[f"S__{moment}_{family}"].to_numpy(float)[rows]
            new = (total + z) / np.maximum(1.0, weight + 1.0) / sd
            share = (1.0 - out["p_loss"].to_numpy(float)[rows]) / 3.0 if moment == "off_org" else 1.0 / 3.0
            v[rows] += share * (new - old)
    return pd.concat([out, pd.Series(v, index=out.index, name="V")], axis=1)


# WHAT IT DOES: V of each alternative of a player at an instant, with the decomposition by factor (the `score` columns).
# INPUT -> OUTPUT: context, index, Moves, reference, moment, position group, factual (x, y, vx, vy) and its path
#   (by default: stay where he is) -> 26 rows (25 actions + factual).
def action_values(ctx: FrameContext, i: int, moves: Moves, reference: FactorReference, moment: str, position_group: str, factual=None, factual_path=None) -> pd.DataFrame:
    st = ctx.st
    factual = factual if factual is not None else (st.x[i], st.y[i], st.vx[i], st.vy[i])
    factual_path = factual_path if factual_path is not None else np.tile([st.x[i], st.y[i]], (len(PATH_FRAMES), 1))
    raw = pd.DataFrame(instant_rows(ctx, i, moment, moves, factual, factual_path))
    raw["moment"], raw["position_group"], raw["p_loss"] = moment, position_group, ctx.p_loss
    return score_actions(raw, reference)


# WHAT IT IS: the fixed pieces of a match, to create frame contexts.
class MatchWorld:
    def __init__(self, frames: pd.DataFrame, profiles, length: float, width: float, xt, pass_model, positions, loss_model):
        self.builder = FrameBuilder(frames, profiles, length, width)
        self.xt, self.pass_model, self.positions, self.loss_model = xt, pass_model, positions, loss_model

    # WHAT IT DOES: context of a frame from a team's perspective, with p_loss computed on the observed state (pre-registered rule).
    def context(self, frame: int, team: str) -> FrameContext:
        ctx = prime_context(FrameContext(self.builder.state(frame, team), self.xt, self.pass_model, self.positions))
        if self.loss_model is not None:
            p = self.loss_model.predict(ctx)
            if p is None:
                p = self.loss_model.mean_p
            if p is not None:
                ctx.p_loss = p
        return ctx


# WHAT IT DOES: what the player actually did: state at t + 2 s and the positions of the path (from his team's perspective), and the
#   energy of the path from the Phase 1 speed over the 21 frames.
def factual_of(world: MatchWorld, f: pd.DataFrame, arrays: dict, row: int, sign: float) -> tuple:
    end = row + HORIZON_FRAMES
    good = arrays["conf"][end] >= MIN_CONF
    state = (sign * arrays["x"][end], sign * arrays["y"][end], sign * arrays["vx"][end] if good else 0.0, sign * arrays["vy"][end] if good else 0.0)
    path = np.column_stack([sign * arrays["x"][row + np.array(PATH_FRAMES)], sign * arrays["y"][row + np.array(PATH_FRAMES)]])
    speed = arrays["speed"][row : end + 1]
    energy, walk, _ = path_energy(speed) if np.isfinite(speed).all() else (np.nan, np.nan, 0)
    return state, path, float(energy), float(walk)


# WHAT IT DOES: computes the instants of ONE match: for each, V and energy of the 25 actions and of the factual.
# PARAMETERS: `chunk` instants per scoring block; `limit` (tests and trials) uses only the first instants.
# OUTPUT: one row per instant: ID_COLUMNS, `v0..v24`, `vf`, `e0..e24`, `ef` (J/kg), `w0..w24`, `wf` (part at rest
#   speed), `i0..i24` (distance to the inertial destination, m) and `clip_<kind>` (steps with clipped ES, by intensity).
def compute_instants(world: MatchWorld, frames: pd.DataFrame, rest: pd.DataFrame, reference: FactorReference, chunk: int = 2000, limit: int | None = None) -> pd.DataFrame:
    table, f = candidate_instants(frames, rest)
    if limit is not None:
        table = table.iloc[:limit]
    arrays = {c: f[c].to_numpy(float) for c in ("x", "y", "vx", "vy", "speed", "conf", "ball_x", "ball_y")}
    match_id = int(f["match_id"].iloc[0])
    done, pending, meta = [], [], []
    clip = np.zeros(4)

    def flush():
        if not meta:
            return
        raw = pd.DataFrame({k: np.concatenate([p.get(k, np.full(N_ACTIONS + 1, np.nan)) for p in pending]) for k in sorted(set().union(*pending))})
        for col in ("moment", "position_group", "p_loss"):
            raw[col] = np.repeat([m[col] for m in meta], N_ACTIONS + 1)
        v = score_actions(raw, reference)["V"].to_numpy(float).reshape(len(meta), N_ACTIONS + 1)
        head = pd.DataFrame(meta)
        blocks = {"v": v[:, :N_ACTIONS], "e": np.stack(head.pop("_e")), "w": np.stack(head.pop("_w")), "i": np.stack(head.pop("_i"))}
        wide = pd.DataFrame(np.hstack(list(blocks.values())).astype(np.float32), columns=[f"{p}{k}" for p in blocks for k in range(N_ACTIONS)])
        head["vf"] = v[:, N_ACTIONS]
        done.append(pd.concat([head, wide], axis=1))
        pending.clear()
        meta.clear()

    for (frame, team), group in table.groupby(["frame", "team"], sort=True):
        ctx = world.context(int(frame), team)
        st = ctx.st
        sign = 1.0 if team == "home" else -1.0
        for r in group.itertuples(index=False):
            i = st.index_of(int(r.player_id))
            moves = simulate_moves(st, i)
            factual, path, ef, wf = factual_of(world, f, arrays, r.row, sign)
            observed = observed_action(moves.x, moves.y, factual[0], factual[1])
            running = (not r.is_rest) and moves.kind[observed] >= RUN
            if not (r.is_rest or r.in_choice or running):
                continue
            pending.append(instant_rows(ctx, i, r.moment, moves, factual, path))
            attacking = 1.0 if r.moment.startswith("off") else -1.0
            bx, by = st.ball_x, st.ball_y
            inertia = np.hypot(moves.x - (st.x[i] + st.vx[i] * HORIZON_S), moves.y - (st.y[i] + st.vy[i] * HORIZON_S))
            np.add.at(clip, moves.kind, moves.clipped)
            meta.append({
                "match_id": match_id, "frame": int(frame), "period": int(r.period), "player_id": int(r.player_id), "team": team, "moment": r.moment,
                "position_group": r.position_group, "is_rest": bool(r.is_rest), "rest_start": int(r.rest_start), "in_choice": bool(r.in_choice),
                "context_conf": float(r.context_conf), "factual_eligible": bool(r.factual_eligible), "observed": int(observed), "p_loss": float(ctx.p_loss),
                "ball_xt": float(ctx.xt.value(attacking * bx, attacking * by)) if np.isfinite(bx) else np.nan,
                "ef": ef, "wf": wf, "_e": moves.energy, "_w": moves.walk_energy, "_i": inertia,
            })  # fmt: skip
            if len(meta) >= chunk:
                flush()
    flush()
    out = pd.concat(done, ignore_index=True) if done else pd.DataFrame(columns=list(ID_COLUMNS))
    out.attrs["clipped_steps"] = clip.tolist()
    return out

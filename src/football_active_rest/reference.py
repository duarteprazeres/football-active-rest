"""Phase 2: reference positions per role (for the coverage time) and frozen reference of the factors and families.

NOTE (reference position): it is the MEAN position of each role when the team defends, given the third and the side where the
ball is, estimated over all frames of the 20 matches. It is the mean, not the optimum: it serves to measure COVERAGE TIME (how much
the player needs to get there), not to say that the mean is the right position.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtri

from football_active_rest.config import KNOTS_MAX, REF_SAMPLE_STEP, Z_CLIP, ZERO_SNAP
THIRD_EDGES_M = (-17.5, 17.5)  # pitch thirds in x (from the team's perspective)
SIDE_EDGES_M = (-11.3, 11.3)  # sides in y (left, centre, right)


def _bin(value: float, edges: tuple[float, float]) -> int:
    return int(np.digitize(value, edges))


# WHAT IT DOES: table of mean positions per (role, ball third, ball side), from the team's own perspective.
# HOW: only frames in defensive organisation (the team defends); with few frames in a cell (< `min_frames`) the
#   role mean in that third is used, and failing that the role mean. The frames come from the processed table.
class ReferencePositions:
    def __init__(self, table: dict, fallback_third: dict, fallback_role: dict):
        self.table, self.fallback_third, self.fallback_role = table, fallback_third, fallback_role

    # WHAT IT DOES: reference position (x, y) of a role given the ball (team perspective, attacks +x); None if the role is unknown.
    def lookup(self, role: str, ball_x: float, ball_y: float):
        if not (np.isfinite(ball_x) and np.isfinite(ball_y)):
            return None
        t, s = _bin(ball_x, THIRD_EDGES_M), _bin(ball_y, SIDE_EDGES_M)
        for key, tab in (((role, t, s), self.table), ((role, t), self.fallback_third), (role, self.fallback_role)):
            if key in tab:
                return tab[key]
        return None

    @staticmethod
    def fit(frames: pd.DataFrame, min_frames: int = 200) -> ReferencePositions:
        d = frames.loc[(frames["moment"].astype(str) == "def_org") & (frames["role"].astype(str) != "GK") & frames["ball_x"].notna()]
        sign = np.where(d["team"].astype(str) == "home", 1.0, -1.0)
        x, y = sign * d["x"].to_numpy(float), sign * d["y"].to_numpy(float)
        bx, by = sign * d["ball_x"].to_numpy(float), sign * d["ball_y"].to_numpy(float)
        df = pd.DataFrame({"role": d["role"].astype(str).to_numpy(), "x": x, "y": y, "t": np.digitize(bx, THIRD_EDGES_M), "s": np.digitize(by, SIDE_EDGES_M)})
        cell = df.groupby(["role", "t", "s"]).agg(x=("x", "mean"), y=("y", "mean"), n=("x", "size")).reset_index()
        table = {(r.role, int(r.t), int(r.s)): (float(r.x), float(r.y)) for r in cell.itertuples() if r.n >= min_frames}
        third = df.groupby(["role", "t"]).agg(x=("x", "mean"), y=("y", "mean")).reset_index()
        role = df.groupby("role").agg(x=("x", "mean"), y=("y", "mean")).reset_index()
        return ReferencePositions(
            table, {(r.role, int(r.t)): (float(r.x), float(r.y)) for r in third.itertuples()}, {r.role: (float(r.x), float(r.y)) for r in role.itertuples()},
        )  # fmt: skip

    def to_frame(self) -> pd.DataFrame:
        rows = [(r, t, s, x, y) for (r, t, s), (x, y) in self.table.items()]
        rows += [(r, t, -1, x, y) for (r, t), (x, y) in self.fallback_third.items()]
        rows += [(r, -1, -1, x, y) for r, (x, y) in self.fallback_role.items()]
        return pd.DataFrame(rows, columns=["role", "third", "side", "x", "y"])

    @staticmethod
    def from_frame(df: pd.DataFrame) -> ReferencePositions:
        table, third, role = {}, {}, {}
        for r in df.itertuples():
            if r.third >= 0 and r.side >= 0:
                table[(r.role, int(r.third), int(r.side))] = (r.x, r.y)
            elif r.third >= 0:
                third[(r.role, int(r.third))] = (r.x, r.y)
            else:
                role[r.role] = (r.x, r.y)
        return ReferencePositions(table, third, role)


# --- frozen reference of the factors (z by quantiles) and of the families (standard deviation) ----------------------------------

TRANSITION_GROUP = {
    "centre_back": "defenders", "full_back": "defenders", "defensive_midfielder": "midfielders", "central_midfielder": "midfielders",
    "winger": "forwards", "centre_forward": "forwards",
}  # fmt: skip
TRANSITION_MOMENTS = ("off_trans", "def_trans")
REFERENCE_COLUMNS = ("kind", "name", "group", "moment", "n", "atom_frac", "shift", "scale", "knots_x", "knots_r")


# WHAT IT DOES: normalisation group of a position in a moment: transitions use 3 groups (small cells), the others 6.
def norm_group(position_group: str, moment: str) -> str:
    return TRANSITION_GROUP.get(position_group, position_group) if moment in TRANSITION_MOMENTS else position_group


# WHAT IT DOES: knots (value, mean rank) of the reference distribution: the mean rank of a value is P(< v) + P(= v) / 2.
# HOW: with many distinct values, KNOTS_MAX quantiles are kept, plus all heavily repeated values (atoms) and their
#   immediate neighbours, so that interpolation does not spread the mass of an atom over the values beside it.
# INPUT -> OUTPUT: 1-D sample -> (chosen distinct values, mean rank of each, fraction of the most repeated value).
def _knots(v: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    values, counts = np.unique(v, return_counts=True)
    right = np.cumsum(counts) / len(v)
    mid = right - counts / (2.0 * len(v))
    if len(values) > KNOTS_MAX:
        keep = np.searchsorted(right, np.linspace(0.0, 1.0, KNOTS_MAX), side="left")
        atoms = np.flatnonzero(counts > len(v) / KNOTS_MAX)
        keep = np.r_[0, len(values) - 1, keep, atoms - 1, atoms, atoms + 1]
        keep = np.unique(np.clip(keep, 0, len(values) - 1))
        values, mid = values[keep], mid[keep]
    return values, mid, float(counts.max() / len(v))


def _quantile_u(value: np.ndarray, x: np.ndarray, r: np.ndarray) -> np.ndarray:
    return np.clip(ndtri(np.interp(value, x, r)), -Z_CLIP, Z_CLIP)


# WHAT IT DOES: shift m such that the mean of clip((u - m) / s) over the reference is 0 (bisection: it is monotonic in m).
def _centre(u: np.ndarray, s: float) -> float:
    lo, hi = float(u.min()) - Z_CLIP * s, float(u.max()) + Z_CLIP * s
    for _ in range(100):
        m = 0.5 * (lo + hi)
        if np.clip((u - m) / s, -Z_CLIP, Z_CLIP).mean() > 0:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


# WHAT IT DOES: the frozen scale, computed over ALL frames without the ball (rest and movement): per (factor, group, moment)
#   the distribution for z, and per (family, group, moment) the standard deviation of the family score.
# Z (Phase 2b correction): u = Phi^-1(mean rank in the reference), clipped to ±3; ties (zeros) keep their mean rank. Then
#   z = clip((u - m) / s, ±3), with s = standard deviation of u in the reference and m chosen so the mean of z is 0. For a
#   continuous factor m ≈ 0 and s ≈ 1 (the standard formula is recovered). For a factor that is almost always zero, the rescaling returns mean 0 and
#   brings the standard deviation close to 1; with more than ~85% zeros this is impossible without making it binary.
#   Before (median/MAD) the zero-inflated factors gave an almost binary z.
# FAMILIES (Phase 2b correction): `sd` of the S_F score in the reference; `score` divides by it, so that a family with a single factor does not weigh
#   more than one with four.
# WHY: Phase 3 compares rest with moving destinations; both must use the SAME scale. A value outside the
#   observed range gets the z of the extreme.
class FactorReference:
    def __init__(self, table: pd.DataFrame):
        missing = set(REFERENCE_COLUMNS) - set(table.columns)
        if missing:
            raise ValueError(f"not a factor reference table (lacks {sorted(missing)}); refit with scripts/compute_rest_value.py")
        self.table = table[list(REFERENCE_COLUMNS)].set_index(["kind", "name", "group", "moment"]).sort_index()
        self._cells = {key: row for key, row in zip(self.table.index, self.table.to_dict("records"))}

    @staticmethod
    def fit(raw: pd.DataFrame, min_n: int = 30) -> FactorReference:
        """`raw`: columns factor, group, moment, value, w (one row per player-frame-factor). Only w > 0.5 counts."""
        r = raw.loc[raw["w"] > 0.5 + 1e-12]
        rows = []
        for (factor, group, moment), s in r.groupby(["factor", "group", "moment"])["value"]:
            v = s.to_numpy(float)
            v = v[np.isfinite(v)]
            v = np.where(np.abs(v) < ZERO_SNAP, 0.0, v)
            if len(v) < min_n:
                continue
            x, ranks, atom = _knots(v)
            shift, scale = float("nan"), float("nan")
            if len(x) > 1:  # a constant factor has no scale
                u = _quantile_u(v, x, ranks)
                scale = float(u.std())
                shift = _centre(u, scale)
            rows.append(("factor", factor, group, moment, len(v), atom, shift, scale, x, ranks))
        return FactorReference(pd.DataFrame(rows, columns=list(REFERENCE_COLUMNS)))

    # WHAT IT DOES: the same reference with the family standard deviations (replaces any existing ones).
    # INPUT -> OUTPUT: rows (family name, group, moment, n, sd) -> new reference.
    def with_families(self, families) -> FactorReference:
        empty = np.zeros(0)
        rows = [("family", name, group, moment, int(n), np.nan, 0.0, float(sd), empty, empty) for name, group, moment, n, sd in families]
        factors = self.table.reset_index()
        factors = factors.loc[factors["kind"] != "family"]
        extra = pd.DataFrame(rows, columns=list(REFERENCE_COLUMNS))
        return FactorReference(pd.concat([factors, extra], ignore_index=True) if len(extra) else factors)

    def z(self, factor: str, group: str, moment: str, value):
        """z of `value` (scalar or array); NaN if the cell has no reference (small sample) or the factor is constant."""
        value = np.asarray(value, float)
        cell = self._cells.get(("factor", factor, group, moment))
        if cell is None or not cell["scale"] > 1e-12:
            return np.full(value.shape, np.nan)[()]
        snapped = np.where(np.abs(value) < ZERO_SNAP, 0.0, value)
        u = _quantile_u(snapped, np.asarray(cell["knots_x"], float), np.asarray(cell["knots_r"], float))
        return np.clip((u - cell["shift"]) / cell["scale"], -Z_CLIP, Z_CLIP)[()]

    def family_sd(self, family: str, group: str, moment: str) -> float:
        """Standard deviation of the family score in the reference; NaN if there is none (small cell or an always-constant family)."""
        cell = self._cells.get(("family", family, group, moment))
        return float(cell["scale"]) if cell is not None and cell["scale"] > 1e-12 else float("nan")

    def save(self, path) -> None:
        out = self.table.reset_index()
        for col in ("knots_x", "knots_r"):
            out[col] = [np.asarray(a, float) for a in out[col]]
        out.to_parquet(path, index=False)

    @staticmethod
    def load(path) -> FactorReference:
        return FactorReference(pd.read_parquet(path))


# WHAT IT DOES: index of the frames that form the reference sample (one every `step`).
def sample_frames(frames: np.ndarray, step: int = REF_SAMPLE_STEP) -> np.ndarray:
    return frames[frames % step == 0]

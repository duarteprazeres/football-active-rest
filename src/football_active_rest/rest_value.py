"""Phase 2: rest value (VR): raw factor values -> z by quantiles -> standardised families -> VR, with decomposition.

Flow: `compute_raw` (factors of each player-frame, only for its moment) -> `fit_reference` (frozen scale, reference.py)
-> `score` (z, families, VR) -> `factor_breakdown` (explanation of one row).

NOTE (combination, with the Phase 2b corrections): each applicable factor is
normalised by quantiles within its position x moment (transitions: 3 groups). Within a family, S_F = sum(w s z) /
max(1, sum(w)): it varies continuously as a factor enters or leaves. S_F is divided by its standard deviation in the reference, so that
families with few factors do not dominate. The VR of a moment is the mean of the families with a FIXED denominator (a family without
applicable factors contributes 0). In offensive organisation, balance enters through the convex combination
VR = (1 - p_loss) V_attack + p_loss V_equilibrium (the additive sum is the sensitivity variant). The factors in
`SUSPENDED_FACTORS` are computed but have weight 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from football_active_rest.ball import attach_ball_state
from football_active_rest.config import MIN_CONF, MOMENTS, P_LOSS_DEFAULT, SAMPLE_STEP_2FPS, SUSPENDED_FACTORS
from football_active_rest.factors import BY_NAME, FACTORS, FrameContext, factors_for
from football_active_rest.geometry import FrameBuilder
from football_active_rest.loss import LossModel
from football_active_rest.passing import PassModel, XThreat
from football_active_rest.reference import FactorReference, ReferencePositions, norm_group

MOMENT_FAMILIES = {
    "off_org": ("A", "B", "C"),  # + balance E, weighted by p_loss
    "def_org": ("A", "B", "C", "D"),
    "def_trans": ("containment", "balance", "closing"),
    "off_trans": ("exit", "space", "support"),
}
TARGET_COLUMNS = ["frame", "player_id", "team", "moment", "position_group"]


# WHAT IT DOES: computes the moment's factors of each player-frame of `targets` (columns TARGET_COLUMNS).
# HOW: groups by (frame, team) to build the state and the context (pitch control, options...) once per frame.
#   Each factor runs in isolation: an exception in a factor marks it not applicable on that row and is counted in `attrs["errors"]`,
#   so a rare case does not bring down the whole match but does not pass silently either.
# OUTPUT: one row per target, with columns `raw__<factor>` and `w__<factor>` (NaN in factors of other moments).
# INPUT -> OUTPUT: frame builder of ONE match + targets + models -> wide table of raw values and weights.
def compute_raw(
    builder: FrameBuilder,
    targets: pd.DataFrame,
    xt: XThreat | None = None,
    pass_model: PassModel | None = None,
    reference: ReferencePositions | None = None,
    p_loss: float | None = None,
    loss_model: LossModel | None = None,
) -> pd.DataFrame:
    xt = xt if xt is not None else XThreat()
    pass_model = pass_model if pass_model is not None else PassModel()
    errors: dict[str, int] = {}
    rows = []
    for (frame, team), group in targets.groupby(["frame", "team"], sort=False, observed=True):
        if not builder.has_frame(int(frame)):
            continue
        ctx = FrameContext(builder.state(int(frame), str(team)), xt, pass_model, reference, p_loss)
        p_default = True
        if loss_model is not None:  # p_loss of this frame (only if the team has the ball); otherwise the model mean
            p_frame = loss_model.predict(ctx)
            if p_frame is not None:
                ctx.p_loss, p_default = p_frame, False
            elif p_loss is None and loss_model.mean_p is not None:
                ctx.p_loss = loss_model.mean_p
        st = ctx.st
        ball = {  # who had the ball in this frame, so the result can be audited (-1 = nobody)
            "ball_state": st.ball_state,
            "carrier_id": int(st.pid[st.carrier]) if st.carrier >= 0 else -1,
            "passer_id": int(st.pid[st.pass_source]) if st.pass_source >= 0 else -1,
        }
        for r in group.itertuples(index=False):
            i = st.index_of(int(r.player_id))
            row = {"frame": int(frame), "player_id": int(r.player_id), "team": str(team), "moment": str(r.moment), "position_group": str(r.position_group), "p_loss": ctx.p_loss, "p_loss_default": p_default, **ball}
            for f in factors_for(str(r.moment)):
                try:
                    v = f.compute(ctx, i)
                    row[f"raw__{f.name}"], row[f"w__{f.name}"] = float(v.raw), float(v.w)
                except Exception:  # noqa: BLE001 - see NOTE above: counted, never silent
                    errors[f.name] = errors.get(f.name, 0) + 1
                    row[f"raw__{f.name}"], row[f"w__{f.name}"] = 0.0, 0.0
            rows.append(row)
    out = pd.DataFrame(rows)
    out.attrs["errors"] = errors
    return out


# WHAT IT DOES: converts the wide table of raw values into long format (factor, group, moment, value, w) to fit the reference.
def to_long(raw: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for f in FACTORS:
        col = f"raw__{f.name}"
        if col not in raw:
            continue
        sel = raw.loc[raw["moment"] == f.moment]
        if sel.empty:
            continue
        parts.append(pd.DataFrame({
            "factor": f.name, "moment": f.moment,
            "group": [norm_group(g, f.moment) for g in sel["position_group"]],
            "value": sel[col].to_numpy(), "w": sel[f"w__{f.name}"].to_numpy(),
        }))  # fmt: skip
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["factor", "moment", "group", "value", "w"])


# WHAT IT DOES: the families of a moment, including balance in offensive organisation.
def all_families(moment: str) -> tuple[str, ...]:
    return MOMENT_FAMILIES[moment] + (("E",) if moment == "off_org" else ())


def _groups(raw: pd.DataFrame) -> np.ndarray:
    return np.array([norm_group(g, m) for g, m in zip(raw["position_group"], raw["moment"])], dtype=object)


# WHAT IT DOES: for the rows of a moment, the z of each factor, the effective weight and the S_F score (not yet standardised).
# INPUT -> OUTPUT: raw values, reference, moment -> (row indices, {factor: (z, weight, contribution w s z)}, {family: (S, denominator)}).
def _family_scores(raw: pd.DataFrame, reference: FactorReference, moment: str, groups: np.ndarray):
    rows = np.flatnonzero(raw["moment"].to_numpy() == moment)
    if len(rows) == 0:  # the columns of this moment may not even exist
        return rows, {}, {}
    num = {fam: np.zeros(len(rows)) for fam in all_families(moment)}
    den = {fam: np.zeros(len(rows)) for fam in all_families(moment)}
    factors = {}
    for f in factors_for(moment):
        value = raw[f"raw__{f.name}"].to_numpy(float)[rows]
        w = raw[f"w__{f.name}"].to_numpy(float)[rows]
        z = np.full(len(rows), np.nan)
        for g in np.unique(groups[rows]):
            m = groups[rows] == g
            z[m] = reference.z(f.name, g, moment, value[m])
        usable = np.isfinite(z) & (w > 0) & (f.name not in SUSPENDED_FACTORS)
        w_eff = np.where(usable, w, 0.0)
        contrib = np.where(usable, w * f.sign * z, 0.0)
        factors[f.name] = (z, w_eff, contrib)
        num[f.family] += contrib
        den[f.family] += w_eff
    scores = {fam: (num[fam] / np.maximum(1.0, den[fam]), np.maximum(1.0, den[fam])) for fam in num}
    return rows, factors, scores


# WHAT IT DOES: fits the full scale from the raw values of the reference sample: first the distribution of each factor,
#   then the standard deviation of each family computed with those z (all rows count, even with the family at zero).
# INPUT -> OUTPUT: wide table from `compute_raw` over `reference_targets` -> FactorReference with factors and families.
def fit_reference(raw: pd.DataFrame, min_n: int = 30) -> FactorReference:
    reference = FactorReference.fit(to_long(raw), min_n)
    groups = _groups(raw)
    families = []
    for moment in MOMENT_FAMILIES:
        rows, _, scores = _family_scores(raw, reference, moment, groups)
        for g in np.unique(groups[rows]) if len(rows) else ():
            m = groups[rows] == g
            for fam, (s, _den) in scores.items():
                if m.sum() >= min_n:
                    families.append((fam, g, moment, m.sum(), s[m].std()))
    return reference.with_families(families)


# WHAT IT DOES: z, standardised families and VR from the raw values and the frozen reference.
# PARAMETERS: `p_loss` (scalar, array, or None to use the frame's `p_loss` column) weights balance in offensive organisation; `additive=True` gives the variant
#   `V_attack + p_loss V_equilibrium`; `family_weights` (dict moment -> {family: weight}) allows coach-set or calibrated weights.
# OUTPUT: `raw` with columns `z__<f>`, `c__<f>` (contribution w s z within the family), `v__<f>` (part of the VR that comes from the
#   factor: summed they give the VR), `S__<moment>_<family>` (already standardised), `V_attack`, `V_equilibrium`, `VR`. A family
#   with a non-zero score and no standard deviation in the reference leaves the VR empty (a missing scale is never used to score).
def score(raw: pd.DataFrame, reference: FactorReference, p_loss=None, additive: bool = False, family_weights: dict | None = None) -> pd.DataFrame:
    n = len(raw)
    if p_loss is None:  # the p_loss of each frame (column of `compute_raw`) or, failing that, the default value
        p_loss = raw["p_loss"].to_numpy(float) if "p_loss" in raw else P_LOSS_DEFAULT
    p = np.broadcast_to(np.asarray(p_loss, float), (n,)).copy()
    groups = _groups(raw)
    new: dict[str, np.ndarray] = {}

    def column(name: str) -> np.ndarray:
        return new.setdefault(name, np.full(n, np.nan))

    vr, v_attack, v_eq = column("VR"), column("V_attack"), column("V_equilibrium")
    for moment, families in MOMENT_FAMILIES.items():
        rows, factors, scores = _family_scores(raw, reference, moment, groups)
        if len(rows) == 0:
            continue
        s, sd = {}, {}
        for fam, (value, _den) in scores.items():
            sd[fam] = np.full(len(rows), np.nan)
            for g in np.unique(groups[rows]):
                sd[fam][groups[rows] == g] = reference.family_sd(fam, g, moment)
            with np.errstate(invalid="ignore"):
                s[fam] = np.where(value == 0, 0.0, value / sd[fam])
            column(f"S__{moment}_{fam}")[rows] = s[fam]
        weights = (family_weights or {}).get(moment, {})
        wt = {fam: weights.get(fam, 1.0) for fam in families}
        mean_families = sum(wt[fam] * s[fam] for fam in families) / len(families)
        share = {fam: np.full(len(rows), wt[fam] / len(families)) for fam in families}  # weight of each family in the VR
        if moment == "off_org":
            pr = p[rows]
            v_attack[rows], v_eq[rows] = mean_families, s["E"]
            attack_weight = np.ones(len(rows)) if additive else 1.0 - pr
            vr[rows] = attack_weight * mean_families + pr * s["E"]
            share = {fam: share[fam] * attack_weight for fam in families}
            share["E"] = pr
        else:
            vr[rows] = mean_families
        for f in factors_for(moment):
            z, _w, contrib = factors[f.name]
            column(f"z__{f.name}")[rows] = z
            column(f"c__{f.name}")[rows] = contrib
            with np.errstate(invalid="ignore"):
                inside = np.where(contrib == 0, 0.0, contrib / scores[f.family][1] / sd[f.family])
            column(f"v__{f.name}")[rows] = share[f.family] * inside
    base = raw.drop(columns=[c for c in raw.columns if c in new or c == "p_loss"])
    return pd.concat([base, pd.DataFrame({"p_loss": p, **new}, index=raw.index)], axis=1)


# WHAT IT DOES: the decomposition of ONE scored row by factor: raw value, applicability weight, z, sign, contribution
#   within the family and part of the VR (the sum of `vr_share` is the VR). Suspended factors appear marked, with 0.
# WHY: "blocks the midfielder's passing lane (-0.5) and is misaligned (-0.4), despite pinning a centre-back (+0.1)".
# INPUT -> OUTPUT: row (Series) of `score` -> table sorted by the part of the VR, with the family of each factor.
def factor_breakdown(row: pd.Series) -> pd.DataFrame:
    recs = []
    for f in factors_for(str(row["moment"])):
        recs.append({
            "factor": f.name, "family": f.family, "sign": f.sign, "raw": row.get(f"raw__{f.name}"), "w": row.get(f"w__{f.name}"),
            "z": row.get(f"z__{f.name}"), "contribution": row.get(f"c__{f.name}"), "vr_share": row.get(f"v__{f.name}"),
            "suspended": f.name in SUSPENDED_FACTORS,
        })  # fmt: skip
    return pd.DataFrame(recs).sort_values("vr_share", key=lambda s: s.abs(), ascending=False, kind="stable").reset_index(drop=True)


# WHAT IT DOES: the player-frames that can be scored: in one of the 4 moments, with a position and enough confidence.
def _scorable(d: pd.DataFrame) -> pd.Series:
    return (d["conf"] >= MIN_CONF) & d["moment"].isin(MOMENTS) & d["position_group"].notna()


def _require_on_ball(frames: pd.DataFrame) -> None:
    if "on_ball" not in frames.columns:
        raise ValueError("frames lacks 'on_ball'; run Phase 1 or football_active_rest.ball.attach_ball_state first")


# WHAT IT DOES: rest targets (player-frames) at 2 fps with the frame's own confidence >= MIN_CONF, from the rest periods.
# WHY: scoring covers only frames that belong to a Phase 1 rest (>= 3 s at <= 6 km/h), sampled at 2 fps. The moment is
#   that of EACH frame (a rest may cross moments; outside the 4 moments nothing is scored). Frames in which the player has the
#   ball are left out (Phase 2b correction: resting with the ball is not an off-the-ball decision) and go in `attrs["on_ball"]`, to be counted.
# INPUT -> OUTPUT: frames and rest periods of ONE match -> table with TARGET_COLUMNS.
def rest_targets(frames: pd.DataFrame, rest: pd.DataFrame, step: int = SAMPLE_STEP_2FPS) -> pd.DataFrame:
    _require_on_ball(frames)
    parts = []
    for r in rest.itertuples(index=False):
        first = int(r.start) + (-int(r.start)) % step
        fr = np.arange(first, int(r.end) + 1, step)
        if len(fr):
            parts.append(pd.DataFrame({"player_id": r.player_id, "period": r.period, "frame": fr}))
    if not parts:
        return pd.DataFrame(columns=TARGET_COLUMNS)
    want = pd.concat(parts, ignore_index=True)
    cols = ["player_id", "period", "frame", "team", "moment", "position_group", "conf", "on_ball"]
    merged = want.merge(frames[cols], on=["player_id", "period", "frame"], how="inner")
    merged = merged.loc[_scorable(merged)]
    on_ball = merged["on_ball"].to_numpy(dtype=bool)
    out = merged.loc[~on_ball, TARGET_COLUMNS].reset_index(drop=True)
    out.attrs["on_ball"] = merged.loc[on_ball, TARGET_COLUMNS].reset_index(drop=True)
    return out


# WHAT IT DOES: targets for the reference: ALL outfield players WITHOUT THE BALL (still or moving) in one frame every `step`.
# WHY: Phase 3 compares rest with movement: the scale must come from all frames, not only from rests. Whoever has the
#   ball is left out, as in the scored rests: the scale is that of off-the-ball decisions.
def reference_targets(frames: pd.DataFrame, step: int) -> pd.DataFrame:
    _require_on_ball(frames)
    d = frames.loc[(frames["frame"] % step == 0) & _scorable(frames) & ~frames["on_ball"].astype(bool)]
    return d[TARGET_COLUMNS].reset_index(drop=True)


# WHAT IT DOES: the public function of Phase 2: the rest value of a match, for one moment (or all), decomposed by factor.
# WHY: `rest_value(frames, rest, reference, moment="offensive_organisation")`; each moment has its own set of
#   factors (factors.py). Returns the scored table: `VR`, `S__<moment>_<family>`, `raw__/w__/z__/c__<factor>`.
# PARAMETERS: `frames` and `rest` (Phase 1 rest periods) of ONE match; `reference` is the frozen reference of all
#   frames (`FactorReference`); `moment` accepts the API names (offensive_organisation, defensive_organisation,
#   offensive_transition, defensive_transition) or the Phase 1 ones (off_org, def_org, off_trans, def_trans); `targets`
#   allows scoring other player-frames instead of the rests.
# INPUT -> OUTPUT: frames, rests, reference, models -> scored DataFrame.
MOMENT_ALIASES = {
    "offensive_organisation": "off_org", "defensive_organisation": "def_org", "offensive_transition": "off_trans", "defensive_transition": "def_trans",
}  # fmt: skip


def rest_value(
    frames: pd.DataFrame,
    rest: pd.DataFrame | None,
    reference: FactorReference,
    moment: str | None = None,
    profiles: pd.DataFrame | None = None,
    xt: XThreat | None = None,
    pass_model: PassModel | None = None,
    positions: ReferencePositions | None = None,
    loss_model: LossModel | None = None,
    length: float = 105.0,
    width: float = 68.0,
    targets: pd.DataFrame | None = None,
    additive: bool = False,
) -> pd.DataFrame:
    moment = MOMENT_ALIASES.get(moment, moment)
    if moment is not None and moment not in MOMENT_FAMILIES:
        raise ValueError(f"unknown moment {moment!r}; use one of {sorted(MOMENT_FAMILIES)} or {sorted(MOMENT_ALIASES)}")
    if targets is None:
        if rest is None:
            raise ValueError("give either rest periods or explicit targets")
        if "on_ball" not in frames.columns:
            frames = attach_ball_state(frames)
        targets = rest_targets(frames, rest)
    if moment is not None:
        targets = targets.loc[targets["moment"].astype(str) == moment]
    builder = FrameBuilder(frames, profiles, length, width)
    raw = compute_raw(builder, targets, xt, pass_model, positions, loss_model=loss_model)
    return score(raw, reference, additive=additive)

"""Phase 2: probability of losing the ball in the next 5 s (`p_loss`), from tracking only.

NOTE: SkillCorner's `xloss` column only exists on `on_ball_engagement` rows (instants of pressure on the carrier),
so it cannot be used as an input; it serves as independent validation. The training target is the possession change from
Phase 1 (`transitions.parquet`): the frame has target 1 if the team with the ball loses it within the next 50 frames. Main
version with tracking only, so the package works with other providers; `overall_pressure` and `passing_option_ease` would be a variant.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from football_active_rest.factors import FrameContext
from football_active_rest.geometry import local_pressure
from football_active_rest.passing import compute_options

LOSS_FEATURES = ("const", "pressure_carrier", "n_opp_8m", "carrier_x_own", "best_option_p", "n_good_options", "carrier_speed")
LOSS_HORIZON_FRAMES = 50  # 5 s


# WHAT IT DOES: instant features for the ball-loss probability of the team with the ball (the carrier belongs to the context's `own` team).
#   STATIC local pressure on the carrier (arrival time of opponents WITHOUT their velocity: the risk of losing the ball
#   depends more on proximity than on approach speed, and opponent velocity is noisy; measured on 10 matches,
#   the correlation with SkillCorner's `xloss` rises from 0.25 to 0.30); opponents within 8 m (/3); carrier position (x/50, from the attacker's
#   perspective: negative = near own goal); best pass probability; number of options with P > 0.5 (/5); carrier speed (/8).
#   "Carrier" here is the pass origin (the last to control it, with the ball in flight). With a loose ball the nearest
#   player to it is used: the loss risk stays defined, unlike the pass factors.
# INPUT -> OUTPUT: FrameContext -> vector (7,) or None if the `own` team does not have the ball in this frame.
def loss_features(ctx: FrameContext) -> np.ndarray | None:
    st = ctx.st
    c = st.pass_source if st.pass_source >= 0 else st.carrier
    if not ctx.has_ball or c < 0 or not st.own[c] or st.possession_own is not True:
        return None
    opp = st.outfield(False)
    near = (np.hypot(st.x[opp] - st.x[c], st.y[opp] - st.y[c]) <= 8.0).sum()
    o = ctx.opts_own if st.pass_source >= 0 else compute_options(st.with_carrier(c), ctx.xt, ctx.model)
    best, good = (float(o.p.max()), int((o.p > 0.5).sum())) if o is not None else (0.0, 0)
    still = replace(st, vx=np.zeros_like(st.vx), vy=np.zeros_like(st.vy))  # no velocities: static pressure
    return np.array([1.0, local_pressure(still, c), near / 3.0, st.x[c] / 50.0, best, good / 5.0, float(np.hypot(st.vx[c], st.vy[c])) / 8.0])


class LossModel:
    """Logistic regression of the ball loss in the next 5 s."""

    def __init__(self, coef: np.ndarray, mean_p: float | None = None):
        self.coef = np.asarray(coef, float)
        # mean of the predictions on the training sample: the default value where the model does not apply (Phase 2b correction)
        self.mean_p = None if mean_p is None else float(mean_p)

    def predict_features(self, X: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(np.atleast_2d(X) @ self.coef, -30, 30)))

    # WHAT IT DOES: p_loss of the context; None if the team does not have the ball.
    def predict(self, ctx: FrameContext) -> float | None:
        f = loss_features(ctx)
        return None if f is None else float(self.predict_features(f)[0])

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps({"features": LOSS_FEATURES, "coef": self.coef.tolist(), "mean_p": self.mean_p}))

    @staticmethod
    def load(path: Path) -> LossModel:
        d = json.loads(Path(path).read_text())
        return LossModel(np.array(d["coef"]), d.get("mean_p"))


# WHAT IT DOES: AUC (probability that a positive has a higher score than a negative) by ranks.
def auc_score(score: np.ndarray, positive: np.ndarray) -> float:
    positive = np.asarray(positive, dtype=bool)
    ranks = pd.Series(np.asarray(score, float)).rank().to_numpy()
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)) if n_pos and n_neg else float("nan")

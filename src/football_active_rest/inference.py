"""Game-level uncertainty: whole matches are resampled, never frames or rests.

NOTE: rests from the same match are not independent; an interval per frame or per rest would be much narrower than
the information available in 20 matches.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# WHAT IT DOES: mean of `values` and the percentile CI from a match-level bootstrap.
# HOW: sum and count per match; each replicate adds them up with the drawn multiplicities.
# INPUT -> OUTPUT: values and the match id of each one -> (mean, lower limit, upper limit); NaN CI with < 2 matches.
def bootstrap_mean_by_match(values, match_id, n_boot: int = 2000, seed: int = 20261203, level: float = 0.95) -> tuple[float, float, float]:
    d = pd.DataFrame({"v": np.asarray(values, float), "g": np.asarray(match_id)}).dropna()
    if d.empty:
        return (float("nan"),) * 3
    per = d.groupby("g")["v"].agg(["sum", "size"])
    mean = float(per["sum"].sum() / per["size"].sum())
    n = len(per)
    if n < 2:
        return mean, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, n, (n_boot, n))
    boot = per["sum"].to_numpy()[pick].sum(axis=1) / per["size"].to_numpy()[pick].sum(axis=1)
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(boot, [tail, 1.0 - tail])
    return mean, float(low), float(high)

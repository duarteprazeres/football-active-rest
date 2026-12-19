"""Calibrates the confidence tau: hides detected players (1-10 s), interpolates and measures the error vs extrapolated time.

NOTE: thin shell over `football_active_rest.calibration`. Writes `docs/results/tau_calibration.csv` (the error
curve) and `tau_predictors.csv` (which definition of the time scale predicts the error best) and prints the fitted tau. The value used in the pipeline is `CONF_TAU_S` in config.py: if the fitted one is very
different, change it there and run `scripts/process_data.py` again.
"""
import argparse
from pathlib import Path

from football_active_rest.calibration import compare_predictors, error_curve, fit_tau, hide_and_interpolate
from football_active_rest.config import CONF_TAU_S, MATCH_IDS, Paths
from football_active_rest.io import load_interim

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--matches", type=int, nargs="*", default=list(MATCH_IDS))
    ap.add_argument("--max-blocks", type=int, default=150, help="hidden blocks per duration and match")
    ap.add_argument("--out", default="docs/results/tau_calibration.csv")
    args = ap.parse_args()

    paths = Paths()
    errors = hide_and_interpolate([load_interim(m, paths) for m in args.matches], max_blocks=args.max_blocks)
    curve = error_curve(errors)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    curve.to_csv(args.out, index=False, float_format="%.3f")
    predictors = compare_predictors(errors)
    predictors.to_csv(Path(args.out).with_name("tau_predictors.csv"), index=False, float_format="%.3f")
    print(curve.round(3).to_string(index=False))
    print("\nAUC of each definition of the time scale as a predictor of the error:")
    print(predictors.round(3).to_string(index=False))
    print(f"\nn hidden frames: {len(errors):,}")
    print(f"exponential fit: tau = {fit_tau(curve):.2f} s   (config CONF_TAU_S = {CONF_TAU_S})")

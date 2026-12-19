"""Fits the xT surface and the pass-probability model from SkillCorner EVENTS.

NOTE: `passing_option` events only exist at event instants and only for the players SkillCorner marked as an
option; a simulated destination has no event. So the events serve as the target: the model learns, from TRACKING features
(interception margin, distance, pressure on the receiver, direction), whether a pass arrives, and can then compute it at
any frame, destination or tracking provider.

TARGET (corrected): the REAL outcome of the options the carrier CHOSE (`targeted`), failed ones included (`received`): it is the quantity
"given that the pass is attempted, does it arrive?". The earlier target, `xpass_completion` of the marked options, has selection bias (distant
options are only marked when the line is open): it has no distance effect and made the model overestimate long passes
(0.67 predicted against 0.55 real at 30-45 m). The (fixed) distance slope comes from the same chosen passes.

Outputs: data/processed/xt_surface.npy, data/processed/pass_model.json and a markdown report in docs/results/ (leave-one-match-out
validation: AUC and calibration by distance on the chosen options, and the correlation with `xpass_completion` as a secondary measure).
"""
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from football_active_rest.config import MATCH_IDS, Paths
from football_active_rest.geometry import FrameBuilder
from football_active_rest.loss import auc_score
from football_active_rest.passing import DEFAULT_PASS_COEF, PassModel, XThreat, compute_options, fit_pass_model, fit_xthreat, pass_features

EVENT_COLUMNS = ["event_type", "frame_start", "period", "team_id", "player_id", "player_in_possession_id", "x_start", "y_start", "xthreat", "xpass_completion", "received", "targeted"]


# WHAT IT DOES: reads the `passing_option` events of a match and the team (home/away) of each one.
def load_options(paths: Paths, mid: int):
    meta = json.load(open(paths.raw_match(mid) / f"{mid}_match.json"))
    ev = pd.read_csv(paths.raw_match(mid) / f"{mid}_dynamic_events.csv", usecols=EVENT_COLUMNS, low_memory=False)
    ev = ev[ev["event_type"] == "passing_option"].dropna(subset=["frame_start", "player_id", "player_in_possession_id", "xpass_completion"]).copy()
    ev["team"] = np.where(ev["team_id"] == meta["home_team"]["id"], "home", "away")
    return ev, float(meta["pitch_length"]), float(meta["pitch_width"])


# WHAT IT DOES: distance (in units of 10 m) and outcome (received or not) of the options the carrier CHOSE (`targeted`), for one match.
# WHY: the effect of distance on the probability that a pass arrives cannot be learned from the options marked by SkillCorner (the
#   distant ones are those with an open line, and the fit gave it 0). Among the CHOSEN ones there are failed passes: there the reception rate drops from
#   0.87-0.90 (up to 20 m) to 0.66 (30-40 m) and 0.49 (40-60 m). This is where the distance coefficient comes from, which stays FIXED in the model.
def chosen_arrays(paths: Paths, mid: int):
    d = pd.read_csv(paths.raw_match(mid) / f"{mid}_dynamic_events.csv", usecols=["event_type", "targeted", "received", "distance_to_player_in_possession_start"], low_memory=False)
    d = d[(d["event_type"] == "passing_option") & (d["targeted"] == True) & d["distance_to_player_in_possession_start"].notna()]  # noqa: E712
    return d["distance_to_player_in_possession_start"].to_numpy(float) / 10.0, (d["received"] == True).to_numpy(float)  # noqa: E712


# WHAT IT DOES: slope b of logit(received) = a + b x (distance / 10 m), by one-variable logistic regression.
def distance_slope(dist: np.ndarray, ok: np.ndarray) -> float:
    X, b = np.column_stack([np.ones(len(dist)), dist]), np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        b = b + np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X, X.T @ (ok - p))
    return float(b[1])


# WHAT IT DOES: tracking features for each pass option of a match, in the frame of reference of the event's team.
def features_for_match(frames: pd.DataFrame, profiles: pd.DataFrame, ev: pd.DataFrame, length: float, width: float):
    b = FrameBuilder(frames, profiles, length, width)
    model, xt = PassModel(), XThreat()
    cache, feats, target, keep = {}, [], [], []
    for r in ev.itertuples(index=False):
        frame = int(r.frame_start)
        if not b.has_frame(frame):
            continue
        key = (frame, r.team, int(r.player_in_possession_id))
        if key not in cache:
            st = b.state(frame, r.team)
            try:
                c = st.index_of(int(r.player_in_possession_id))
            except KeyError:
                cache[key] = None
            else:
                cache[key] = compute_options(st.with_carrier(c), xt, model)
        o = cache[key]
        if o is None:
            continue
        pid = np.flatnonzero(b.pid[b.starts[np.searchsorted(b.frames_u, frame)] : b.ends[np.searchsorted(b.frames_u, frame)]] == int(r.player_id))
        if len(pid) == 0 or pid[0] not in o.idx:
            continue
        k = int(np.flatnonzero(o.idx == pid[0])[0])
        feats.append(o.features[k])
        target.append(float(r.xpass_completion))
        keep.append(r)
    return np.array(feats), np.array(target), pd.DataFrame(keep)


def main() -> None:
    paths = Paths()
    profiles = pd.read_parquet(paths.processed / "player_profile.parquet")
    pf = pq.ParquetFile(paths.processed / "frames.parquet")
    groups = {int(pf.read_row_group(i, columns=["match_id"]).column(0)[0].as_py()): i for i in range(pf.num_row_groups)}

    xs, ys, vs, per_match, chosen = [], [], [], {}, {}
    for mid in MATCH_IDS:
        ev, length, width = load_options(paths, mid)
        xs.append(ev["x_start"].to_numpy(float))
        ys.append(ev["y_start"].to_numpy(float))
        vs.append(ev["xthreat"].to_numpy(float))
        frames = pf.read_row_group(groups[mid]).to_pandas()
        X, xpass, keep = features_for_match(frames, profiles, ev, length, width)
        per_match[mid] = (X, xpass, keep["received"].astype(bool).to_numpy(), keep["targeted"].astype(bool).to_numpy())
        chosen[mid] = chosen_arrays(paths, mid)
        print(f"{mid}: {len(xpass)} options out of {len(ev)} events with tracking ({int(per_match[mid][3].sum())} chosen)", flush=True)

    # xT: per-cell mean of the events' xthreat, shrunk towards the geometric prior
    xt = fit_xthreat(np.concatenate(xs), np.concatenate(ys), np.concatenate(vs))
    xt.save(paths.processed / "xt_surface.npy")

    def train(matches):
        X = np.vstack([per_match[m][0][per_match[m][3]] for m in matches])  # only the chosen options
        r = np.concatenate([per_match[m][2][per_match[m][3]] for m in matches]).astype(float)
        slope = distance_slope(*(np.concatenate(a) for a in zip(*[chosen[m] for m in matches])))
        return fit_pass_model(X, r, fixed={1: slope, 2: 0.0}), slope

    bins = [(0, 20), (20, 30), (30, 45), (45, 200)]
    rows, calib = [], []
    for mid in MATCH_IDS:
        model, _ = train([m for m in MATCH_IDS if m != mid])
        X, xpass, rec, tgt = per_match[mid]
        p, base = model.predict(X), PassModel().predict(X)
        dist = X[:, 1] * 10
        rows.append({"match_id": mid, "n_chosen": int(tgt.sum()), "AUC_chosen": auc_score(p[tgt], rec[tgt]), "AUC_default": auc_score(base[tgt], rec[tgt]), "AUC_xpass_SC": auc_score(xpass[tgt], rec[tgt]),
                     "corr_xpass_all": float(np.corrcoef(p, xpass)[0, 1]), "received_real": float(rec[tgt].mean()), "received_predicted": float(p[tgt].mean())})  # fmt: skip
        for lo, hi in bins:
            m = tgt & (dist >= lo) & (dist < hi)
            calib.append({"bin": f"{lo}-{hi if hi < 200 else '+'} m", "n": int(m.sum()), "real": float(rec[m].sum()), "predicted": float(p[m].sum()), "xpass_SC": float(xpass[m].sum())})
    res = pd.DataFrame(rows)
    cal = pd.DataFrame(calib).groupby("bin", sort=False).sum()
    cal = pd.DataFrame({"n": cal["n"], "real received": cal["real"] / cal["n"], "predicted (model)": cal["predicted"] / cal["n"], "SkillCorner xpass": cal["xpass_SC"] / cal["n"]})

    final, slope_all = train(list(MATCH_IDS))
    final.save(paths.processed / "pass_model.json")
    names = ["const", "dist_10m", "dist_10m_sq", "logit_clean", "margin_s", "pressure_recv", "cos_forward"]
    open_line = {d: float(final.predict(pass_features([d], [0.98], [1.0], [0.05], [1.0]))[0]) for d in (8.0, 55.0)}

    out = paths.root / "docs" / "results" / "pass_model.md"
    out.write_text(
        "# Pass model and xT surface (generated by `scripts/fit_pass_model.py`)\n\n"
        f"Target: the real outcome (`received`) of the options the carrier CHOSE (`targeted`), failed ones included, over {int(sum(per_match[m][3].sum() for m in MATCH_IDS))} attempted passes from {len(MATCH_IDS)} matches. "
        "Features: tracking only. SkillCorner's `xpass_completion` is no longer the target: it has selection bias (distant options are only marked when the line is open).\n\n"
        "## Leave-one-match-out validation (chosen options)\n\n" + res.round(3).to_markdown(index=False)
        + f"\n\nMean: AUC {res['AUC_chosen'].mean():.3f} (default model {res['AUC_default'].mean():.3f}; SkillCorner `xpass_completion` {res['AUC_xpass_SC'].mean():.3f}); "
        f"real reception rate {res['received_real'].mean():.3f}, predicted {res['received_predicted'].mean():.3f}. Correlation with `xpass_completion` (all options, secondary measure): {res['corr_xpass_all'].mean():.3f}.\n\n"
        "## Calibration by pass distance (chosen options, left-out matches)\n\n" + cal.round(3).to_markdown()
        + f"\n\n## Distance effect (fixed)\n\nSlope of logit(received) per 10 m on the chosen options (failed ones included): **{slope_all:.3f}**. It stays as the fixed coefficient of `dist_10m` (`dist_10m_sq` = 0). "
        f"An open line (`p_clean` 0.98, pressure 0.05) is worth {open_line[8.0]:.3f} at 8 m and {open_line[55.0]:.3f} at 55 m; with the earlier target it was worth the same at both.\n\n"
        "## Final coefficients\n\n" + pd.DataFrame({"feature": names, "coef": final.coef.round(3), "default": DEFAULT_PASS_COEF}).to_markdown(index=False) + "\n"
    )
    print(res.round(3).to_string(index=False))
    print(cal.round(3).to_string())
    print(f"\nmean: AUC {res['AUC_chosen'].mean():.3f} (default {res['AUC_default'].mean():.3f}; xpass SC {res['AUC_xpass_SC'].mean():.3f}); corr with xpass {res['corr_xpass_all'].mean():.3f}")
    print("coef:", dict(zip(names, final.coef.round(3))), "| fixed slope:", round(slope_all, 3), "| open line 8 m / 55 m:", {k: round(v, 3) for k, v in open_line.items()})
    print("xT em (40,0):", round(float(xt.value(40, 0)), 3), "(0,0):", round(float(xt.value(0, 0)), 3), "(-40,0):", round(float(xt.value(-40, 0)), 3))


if __name__ == "__main__":
    main()

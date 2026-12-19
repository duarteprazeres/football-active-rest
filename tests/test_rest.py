"""Tests of the rest periods, the calibration and the complete pipeline (synthetic match)."""
import numpy as np
import pandas as pd
import pytest

from football_active_rest.calibration import compare_predictors, error_curve, fit_tau, hide_and_interpolate
from football_active_rest.config import MOMENT_VALUES, MOMENTS
from football_active_rest.io import convert_match
from football_active_rest.pipeline import load_processed, process_all
from football_active_rest.rest import extract_rest_periods, rest_summary


# FACTORY: frames of ONE player with the given speed (m/s) and moment per frame.
def frames_df(speed, moment="def_org", frame0=0, valid=None, role="CB", group="centre_back", player_id=7):
    n = len(speed)
    moment = [moment] * n if isinstance(moment, str) else list(moment)
    df = pd.DataFrame(
        {
            "match_id": 1, "player_id": player_id, "period": 1, "frame": np.arange(frame0, frame0 + n),
            "speed": np.asarray(speed, dtype="float32"), "valid": True if valid is None else valid,
            "conf": 1.0, "is_detected": True, "team": "home", "role": role,
        }
    )  # fmt: skip
    df["moment"] = pd.Categorical(moment, categories=list(MOMENT_VALUES))
    df["position_group"] = pd.Categorical([group] * n, categories=["centre_back", "full_back"])
    return df


# TEST: standing still for 2.9 s does not generate a rest; 3.0 s and 3.1 s do (duration = frames / 10).
def test_minimum_duration():
    assert extract_rest_periods(frames_df(np.zeros(29))).empty
    out = extract_rest_periods(frames_df(np.zeros(31)))
    assert len(out) == 1 and out.loc[0, "duration"] == pytest.approx(3.1)
    assert len(extract_rest_periods(frames_df(np.zeros(30)))) == 1


# TEST: the limit is 6 km/h inclusive; 6.5 km/h (brisk walk/jog) is not rest.
def test_speed_threshold_is_inclusive():
    assert len(extract_rest_periods(frames_df(np.full(40, 6.0 / 3.6)))) == 1
    assert extract_rest_periods(frames_df(np.full(40, 6.5 / 3.6))).empty


# TEST: a sprint in the middle splits the rest in two; each half counts only if it has >= 3 s.
def test_sprint_splits_rest():
    speed = np.r_[np.zeros(40), np.full(5, 7.0), np.zeros(25)]
    out = extract_rest_periods(frames_df(speed))
    assert len(out) == 1 and out.loc[0, ["start", "end"]].tolist() == [0, 39]


# TEST: the moment does not cut the rest: it is a single one, with the onset moment, the fraction in each one and `crosses_moment`.
#   Before, two fragments came out.
def test_rest_is_not_cut_at_moment_change():
    moment = ["def_org"] * 35 + ["def_trans"] * 35
    out = extract_rest_periods(frames_df(np.zeros(70), moment=moment))
    assert len(out) == 1 and out.loc[0, "n_frames"] == 70 and out.loc[0, "moment_onset"] == "def_org"
    assert out.loc[0, "crosses_moment"] and out.loc[0, "frac_def_org"] == pytest.approx(0.5) and out.loc[0, "frac_def_trans"] == pytest.approx(0.5)
    # 2 s + 5 s: none of the old 2 s fragments was lost, now the rest starts where it starts
    whole = extract_rest_periods(frames_df(np.zeros(70), moment=["def_org"] * 20 + ["def_trans"] * 50))
    assert whole.loc[0, ["start", "end"]].tolist() == [0, 69] and whole.loc[0, "moment_onset"] == "def_org"
    # two 2 s stretches in different moments: together they are a 4 s rest (before there was no rest at all)
    joined = extract_rest_periods(frames_df(np.zeros(40), moment=["def_org"] * 20 + ["def_trans"] * 20))
    assert len(joined) == 1 and joined.loc[0, "duration"] == pytest.approx(4.0)
    same = extract_rest_periods(frames_df(np.zeros(40)))
    assert not same.loc[0, "crosses_moment"] and same.loc[0, "frac_def_org"] == 1.0


# TEST: a rest that starts in a set piece has an empty `moment_onset` (and not the moment that comes after); the contest
#   `contested` is a moment value; the fractions add up to 1.
def test_rest_onset_without_moment_and_contested():
    moment = [None] * 10 + ["contested"] * 10 + ["off_trans"] * 20
    out = extract_rest_periods(frames_df(np.zeros(40), moment=moment))
    assert pd.isna(out.loc[0, "moment_onset"]) and out.loc[0, "crosses_moment"]
    fractions = out.loc[0, ["frac_off_org", "frac_def_org", "frac_off_trans", "frac_def_trans", "frac_contested", "frac_no_moment"]]
    assert fractions.sum() == pytest.approx(1.0) and out.loc[0, "frac_contested"] == pytest.approx(0.25)
    assert rest_summary(out).loc["centre_back", "no_moment"] == 1
    assert extract_rest_periods(frames_df(np.zeros(40), moment=moment[::-1])).loc[0, "moment_onset"] == "off_trans"


# TEST: the fraction of the rest in which the player has the ball stays in the table; without the column, it is empty.
def test_rest_records_time_on_ball():
    df = frames_df(np.zeros(40), moment="off_org")
    assert pd.isna(extract_rest_periods(df).loc[0, "frac_on_ball"])
    df["on_ball"] = np.arange(40) < 10
    assert extract_rest_periods(df).loc[0, "frac_on_ball"] == pytest.approx(0.25)


# TEST: invalid speed interrupts the rest; a missing frame too; no moment or goalkeepers are left out.
def test_invalid_gap_nomoment_and_goalkeeper():
    valid = np.ones(70, bool)
    valid[35] = False
    out = extract_rest_periods(frames_df(np.zeros(70), valid=valid))  # frame 35 splits the rest into 35 + 34 frames
    assert out[["start", "end"]].values.tolist() == [[0, 34], [36, 69]]
    short = np.ones(70, bool)
    short[[10, 50]] = False  # blocks of 10, 39 and 19 frames: only the middle one reaches 3 s
    assert extract_rest_periods(frames_df(np.zeros(70), valid=short))[["start", "end"]].values.tolist() == [[11, 49]]
    gap = pd.concat([frames_df(np.zeros(20)), frames_df(np.zeros(20), frame0=21)])  # frame 20 is missing
    assert extract_rest_periods(gap).empty
    still = extract_rest_periods(frames_df(np.zeros(50), moment=[None] * 50))  # set piece: the rest exists, without a moment
    assert len(still) == 1 and pd.isna(still.loc[0, "moment_onset"]) and still.loc[0, "frac_no_moment"] == 1.0
    assert extract_rest_periods(frames_df(np.zeros(50), role="GK", group=None)).empty


# TEST: keeps the mean/minimum confidence, the fraction detected and the mean speed; several players do not get mixed.
def test_rest_statistics_and_players():
    a = frames_df(np.full(40, 1.0))
    a["conf"] = np.linspace(1, 0.2, 40)
    a["is_detected"] = np.arange(40) < 10
    b = frames_df(np.zeros(40), player_id=9)
    out = extract_rest_periods(pd.concat([a, b])).set_index("player_id")
    assert out.loc[7, "mean_conf"] == pytest.approx(0.6, abs=1e-6) and out.loc[7, "min_conf"] == pytest.approx(0.2)
    assert out.loc[7, "frac_detected"] == pytest.approx(0.25) and out.loc[7, "mean_speed"] == pytest.approx(1.0)
    assert out.loc[9, "mean_speed"] == 0 and len(out) == 2
    assert rest_summary(out.reset_index()).loc["centre_back", "def_org"] == 2


# TEST: calibration: a runner in a straight line at constant speed is interpolated with no error at all.
def test_hide_and_interpolate_exact_for_straight_line():
    n = 600
    df = pd.DataFrame(
        {
            "frame": np.arange(n), "player_id": 7, "period": 1, "role": "CB", "x": (np.arange(n) * 0.3).astype("float32"),
            "y": np.zeros(n, "float32"), "is_detected": True,
        }
    )  # fmt: skip
    errors = hide_and_interpolate([df], hide_s=(1, 3), max_blocks=3)
    assert len(errors) > 0 and errors["pos_err"].max() < 1e-3 and errors["speed_err"].abs().max() < 1e-3
    assert set(errors["hidden_s"]) == {1.0, 3.0}


# TEST: error_curve summarises by block duration, and fit_tau recovers the τ of a known exponential curve.
def test_error_curve_by_block_duration_and_fit_tau():
    rows = []
    for L in (1, 2, 4, 8):
        n = 1000
        wrong = int(round(n * (1 - np.exp(-L / 5.0)) / 2))  # accuracy = (1 + exp(-L/5)) / 2  ->  skill = exp(-L/5)
        true_speed = np.r_[np.full(wrong, 0.5), np.full(n - wrong, 3.0)]
        speed_err = np.r_[np.full(wrong, 2.0), np.zeros(n - wrong)]  # 0.5 -> 2.5 m/s: goes from rest to non-rest
        rows.append(pd.DataFrame({"hidden_s": float(L), "since_s": 1.0, "until_s": 1.0, "pos_err": 1.0 * L, "speed_err": speed_err, "true_speed": true_speed}))
    curve = error_curve(pd.concat(rows))
    assert curve["hidden_s"].tolist() == [1.0, 2.0, 4.0, 8.0] and (curve["n"] == 1000).all()
    assert curve["pos_rmse"].tolist() == pytest.approx([1.0, 2.0, 4.0, 8.0])
    assert (curve["speed_bias"].diff().dropna() >= 0).all() and curve["speed_bias"].iloc[0] > 0
    assert (curve["skill"].diff().dropna() < 0).all()  # the longer hidden, the worse the rest decision
    assert fit_tau(curve) == pytest.approx(5.0, rel=0.05)


# TEST: compare_predictors chooses the block duration when it is what determines the error (and not the position in the block).
def test_compare_predictors_prefers_the_block_duration():
    rng = np.random.default_rng(0)
    rows = []
    for L in (1, 3, 6, 10):
        k = np.arange(1, 10 * L + 1) / 10
        p_err = np.clip(0.1 * L / 3, 0, 0.9)  # the error probability grows with L and does not depend on the position
        wrong = rng.random(len(k)) < p_err
        rows.append(pd.DataFrame({"hidden_s": float(L), "since_s": k, "until_s": L + 0.1 - k + 0.1,
                                  "pos_err": 0.0, "speed_err": np.where(wrong, 2.0, 0.0), "true_speed": 1.0}))
    out = compare_predictors(pd.concat(rows)).set_index("predictor")
    assert out["auc_speed_ok"].idxmax() == "gap_duration" and out.loc["gap_duration", "auc_speed_ok"] > 0.6
    assert out.loc["gap_duration", "auc_rest_ok"] > out.loc["nearest_detection", "auc_rest_ok"]


# TEST (audit): different players, matches or periods with consecutive frames do NOT merge into one rest.
def test_rest_is_not_merged_across_periods_or_matches():
    first = frames_df(np.zeros(25))  # 2.5 s
    second_period = frames_df(np.zeros(25), frame0=25).assign(period=2)
    assert extract_rest_periods(pd.concat([first, second_period])).empty
    second_match = frames_df(np.zeros(25), frame0=25).assign(match_id=2)
    assert extract_rest_periods(pd.concat([first, second_match])).empty
    second_player = frames_df(np.zeros(25), frame0=25, player_id=9)
    assert extract_rest_periods(pd.concat([first, second_player])).empty
    # the same sequence in the same player/period/match merges (50 frames)
    assert extract_rest_periods(pd.concat([first, frames_df(np.zeros(25), frame0=25)]))["n_frames"].tolist() == [50]


# TEST (audit): the rest limit (6 km/h) is exact even with the speed in float32, and consistent with the "rest" band.
def test_rest_threshold_is_exact_in_float32():
    at_limit = np.full(40, 6.0 / 3.6, dtype="float32")
    assert len(extract_rest_periods(frames_df(at_limit))) == 1
    assert extract_rest_periods(frames_df(np.full(40, 6.05 / 3.6, dtype="float32"))).empty


# TEST: complete pipeline on the synthetic match: files, types, contracts between tables and per-match reading.
def test_pipeline_on_synthetic_match(synthetic_paths):
    from conftest import MATCH_ID  # noqa: PLC0415  (pytest puts tests/ on sys.path; `tests` is not a package)

    convert_match(MATCH_ID, synthetic_paths)
    stats = process_all([MATCH_ID], synthetic_paths, progress=False)
    assert len(stats) == 1 and stats.loc[0, "match_id"] == MATCH_ID
    frames = load_processed("frames", synthetic_paths)
    for col in ("vx", "vy", "speed", "acc", "valid", "conf", "speed_band", "moment", "position_group", "sub_phase"):
        assert col in frames.columns
    interim = pd.read_parquet(synthetic_paths.interim_file(MATCH_ID))
    assert len(frames) == len(interim)  # no row lost or duplicated
    assert (frames.loc[frames["is_detected"], "conf"] == 1).all()
    assert frames.loc[frames["role"] == "GK", "position_group"].isna().all()
    rest = load_processed("rest_periods", synthetic_paths)
    assert (rest["duration"] >= 3.0).all() and (rest["position_group"] != "GK").all()
    assert set(load_processed("moments", synthetic_paths)["moment"].astype(str)) <= set(MOMENT_VALUES)
    for col in ("ball_state", "carrier_id", "passer_id", "on_ball"):
        assert col in frames.columns
    assert {"moment_onset", "crosses_moment", "frac_on_ball"} <= set(rest.columns)
    assert len(load_processed("frames", synthetic_paths, match_ids=[MATCH_ID])) == len(frames)
    with pytest.raises(ValueError):
        load_processed("nope", synthetic_paths)

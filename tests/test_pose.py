"""Synthetic tests of Block P: loader, orientation, alignment, flight, steps, 50% point, head turns and SHA-256."""
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from football_active_rest import pose
from football_active_rest.config import Paths


# --- synthetic skeleton ------------------------------------------------------------------------------------------------------


def skeleton(facing_deg, centre=(0.0, 0.0), swap_lr=False, drop=(), head_turn=0.0, mae=10.0, mae_by=None, z_ankle=(0.1, 0.1)):
    """Player facing `facing_deg`: shoulders/hips at ±0.2/0.15 m, nose and toes in front. `swap_lr` swaps the L/R labels."""
    f = np.array([np.cos(np.radians(facing_deg)), np.sin(np.radians(facing_deg))])
    left = np.array([-f[1], f[0]])
    h = np.radians(facing_deg + head_turn)
    fh, lh = np.array([np.cos(h), np.sin(h)]), np.array([-np.sin(h), np.cos(h)])
    c = np.array(centre, float)

    def at(offset_xy, z):
        return list(c + offset_xy) + [z]

    place = {
        "nose": at(0.12 * fh, 1.65), "neck": at(0.03 * f, 1.5),
        "lEar": at(0.08 * lh, 1.65), "rEar": at(-0.08 * lh, 1.65),
        "lShoulder": at(0.2 * left, 1.45), "rShoulder": at(-0.2 * left, 1.45),
        "lHip": at(0.15 * left, 0.95), "rHip": at(-0.15 * left, 0.95),
        "lAnkle": at(0.1 * left, z_ankle[0]), "rAnkle": at(-0.1 * left, z_ankle[1]),
        "lHeel": at(0.1 * left - 0.05 * f, 0.05), "rHeel": at(-0.1 * left - 0.05 * f, 0.05),
        "lBigToe": at(0.1 * left + 0.2 * f, 0.02), "rBigToe": at(-0.1 * left + 0.2 * f, 0.02),
    }  # fmt: skip
    if swap_lr:  # swaps the L/R labels of the pairs, keeping the positions
        base = skeleton(facing_deg, centre, False, drop, head_turn, mae)
        pairs = ("Ear", "Shoulder", "Hip", "Ankle", "Heel", "BigToe")
        flip = {**{"l" + q: "r" + q for q in pairs}, **{"r" + q: "l" + q for q in pairs}}
        place = {flip.get(k, k): v["xyz"] for k, v in base.items()}
    errors = mae_by or {}
    return {k: {"xyz": list(map(float, v)), "p90_mae_cm": float(errors.get(k, mae))} for k, v in place.items() if k not in drop}


def derive(*skeletons):
    pairs = [pose.joint_arrays(s) for s in skeletons]
    return pose.orientation_table(np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs]))


# --- P1: orientation, front/back, p90 filter ----------------------------------------------------------------------------------


@pytest.mark.parametrize("angle", [0.0, 30.0, 90.0, -90.0, 135.0, 179.0, -170.0])
def test_torso_orientation_known(angle):
    out = derive(skeleton(angle))
    assert pose.angle_error_deg(out["torso_deg"][0], angle) < 1e-6
    assert out["torso_source"][0] == 1
    assert out["hip_diff_deg"][0] < 1e-6
    assert not out["flipped"][0]


@pytest.mark.parametrize("angle", [0.0, 75.0, -120.0])
def test_front_back_resolved_by_nose_and_toes_when_labels_swapped(angle):
    out = derive(skeleton(angle, swap_lr=True))
    assert pose.angle_error_deg(out["torso_deg"][0], angle) < 1e-6  # the front vector prevails
    assert out["flipped"][0]


def test_front_back_falls_back_to_handedness_without_nose_and_toes():
    no_front = ("nose", "lBigToe", "rBigToe", "lHeel", "rHeel")
    out = derive(skeleton(40.0, drop=no_front), skeleton(40.0, swap_lr=True, drop=no_front))
    assert pose.angle_error_deg(out["torso_deg"][0], 40.0) < 1e-6
    assert pose.angle_error_deg(out["torso_deg"][1], 40.0 + 180.0) < 1e-6  # without a front, the laterality decides
    assert not out["flipped"].any()


def test_toes_alone_resolve_front_back():
    out = derive(skeleton(10.0, swap_lr=True, drop=("nose", "neck")))
    assert pose.angle_error_deg(out["torso_deg"][0], 10.0) < 1e-6


def test_p90_filter_drops_noisy_joints_and_uses_hips():
    noisy = {"lShoulder": 20.0, "rShoulder": 20.0}
    out = derive(skeleton(60.0, mae_by=noisy), skeleton(60.0, mae=20.0), skeleton(60.0, mae_by={"lShoulder": 15.0, "rShoulder": 15.0}))
    assert out["torso_source"].tolist() == [2, 0, 1]  # hips; nothing; 15 cm still serves (<= 15)
    assert pose.angle_error_deg(out["torso_deg"][0], 60.0) < 1e-6
    assert np.isnan(out["torso_deg"][1]) and np.isnan(out["head_rel_deg"][1])
    assert out["err_torso_cm"][2] == pytest.approx(12.5)  # (15 + 15 + 10 + 10) / 4


def test_head_relative_to_torso_and_ankle_heights():
    out = derive(skeleton(20.0, head_turn=60.0, z_ankle=(0.05, 0.3)), skeleton(20.0, head_turn=-45.0))
    assert out["head_rel_deg"][0] == pytest.approx(60.0, abs=1e-4)
    assert out["head_rel_deg"][1] == pytest.approx(-45.0, abs=1e-4)
    assert out["ankle_l_z"][0] == pytest.approx(0.05) and out["ankle_r_z"][0] == pytest.approx(0.3)


# --- P1: streaming read -----------------------------------------------------------------------------------------------------


def frame_record(frame, period, players, ball=(1.0, 2.0, 0.3)):
    return {
        "frame": frame, "period": period, "ball_data": {"x": ball[0], "y": ball[1], "z": ball[2], "is_detected": True},
        "player_data": [{"player_id": pid, "x": x, "y": y, "is_detected": True, "joints": joints} for pid, x, y, joints in players],
    }  # fmt: skip


def write_zip(path, records, name="1.jsonl"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(name, "".join(json.dumps(r) + "\n" for r in records))


def test_reader_streams_one_frame_at_a_time_and_flips_periods(tmp_path):
    records = [
        frame_record(25, 1, [(7, 5.0, 1.0, skeleton(0.0, centre=(5.0, 1.0)))]),
        frame_record(26, 2, [(7, 5.0, 1.0, skeleton(0.0, centre=(5.0, 1.0))), (8, 0.0, 0.0, None)]),
    ]
    path = tmp_path / "1.jsonl.zip"
    write_zip(path, records)
    stream = pose.iter_pose_frames(path)
    assert next(stream)["frame"] == 25  # generator: it did not read the rest
    table = pose.pose_table(pose.iter_pose_frames(path), attack_sign={1: 1, 2: -1})
    assert table["frame"].tolist() == [25, 26] and table["player_id"].tolist() == [7, 7]  # the player without joints drops out
    assert table["x"].tolist() == [5.0, -5.0] and table["ball_x"].tolist() == [1.0, -1.0] and table["ball_z"].tolist() == [pytest.approx(0.3)] * 2
    assert pose.angle_error_deg(table["torso_deg"].iloc[0], 0.0) < 1e-4
    assert pose.angle_error_deg(table["torso_deg"].iloc[1], 180.0) < 1e-4  # period with the home team attacking -x: rotates 180°
    assert table["is_detected"].all()


def test_reader_rotates_joints_with_the_period(tmp_path):
    rec = frame_record(30, 1, [(7, 0.0, 0.0, skeleton(0.0))])
    table = pose.pose_table([rec], attack_sign={1: -1})
    assert pose.angle_error_deg(table["torso_deg"].iloc[0], 180.0) < 1e-4  # rotating 180° flips the orientation


def test_reader_drops_frames_without_period_and_counts_them():
    """Real data: the frames without a whistle (start and half-time) carry `period: null`, a null ball and no players."""
    empty = {"frame": 0, "timestamp": None, "period": None, "ball_data": {"x": None, "y": None, "z": None, "is_detected": None}, "player_data": []}
    odd = {**frame_record(2, None, [(7, 0.0, 0.0, skeleton(0.0))]), "ball_data": {"x": None, "y": None, "z": None, "is_detected": None}}
    records = [empty, {**empty, "frame": 1}, odd, frame_record(25, 1, [(7, 5.0, 1.0, skeleton(0.0, centre=(5.0, 1.0)))]), {**empty, "frame": 26}]
    stats: dict = {}
    table = pose.pose_table(records, attack_sign={1: 1}, stats=stats)
    assert table["frame"].tolist() == [25] and table["period"].tolist() == [1]
    assert stats == {"frames_read": 5, "frames_no_period": 4, "frames_no_period_with_players": 1}
    only_empty = pose.pose_table([empty], stats=(stats := {}))
    assert only_empty.empty and stats["frames_no_period"] == 1


def test_reader_handles_null_ball_flag_and_missing_player_joints():
    rec = frame_record(30, 1, [(7, 0.0, 0.0, skeleton(0.0)), (8, 1.0, 1.0, None)])
    rec["ball_data"] = {"x": None, "y": None, "z": None, "is_detected": None}
    table = pose.pose_table([rec])
    assert table["player_id"].tolist() == [7] and table["ball_x"].isna().all() and not table["ball_is_detected"].any()


# --- SHA-256 ------------------------------------------------------------------------------------------------------------------


def make_manifest(paths, match, sha):
    entry = {"sha256": sha, "bytes": 1}
    pose.write_pose_manifest({f"{match}/{match}.jsonl.zip": entry}, paths)


def test_wrong_sha256_raises_and_right_one_passes(tmp_path):
    paths = Paths(tmp_path)
    write_zip(pose.pose_zip_path(paths, 5), [frame_record(25, 1, [])])
    real = pose.sha256_file(pose.pose_zip_path(paths, 5))
    make_manifest(paths, 5, "0" * 64)
    with pytest.raises(pose.ChecksumError):
        pose.verify_pose_file(paths, 5)
    with pytest.raises(pose.ChecksumError):
        pose.load_match_pose(paths, 5, {})  # the loader also checks before reading
    make_manifest(paths, 5, real)
    assert pose.verify_pose_file(paths, 5) == pose.pose_zip_path(paths, 5)
    assert len(pose.load_match_pose(paths, 5, {})) == 0  # zip without players: empty but valid table


def test_missing_files_give_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_pose"):
        pose.verify_pose_file(Paths(tmp_path), 1925299)


def test_stream_download_checks_hash_and_size(tmp_path):
    data = b"pose" * 1000
    good = pose.hashlib.sha256(data).hexdigest()
    done = pose.stream_download(io.BytesIO(data), tmp_path / "ok.zip", good, len(data), chunk=777)
    assert done == {"sha256": good, "bytes": len(data)} and (tmp_path / "ok.zip").read_bytes() == data
    with pytest.raises(pose.ChecksumError):
        pose.stream_download(io.BytesIO(data), tmp_path / "bad.zip", "0" * 64, len(data))
    assert not (tmp_path / "bad.zip").exists() and not (tmp_path / "bad.zip.part").exists()
    with pytest.raises(pose.ChecksumError):
        pose.stream_download(io.BytesIO(data[:-1]), tmp_path / "short.zip", good, len(data))
    assert not (tmp_path / "short.zip").exists()


def test_published_checksums_are_complete():
    assert set(pose.PUBLISHED) == set(pose.POSE_MATCHES)
    assert all(len(v["sha256"]) == 64 and v["bytes"] > 0 for v in pose.PUBLISHED.values())


# --- alignment --------------------------------------------------------------------------------------------------------------


def test_only_even_tracking_frames_align():
    t = np.arange(10, 31)
    p = pose.aligned_pose_frame(t)
    assert (p[t % 2 == 1] == -1).all()
    assert (p[t % 2 == 0] == (5 * t[t % 2 == 0]) // 2).all()
    assert (p[t % 2 == 0] % 5 == 0).all()


def test_pose_frame_never_takes_a_later_tracking_frame():
    p = np.arange(25, 400)
    t = pose.tracking_frame_at_or_before(p)
    assert (2.5 * t <= p).all() and (2.5 * (t + 1) > p).all()  # equal or earlier, and the most recent
    exact = p[p % 5 == 0]
    assert (pose.tracking_frame_at_or_before(exact) * 2.5 == exact).all()


def tracking_table(match=1, player=1, frames=range(10, 40), shift=0.0):
    f = np.array(list(frames))
    return pd.DataFrame({
        "match_id": match, "player_id": player, "frame": f, "x": f * 0.1 + shift, "y": 0.0 + shift, "is_detected": True,
        "speed": f.astype(float), "team": "home",
    })  # fmt: skip


def test_link_tracking_uses_only_past_frames():
    pose_df = pd.DataFrame({"match_id": 1, "player_id": 1, "frame": np.arange(25, 100), "x": 0.0, "y": 0.0})
    tracking = tracking_table(frames=range(10, 40))
    linked = pose.link_tracking(pose_df, tracking, ["speed"])
    assert (linked["trk_speed"] <= linked["frame"] / 2.5 + 1e-9).all()  # never the later frame
    assert (linked["trk_speed"] == np.floor(linked["frame"] / 2.5)).all()
    aligned = pose.link_tracking(pose_df, tracking, ["speed"], aligned_only=True)
    assert (aligned["frame"] % 5 == 0).all() and (aligned["trk_speed"] * 2.5 == aligned["frame"]).all()
    assert pose.link_tracking(pose_df, tracking.iloc[:3], ["speed"])["trk_speed"].iloc[-1] != linked["trk_speed"].iloc[-1]  # no tracking: NaN


def test_alignment_check_stops_when_positions_disagree():
    f = np.arange(25, 100, 5)
    pose_df = pd.DataFrame({"match_id": 1, "player_id": 1, "frame": f, "x": (2 * f // 5) * 0.1, "y": 0.0})
    tracking = tracking_table(frames=range(10, 40))
    assert pose.check_alignment(pose_df, tracking) < 1e-6
    with pytest.raises(pose.AlignmentError):
        pose.check_alignment(pose_df, tracking_table(frames=range(10, 40), shift=3.0))


def test_in_rests_keeps_only_frames_inside_the_rest():
    df = pd.DataFrame({"match_id": 1, "player_id": [1, 1, 1, 2], "trk_frame": [9, 12, 31, 12]})
    rests = pd.DataFrame({"match_id": [1], "player_id": [1], "start": [10], "end": [30]})
    assert pose.in_rests(df, rests)["trk_frame"].tolist() == [12]


# --- P3 and P4: flight and steps in a synthetic gait -----------------------------------------------------------------------


def gait(mode, n=100, first=25, speed=3.0):
    """Ankles of a player at 25 fps. `walk`: alternating feet (1 s cycle, never together in the air); `run`: both feet in the air 4 of
    every 10 frames; `stand`: 1 cm noise."""
    i = np.arange(n)
    left, right = np.zeros(n), np.zeros(n)
    if mode == "walk":
        c = i % 25
        left = np.where(c < 10, 0.08 * np.sin(np.pi * c / 10), 0.0)
        right = np.where((c >= 12) & (c < 22), 0.08 * np.sin(np.pi * (c - 12) / 10), 0.0)
    elif mode == "run":
        c = i % 10
        left = right = np.where(c < 4, 0.2 * np.sin(np.pi * (c + 0.5) / 4.5), 0.0)
    else:
        left = right = 0.01 * (i % 2)
    return pd.DataFrame({
        "match_id": 1, "player_id": 1, "period": 1, "frame": first + i, "ankle_l_z": left, "ankle_r_z": right,
        "trk_speed_kmh": speed, "trk_detected": True,
    })  # fmt: skip


def test_flight_windows_separate_run_from_walk_and_stand():
    walk = pose.flight_windows(gait("walk", first=0, speed=4.0))
    run = pose.flight_windows(gait("run", first=0, speed=14.0).assign(player_id=2))
    stand = pose.flight_windows(gait("stand", first=0, speed=0.5).assign(player_id=3))
    assert len(walk) == 10 and walk["flight"].sum() == 0
    assert len(run) == 10 and run["flight"].sum() == 10
    assert stand["flight"].sum() == 0
    assert (walk["v_kmh"] == 4.0).all()


def test_flight_needs_two_consecutive_frames():
    g = gait("stand", n=20, first=0)
    g.loc[g["frame"] == 3, ["ankle_l_z", "ankle_r_z"]] = 0.3  # a single frame in the air
    g.loc[g["frame"].isin([14, 15]), ["ankle_l_z", "ankle_r_z"]] = 0.3  # two frames: flight
    w = pose.flight_windows(g)
    assert w["flight"].tolist() == [0, 1]


def test_flight_requires_both_ankles_and_complete_windows():
    g = gait("run", n=20, first=0)
    one_foot = g.assign(ankle_r_z=0.0)
    assert pose.flight_windows(one_foot)["flight"].sum() == 0
    holes = g.drop(index=[4])  # gap in the 1st block: incomplete window, does not enter
    assert len(pose.flight_windows(holes)) == 1
    undetected = g.assign(trk_detected=[False] * 10 + [True] * 10)
    assert len(pose.flight_windows(undetected)) == 1
    assert len(pose.flight_windows(undetected, require_detected=False)) == 2
    assert len(pose.flight_windows(g.assign(trk_speed_kmh=np.nan))) == 0


def test_step_count_in_one_second_rest_windows():
    walk, stand = gait("walk", n=110, first=25), gait("stand", n=110, first=25).assign(player_id=2)
    pose_df = pd.concat([walk, stand], ignore_index=True)
    pose_df["match_id"] = 1
    rests = pd.DataFrame({"match_id": [1, 1], "player_id": [1, 2], "start": [10, 10], "end": [50, 50]})
    out = pose.rest_step_windows(pose.step_frames(pose_df), rests)
    by = out.groupby("player_id")["steps"].agg(["size", "min", "max"])
    assert by.loc[1].tolist() == [4, 2, 2]  # 2 steps per second (one per foot)
    assert by.loc[2].tolist() == [4, 0, 0]  # standing: none
    assert (out.groupby("player_id")["steps"].apply(lambda s: (s == 0).mean())).tolist() == [0.0, 1.0]


def test_steps_alternate_between_feet():
    g = gait("walk", n=50, first=0)
    g["ankle_r_z"] = 0.0  # only the left foot lifts: two consecutive maxima of the same foot count 1 step each, but only if they alternate
    steps = pose.step_frames(g)
    assert steps["is_step"].sum() == 1  # the two maxima of the same foot, without the other in between, collapse into a single step


# --- P3: 50% point on a planted logistic --------------------------------------------------------------------------------


def planted(centre, scale=0.7, n=6000, players=60, seed=1):
    rng = np.random.default_rng(seed)
    v = rng.uniform(0, 12, n)
    flight = (rng.random(n) < 1 / (1 + np.exp(-(v - centre) / scale))).astype(int)
    return v, flight, rng.integers(0, players, n)


def test_point50_recovers_planted_logistic():
    v, flight, player = planted(6.0)
    theta = pose.fit_flight_logistic(v, flight)
    assert pose.point50(theta) == pytest.approx(6.0, abs=0.25)
    point, low, high, n = pose.point50_bootstrap(v, flight, player, n_boot=100)
    assert low <= 6.0 <= high and low < point < high and n > 90
    assert pose.p3_rule(point) == "keep_6"


def test_p3_rule_when_point_is_outside_5_to_7():
    v, flight, player = planted(9.0)
    point, *_ = pose.point50_bootstrap(v, flight, player, n_boot=10)
    assert point == pytest.approx(9.0, abs=0.3) and pose.p3_rule(point) == "owner_decides"
    assert pose.p3_rule(5.0) == "keep_6" and pose.p3_rule(7.0) == "keep_6" and pose.p3_rule(4.99) == "owner_decides"
    assert pose.p3_rule(float("nan")) == "undetermined"
    assert np.isnan(pose.point50(np.array([1.0, -0.5])))


def test_speed_classes_width():
    w = pd.DataFrame({"v_kmh": [0.1, 0.4, 0.6, 5.9], "flight": [0, 1, 1, 0]})
    c = pose.speed_classes(w)
    assert c["class_kmh"].tolist() == [0.0, 0.5, 5.5] and c["n"].tolist() == [2, 1, 1] and c["p_flight"].tolist() == [0.5, 1.0, 0.0]


# --- P2: rule and circular model ----------------------------------------------------------------------------------------------


def test_p2_rule_boundaries():
    assert [pose.p2_rule(x) for x in (0.0, 30.0, 30.01, 60.0, 60.01)] == ["proxy", "proxy", "model", "model", "b1_out"]
    assert pose.p2_rule(float("nan")) == "undetermined"


def p2_games(weights=(1.0, 0.5, 0.2), noise=8.0, n=800, seed=3, planted_model=True):
    rng = np.random.default_rng(seed)
    parts = []
    for match in pose.POSE_MATCHES:
        ball, goal = rng.uniform(-180, 180, n), rng.uniform(-60, 60, n)
        vx, vy = rng.normal(0, 0.6, n), rng.normal(0, 0.6, n)
        theta = pose.predict_circular(weights, ball, goal, vx, vy) + rng.normal(0, noise, n) if planted_model else rng.uniform(-180, 180, n)
        parts.append(pd.DataFrame({"match_id": match, "torso_deg": pose.wrap_deg(theta), "ball_deg": ball, "goal_deg": goal, "trk_vx": vx, "trk_vy": vy}))
    return pd.concat(parts, ignore_index=True)


def test_circular_model_is_recovered_and_validated_leave_game_out():
    table = p2_games()
    w = pose.fit_circular_model(table["torso_deg"], table["ball_deg"], table["goal_deg"], table["trk_vx"], table["trk_vy"])
    assert np.allclose(w, np.array([1.0, 0.5, 0.2]) / np.linalg.norm([1.0, 0.5, 0.2]), atol=0.12)
    result = pose.leave_game_out(table)
    assert result["accepted"] and len(result["directions"]) == 2
    assert [d["fit"] for d in result["directions"]] == [1925299, 1996435] and [d["test"] for d in result["directions"]] == [1996435, 1925299]
    assert all(d["median_error_deg"] <= 30 for d in result["directions"])


def test_circular_model_is_rejected_without_structure():
    assert not pose.leave_game_out(p2_games(planted_model=False))["accepted"]


def test_p2_summary_and_inputs():
    table = pd.DataFrame({
        "match_id": 1, "x": [0.0, 0.0], "y": [0.0, 0.0], "ball_x": [10.0, 0.0], "ball_y": [0.0, -3.0], "torso_deg": [30.0, 90.0],
        "trk_team": ["home", "away"], "trk_position_group": ["full_back", "full_back"], "trk_moment": ["off_org", "def_org"],
    })  # fmt: skip
    d = pose.p2_inputs(table, 105.0)
    assert d["ball_deg"].tolist() == pytest.approx([0.0, -90.0]) and d["goal_deg"].tolist() == pytest.approx([0.0, 180.0])
    assert d["proxy_error_deg"].tolist() == pytest.approx([30.0, 180.0])  # 90 contra -90
    s = pose.p2_summary(d)
    assert s["global"]["median_deg"].iloc[0] == pytest.approx(105.0) and s["global"]["p_leq_30"].iloc[0] == 0.5
    assert set(s) == {"global", "position", "moment", "distance", "match"}


# --- P5: head turns ---------------------------------------------------------------------------------------------------


def test_head_rotations_counted_once_per_entry():
    frames = np.arange(100, 225)
    head = np.r_[np.zeros(50), np.full(25, 90.0), np.zeros(25), np.full(25, 90.0)]
    n, seconds = pose.rest_rotations(frames, head)
    assert n == 2 and seconds == pytest.approx(5.0)
    rng = np.random.default_rng(0)
    assert pose.rest_rotations(frames, rng.uniform(-5, 5, len(frames)))[0] == 0
    assert pose.rest_rotations(frames, np.full(len(frames), 80.0))[0] == 0  # always in the same zone: the median of the rest is that one


def test_head_rotation_ignores_gaps_and_isolated_spikes():
    frames = np.arange(0, 100)
    head = np.zeros(100)
    head[40] = 120.0  # 1-frame peak: the 5-frame moving median removes it
    assert pose.rest_rotations(frames, head)[0] == 0
    gap = np.r_[np.arange(0, 50), np.arange(60, 110)]
    jump = np.r_[np.zeros(50), np.full(50, 90.0)]  # the crossing happens in the gap: does not count
    assert pose.rest_rotations(gap, jump)[0] == 0


def test_circular_median_handles_wraparound():
    assert abs(pose.wrap_deg(pose.circular_median_deg([179.0, -179.0, 178.0]) - 179.0)) <= 1.0


def test_rest_rotation_rates_per_rest():
    f = np.arange(25, 25 + 125)  # 5 s of pose, tracking rest 10..60
    head = np.r_[np.zeros(50), np.full(25, 90.0), np.zeros(50)]
    pose_df = pd.DataFrame({"match_id": 1, "player_id": 1, "frame": f, "head_rel_deg": head})
    rests = pd.DataFrame({"match_id": [1], "player_id": [1], "start": [10], "end": [60]})
    out = pose.rest_rotation_rates(pose_df, rests)
    assert out["rotations"].tolist() == [1] and out["rate_10s"].iloc[0] == pytest.approx(2.0)
    assert pose.rest_rotation_rates(pose_df.iloc[:20], rests).empty  # less than 2 s of head observed


def test_spearman_bootstrap_detects_monotone_link_by_players():
    rng = np.random.default_rng(2)
    player = rng.integers(0, 30, 400)
    x = rng.normal(size=400)
    y = x + rng.normal(scale=0.5, size=400)
    rho, low, high, n = pose.spearman_bootstrap(x, y, player, n_boot=200)
    assert rho > 0.7 and low > 0.5 and high <= 1.0 and n == 400
    assert np.isnan(pose.spearman_bootstrap([1.0, 1.0, 1.0, 1.0], [1.0, 2.0, 3.0, 4.0], [1, 2, 3, 4])[0])

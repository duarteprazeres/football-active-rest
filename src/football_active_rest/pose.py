"""Phase 5, Block P: 3D pose of two matches (1925299 and 1996435), P1-P5.

NOTE (the data): zipped `.jsonl` file, one JSON object per video frame (25 fps), 29 joints per player with
`xyz` (m) and `p90_mae_cm`. The `z` is only reliable relative to the player centre; the x, y coordinates follow the raw tracking
convention (the home team does NOT always attack towards +x), so the loader rotates by 180 degrees the periods in which the home team attacks towards -x
(`attack_sign`) and everything ends up in the frame of the interim tables (home attacking +x).

NOTE (alignment): `pose_frame = 2.5 x tracking_frame`. Only EVEN tracking frames have an equal pose frame
(multiples of 5). P3-P5 use the native 25 fps and give each pose frame the speed of the last tracking frame equal
or earlier (`(2 p) // 5`), never a later one.

NOTE (reading): streamed, one frame at a time; only the derived quantities are kept, never the 29 joints.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd
from scipy import optimize, stats

from football_active_rest.choice import fit_logit
from football_active_rest.config import Paths
from football_active_rest.orientation import home_attack_sign
from football_active_rest.provenance import sha256_file

DATASET = "SkillCorner/opendata-bodypose"
POSE_MATCHES = (1925299, 1996435)
BASE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/main/raw"
TREE_URL = f"https://huggingface.co/api/datasets/{DATASET}/tree/main/raw"
MANIFEST_POSE = "MANIFEST_pose.json"
# Size and SHA-256 published by Hugging Face (`lfs.oid` field of the API, queried on 18 Dec 2026, before downloading).
PUBLISHED = {
    1925299: {"bytes": 623408231, "sha256": "0415665098d594fb5681815000f7a6312037788a3237910a9f41bb8de5c336a0"},
    1996435: {"bytes": 644327811, "sha256": "64bcab2be9776172d062521d9a97e0e6f391fc9cacb331f9e42a6fe88cf8434b"},
}  # fmt: skip

JOINTS = (
    "nose", "neck", "lEye", "rEye", "lEar", "rEar", "lShoulder", "rShoulder", "lElbow", "rElbow", "lWrist", "rWrist", "lThumb",
    "rThumb", "lPinky", "rPinky", "midHip", "lHip", "rHip", "lKnee", "rKnee", "lAnkle", "rAnkle", "lHeel", "rHeel", "lBigToe",
    "rBigToe", "lSmallToe", "rSmallToe",
)  # fmt: skip
IDX = {name: i for i, name in enumerate(JOINTS)}
TORSO_JOINTS = ("lShoulder", "rShoulder", "lHip", "rHip")

P90_MAX_CM = 15.0  # pre-registered: only joints with p90_mae_cm <= 15
POSE_HZ = 25
FLIGHT_MARGIN_M = 0.03  # P3/P4: ankle above support + 3 cm
FLIGHT_MIN_FRAMES = 2  # P3: 2 consecutive pose frames = 80 ms
WINDOW_FRAMES = 10  # P3: 0.4 s
SUPPORT_QUANTILE = 0.05  # P3: support level = 5th percentile of each player's ankle height
STEP_WINDOW_FRAMES = POSE_HZ  # P4: 1 s windows
HEAD_ZONE_DEG = 45.0  # P5
HEAD_MEDIAN_FRAMES = 5  # P5
MIN_OBSERVED_S = 2.0  # P5: minimum time with the head observed for the head-turn rate of a rest to count (implementation choice, descriptive only)
ALIGNMENT_MAX_MEDIAN_M = 0.5  # start-up check: median pose-tracking distance on the even frames
P2_REENTER_DEG, P2_MODEL_DEG = 30.0, 60.0
P3_LOW_KMH, P3_HIGH_KMH = 5.0, 7.0
SEED = 20261203


class ChecksumError(ValueError):
    """The SHA-256 of a file is not the expected one."""


class AlignmentError(ValueError):
    """Pose and tracking do not coincide on the even frames: the block stops."""


# --- P1: files, manifest and SHA-256 --------------------------------------------------------------------------------------


def pose_zip_path(paths: Paths, match_id: int) -> Path:
    return paths.raw / "pose" / str(match_id) / f"{match_id}.jsonl.zip"


def manifest_path(paths: Paths) -> Path:
    return paths.raw / "pose" / MANIFEST_POSE


# WHAT IT DOES: compares the SHA-256 of a file with the expected one; raises ChecksumError if it differs.
def verify_sha256(path: Path, expected: str) -> str:
    got = sha256_file(Path(path))
    if got.lower() != str(expected).lower():
        raise ChecksumError(f"{path}: SHA-256 {got} differs from the expected {expected}")
    return got


# WHAT IT DOES: copies a stream (HTTP response or open file) to `dest`, in blocks, computing the SHA-256 on arrival.
# HOW: writes to `dest.part`; only renames if the SHA-256 (and the size, when given) match; otherwise removes the `.part` and fails.
# INPUT -> OUTPUT: stream with `.read(n)`, destination, expected SHA-256, expected size -> {"sha256", "bytes"}.
def stream_download(source, dest: Path, expected_sha256: str, expected_bytes: int | None = None, chunk: int = 1 << 20) -> dict:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    digest, total = hashlib.sha256(), 0
    with open(tmp, "wb") as out:
        while block := source.read(chunk):
            out.write(block)
            digest.update(block)
            total += len(block)
    got = digest.hexdigest()
    if got.lower() != expected_sha256.lower() or (expected_bytes is not None and total != expected_bytes):
        tmp.unlink(missing_ok=True)
        raise ChecksumError(f"{dest.name}: received {total} bytes with SHA-256 {got}; expected {expected_bytes} bytes and {expected_sha256}")
    tmp.replace(dest)
    return {"sha256": got, "bytes": total}


def write_pose_manifest(entries: dict, paths: Paths | None = None) -> Path:
    paths = paths or Paths()
    path = manifest_path(paths)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"source": f"https://huggingface.co/datasets/{DATASET}", "files": entries}
    path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return path


def manifest_entry(match_id: int, info: dict) -> tuple[str, dict]:
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return f"{match_id}/{match_id}.jsonl.zip", {**info, "published_sha256": PUBLISHED[match_id]["sha256"], "downloaded": day}


# WHAT IT DOES: confirms that the zip of a match exists, that the manifest has its entry and that the SHA-256 matches.
# INPUT -> OUTPUT: data folder and match -> zip path; FileNotFoundError or ChecksumError if it fails.
def verify_pose_file(paths: Paths, match_id: int) -> Path:
    zip_path, manifest = pose_zip_path(paths, match_id), manifest_path(paths)
    if not zip_path.exists() or not manifest.exists():
        raise FileNotFoundError(f"missing {zip_path} or {manifest}; run scripts/download_pose.py")
    entry = json.loads(manifest.read_text(encoding="utf-8"))["files"].get(f"{match_id}/{match_id}.jsonl.zip")
    if entry is None:
        raise FileNotFoundError(f"{match_id} is not in {manifest}")
    verify_sha256(zip_path, entry["sha256"])
    return zip_path


# WHAT IT DOES: reads the zip as a stream, one frame (one JSON object) at a time; never loads the match into memory.
def iter_pose_frames(zip_path: Path) -> Iterator[dict]:
    with zipfile.ZipFile(zip_path) as z:
        name = next(n for n in z.namelist() if n.endswith(".jsonl"))
        with z.open(name) as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


# --- P1: torso and head orientation, ankle height -------------------------------------------------------------------------


def wrap_deg(angle) -> np.ndarray:
    """Angle in degrees in the interval [-180, 180)."""
    return (np.asarray(angle, float) + 180.0) % 360.0 - 180.0


# WHAT IT DOES: the joints of a player as an (29, 3) xyz matrix and a (29,) error vector, with NaN in those that are missing or have
#   p90_mae_cm > max_mae (or no known error).
def joint_arrays(joints: dict | None, max_mae: float = P90_MAX_CM) -> tuple[np.ndarray, np.ndarray]:
    xyz = np.full((len(JOINTS), 3), np.nan)
    mae = np.full(len(JOINTS), np.nan)
    for name, value in (joints or {}).items():
        i = IDX.get(name)
        if i is None or not value:
            continue
        error, point = value.get("p90_mae_cm"), value.get("xyz")
        if error is None or point is None or not error <= max_mae:
            continue
        xyz[i], mae[i] = point, error
    return xyz, mae


def _unit(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return v / np.where(norm > 1e-6, norm, np.nan)


def _angle_deg(v: np.ndarray) -> np.ndarray:
    return np.degrees(np.arctan2(v[..., 1], v[..., 0]))


# WHAT IT DOES: perpendicular to the left -> right vector, rotated +90 degrees (front of someone with their right on the right). (n, 2), unit length.
def _side_normal(J: np.ndarray, left: str, right: str) -> np.ndarray:
    s = J[:, IDX[right], :2] - J[:, IDX[left], :2]
    return _unit(np.stack([-s[:, 1], s[:, 0]], axis=1))


# WHAT IT DOES: sum of the available «forward» vectors: nose - neck (or mid-shoulders) and, on each foot, toe - heel.
def _front_vector(J: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    neck = J[:, IDX["neck"], :2]
    middle = (J[:, IDX["lShoulder"], :2] + J[:, IDX["rShoulder"], :2]) / 2.0
    base = np.where(np.isfinite(neck), neck, middle)
    vectors = (
        J[:, IDX["nose"], :2] - base,
        J[:, IDX["lBigToe"], :2] - J[:, IDX["lHeel"], :2],
        J[:, IDX["rBigToe"], :2] - J[:, IDX["rHeel"], :2],
    )
    total, have = np.zeros((len(J), 2)), np.zeros(len(J), bool)
    for v in vectors:
        ok = np.isfinite(v).all(axis=1)
        total[ok] += v[ok]
        have |= ok
    return total, have


# WHAT IT DOES: chooses the direction (front/back) of a normal: that of the «forward» vector; without it, that of the laterality (left/right).
# RETURNS: oriented normal and `flipped` (the front vector contradicted the laterality, e.g. left and right swapped).
def _resolve_front(normal: np.ndarray, front: np.ndarray, have: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dot = np.einsum("ij,ij->i", np.nan_to_num(normal), front)
    sign = np.where(have & (np.abs(dot) > 1e-9), np.sign(dot), 1.0)
    return normal * sign[:, None], sign < 0


# WHAT IT DOES: all the derived quantities of a batch of players (n, 29, 3) and errors (n, 29).
# RETURNS (arrays of length n):
#   torso_deg: direction the chest faces, in degrees (atan2(y, x)), from the perpendicular shoulder L -> R (hips if the
#     shoulders are missing), with front/back from the nose and the toes; torso_source 1 = shoulders, 2 = hips, 0 = no orientation;
#   flipped: the laterality and the front vector disagreed (the front prevailed);
#   hip_diff_deg: |shoulders - hips| (torso confirmation), NaN if either is missing;
#   head_rel_deg: head direction (perpendicular to the ears, towards the nose) minus torso_deg, in [-180, 180);
#   ankle_l_z, ankle_r_z: height (z) of the ankles; err_torso_cm: mean of the p90_mae_cm of the torso joints used.
def orientation_table(J: np.ndarray, E: np.ndarray) -> dict[str, np.ndarray]:
    front, have = _front_vector(J)
    shoulders, flipped = _resolve_front(_side_normal(J, "lShoulder", "rShoulder"), front, have)
    hips, _ = _resolve_front(_side_normal(J, "lHip", "rHip"), front, have)
    a_shoulder, a_hip = _angle_deg(shoulders), _angle_deg(hips)
    torso = np.where(np.isfinite(a_shoulder), a_shoulder, a_hip)
    source = np.where(np.isfinite(a_shoulder), 1, np.where(np.isfinite(a_hip), 2, 0)).astype(np.int8)
    with np.errstate(invalid="ignore"):
        hip_diff = np.abs(wrap_deg(a_shoulder - a_hip))

    ears = _side_normal(J, "lEar", "rEar")
    to_nose = J[:, IDX["nose"], :2] - (J[:, IDX["lEar"], :2] + J[:, IDX["rEar"], :2]) / 2.0
    head, _ = _resolve_front(ears, np.nan_to_num(to_nose), np.isfinite(to_nose).all(axis=1))
    with np.errstate(invalid="ignore"):
        head_rel = wrap_deg(_angle_deg(head) - torso)

    cols = [IDX[j] for j in TORSO_JOINTS]
    err = E[:, cols]
    seen = np.isfinite(err).sum(axis=1)
    err_mean = np.where(seen > 0, np.nansum(err, axis=1) / np.maximum(seen, 1), np.nan)
    return {
        "torso_deg": torso, "torso_source": source, "flipped": flipped & (source > 0), "hip_diff_deg": hip_diff, "head_rel_deg": head_rel,
        "ankle_l_z": J[:, IDX["lAnkle"], 2], "ankle_r_z": J[:, IDX["rAnkle"], 2], "err_torso_cm": err_mean,
    }  # fmt: skip


def attack_signs(home_team_side: list[str], periods=(1, 2)) -> dict[int, int]:
    return {int(p): home_attack_sign(home_team_side, int(p)) for p in periods if p <= len(home_team_side)}


_COLUMNS = ("frame", "period", "player_id", "x", "y", "is_detected", "ball_x", "ball_y", "ball_z", "ball_is_detected")


# WHAT IT DOES: walks the pose frames (one at a time) and returns the player-frame table with the derived quantities.
# HOW: only players with joints enter; those with p90_mae_cm > `max_mae` are ignored; in the periods in which the home team attacks
#   towards -x it rotates 180 degrees (x and y negated in player, ball and joints; z unchanged). Processes in batches of `chunk` players.
#   Frames without a period (`period: null`: before the first whistle and at half-time, with no players in the real data) are not play
#   and are dropped; if `stats` is a dict it receives `frames_read`, `frames_no_period` (dropped) and `frames_no_period_with_players`
#   (dropped frames that carried players; expected 0). No pre-registered rule depends on them.
# INPUT -> OUTPUT: iterable of frames (dicts) and {period: sign} -> DataFrame (one row per player-frame with pose).
def pose_table(
    frames: Iterable[dict], attack_sign: dict[int, int] | None = None, max_mae: float = P90_MAX_CM, chunk: int = 100_000, stats: dict | None = None
) -> pd.DataFrame:
    attack_sign = attack_sign or {}
    counts = {"frames_read": 0, "frames_no_period": 0, "frames_no_period_with_players": 0}
    meta: list[tuple] = []
    joints_xyz: list[np.ndarray] = []
    joints_err: list[np.ndarray] = []
    parts: list[pd.DataFrame] = []

    def flush() -> None:
        if not meta:
            return
        table = pd.DataFrame(meta, columns=list(_COLUMNS))
        derived = orientation_table(np.stack(joints_xyz), np.stack(joints_err))
        parts.append(pd.concat([table, pd.DataFrame(derived)], axis=1))
        meta.clear(), joints_xyz.clear(), joints_err.clear()

    for fr in frames:
        counts["frames_read"] += 1
        if fr.get("period") is None:
            counts["frames_no_period"] += 1
            counts["frames_no_period_with_players"] += bool(fr.get("player_data"))
            continue
        period = int(fr["period"])
        sign = -1.0 if attack_sign.get(period, 1) == -1 else 1.0
        ball = fr.get("ball_data") or {}
        bx, by, bz = ball.get("x"), ball.get("y"), ball.get("z")
        for player in fr.get("player_data") or ():
            joints = player.get("joints")
            if not joints:
                continue
            xyz, err = joint_arrays(joints, max_mae)
            if not np.isfinite(xyz).any():
                continue
            xyz[:, :2] *= sign
            px, py = player.get("x"), player.get("y")
            meta.append((
                int(fr["frame"]), period, int(player["player_id"]), np.nan if px is None else sign * px, np.nan if py is None else sign * py,
                bool(player.get("is_detected")), np.nan if bx is None else sign * bx, np.nan if by is None else sign * by,
                np.nan if bz is None else bz, bool(ball.get("is_detected")),
            ))  # fmt: skip
            joints_xyz.append(xyz.astype(np.float32))
            joints_err.append(err.astype(np.float32))
        if len(meta) >= chunk:
            flush()
    flush()
    if stats is not None:
        stats.update(counts)
    if not parts:
        return pd.DataFrame(columns=[*_COLUMNS, "torso_deg", "torso_source", "flipped", "hip_diff_deg", "head_rel_deg", "ankle_l_z", "ankle_r_z", "err_torso_cm"])
    out = pd.concat(parts, ignore_index=True)
    for c in out.columns:
        if out[c].dtype == np.float64 and c not in ("x", "y", "ball_x", "ball_y"):
            out[c] = out[c].astype("float32")
    return out


# WHAT IT DOES: pose table of a match, after checking the SHA-256 of the zip against the manifest.
#   `stats` (optional) receives the counts of `pose_table` (frames read and dropped for having no period).
def load_match_pose(paths: Paths, match_id: int, attack_sign: dict[int, int], stats: dict | None = None) -> pd.DataFrame:
    table = pose_table(iter_pose_frames(verify_pose_file(paths, match_id)), attack_sign, stats=stats)
    table.insert(0, "match_id", np.int32(match_id))
    return table


# --- alignment with the tracking ------------------------------------------------------------------------------------------


# WHAT IT DOES: pose frame equal to an EVEN tracking frame (2.5 x t); -1 on the odd ones (there is no coinciding pose frame).
def aligned_pose_frame(tracking_frame) -> np.ndarray:
    t = np.asarray(tracking_frame, np.int64)
    return np.where(t % 2 == 0, 5 * t // 2, -1)


# WHAT IT DOES: the last tracking frame equal to or before a pose frame (never later): floor(p / 2.5).
def tracking_frame_at_or_before(pose_frame) -> np.ndarray:
    return (2 * np.asarray(pose_frame, np.int64)) // 5


# WHAT IT DOES: adds to the pose the columns `trk_<name>` of the tracking frame equal or earlier (`aligned_only`: only the pose frames that
#   coincide with an even tracking frame). Missing tracking frames give NaN (it does not go back further).
def link_tracking(pose: pd.DataFrame, tracking: pd.DataFrame, columns: Iterable[str], aligned_only: bool = False) -> pd.DataFrame:
    columns = list(columns)
    base = pose.loc[pose["frame"] % 5 == 0] if aligned_only else pose
    base = base.assign(trk_frame=tracking_frame_at_or_before(base["frame"].to_numpy()))
    right = tracking[["match_id", "player_id", "frame", *columns]].rename(columns={"frame": "trk_frame", **{c: f"trk_{c}" for c in columns}})
    right = right.astype({"match_id": "int64", "player_id": "int64", "trk_frame": "int64"})
    left = base.astype({"match_id": "int64", "player_id": "int64", "trk_frame": "int64"})
    return left.merge(right, on=["match_id", "player_id", "trk_frame"], how="left").reset_index(drop=True)


# WHAT IT DOES: median distance (m) between the pose position and the tracking one on the even frames, only with detected tracking.
# WHY: to validate the alignment and the sign of the 180-degree rotation before any result; if it fails, the block stops.
def alignment_error_m(pose: pd.DataFrame, tracking: pd.DataFrame) -> tuple[float, int]:
    linked = link_tracking(pose, tracking, ["x", "y", "is_detected"], aligned_only=True)
    ok = linked["trk_is_detected"].fillna(False).astype(bool) & linked["trk_x"].notna() & linked["x"].notna()
    if not ok.any():
        return float("nan"), 0
    d = np.hypot(linked.loc[ok, "x"] - linked.loc[ok, "trk_x"], linked.loc[ok, "y"] - linked.loc[ok, "trk_y"])
    return float(np.median(d)), int(ok.sum())


def check_alignment(pose: pd.DataFrame, tracking: pd.DataFrame, max_median_m: float = ALIGNMENT_MAX_MEDIAN_M) -> float:
    median, n = alignment_error_m(pose, tracking)
    if not np.isfinite(median) or median > max_median_m:
        raise AlignmentError(f"pose and tracking differ by a median of {median} m over {n} even frames (limit {max_median_m} m)")
    return median


# WHAT IT DOES: adds `rest_start` and `rest_end` to the frames (col. `frame_col`, in tracking frames) that fall within a rest of the
#   same player; the rest drop out. `rests` needs match_id, player_id, start, end (tracking frames).
def in_rests(df: pd.DataFrame, rests: pd.DataFrame, frame_col: str = "trk_frame") -> pd.DataFrame:
    left = df.astype({"match_id": "int64", "player_id": "int64", frame_col: "int64"}).sort_values(frame_col, kind="stable")
    right = rests[["match_id", "player_id", "start", "end"]].astype("int64").rename(columns={"start": "rest_start", "end": "rest_end"})
    joined = pd.merge_asof(left, right.sort_values("rest_start"), left_on=frame_col, right_on="rest_start", by=["match_id", "player_id"])
    return joined.loc[joined[frame_col] <= joined["rest_end"]].reset_index(drop=True)


# --- P2: where a player at rest is facing -----------------------------------------------------------------------------------


def bearing_deg(dx, dy) -> np.ndarray:
    return np.degrees(np.arctan2(np.asarray(dy, float), np.asarray(dx, float)))


def angle_error_deg(a, b) -> np.ndarray:
    return np.abs(wrap_deg(np.asarray(a, float) - np.asarray(b, float)))


# WHAT IT DOES: applies the P2 rule to the global median error (degrees). Boundaries: <= 30 re-enters; <= 60 model; > 60 out.
def p2_rule(median_deg: float) -> str:
    if not np.isfinite(median_deg):
        return "undetermined"
    if median_deg <= P2_REENTER_DEG:
        return "proxy"
    return "model" if median_deg <= P2_MODEL_DEG else "b1_out"


# WHAT IT DOES: direction to the ball and to the opposing goal, in degrees, in the frame with the home team attacking +x.
def p2_inputs(table: pd.DataFrame, pitch_length: float) -> pd.DataFrame:
    out = table.copy()
    out["ball_deg"] = bearing_deg(out["ball_x"] - out["x"], out["ball_y"] - out["y"])
    out["ball_dist"] = np.hypot(out["ball_x"] - out["x"], out["ball_y"] - out["y"])
    goal_x = np.where(out["trk_team"].astype(str) == "home", pitch_length / 2.0, -pitch_length / 2.0)
    out["goal_deg"] = bearing_deg(goal_x - out["x"], 0.0 - out["y"])
    out["proxy_error_deg"] = angle_error_deg(out["torso_deg"], out["ball_deg"])
    return out


def _unit_angles(deg) -> np.ndarray:
    r = np.radians(np.asarray(deg, float))
    return np.stack([np.cos(r), np.sin(r)], axis=-1)


# WHAT IT DOES: vectors of the circular model: ball and goal (unit length) and velocity (m/s, length capped at 1).
def _model_vectors(ball_deg, goal_deg, vx, vy) -> np.ndarray:
    v = np.stack([np.nan_to_num(np.asarray(vx, float)), np.nan_to_num(np.asarray(vy, float))], axis=-1)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    v = v / np.maximum(norm, 1.0)
    return np.stack([_unit_angles(ball_deg), _unit_angles(goal_deg), v], axis=1)  # (n, 3, 2)


def predict_circular(weights, ball_deg, goal_deg, vx, vy) -> np.ndarray:
    z = np.einsum("k,nkc->nc", np.asarray(weights, float), _model_vectors(ball_deg, goal_deg, vx, vy))
    return np.degrees(np.arctan2(z[:, 1], z[:, 0]))


# WHAT IT DOES: fits the simple circular model: torso direction = direction of w1 x ball + w2 x goal + w3 x velocity.
# HOW: maximises the sum of cos(error) (von Mises likelihood of fixed concentration) with Nelder-Mead from several starts;
#   the weights come out normalised (norm 1).
def fit_circular_model(theta_deg, ball_deg, goal_deg, vx, vy) -> np.ndarray:
    vectors = _model_vectors(ball_deg, goal_deg, vx, vy)
    target = _unit_angles(theta_deg)

    def loss(w):
        z = np.einsum("k,nkc->nc", w, vectors)
        norm = np.linalg.norm(z, axis=1)
        cos = np.where(norm > 1e-12, np.einsum("nc,nc->n", z, target) / np.maximum(norm, 1e-12), 0.0)
        return -float(cos.mean())

    best = None
    for start in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1), (1, 0.3, 0.3)):
        result = optimize.minimize(loss, np.array(start, float), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 2000})
        if best is None or result.fun < best.fun:
            best = result
    w = best.x / max(np.linalg.norm(best.x), 1e-12)
    return w


def _median_error(weights, table: pd.DataFrame) -> float:
    pred = predict_circular(weights, table["ball_deg"], table["goal_deg"], table["trk_vx"], table["trk_vy"])
    return float(np.median(angle_error_deg(table["torso_deg"], pred)))


# WHAT IT DOES: leave-one-match-out validation of the circular model: fits on one match, measures the median error on the other, both ways.
# OUTPUT: {"directions": [{"fit", "test", "median_error_deg", "weights"}], "accepted": both <= 30 degrees}.
def leave_game_out(table: pd.DataFrame, games: tuple[int, int] = POSE_MATCHES) -> dict:
    directions = []
    for fit_game, test_game in (games, games[::-1]):
        train, test = table[table["match_id"] == fit_game], table[table["match_id"] == test_game]
        if train.empty or test.empty:
            directions.append({"fit": fit_game, "test": test_game, "median_error_deg": float("nan"), "weights": [float("nan")] * 3})
            continue
        w = fit_circular_model(train["torso_deg"], train["ball_deg"], train["goal_deg"], train["trk_vx"], train["trk_vy"])
        directions.append({"fit": fit_game, "test": test_game, "median_error_deg": _median_error(w, test), "weights": [float(v) for v in w]})
    accepted = all(np.isfinite(d["median_error_deg"]) and d["median_error_deg"] <= P2_REENTER_DEG for d in directions)
    return {"directions": directions, "accepted": bool(accepted)}


DISTANCE_EDGES_M = (0.0, 5.0, 10.0, 20.0, 40.0, np.inf)


# WHAT IT DOES: median error (and n, and % <= 30 degrees) global and by position, moment and distance to the ball (the strata are descriptive only).
def p2_summary(table: pd.DataFrame, error: str = "proxy_error_deg") -> dict[str, pd.DataFrame]:
    d = table.loc[table[error].notna()].copy()
    d["dist_class"] = pd.cut(d["ball_dist"], list(DISTANCE_EDGES_M), right=False).astype(str)
    out = {}
    for name, column in (("position", "trk_position_group"), ("moment", "trk_moment"), ("distance", "dist_class"), ("match", "match_id")):
        g = d.groupby(column, observed=True, dropna=False)[error]
        out[name] = pd.DataFrame({"n": g.size(), "median_deg": g.median(), "p_leq_30": g.apply(lambda s: float((s <= P2_REENTER_DEG).mean()))}).reset_index()
    out["global"] = pd.DataFrame({"n": [len(d)], "median_deg": [float(d[error].median())], "p_leq_30": [float((d[error] <= P2_REENTER_DEG).mean())]})
    return out


# --- P3: flight phase and the 6 km/h threshold ------------------------------------------------------------------------------


def _player_key(df: pd.DataFrame) -> np.ndarray:
    return df["match_id"].to_numpy(np.int64) * 10_000_000 + df["player_id"].to_numpy(np.int64)


# WHAT IT DOES: support level of each player: 5th percentile of the height (z) of both ankles together, over all their pose frames.
# INPUT -> OUTPUT: pose table -> Series (per row) with the support level of the player of the row.
def support_level(pose: pd.DataFrame, quantile: float = SUPPORT_QUANTILE) -> pd.Series:
    key = _player_key(pose)
    z = np.concatenate([pose["ankle_l_z"].to_numpy(float), pose["ankle_r_z"].to_numpy(float)])
    levels = pd.Series(z).groupby(np.concatenate([key, key])).quantile(quantile)
    return pd.Series(levels.reindex(key).to_numpy(), index=pose.index)


# WHAT IT DOES: complete windows (blocks of `window` pose frames, non-overlapping) and their «with flight» flag.
# RULES: complete window = `window` consecutive frames with both ankles valid (no gaps); with `require_detected` only
#   windows whose associated tracking frames are all detected enter; speed = mean (km/h) of the `window` frames, each
#   with that of the last tracking frame equal or earlier (`trk_speed_kmh`); «with flight» = there is a phase (>= `min_frames`
#   consecutive, within the window) with BOTH ankles above support + margin.
# INPUT -> OUTPUT: pose with `trk_speed_kmh` and `trk_detected` -> one row per window: player, block, v_kmh, flight (0/1).
def flight_windows(
    pose: pd.DataFrame, margin: float = FLIGHT_MARGIN_M, window: int = WINDOW_FRAMES, min_frames: int = FLIGHT_MIN_FRAMES, require_detected: bool = True,
) -> pd.DataFrame:  # fmt: skip
    level = support_level(pose)
    d = pd.DataFrame({
        "match_id": pose["match_id"].to_numpy(), "player_id": pose["player_id"].to_numpy(), "period": pose["period"].to_numpy(),
        "frame": pose["frame"].to_numpy(np.int64), "key": _player_key(pose),
        "speed": pose["trk_speed_kmh"].to_numpy(float), "detected": pose["trk_detected"].fillna(False).to_numpy(bool),
    })  # fmt: skip
    left, right, level = pose["ankle_l_z"].to_numpy(float), pose["ankle_r_z"].to_numpy(float), level.to_numpy(float)
    d["both"] = np.isfinite(left) & np.isfinite(right)
    with np.errstate(invalid="ignore"):
        d["fly"] = d["both"].to_numpy() & (left > level + margin) & (right > level + margin)
    d = d.sort_values(["key", "period", "frame"], kind="stable").reset_index(drop=True)
    d["block"] = d["frame"] // window
    k, per, blk = d["key"].to_numpy(), d["period"].to_numpy(), d["block"].to_numpy()
    new_win = np.r_[True, (k[1:] != k[:-1]) | (per[1:] != per[:-1]) | (blk[1:] != blk[:-1])]
    d["win"] = np.cumsum(new_win)
    new_run = new_win | np.r_[True, d["fly"].to_numpy()[1:] != d["fly"].to_numpy()[:-1]] | np.r_[True, np.diff(d["frame"].to_numpy()) != 1]
    run_length = d.groupby(np.cumsum(new_run))["frame"].transform("size")
    d["phase"] = d["fly"] & (run_length >= min_frames)
    g = d.groupby("win", sort=True)
    out = g.agg(
        match_id=("match_id", "first"), player_id=("player_id", "first"), period=("period", "first"), block=("block", "first"), n=("frame", "size"),
        n_both=("both", "sum"), v_kmh=("speed", "mean"), n_speed=("speed", lambda s: int(s.notna().sum())), all_detected=("detected", "all"),
        flight=("phase", "any"),
    )  # fmt: skip
    keep = (out["n"] == window) & (out["n_both"] == window) & (out["n_speed"] == window)
    if require_detected:
        keep &= out["all_detected"]
    out = out.loc[keep].drop(columns=["n", "n_both", "n_speed", "all_detected"]).reset_index(drop=True)
    out["flight"] = out["flight"].astype(int)
    return out


# WHAT IT DOES: logistic P(flight) = 1 / (1 + exp(-(b0 + b1 v))) with `choice.fit_logit` (two alternatives: no flight, utility 0; with flight,
#   b0 + b1 v). `weight` serves the bootstrap (multiplicities).
def fit_flight_logistic(v, flight, weight=None) -> np.ndarray:
    v = np.asarray(v, float)
    x = np.zeros((len(v), 2, 2))
    x[:, 1, 0] = 1.0
    x[:, 1, 1] = v
    return fit_logit(x, np.asarray(flight, int), weight)


def point50(theta) -> float:
    b0, b1 = float(theta[0]), float(theta[1])
    return -b0 / b1 if b1 > 1e-9 else float("nan")


# WHAT IT DOES: 50% point = -b0/b1 and the 95% CI by bootstrap of PLAYERS (players are resampled, with all their windows).
# INPUT -> OUTPUT: speeds, flight flags, player id (unique across matches) -> (point, low, high, number of valid replicates).
def point50_bootstrap(v, flight, player, n_boot: int = 1000, seed: int = SEED, level: float = 0.95) -> tuple[float, float, float, int]:
    v, flight = np.asarray(v, float), np.asarray(flight, int)
    codes, uniques = pd.factorize(np.asarray(player))
    point = point50(fit_flight_logistic(v, flight))
    if len(uniques) < 2:
        return point, float("nan"), float("nan"), 0
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        counts = rng.multinomial(len(uniques), np.full(len(uniques), 1.0 / len(uniques)))
        w = counts[codes].astype(float)
        if w.sum() == 0 or flight[w > 0].min() == flight[w > 0].max():
            continue
        p = point50(fit_flight_logistic(v, flight, w))
        if np.isfinite(p):
            draws.append(p)
    if len(draws) < 2:
        return point, float("nan"), float("nan"), len(draws)
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(draws, [tail, 1.0 - tail])
    return point, float(low), float(high), len(draws)


# WHAT IT DOES: applies the P3 rule to the 50% point: between 5 and 7 km/h 6 is kept; otherwise the project owner decides.
def p3_rule(point_kmh: float) -> str:
    if not np.isfinite(point_kmh):
        return "undetermined"
    return "keep_6" if P3_LOW_KMH <= point_kmh <= P3_HIGH_KMH else "owner_decides"


# WHAT IT DOES: speed classes of 0.5 km/h: number of windows and fraction with flight.
def speed_classes(windows: pd.DataFrame, width: float = 0.5, top: float = 15.0) -> pd.DataFrame:
    d = windows.loc[windows["v_kmh"] < top]
    lower = (np.floor(d["v_kmh"] / width) * width).round(3)
    g = d.groupby(lower)["flight"]
    return pd.DataFrame({"class_kmh": g.size().index, "n": g.size().to_numpy(), "p_flight": g.mean().to_numpy()})


# --- P4: steps ----------------------------------------------------------------------------------------------------------------


# WHAT IT DOES: marks the pose frames where there is a step: local maximum of the height of an ankle above support + margin, alternating
#   between feet (two consecutive maxima of the same foot, within the same continuous stretch, count as a single step).
# INPUT -> OUTPUT: pose -> DataFrame sorted by player, period and frame, with `is_step` and `ankles_ok`.
def step_frames(pose: pd.DataFrame, margin: float = FLIGHT_MARGIN_M) -> pd.DataFrame:
    level = support_level(pose).to_numpy(float)
    d = pose[["match_id", "player_id", "period", "frame"]].copy()
    d["key"] = _player_key(pose)
    d["hl"] = pose["ankle_l_z"].to_numpy(float) - level
    d["hr"] = pose["ankle_r_z"].to_numpy(float) - level
    d = d.sort_values(["key", "period", "frame"], kind="stable").reset_index(drop=True)
    key, per, fr = d["key"].to_numpy(), d["period"].to_numpy(), d["frame"].to_numpy(np.int64)
    prev_ok = np.r_[False, (key[1:] == key[:-1]) & (per[1:] == per[:-1]) & (np.diff(fr) == 1)]
    next_ok = np.r_[prev_ok[1:], False]
    run = np.cumsum(~prev_ok)

    def peaks(h: np.ndarray) -> np.ndarray:
        before, after = np.r_[np.nan, h[:-1]], np.r_[h[1:], np.nan]
        with np.errstate(invalid="ignore"):
            return prev_ok & next_ok & (h > margin) & (h > before) & (h >= after)

    left, right = np.flatnonzero(peaks(d["hl"].to_numpy())), np.flatnonzero(peaks(d["hr"].to_numpy()))
    pos = np.r_[left, right]
    foot = np.r_[np.zeros(len(left), int), np.ones(len(right), int)]
    order = np.argsort(pos, kind="stable")
    pos, foot = pos[order], foot[order]
    keep = np.ones(len(pos), bool)
    if len(pos) > 1:
        keep[1:] = (run[pos][1:] != run[pos][:-1]) | (foot[1:] != foot[:-1])
    step = np.zeros(len(d), bool)
    step[pos[keep]] = True
    d["is_step"] = step
    d["ankles_ok"] = np.isfinite(d["hl"].to_numpy()) & np.isfinite(d["hr"].to_numpy())
    return d.drop(columns=["hl", "hr"])


# WHAT IT DOES: 1 s windows of each rest (starting at the first pose frame of the rest, non-overlapping) that are complete (25 frames
#   with both ankles) and the number of steps in each.
# INPUT -> OUTPUT: output of `step_frames` and rests (match_id, player_id, start, end) -> one row per window: rest, `steps`.
def rest_step_windows(steps: pd.DataFrame, rests: pd.DataFrame, window: int = STEP_WINDOW_FRAMES) -> pd.DataFrame:
    d = steps.assign(trk_frame=tracking_frame_at_or_before(steps["frame"].to_numpy()))
    d = in_rests(d, rests)
    d["p0"] = (5 * d["rest_start"] + 1) // 2  # first pose frame of the rest: ceil(2.5 x start)
    d["w"] = (d["frame"] - d["p0"]) // window
    g = d.groupby(["match_id", "player_id", "rest_start", "w"], sort=True)
    out = g.agg(n=("frame", "size"), ok=("ankles_ok", "all"), steps=("is_step", "sum")).reset_index()
    out = out.loc[(out["n"] == window) & out["ok"]].drop(columns=["n", "ok"]).reset_index(drop=True)
    out["steps"] = out["steps"].astype(int)
    return out


# --- P5: visual scanning (H7), descriptive only ---------------------------------------------------------------------------------


def circular_median_deg(angle) -> float:
    """Median of angles: median of the deviations from the circular mean, added to the circular mean."""
    a = np.asarray(angle, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    r = np.radians(a)
    centre = np.degrees(np.arctan2(np.sin(r).mean(), np.cos(r).mean()))
    return float(wrap_deg(centre + np.median(wrap_deg(a - centre))))


def _trailing_median(values: np.ndarray, size: int) -> np.ndarray:
    out = np.full(len(values), np.nan)
    if len(values) >= size:
        windows = np.lib.stride_tricks.sliding_window_view(values, size)
        out[size - 1 :] = np.median(windows, axis=1)
    return out


# WHAT IT DOES: number of head turns of ONE rest and the observed time (s).
# HOW: head angle relative to the torso -> deviation from the median of the rest (circular) -> 5-frame moving median, using only the
#   past and within continuous stretches -> each crossing from <= 45 degrees to > 45 degrees counts 1 turn (no gaps between the two frames).
# INPUT -> OUTPUT: pose frames (sorted) and relative angle (degrees, NaN = not measured) -> (turns, seconds observed).
def rest_rotations(frames: np.ndarray, head_rel: np.ndarray, zone: float = HEAD_ZONE_DEG, size: int = HEAD_MEDIAN_FRAMES) -> tuple[int, float]:
    frames, head_rel = np.asarray(frames, np.int64), np.asarray(head_rel, float)
    ok = np.isfinite(head_rel)
    if not ok.any():
        return 0, 0.0
    deviation = wrap_deg(head_rel - circular_median_deg(head_rel))
    rotations = 0
    start = 0
    for i in range(1, len(frames) + 1):
        if i == len(frames) or frames[i] - frames[i - 1] != 1 or ok[i] != ok[i - 1]:
            if ok[start]:
                smooth = _trailing_median(deviation[start:i], size)
                zoned = np.abs(smooth) > zone
                valid = np.isfinite(smooth)
                rotations += int((zoned[1:] & ~zoned[:-1] & valid[1:] & valid[:-1]).sum())
            start = i
    return rotations, float(ok.sum()) / POSE_HZ


# WHAT IT DOES: head-turn rate per 10 s of rest, per rest (time = that with the head observed; rests with < MIN_OBSERVED_S drop out).
# INPUT -> OUTPUT: pose (with head_rel_deg) and rests -> one row per rest: rotations, observed_s, rate_10s.
def rest_rotation_rates(pose: pd.DataFrame, rests: pd.DataFrame, min_observed_s: float = MIN_OBSERVED_S) -> pd.DataFrame:
    d = pose[["match_id", "player_id", "frame", "head_rel_deg"]].assign(trk_frame=tracking_frame_at_or_before(pose["frame"].to_numpy()))
    d = in_rests(d, rests).sort_values(["match_id", "player_id", "rest_start", "frame"], kind="stable")
    rows = []
    for (match, player, start), g in d.groupby(["match_id", "player_id", "rest_start"], sort=False):
        n, seconds = rest_rotations(g["frame"].to_numpy(), g["head_rel_deg"].to_numpy())
        if seconds >= min_observed_s:
            rows.append((match, player, start, n, seconds, 10.0 * n / seconds))
    return pd.DataFrame(rows, columns=["match_id", "player_id", "start", "rotations", "observed_s", "rate_10s"])


# WHAT IT DOES: Spearman between x and y with a 95% CI by bootstrap of players (players are resampled, with all their rests).
# INPUT -> OUTPUT: x, y, player id (unique across matches) -> (rho, low, high, n).
def spearman_bootstrap(x, y, player, n_boot: int = 1000, seed: int = SEED, level: float = 0.95) -> tuple[float, float, float, int]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, player = x[ok], y[ok], np.asarray(player)[ok]
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan"), float("nan"), float("nan"), int(len(x))
    rho = float(stats.spearmanr(x, y).statistic)
    codes, uniques = pd.factorize(player)
    members = [np.flatnonzero(codes == k) for k in range(len(uniques))]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = np.concatenate([members[k] for k in rng.integers(0, len(uniques), len(uniques))])
        if np.ptp(x[pick]) == 0 or np.ptp(y[pick]) == 0:
            continue
        draws.append(stats.spearmanr(x[pick], y[pick]).statistic)
    if len(draws) < 2:
        return rho, float("nan"), float("nan"), int(len(x))
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(draws, [tail, 1.0 - tail])
    return rho, float(low), float(high), int(len(x))

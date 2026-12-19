"""Tests of `Settings`: defaults = config.py, JSON round trip, validation and root resolution."""
import json

import pytest

from football_active_rest import config
from football_active_rest.settings import ROOT_ENV_VAR, Settings, resolve_root


# TEST: the defaults are exactly those of config.py (if one changes without the other, this fails).
def test_defaults_equal_config():
    s = Settings()
    assert s.rest_speed_kmh == config.REST_SPEED_KMH == 6.0
    assert s.min_rest_s == config.MIN_REST_S == 3.0
    assert s.min_conf == config.MIN_CONF
    assert s.conf_tau_s == config.CONF_TAU_S
    assert s.horizon_s == config.SPACE_HORIZON_S == 3.0
    assert s.context_conf_min == config.CONTEXT_CONF_MIN
    assert (s.sg_window_frames, s.sg_polyorder, s.max_gap_frames) == (config.SG_WINDOW_FRAMES, config.SG_POLYORDER, config.MAX_GAP_FRAMES)
    assert s.seed == config.SPACE_SEED
    assert s.root is None and s.is_study_default()


# TEST: saving and loading returns the same object; the file has a format version and sorted keys.
def test_json_round_trip(tmp_path):
    s = Settings(rest_speed_kmh=5.0, min_rest_s=2.5, seed=7, root=str(tmp_path))
    path = s.save(tmp_path / "out" / "settings.json")
    assert Settings.load(path) == s
    body = json.loads(path.read_text(encoding="utf-8"))
    assert body["schema_version"] == 1 and list(body) == sorted(body)
    assert not path.with_name("settings.json.tmp").exists()


# TEST: missing fields keep their defaults; unknown fields and future versions are an error (nothing passes silently).
def test_from_dict_missing_unknown_and_version():
    assert Settings.from_dict({"min_rest_s": 4}) == Settings(min_rest_s=4.0)
    with pytest.raises(ValueError, match="unknown setting"):
        Settings.from_dict({"rest_speed": 6.0})
    with pytest.raises(ValueError, match="schema_version"):
        Settings.from_dict({"schema_version": 99})
    with pytest.raises(TypeError):
        Settings.from_dict([1, 2])  # type: ignore[arg-type]


def test_load_errors_are_clear(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        Settings.load(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        Settings.load(bad)


# TEST: types and ranges. 6 m/s instead of 6 km/h, bool, text, NaN and an even window are rejected.
@pytest.mark.parametrize(
    "kwargs, exc",
    [
        ({"rest_speed_kmh": 0.0}, ValueError),
        ({"rest_speed_kmh": 60.0}, ValueError),
        ({"rest_speed_kmh": "6"}, TypeError),
        ({"rest_speed_kmh": True}, TypeError),
        ({"rest_speed_kmh": float("nan")}, ValueError),
        ({"min_rest_s": -1}, ValueError),
        ({"min_conf": 1.5}, ValueError),
        ({"horizon_s": 0}, ValueError),
        ({"sg_window_frames": 10}, ValueError),
        ({"sg_window_frames": 2, "sg_polyorder": 2}, ValueError),
        ({"sg_window_frames": 11.5}, TypeError),
        ({"seed": -1}, ValueError),
        ({"root": ""}, ValueError),
        ({"root": 5}, TypeError),
    ],
)
def test_validation_rejects(kwargs, exc):
    with pytest.raises(exc):
        Settings(**kwargs)


# TEST: integers become float where the field is float; with_values revalidates and rejects wrong names.
def test_coercion_and_with_values():
    s = Settings(rest_speed_kmh=6, min_rest_s=3)
    assert isinstance(s.rest_speed_kmh, float) and isinstance(s.min_rest_s, float)
    assert s.with_values(min_rest_s=4).min_rest_s == 4.0
    with pytest.raises(ValueError, match="unknown setting"):
        s.with_values(speed=1)
    with pytest.raises(ValueError):
        s.with_values(min_conf=2)
    with pytest.raises(Exception):
        s.min_rest_s = 5.0  # type: ignore[misc]  # frozen


# TEST: the fingerprint ignores the root (it changes from machine to machine) but changes with the parameters.
def test_fingerprint():
    base = Settings()
    assert Settings(root="/x").fingerprint() == base.fingerprint()
    other = Settings(rest_speed_kmh=7.0)
    assert other.fingerprint() != base.fingerprint() and not other.is_study_default()


# TEST: the root is resolved by FAR_ROOT, then by pyproject.toml going up, then by the current folder.
def test_resolve_root_priority(tmp_path):
    env_dir = tmp_path / "env_root"
    env_dir.mkdir()
    project = tmp_path / "proj"
    (project / "a" / "b").mkdir(parents=True)
    (project / "pyproject.toml").write_text("", encoding="utf-8")
    assert resolve_root(start=project / "a" / "b", env={ROOT_ENV_VAR: str(env_dir)}) == env_dir.resolve()
    assert resolve_root(start=project / "a" / "b", env={}) == project.resolve()
    assert resolve_root(start=project / "a" / "b", env={ROOT_ENV_VAR: "  "}) == project.resolve()  # empty = not set


def test_resolve_root_env_must_exist(tmp_path):
    with pytest.raises(ValueError, match="FAR_ROOT"):
        resolve_root(env={ROOT_ENV_VAR: str(tmp_path / "missing")})


# TEST: without pyproject.toml in the chain (nor in the package) it falls back on the current folder. The package is inside the project, so
#   step 2 finds the project's own pyproject: the result is that root, never an invented folder.
def test_resolve_root_fallback_is_a_real_directory(tmp_path):
    root = resolve_root(start=tmp_path, env={})
    assert root.is_dir()
    assert root == tmp_path.resolve() or (root / "pyproject.toml").is_file()


def test_paths_use_the_declared_root(tmp_path):
    s = Settings(root=str(tmp_path))
    assert s.paths().raw == tmp_path.resolve() / "data" / "raw"
    assert s.resolved_root() == tmp_path.resolve()

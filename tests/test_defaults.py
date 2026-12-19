"""Synthetic tests of the packaged defaults: they load, are complete and agree with the study's configuration."""
import json

import numpy as np

import football_active_rest as far
from football_active_rest import config
from football_active_rest.clips import POSITION_LABELS
from football_active_rest.defaults import DEFAULTS_SCHEMA_VERSION, default_threat_surface, load_defaults, pending_todos
from football_active_rest.passing import XT_LENGTH_M, XT_WIDTH_M, XT_CELL_M, XThreat
from football_active_rest.profile import POSITIONS


def test_defaults_load_with_the_adopted_model():
    d = load_defaults()
    assert d["schema_version"] == DEFAULTS_SCHEMA_VERSION
    assert d["model"]["defence_variant"] == "compact_half_d33"
    assert d["model"]["attack_offside"] == "dynamic_d33"
    assert d["model"]["horizon_s"] == config.SPACE_HORIZON_S == 3.0
    assert d["model"]["replan"] == {"step_s": 0.3, "delay_s": 0.3, "look_s": 1.0, "window_s": 3.0}
    assert d["rest"]["max_speed_kmh"] == config.REST_SPEED_KMH == 6.0
    assert d["rest"]["min_duration_s"] == config.MIN_REST_S == 3.0
    assert tuple(d["rest"]["moments"]) == config.MOMENTS


def test_every_block_records_its_origin():
    d = load_defaults()
    for block in ("model", "threat_surface", "damping", "reposition_thresholds", "physical_profile", "clip_selection", "player_summary"):
        assert d[block]["source"], block


def test_threat_surface_is_a_valid_xthreat_grid():
    grid = default_threat_surface()
    nx, ny = int(XT_LENGTH_M / XT_CELL_M) + 1, int(XT_WIDTH_M / XT_CELL_M) + 1
    assert grid.shape == (nx, ny) and np.isfinite(grid).all()
    xt = XThreat(grid)
    assert xt.value(50.0, 0.0) > xt.value(-50.0, 0.0)  # the goal we attack is more dangerous than our own


def test_thresholds_cover_every_moment_and_grow_with_the_tercile():
    t = load_defaults()["reposition_thresholds"]
    assert set(t["by_moment"]) == set(config.MOMENTS)
    for moment, block in t["by_moment"].items():
        edges, delta = block["tercile_edges"], block["delta"]
        assert len(edges) == 2 and edges[0] < edges[1], moment
        assert len(delta) == 3 and all(v > 0 for v in delta) and delta == sorted(delta), moment


def test_physical_profile_covers_the_position_groups():
    by_position = load_defaults()["physical_profile"]["by_position"]
    assert set(by_position) == set(POSITIONS) == set(POSITION_LABELS)
    for profile in by_position.values():
        assert 6.0 < profile["v_max"] < 10.0 and 3.0 < profile["a0"] < 8.0 and 2.0 < profile["d_max"] < 7.0


def test_damping_and_models_are_present():
    d = load_defaults()
    assert d["damping"]["estimator_window"] % 2 == 1 and 0.5 < d["damping"]["m"] < 1.0 and d["damping"]["k_s"] > 0
    assert len(d["pass_model"]["features"]) == len(d["pass_model"]["coef"])
    assert len(d["loss_model"]["features"]) == len(d["loss_model"]["coef"])


def test_load_defaults_returns_a_copy():
    a = load_defaults()
    a["model"]["horizon_s"] = 99
    assert load_defaults()["model"]["horizon_s"] == 3.0


def test_no_open_markers_remain():
    assert pending_todos() == []
    assert "PENDING_RECALIBRATION" not in load_defaults()["reposition_thresholds"]
    assert "leave-one-match-out" in load_defaults()["reposition_thresholds"]["source"]


def test_public_api_is_exported():
    for name in ("load_defaults", "default_threat_surface", "player_summary", "select_clips", "plot_rest_clip", "animate_rest_clip"):
        assert name in far.__all__ and callable(getattr(far, name))


def test_package_data_is_declared():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert "package-data" in text and "data/*.json" in text and "plot = [" in text
    assert json.loads((Path(far.__file__).parent / "data" / "defaults.json").read_text(encoding="utf-8"))["schema_version"] == DEFAULTS_SCHEMA_VERSION

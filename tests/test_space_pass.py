"""Phase 3b: the pass for the suggested run."""
import numpy as np
import pytest

from football_active_rest.geometry import FrameBuilder
from football_active_rest.passing import PassModel, XThreat
from football_active_rest.space_pass import beyond_line, carrier, grid_run_context, run_label
from football_active_rest.space_value import SpaceWorld, ThreatGrid
from test_phase3 import synthetic_match


@pytest.fixture(scope="module")
def scene():
    st = FrameBuilder(synthetic_match(seed=3, frames=11)).state(0, "home")
    st.vx[:], st.vy[:] = 0.0, 0.0
    world = SpaceWorld(st, ThreatGrid(st.length, st.width, XThreat()), 2.0, 0.4)
    i = int(next(a for a in st.outfield(True) if a != st.pass_source))
    return world, i


def test_labels_follow_the_registered_order():
    assert run_label(-1, 0.0, 0.9, 0.0, 5.0) == "no_carrier"
    assert run_label(1, 3.0, 0.9, 0.0, 5.0) == "offside"  # offside, even with a "pass"
    assert run_label(1, 0.0, 0.5, 0.0, 5.0) == "viable_pass"
    assert run_label(1, 0.0, 0.2, 3.0, 5.0) == "drag"
    assert run_label(1, 0.0, 0.2, 1.0, 5.0) == "no_clear_pass"
    assert run_label(1, 0.0, 0.2, 0.0, -1.0) == "no_clear_pass"  # without gain there is no dragging to claim


def test_the_player_with_the_ball_has_no_carrier_to_pass_to_them(scene):
    world, _ = scene
    assert carrier(world, int(world.st.pass_source))[0] == -1


def test_beyond_line_only_in_the_offside_position(scene):
    world, _ = scene
    assert beyond_line(world, world.offside_line + 3.0) == pytest.approx(3.0) or world.offside_line + 3.0 <= max(0.0, world.st.ball_x)
    assert beyond_line(world, -10.0) == 0.0 and beyond_line(world, world.offside_line) == 0.0


def test_grid_run_context_gives_a_probability_and_a_consistent_decomposition(scene):
    world, i = scene
    out = grid_run_context(world, i, 17, 0, XThreat(), PassModel())
    assert 0.0 <= out["p"] <= 1.0 and out["carrier_s"] > 0 and out["label"] != "no_carrier"
    assert np.isfinite(out["dv"]) and np.isfinite(out["drag"])

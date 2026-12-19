"""Tests of config (role map) and plotting (previously without tests)."""
import matplotlib

matplotlib.use("Agg")  # no window: runs in CI
import matplotlib.pyplot as plt
import pandas as pd
import pytest

from football_active_rest.config import KLOPPY_TO_PACKAGE_ROLE, ROLE_TO_POSITION_GROUP, project_root
from football_active_rest.plotting import plot_correlation, plot_frame, plot_heatmap


# TEST: ALL outfield roles of the 20 matches have a position group. An earlier version listed only 12 and
#        left ~19% of the data without a group. Fixed list verified against the 20 match.json files.
def test_all_field_roles_have_a_group():
    field_roles = {"AM", "CB", "CF", "DM", "LB", "LCB", "LDM", "LF", "LM", "LW", "LWB", "RB", "RCB", "RDM", "RF", "RM", "RW", "RWB"}
    assert field_roles <= set(ROLE_TO_POSITION_GROUP)
    assert all(ROLE_TO_POSITION_GROUP[r] for r in field_roles)
    assert ROLE_TO_POSITION_GROUP["GK"] is None  # goalkeepers outside the position analyses
    assert len(set(filter(None, ROLE_TO_POSITION_GROUP.values()))) == 6
    assert KLOPPY_TO_PACKAGE_ROLE["ST"] == "CF"
    # confirmed decisions: LM/RM are wide midfielders (|y| ~12 m like LDM/RDM), LF/RF follow the wingers
    assert ROLE_TO_POSITION_GROUP["LM"] == ROLE_TO_POSITION_GROUP["RM"] == "central_midfielder"
    assert ROLE_TO_POSITION_GROUP["LF"] == ROLE_TO_POSITION_GROUP["RF"] == "winger"


# TEST: the project root is the one with pyproject.toml, wherever the call comes from (notebooks/data bug).
def test_project_root_from_subfolder(monkeypatch):
    monkeypatch.chdir(project_root() / "notebooks")
    assert (project_root() / "pyproject.toml").exists() and project_root().name != "notebooks"


# TEST: plot_frame draws a frame and rejects an empty frame.
def test_plot_frame_and_empty():
    frame = pd.DataFrame({"team": ["home", "away"], "x": [1.0, -5.0], "y": [0.0, 3.0], "is_detected": [True, False], "ball_x": 0.0, "ball_y": 0.0})
    fig, ax = plt.subplots()
    plot_frame(ax, frame, "t", {"home": 1, "away": -1}, pitch_length=100, pitch_width=60)
    assert ax.get_xlim()[1] == 55  # uses the requested dimensions: 100/2 + 5
    with pytest.raises(ValueError, match="empty"):
        plot_frame(ax, frame.iloc[0:0])
    plt.close(fig)


# TEST: a frame coming from from_kloppy has an empty is_detected (<NA>); the plot cannot blow up.
def test_plot_frame_with_unknown_detection():
    frame = pd.DataFrame({"team": ["home", "away"], "x": [1.0, -5.0], "y": [0.0, 3.0], "is_detected": pd.array([pd.NA, pd.NA], dtype="boolean"), "ball_x": 0.0, "ball_y": 0.0})
    fig, ax = plt.subplots()
    plot_frame(ax, frame)
    plt.close(fig)


# TEST: the correlation map and the heat map draw without errors and the normalised heatmap adds up to 100%.
def test_plot_correlation_and_heatmap():
    corr = pd.DataFrame([[1.0, 0.5], [0.5, 1.0]], index=["a", "b"], columns=["a", "b"])
    fig, (ax1, ax2) = plt.subplots(1, 2)
    plot_correlation(ax1, corr, "c")
    mesh = plot_heatmap(ax2, pd.Series([0.0, 10.0, -20.0]), pd.Series([0.0, 5.0, -3.0]), bins=(4, 3))
    assert mesh.get_array().sum() == pytest.approx(100.0)
    plt.close(fig)

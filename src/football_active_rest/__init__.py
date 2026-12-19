"""football-active-rest: is resting the best decision, or was there a movement worth more?

Public API (everything else is internal and may change):

* ``load_defaults`` / ``default_threat_surface`` / ``pending_todos``: the pre-calibrated defaults shipped with the package, so
  a single match can be classified without the 20 matches they were calibrated on.
* ``player_summary``: per player, split between attack and defence, from a table of classified rests.
* ``select_clips`` / ``plot_rest_clip`` / ``animate_rest_clip``: pick the most telling rests and draw them as PNG or GIF
  (needs the optional extra ``plot``: ``pip install football-active-rest[plot]``).
* ``prepare_match`` / ``rest_ghosts``: build the model of one match and compute the pause/run "ghosts" of a rest, so a
  single match is enough to classify rests and draw clips.
"""
from football_active_rest.clips import animate_rest_clip, plot_rest_clip, select_clips
from football_active_rest.defaults import default_threat_surface, load_defaults, pending_todos
from football_active_rest.ghosts import MatchModel, prepare_match, rest_ghosts
from football_active_rest.summary import player_summary

__version__ = "1.0.0"

__all__ = [
    "MatchModel",
    "__version__",
    "animate_rest_clip",
    "default_threat_surface",
    "load_defaults",
    "pending_todos",
    "player_summary",
    "plot_rest_clip",
    "prepare_match",
    "rest_ghosts",
    "select_clips",
]

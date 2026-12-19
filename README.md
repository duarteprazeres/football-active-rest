# football-active-rest

**When a player rests, was it the best decision, or was there a more valuable move?**

This is a Python package and a study for the Analytics Cup 2.0 (PySport x SkillCorner, football track). It uses broadcast tracking from 20 A-League 2024/25 matches.

![A rest verdict: the real path (dotted), the best place to rest and the best run suggested by the model, a full-pitch mini-map and three plain-language cards.](docs/figures/fig1_method.png)

## The idea

Most of a match is spent off the ball, and a good part of that is players who are, for a few moments, walking or standing: a winger holding the width, a centre-back keeping the line, a midfielder waiting for the ball to come back. We call these moments rests. By default that means at least three seconds at 6 km/h or less; you can change both limits with `extract_rest_periods` (in `football_active_rest.rest`), although the verdict thresholds were calibrated on the default. A rest is not just an absence of movement but a choice, and a different choice (a run into the channel, a step inside) might have been worth more to the team. This project judges how good each rest was, taking into account the moment of the game and the movements of the other players.

The method works in three steps and uses only what had already happened at that point of the match, never the future. First, it asks whether the spot where the rest begins suits that moment of the game, compared with how players position themselves when they are moving. Second, it asks what the player could have done instead: a "ghost" version of the player keeps re-planning from the real situation every fraction of a second, looking for the place or run that gives the team the most dangerous space (or, in defence, closes the most dangerous space), respecting offside and the defensive line. Third, it compares the ghost with the real player and gives a verdict. If a clearly better option existed, the rest is a **reposition**; if not, it is **well positioned**, and resting was the right call. When the suggested spot would be offside, or implausibly far behind the real defensive line, the verdict is marked **inconclusive** rather than pretending to be sure, since the calculations behind this idea have their limits.

## Installation

Start from a clean virtual environment (Python 3.10 or newer):

```bash
python -m venv .venv
source .venv/bin/activate         # on Windows: .venv\Scripts\activate
pip install -e ".[plot]"          # the extra "plot" adds matplotlib and Pillow (PNG/GIF clips)
python scripts/download_data.py   # ~1.8 GB of SkillCorner open data into data/raw
python scripts/convert_data.py    # data/interim/<match>.parquet
```

## Quickstart

The example below takes one match, finds its rest periods, runs the ghost comparison on a sample of them, summarises the result by player and writes a picture and an animation for the most instructive cases.

```python
import pandas as pd
from football_active_rest import (load_defaults, prepare_match, rest_ghosts, select_clips,
                                  plot_rest_clip, animate_rest_clip, player_summary)
from football_active_rest.pipeline import process_match

pm = process_match(1874553)                    # one match -> tracking frames + rest periods
frames, rests = pm.frames, pm.rest
print(load_defaults()["model"])                # packaged, pre-calibrated defaults

model = prepare_match(frames)                  # once per match (a few seconds)
good = rests[(rests.frac_detected >= 0.9) & (rests.mean_conf >= 0.9)].head(40)
table = pd.DataFrame([rest_ghosts(frames, r, model=model)["rest"] for _, r in good.iterrows()])

print(player_summary(table))                   # per player, attack vs defence
for _, clip in select_clips(table, n=3).iterrows():
    rest = good[(good.player_id == clip.player_id) & (good.start == clip.rest_start)].iloc[0]
    focus = "run" if clip.category == "run_opportunity" else "verdict"
    g = rest_ghosts(frames, rest, model=model, focus=focus)
    plot_rest_clip(g["rest"], frames, f"clip_{clip.name}.png", ghosts=g["ghosts"])
    animate_rest_clip(g["rest"], frames, f"clip_{clip.name}.gif", ghosts=g["ghosts"])
```

One match is enough to try it: the thresholds, the physical profiles and the threat map all ship with the package.

## What we learned

Across the 20 matches, most rests were already well positioned, yet in about one rest in five there was a better place to be. Role matters: in attacking organisation, centre-backs and defensive midfielders are rarely caught with a better option, while wingers and centre-forwards are caught far more often. The defensive reading is spatial and only indicative. One idea did not survive: we expected players to drift towards the places where resting was most valuable, but the data showed the opposite, so that hypothesis was refuted and we rebuilt the method around the comparison with the ghost. To become more precise and reliable, the model still has a lot to learn about the game and the logic behind what players do.

![Share of rests already well positioned, by position and game moment, with 95% intervals; defensive panels are labelled indicative.](docs/figures/fig2_result.png)

Each dot shows how often a role was already well positioned in a game moment; the bar shows the uncertainty.

## Limitations

The defensive reading shows where the model thinks the danger was, not what a coach should have told the player. One of our own pre-registered tactical checks on the defensive model was missed by a hair's breadth, and we kept the model as a deliberate scope decision rather than claim it passed. Broadcast tracking estimates players who are off camera, so some rests cannot be judged. We also analysed 3D body pose in two matches to test our definition of rest, but the analysis was not informative and the definition stays. Verdicts have not yet been judged blind by coaches.

## Data, licence, citation

Data: [SkillCorner open data](https://github.com/SkillCorner/opendata), A-League 2024/25, MIT licence. Code: MIT (`LICENSE.md`). Please cite as: Duarte Prazeres (2026), *football-active-rest: evaluating rest as a tactical decision*, Analytics Cup 2.0.

## Testing and reproducing the study

```bash
pip install -e ".[dev,plot]"   # adds pytest
pytest -m "not data"     # synthetic tests; the ones that need the raw data are deselected
```

The [final report](docs/report/final_report.md) describes the full study: the hypotheses fixed in advance, what held and what did not, and the numbers behind the pictures above. The scripts in `scripts/` rebuild each stage from the raw data, in the order the report gives, with fixed seeds.

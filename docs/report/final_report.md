# Active Rest: was resting the best decision, or was there a more valuable move?

Final report, Analytics Cup 2.0 (PySport x SkillCorner), football track. Package: `football-active-rest`.

## 1. Question and answer in brief

**Question.** When a player rests (is nearly still), was that the best decision for the team, or was there a movement worth more? And in which positions and game moments is resting most often the right call?

**Short answer.**

- **Position and moment matter.** The share of rests that were already well positioned differs by position in all four game moments (pre-registered permutation test, Holm-adjusted p <= 0.002). Example: in attacking organisation, centre-backs are well positioned in 98% of rests and wingers in 55%.
- **About one rest in five had a better place.** Of 24,970 rests with a verdict, 22.1% were classed *reposition* and 77.9% *well positioned*.
- **The defensive reading is only indicative.** It is a spatial reading by the model, not a recommendation to a coach.
- **Negative result.** The first opportunity-cost model failed its pre-registered test (section 7.2); the delivered method is a revision, tested only exploratorily.
- **3D body pose (two matches) was run and is not informative.** The pre-registered test of the 6 km/h rest threshold gave a degenerate result, so the threshold stays (section 7.8). The blind coach evaluation is not done (section 10).

## 2. Data

- **Source.** SkillCorner open data: 20 A-League 2024/25 matches (two batches of ten), 13 teams, broadcast-based tracking at 10 fps, with phases of play and dynamic events.
- **Size.** 17,577,260 outfield player-frame records.
- **Extrapolation.** 39.3% of positions are extrapolated by the provider (`is_detected = False`) and are never treated as measurements. A confidence score decays with the length of the undetected gap (time constant 8.7 s, calibrated by hiding and re-estimating known positions); 72.6% of records have confidence of at least 0.5.
- **Speed.** Computed from the past only (a centred filter would see 0.5 s of the future). 0.032% of speeds are physically invalid and are marked, not clipped.
- **Coordinates.** Pitch centre as origin, metres, the home team always attacking towards +x.

## 3. Method

### 3.1 What is a rest

An outfield player at 6 km/h or less for at least 3 s. The 20 matches contain 88,328 rests (196.8 hours). A rest is assigned to the game moment in which it starts.

The four moments are attacking organisation (own team with the ball), defensive organisation, attacking transition and defensive transition. A transition ends when the team that lost the ball is reorganised, with a 12 s cap. Set pieces are excluded. Frames in which the player has the ball (12,664 at 2 fps) are excluded from every analysis: that is not an off-the-ball decision.

### 3.2 Three steps

1. **Initial positioning.** A *rest value* (RV) scores the position where the rest starts: about 30 tactical factors, grouped by moment, each standardised against a frozen reference of moving frames. It is signed: positive helps the team, negative hurts it. It was frozen after its validity gate (section 6) and has not changed since.
2. **Opportunity cost with causal replanning.** A "ghost" version of the player plays out 3 s (h = 3 s, the minimum length of a rest). It re-plans every 0.3 s, with a 0.3 s reaction delay and a 1.0 s look-ahead, using only what had already happened. The model compares the value of the ghost's best "pause" (stay or walk) with the value of what the player actually did. A second, informative reading compares the best run against the best pause and reports the energy the run costs; energy is not part of the verdict.
3. **Verdict.** If the ghost's pause beats the real path by more than a threshold, the rest is *reposition* (it was worse because something better existed). Otherwise it is *well positioned* (the rest is valued). The threshold is the 90th percentile of the same gap in normal, non-resting decisions in the other 19 matches, by game moment and by tercile of the ball's expected threat. The verdict uses the peak: the highest average excess over two consecutive instants of the rest.

### 3.3 The value being compared

- **Threat surface.** An expected-threat grid (xT) fitted on the 20 matches.
- **Value V.** Team-controlled space (pitch control on a 2.5 m grid) weighted by the threat surface. Attacking: the team's own xT. Defending: the opponent's xT. V is **not** a goal probability.
- **Candidate actions.** 25: stay; walk, run (60% of the player's maximum speed) and sprint, each in 8 directions. Physical limits come from each player's profile (the package ships position-group medians).
- **Other players.** They move to p + k v with final velocity m v (k and m fitted by least squares on the other 19 matches). In attack, the nearest opponent within 12 m chases the ghost, as he chases the real player.

### 3.4 Attacking value and offside

The part of V that belongs to the player is multiplied by an offside gate: a spot beyond the opposing line counts less. The adopted rule is *dynamic*: for a run, the line is read at the moment a pass could be released, but only when the player is not already offside and the pass can leave after the reaction time. Pauses keep the static rule, so pause ghosts are identical to the earlier configuration by construction.

### 3.5 Defensive value

The adopted defensive variant (`compact_half_d33` in the code) has three parts:

- **Corridor.** It prefers the central corridor between ball and goal, the most dangerous zone because of the shooting angle.
- **Opponents and teammates.** It counts opponent control (weight 1.0) and mild compactness between teammates (weight 0.5).
- **Fixed line rule.** The suggested spot may not drop more than 0.5 m behind the line of the team's observed defenders. An opponent in an offside position does not count.

A verdict is marked **INCONCLUSIVE** when the suggested spot ends offside (attack) or more than 0.5 m behind the real defensive line (defence). Reports show defensive results with and without these rests.

### 3.6 Causality and what is not modelled

Everything uses information available up to the replanning instant. Teammates and opponents move as they really did, so they reacted to the real player, not to the ghost; every clip says so.

## 4. Pre-registration and how decisions were made

Every trial with a decision rule was written down as a pre-registered rule before the numbers were computed. Negative results are recorded and are not re-tuned afterwards. The pre-registered rules and their outcomes are summarised in this report; the table below gathers them. Four declared limits:

- Rules for the adopted model were written before the 20-match run, but nothing was committed to version control before running. Their order is evidenced only by file timestamps.
- The result of the corrective trial was appended after seeing the numbers.
- Reports record the commit with a "-dirty" suffix: the working tree had uncommitted changes at run time.
- The opportunity-cost method was revised after the original hypothesis was refuted. That makes it post-hoc and exploratory.

| Pre-registered rule | Outcome | Section |
|---|---|---|
| H1: rest has measurable tactical value (at least one of 24 cells, adjusted p < 0.05, difference >= 0.1) | Confirmed, weakly (4 of 24 cells, all defensive) | 7.1 |
| H5: players move to where rest value is highest | Refuted (negative coefficient in both organisation moments) | 7.2 |
| H5b (revision, fixed after seeing two matches): space value predicts choices beyond energy plus inertia | Small positive gains in every moment; post-hoc, exploratory | 7.2 |
| H2: position x moment differences in the share of well-positioned rests | Supported in all four moments (Holm p <= 0.002) | 7.4 |
| H3 / H4: rest value against outcomes | Partial (only attacking organisation counts); placebos show the link is not specific | 7.7 |
| Adoption gates 1 to 4 on 20 matches | All passed; one earlier tactical-example rule missed by 1.7 cm in defence | 5.2, 5.3 |
| Block P, P2: body orientation against "facing the ball" | Median error 30.69 degrees; circular model accepted (19.7 / 21.0 degrees held-out) | 7.8 |
| Block P, P3: does 6 km/h separate walking from running (flight phases)? | Degenerate, not informative; threshold kept at 6 km/h | 7.8 |
| Block P, P4 / P5 (H7): steps and head rotation | Steps not usable; H7 descriptive, no detectable effect | 7.8 |
| H6: blind coach evaluation | Not carried out | 10 |

## 5. Model adoption and its gates

### 5.1 Why a new model

An earlier configuration (fixed 0.5 m line for defence, static offside for attack) had two defects. Defensive suggestions sat far from the central corridor (75.4% of rests, more than 0.5 m away). Attacking runs ignored the moment of the pass. A first trial introduced side effects (suggestions too far behind the real line; continuous offside runs). A corrective second trial fixed them, tested against pre-registered rules on two matches.

### 5.2 The rule the defence failed

**The adopted defensive variant did not pass every pre-registered rule of that second trial.** In the second tactical example (a defensive case), the suggestion ended 0.517 m behind the real line against a cap of 0.50 m, **1.7 cm over the limit**. The cut was not relaxed. The attacking rule passed in full, and the defensive variant passed the behaviour and geometry rules. Adopting it was a scope decision by the author, not a pass by rule.

### 5.3 Gates on all 20 matches (written before the run)

The new model ran on the same instants, samples and seeds as the earlier one (83 minutes). The gates compare the two models.

| Gate | What it checks | Earlier | Adopted | Limit | Result |
|---|---|---|---|---|---|
| 1 | Real offside at t + 3 s, attack: pause / run | 1.72% / 3.65% | 1.72% / 3.76% | pause no worse; run +3.0 pp | pass |
| 2 | Behind the real line by more than 0.5 m, defence (pause) | 5.68% | 5.79% | +1.5 pp | pass |
| 3 | Far from the corridor (more than 0.5 m) | 75.4% | 45.6% | fall of at least 15 pp | pass |
| 3 | Empty space (more than 10 m) | 13.4% | 11.0% | must fall | pass |
| 3 | Overlap with a teammate under 2 m | 5.45% | 2.19% | no rise above 2 pp | pass |
| 4 | Out-of-sample choice gains stay positive in 4 moments x 2 horizons x 2 comparators; no significant loss against the earlier model; sprint top-2 in defensive organisation | 0.49 / 0.50 | 0.56 / 0.52 | no fall above 0.03 | pass |

Declared details:

- Gate 1's pause line tests nothing: the pause is identical by construction.
- In defence, the informative *run* reading rises from 4.95% to 6.25% behind the line (+1.30 pp); it is outside the gate.
- Gate 4 is decided on 18 matches; the 20-match version agrees. At h = 1 s the attacking gains tie with the earlier model; at h = 3 s the new model gains in every moment.
- In the code, when the exit frame of a pass is used, the player is not checked to be onside at that frame (a conservative reading, kept so the tested numbers hold).
- Result tables of the adopted model keep the earlier model's state labels; they are labels only.

All gates passed, so the new model is the final configuration. The position, player and team analyses (sections 7.4 to 7.6) use it; the rest-value checks in sections 7.1 and 7.7 do not depend on the space model. The adoption rule also requires showing the Phase 4 result on the earlier model as a robustness check (section 7.4).

## 6. Validation of the method

The checks below on the replanning step, reproduction, offside and the definition of the class were measured on the earlier configuration and not repeated on the adopted model; the attacking pause is identical by construction.

- **Rest value gate (before opportunity cost).** With the corrected value, the top-minus-bottom tercile contrast in the xT reached in the next 10 s had the predicted sign with an interval excluding zero in attacking organisation (+0.0058, interval 0.0024 to 0.0091). In defensive organisation the contrast was significant in the **opposite** direction (+0.0080). The rule needed one of two moments, so the gate passed. Two acceptance criteria failed: one factor family correlated at 0.741 with the rest value (limit 0.7), and 2 of 30 factors had a standard deviation outside 0.95 to 1.05.
- **Replanning step.** 0.3 s against 0.1 s on three matches: agreement kappa = 0.984.
- **Reproduction.** The earlier defensive result is reproduced with zero differences on one match. Causality and behaviour of the replanning were tested **only on synthetic cases**, not on real data.
- **Offside check in attack.** Two matches have more than twice the reference share of offside suggestions; closed with a descriptive explanation (centre-forwards and wingers, following the real players), **not proven**.
- **Class depends on the definition.** The earlier fixed-trajectory cost definition and the replanned one agree on 87.5% of the same 24,970 rests (kappa = 0.61). Individual verdicts and player profiles must be read with that in mind.

## 7. Results by phase

### 7.1 Rest value (hypothesis H1: rest has measurable tactical value)

**Confirmed by the pre-registered rule, weakly.** H1 compares RV on resting frames with RV on a reference sample of moving frames (380,486 resting and 311,111 moving frames; bootstrap over whole matches, 10,000 replicates, Holm over 24 position x moment cells). The rule asks for at least one cell with adjusted p < 0.05 and a difference of at least 0.1.

Four of 24 cells qualify, all in defensive moments:

| Cell | Difference (rest - movement) | 95% interval |
|---|---|---|
| Centre-back, defensive organisation | +0.176 | 0.152 to 0.202 |
| Full-back, defensive organisation | +0.116 | 0.098 to 0.138 |
| Full-back, defensive transition | +0.200 | 0.131 to 0.267 |
| Central / attacking midfielder, defensive transition | +0.153 | 0.095 to 0.209 |

Excluding moving frames that fall inside rests, 6 of 24 cells qualify (descriptive).

### 7.2 Hypothesis H5: refuted

**H5 asked whether players move to where the rest value is highest.** It is **refuted** (frozen, never edited). The choice model's coefficient on value is negative in attacking organisation (-0.446, interval -0.487 to -0.406) and defensive organisation (-0.376, interval -0.410 to -0.342), and positive in transitions (+1.174 and +1.427). The value-plus-energy model is below an "inertia only" baseline in all four moments. Without a positive coefficient there is no cost of opportunity in those moments, so the original classification does not exist there.

**The revision (exploratory).** After the refutation, value was redefined as threat-weighted controlled space (section 3.3). The new test, H5b, asks whether this value helps predict choices beyond energy plus inertia. It was fixed after seeing two matches, so it is post-hoc, with a weaker comparator. It is evaluated on the 18 matches not used for tuning, leaving one match out at a time.

Gain in out-of-sample log-likelihood per decision instant (nats), value over energy plus inertia, adopted model:

| Moment | n instants | h = 1 s | h = 3 s |
|---|---|---|---|
| Attacking organisation | 62,950 | +0.0126 [0.0112; 0.0140] | +0.0265 [0.0242; 0.0289] |
| Defensive organisation | 76,479 | +0.0142 [0.0126; 0.0158] | +0.0311 [0.0283; 0.0342] |
| Attacking transition | 6,726 | +0.0397 [0.0313; 0.0483] | +0.0658 [0.0552; 0.0760] |
| Defensive transition | 7,721 | +0.0327 [0.0250; 0.0401] | +0.0893 [0.0740; 0.1053] |

Gains are positive in every moment and horizon, also over a threat-only placebo, but **small** and exploratory. In defensive organisation, the direction of an observed sprint ranks among the model's top 2 sprint options in 56% (h = 1 s) and 52% (h = 3 s) of cases (2 of 8 directions would be 25% by chance).

### 7.3 Verdicts (adopted model)

- 37,403 rests enter the model; 24,970 have a verdict. 5,525 are *reposition* (22.1%).
- By moment of the peak: attacking organisation 22.5%, defensive organisation 22.2%, attacking transition 19.9%, defensive transition 16.3%.
- **12,433 rests (33.2%) have no verdict.** A verdict needs two consecutive valid instants and a fully observed real path; the missing ones are largely linked to poor detection (also short rests and rests that cross moments), so this is not random. Section 7.4 corrects part of it with weights.

### 7.4 Pillar 1: position x moment (hypothesis H2: supported)

**Population.** 19,770 rests in the main sample (detected, off the ball, reliable context), 14,549 with a verdict, 253 outfield players.

**Method.** The measure is the share *well positioned*, weighted by inverse probability of having a verdict (verdicts are missing non-randomly) and standardised for context, with bootstrap intervals by match.

**Test.** For each moment, a statistic of position differences is compared with 2,000 permutations of the position labels within match and team, plus a planned contrast per moment, with Holm correction.

| Moment | Global p (Holm) | Planned contrast | Difference [95% interval] | p (Holm) |
|---|---|---|---|---|
| Attacking organisation | 0.0020 | Defensive midfielder minus the others | +0.193 [0.132; 0.233] | 0.0020 |
| Defensive organisation | 0.0020 | Centre-forward minus the others | +0.193 [0.170; 0.215] | 0.0020 |
| Attacking transition | 0.0020 | Defenders (centre-backs, full-backs) minus forwards (wingers, centre-forwards) | +0.261 [0.199; 0.370] | 0.0020 |
| Defensive transition | 0.0020 | Defenders minus forwards | -0.125 [-0.258; -0.038] | 0.0050 |

**Verdict: supported.** A version that treats each player as the unit (swapping labels between players of a team) agrees in all four moments.

Share *well positioned*, by position and moment (main analysis):

| Position | Att. organisation | Def. organisation | Att. transition | Def. transition |
|---|---|---|---|---|
| Centre-back | 0.979 | 0.744 | 0.982 | 0.754 |
| Full-back | 0.750 | 0.550 | 0.845 | 0.605 |
| Defensive midfielder | 0.931 | 0.814 | 1.000 | 0.842 |
| Central / attacking midfielder | 0.841 | 0.840 | 0.834 | 0.843 |
| Winger | 0.548 | 0.748 | 0.608 | 0.783 |
| Centre-forward | 0.573 | 0.933 | 0.689 | 0.925 |

**Reading.** In attack, centre-backs and defensive midfielders are rarely judged to have had a better place, while wingers and centre-forwards are judged so far more often. In defence, centre-forwards are the best-resting group and full-backs the least often well positioned, in both defensive moments. These are descriptions; the reasons were not tested.

**Coherence with the league.** Using season aggregates, the order of positions by high-speed running per 90 minutes is exactly the reverse of the order by well-positioned share in attacking organisation (six points, no p-value).

**Defensive comparisons.** They are reported with and without INCONCLUSIVE rests. Cells move by at most about 1.1 points (largest: full-backs in defensive organisation, 55.0% to 56.2%).

**Robustness on the earlier model.** As the adoption rule requires, the same analysis on the earlier configuration also gives H2 supported in all four moments (Holm p = 0.0020 in each). The overall share of rests judged *reposition* is 21.9% there against 22.1% in the adopted model.

**Limits.**

- At 80% power the smallest detectable difference exceeds 15 pp for defensive midfielders in organisation and for most transition cells: those are indicative.
- The permutation test rejects more often than 5% when there is no effect (up to 15% in simulations), so its p-values are optimistic. The player-level version addresses this and agrees.
- The ranking of positions in defensive transition is **not stable** across variants (rank correlation down to 0.14 without rests that cross moments). It is stable in the other three moments (at least 0.8).
- Exposure was changed after the first run to count only detected frames; the verdict is the same under both rules.
- A third of the rests that start in the four moments (14,608) never enter the model because the player was too poorly detected. Rates per 30 minutes are therefore lower bounds.

### 7.5 Pillar 2: individual profile with shrinkage

**Descriptive; no tests.** 70 players qualify (at least 3 matches and 60 verdicts). Raw shares from few rests are noisy, so each share is shrunk towards its position average by a beta-binomial model on raw counts. Rates per 30 minutes use gamma-Poisson shrinkage.

Where the data show no between-player variation beyond position, all players of a position receive the position mean (flat prior). Examples:

- Full-backs in attacking organisation: raw 0.44 to 0.83, shrunk 0.62 to 0.77.
- Wingers in attacking organisation: flat prior, 0.57 for all ten.

It is meant as a second opinion for scouting and load management, not as a ranking.

### 7.6 Pillar 3: team style

**Descriptive; no tests.** Per team and moment: raw, shrunk and mix-standardised shares. 5 of 13 teams have fewer than 3 matches and are marked "short sample". Among teams with at least 3 matches, in defensive organisation the mix-standardised share runs from 0.688 (Western United) to 0.821 (Brisbane Roar). The intervals of these two teams do not overlap, but with 3 to 4 matches per team this stays descriptive.

### 7.7 Rest value against outcomes (H3, H4, placebos, one diagnostic)

Unit: a rest with a rest value, off the ball, in one of the four moments (20 matches). Outcome: in the 10 s after the rest, the highest xT of the ball while the own team has possession (attack), or the same for the opponent (defence).

| Hypothesis | Rule | Result |
|---|---|---|
| H3: high rest value protects the team | Confirmed if at least 2 evaluable moments count | **Partial** |
| H4: a very low rest value (bottom decile) hurts | Confirmed if the outcome is worse in at least 2 evaluable moments | **Partial** |

- **Attacking organisation (the only moment that counts).** High minus low rest value: +0.0073 xT (95% interval 0.0056 to 0.0091), monotone, and the pre-rest placebo is null. The bottom decile is worse than the middle tercile (-0.0047, interval -0.0065 to -0.0028).
- **Transitions.** Intervals include zero.
- **Defensive organisation.** Not evaluable: the outcome *before* the rest already differs by rest value (placebo not null, +0.0132). Reported but does not count.

Placebos:

- **Temporal placebo.** The rest value from 60 s or more earlier also predicts the outcome slightly in attacking organisation (+0.0027, interval 0.0007 to 0.0047).
- **Teammate placebo.** Never confirms specificity (a teammate's rest value does about as well).

The link between rest value and outcomes is therefore **not specific** to the player's own rest.

**Diagnostic T4** (not a hypothesis): after a low "zone cover" score in defensive transition, do teammates sprint in more often? Result: null (difference +0.011, two-sided p = 0.584; 810 rests in 260 plays).

### 7.8 Block P: 3D body pose (two matches, no detectable effect)

**What was done.** Pose files (25 fps, 3D body keypoints) were loaded for two matches, 1925299 and 1996435 (four teams, only detected players, so rests near the camera). The block is calibration and description only: nothing generalises beyond these matches. The rules were fixed before the numbers were computed and none was changed afterwards.

**Technical note.** In each match, 47 frames with no match period (before kick-off and at half-time, with no players and no ball) are discarded; none of them contains players.

**Alignment (pass).** The median distance between pose and tracking positions is 0.197 m and 0.170 m (limit 0.5 m), so the block continued.

**P2: body orientation against "facing the ball".** On 195,385 resting frames, the median angular error of the torso direction against the direction to the ball is **30.69 degrees** (49% of frames within 30 degrees). That is 0.69 degrees above the 30-degree cut, a short margin, so the pre-registered rule moved on to a circular model that mixes the directions to the ball, to the goal and of the velocity. Fitted on one match and tested on the other, it gives **19.7 and 21.0 degrees**, below the 30-degree limit, so it is accepted. It was **not** wired into the rest value: that would need a new pre-registered rule and a rerun, so the "facing the ball" factor stays at weight 0.

**P3: does the 6 km/h threshold separate walking from running?** A flight phase is a window of 0.4 s in which the ankles rise above the player's 5th-percentile height plus 3 cm. Of 129,936 windows (58 players), **96% have flight even at 0 to 0.5 km/h**. The speed at which half of the windows show flight is -43.07 km/h (95% interval -62.90 to -31.66, bootstrap over players), which is impossible and outside the 5 to 7 km/h band. The cause is the real noise in the ankle height (it varies 0.10 to 0.45 m while walking slowly): the flight definition does not discriminate. The test is therefore **not informative**, and it gives no basis to change the threshold. **The rest threshold stays at 6 km/h.** Redefining flight after seeing this outcome would need a new pre-registered rule before recomputing, so it is left as future work.

**P4: standing against walking.** The share of 1 s windows with no step is 0.002 and the mean is about 4.5 steps per second, which is implausible (same ankle noise). **Not usable.**

**P5 (H7, descriptive): head rotation.** 6,189 rests have the head observed for at least 2 s; the median rate of head rotations above 45 degrees is 0 per 10 s. Spearman correlation of the rate with rest value: -0.008 (95% interval -0.050 to 0.033; n = 3,311). With the *reposition* class: +0.044 (interval 0.000 to 0.086; n = 2,991). **No detectable effect**; the rate uses the rest's own time and rest value is that of the same rest, so no conclusion is drawn.

## 8. Limitations

- **Defensive reading.** Spatial and indicative; the adopted defensive model failed one pre-registered rule by 1.7 cm.
- **Broadcast tracking.** 39.3% of positions are extrapolated, and a third of rests have no verdict, not at random.
- **V is not a goal probability.** The xT surface, physical profiles and rest-value reference were built on the same 20 matches, so those parts have no out-of-sample control.
- **Teammates do not react to the ghost**, so suggestions are one-sided readings.
- **Small samples** in transitions; 20 matches from one league and season.
- **Pose is not informative for the threshold.** The 6 km/h rest threshold was not validated with body data: the only pose test of it was degenerate (section 7.8). The pose block covers two matches only.
- **Classification depends on its definition** (kappa = 0.61 between two cost definitions).
- **Other providers.** The package assumes 10 Hz tracking and SkillCorner role names; other providers are only partly supported.

## 9. Reproducibility

- Install with `pip install -e ".[plot]"`. The README quickstart reruns the method on one match with the shipped defaults.
- Tests: `pytest -m "not data"` (all synthetic tests pass). Seeds are fixed; each report records its commit (a "dirty" one, section 4) and software versions.
- Study order: `process_data.py`, `build_player_profile.py`, `fit_pass_model.py`, `fit_loss_model.py`, `compute_rest_value.py`, `run_d27.py --stages prep --all-matches`, `run_d34.py --all-matches`, `run_phase4.py --model d34`, `run_phase5a.py`. In file names, `d27` labels the earlier configuration and `d34` the adopted one. Limitation: reproducing the adoption gates from scratch also requires running the earlier configuration, because the gates compare against it.
- Results: the pre-registered rules and their outcomes are summarised in this report (section 4 and sections 5 to 7).

## 10. Not done and future work

- **New definition of ankle flight (pose).** The pose block was run (section 7.8) but its flight definition was degenerate. A new definition, fixed in writing before recomputing, and the use of the validated circular orientation model in the rest value are left as future work.
- **Blind coach evaluation (H6).** Not carried out; no agreement figures exist.
- **Robustness sweeps** (rest threshold between 5 and 7 km/h, parameter variation) were not run in this submission.
- **Future work:** more matches and providers.

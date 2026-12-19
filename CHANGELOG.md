# Changelog

All notable changes to the `football-active-rest` package are listed here. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning: [Semantic Versioning](https://semver.org/). This file only says what changed; the method and the results are described in the
README and in `docs/report/final_report.md`.

## [1.0.0]

First complete release of the study.

### Added
- Rest by position x game moment, individual player profiles (with shrinkage) and team style, as the three practical pillars of the analysis.
- Validation of the value model (H1) against three placebos, plus an end-to-end check of the pipeline on a second provider.
- 3D pose block on two matches, to test whether body orientation adds information to the rest reading.
- Pre-calibrated defaults shipped inside the package (`data/defaults.json`), so the method runs without re-fitting.
- `Settings` with the method's parameters (rest threshold, minimum duration, horizon, seed, root), saved to and loaded from JSON, with type and range checks;
  the project root comes from `FAR_ROOT`, from a `pyproject.toml` search or from the current folder.
- Command line `python -m football_active_rest` (`reproduce`, `version`, `settings show`): steps are skipped when their outputs are newer
  than their inputs, with `--force`, `--dry-run` and `--quick`; partial runs never overwrite the 20-match tables unless `--allow-partial` is given.
- `io.capabilities`: capability matrix per kloppy provider and `capabilities(dataset)`, tested with synthetic datasets and the kloppy EPTS fixture.
- Clip and figure generation (PNG and GIF) with one palette per GIF, a full-pitch mini-map and an INCONCLUSIVE label when the verdict is doubtful.
- `Makefile` (install, tests, reproduction, lint, type checks) and this changelog.
- Final report and 60-second pitch in `docs/report/`.

### Known limitations
- With kloppy data from another provider the pipeline assumes 10 Hz (Metrica runs at 25 Hz), `add_kinematics` fails on text player ids and
  `add_position_group` fails on unknown roles (`UNK`, `CM`, `CAM`, ...). This is documented and covered by tests (one of them marked `xfail`).

## [0.3.0]

Opportunity cost with causal replanning.

### Added
- Threat-weighted controlled-space value, with causal replanning at 0.3 s, two readings of a rest ("reposition" and "run that was worth more")
  and an INCONCLUSIVE label when the verdict is doubtful.
- Attack: static offside line built from the projected defenders. Defence: the offside opponent does not count, and only suggestions that do not
  drop the defensive line are made. Several alternative defensive values were tried and closed without adoption.
- Recomputation on the 20 matches and five final clips; the confirmatory test on 18 matches passes in an exploratory way.

### Changed
- Speeds use only the past: the centred filter sees 0.5 s of the future and was left out of the value.

## [0.2.0]

Opportunity cost and validation.

### Added
- Metabolic power (di Prampero/Osgnach), a 25-action simulator per player, a choice model and rest classes.
- Pre-registered rules for the validity gate; 20 matches (previously 10), two data batches, `MANIFEST.json` with SHA-256, loss probability
  by default equal to the model mean, quantile z-scores, standardised families, offside and attack radii fixed.
- Rest value: 30 factors in attack and defence families, pass and loss models, xT surface, visual examples.

### Changed
- The validity gate passes in attack and goes the opposite way in defence (round 1).
- The first opportunity-cost hypothesis was refuted (the coefficient is not positive in offensive and defensive organisation); the result is kept as reported.
- Factor B1 suspended.

## [0.1.0]

First milestone of the study, with no PyPI release.

### Added
- Package `football_active_rest` (`src/` layout), download with verification, SkillCorner to Parquet conversion with normalised orientation
  (home always attacks towards +x), `from_kloppy` adapter and tests on a synthetic match.
- Pre-processing: segmentation, Savitzky-Golay smoothing (window 11, degree 2), confidence `conf = exp(-dt/tau)` with calibrated tau = 8.7 s, game
  moments (organisation and transitions, no set pieces) and rest = speed <= 6 km/h for >= 3 s.

### Fixed
- External audit fixes: chaotic duels without a moment, confidence, camera blackouts; clock aligned between matches in the exploratory analysis.

# Changelog

## 2026.12.21

This release is a major revision. Files saved by the July and August 2026
releases are incompatible with this version. Reprocess raw sessions with this
release.

### Changed

- The ERPA package license changed to the GNU General Public License version 3.0
  (GPL-3.0).
- Each session requires one trial file in a fixed schema. `load_behavior_csv`
  validates the file without modifying it. See `docs/input_formats.md`.
- Video alignment takes an explicit `sync_time_s`, the behavior-clock time to
  which `frame0_time` refers. This release removes `trial_offset`.
- `RigConfig` requires explicit body points. Specify `posterior_nodes` and
  `heading_node` from your pose model. This release removes `DEFAULT_CONFIG`.
- Trial numbers appear in `trial`, and the identity columns are `animal`,
  `animal_id`, `session`, and `session_id`.
- Scalar measures use short names. Deviation measures are positive toward
  the chosen port. `erpa/MEASUREMENTS.md` defines each measure.
- Functional data analysis (FDA) comparisons accept any categorical column
  through `groupby`.
- This release includes major revisions to the README, the guides in `docs/`,
  and the measurement dictionary for readers new to the package. Every Python
  example in these documents runs on the MW02 session.
- The `fda` extra requires only fdasrsf.

### Added

- `erpa.preprocessing`: `process_session` measures the ports, screens tracking
  quality, and writes the trial and frame-by-frame tables for one session.
  `merge_processed_sessions` pools sessions while preserving each session's
  ports and pixel scale.
- Clock-drift estimation with `estimate_frame_rate` and `estimate_clock_drift`.
- The `erpa_dynamics` package: frame-by-frame measures, reversal counts, and
  movement motif searches with LAMA and STUMPY, including surrogate tests.
- `erpa.trajectory_analysis`: 16 path measures and elastic shape analysis.
  Movement phenotype classification remains in development for a future release.
- Optional tools in `erpa.extras`: the Viewer, the trajectory browser, the
  angle explorer, and the outlier screen.
- A NumPy-style docstring with units and a runnable example for every public
  function.
- The MW02 example session in `data/`.
- User guides in `docs/`.

### Removed

- `erpa.extras.stats` and its permutation tests.
- `erpa.extras.clustering.fda_clustering`.
- `erpa.fda.dataset` and `erpa.fda.functional`, with the `storage` extra.
- Shapelet classification in `erpa.extras.tsc`. MultiRocket remains.
- The `all` extra.
- The `representation` argument of `plot_erpa_trial` and the
  `--representation` option of `erpa-plot-trial`. A session has one table of
  frame-by-frame signals.

### Fixed

- `.gitignore` preserves the processed MW02 files in `data/` and figures in
  `docs/` so that they are included in the repository.

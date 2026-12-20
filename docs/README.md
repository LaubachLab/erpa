# ERPA Technical Guides

These guides explain every step of Event-Related Pose Analysis (ERPA). They cover aligning behavioral timestamps with video tracking and quantifying single-trial kinematics, curve timing, and repeating multi-signal motifs.

Read the root [README](../README.md) first for installation instructions and a quick start on the included `MW02` session. If you are new to ERPA, start with these three documents in order:

1. **Visualizing orientation:** [Angle guide](../erpa/extras/angle_explorer/README.md) illustrates head direction, path direction, and head-path alignment.
2. **Building analysis tables:** [Preprocessing](preprocessing.md) explains how to turn raw pose and trial files into quality-checked tables.
3. **Looking up trial metrics:** [Measurement dictionary](../erpa/MEASUREMENTS.md) defines the time window, coordinate reference, and physical unit of every per-trial measure.

## Raw Data, Clock Alignment, and Session Tables

| Guide | Behavioral and Technical Scope |
|---|---|
| [Input formats](input_formats.md) | Formatting and validating per-session behavioral trial CSV files, including tasks without a stimulus-sampling hold. |
| [Preprocessing](preprocessing.md) | Running `process_session`, filtering trials by tracking quality, saving the five session outputs, and pooling multiple recordings with `merge_processed_sessions`. |
| [Frame rate and alignment](frame_rate_and_alignment.md) | Synchronizing the behavioral controller clock to video frames, estimating linear clock drift in parts per million (`ppm`), and applying drift corrections. |
| [Identities](identities.md) | Tracking unique trials across pooled animals and sessions with `animal_id`, `session_id`, and `trial`. |

## Kinematic Signals and Coordinate Frames

| Guide | Behavioral and Technical Scope |
|---|---|
| [Measurement dictionary](../erpa/MEASUREMENTS.md) | Reference table for all 44 standard per-trial scalar measures and `lin_vel_lag`, including windows and units (`s`, `cm/s`, radians (`rad`), `rad/s`, and `port spacings`). |
| [Head and path angles](angles.md) | The `axis`, `chosen`, `target`, and port-bearing coordinate frames, frame-by-frame angular columns, center-entry (`_init`) snapshots, and gap-safe Gaussian smoothing. |
| [The eight movement signals](../erpa_dynamics/analysis/MOVEMENT_MEASURES.md) | Continuous cosine, sine, alignment, turning-rate, and speed time series used for motif discovery under `"chosen_axis"` and `"chosen_port"` references. |
| [Angle guide](../erpa/extras/angle_explorer/README.md) | Illustrated geometric primer on trigonometric angle representations and the interactive `erpa-angle-explorer` tool. |

## Trial-Level and Time-Series Analyses

| Guide | Behavioral and Technical Scope |
|---|---|
| [Trajectory analysis](trajectory_analysis.md) | Quantifying decision paths from center entry to choice entry with 16 geometric and progress metrics and arc-length elastic shape analysis. |
| [Functional data analysis](fda.md) | Separating movement timing from amplitude via curve registration, summarizing curve variation with functional principal component analysis (fPCA), and comparing trial groups. |
| [Movement motifs](movement_motifs.md) | Discovering repeating sub-trial multi-signal patterns across trials with LAMA and STUMPY, and testing statistical significance against surrogate recordings. |

## Visualization and Interactive Inspection

| Guide | Behavioral and Technical Scope |
|---|---|
| [Trial plots](trial_plots.md) | Generating publication-ready single-trial trajectory and time-series figures from Python with `plot_erpa_trial` or from the command line with `erpa-plot-trial`. |
| [Show motif signals in the Viewer](../erpa_dynamics/analysis/PACKED_TO_VIEWER.md) | Exporting packed motif-search trials back into session files that open in the interactive ERPA Viewer. |
| [Optional tools](../erpa/extras/README.md) | Launching the interactive Viewer (`erpa-viewer`), extremes browser (`erpa-extremes-viewer`), angle explorer, and example classification or clustering workflows in `erpa.extras`. |
| [Outlier review](../erpa/extras/OUTLIER_SCREEN.md) | Ranking unusual trials within each animal for visual inspection while retaining all data. |
| [Plotting colors](../erpa/plotting/COLORS.md) | Colorblind-safe Okabe-Ito palette definitions used across ERPA figures and viewers. |

## Verification

| Guide | Behavioral and Technical Scope |
|---|---|
| [Validation](validation.md) | Running the `pytest` suite, reviewing synthetic ground-truth checks, and understanding untested boundaries. |

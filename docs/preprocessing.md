# Preprocessing: From Raw Pose and Event Logs to Analysis Tables

`process_session` executes the complete single-session pipeline in one call. Every output file therefore describes the exact same cohort of retained trials in consistent physical units (cm, cm/s, s, rad, rad/s, and port spacings). `merge_processed_sessions` then pools processed sessions across days and animals while preserving each recording's camera geometry and pixel calibration.

For trial-file formatting rules, read [Input formats](input_formats.md) first.

## Main module: `process_session`

1. **Load and validate inputs:** Reads the SLEAP `.analysis.h5` file and validates the behavioral trial CSV while preserving original trial numbers.
2. **Calibrate arena geometry:** Measures or loads pixel coordinates (`x_px`, `y_px`) for the center, left, and right ports, then derives the cm/px scale factor from the physical port spacing (`port_spacing_cm`) in `RigConfig`.
3. **Align clocks:** Maps center entry, center exit, choice entry, and optional reward entry from behavioral controller seconds onto video frames using `sync_time_s`, `frame0_time`, and `drift_ppm`.
4. **Screen decision-window tracking quality:** Audits the raw, uninterpolated SLEAP coordinates from center entry through choice entry and excludes trials with excessive dropouts.
5. **Compute per-trial and frame-by-frame kinematics:** Assembles the trial-summary table (`scalars`), the frame-by-frame time-series table (`continuous`), and the path-metric diagnostic log (`trajectory_qc`).

## Processing a Single Session

```python
from erpa.core.config import RigConfig
from erpa.core.ports import read_saved_port_geometry
from erpa.preprocessing import process_session

rig_config = RigConfig(
    posterior_nodes=("leftear", "rightear"),
    centroid_nodes=("leftear", "rightear"),
    heading_node=None,
    framerate=25.0022,      # effective video rate in Hz (nominal camera rate is 25.0 Hz)
    port_spacing_cm=4.0,    # center-to-choice port spacing in cm
)

saved_ports = read_saved_port_geometry(
    "data/MW02_2026-03-18_Ports.json",
    "data/MW02_2026-03-18_Port_Centers.csv",
)

processed = process_session(
    "data/MW02_2026-03-18_Pose.h5",
    "data/MW02_2026-03-18_Trials.csv",
    animal_id="MW02",
    session_id="2026-03-18",
    frame0_time=4.0,        # video timestamp in s of the reference center entry
    sync_time_s=5.984,      # behavior-clock timestamp in s of that same event
    config=rig_config,
    ports_record=saved_ports[("MW02", "2026-03-18")],
)
written_files = processed.save("processed")
```

Here, `framerate=25.0022` Hz applies the clock-drift calibration for `MW02`, a 25.0 Hz camera recording; see [Frame rate and alignment](frame_rate_and_alignment.md) for passing `drift_ppm` directly instead. The reference files in `data/` were additionally processed with `RigConfig(..., pre_s=2.0, post_s=2.0)`, `add_fda=True`, and 35 user-excluded trials (`exclude_trials`). Running the minimal call above retains 333 of 334 trials and drops only trial `199` for pose dropouts.

Provide port coordinates through exactly one of two routes:

- **Pre-measured port files (`ports_record`):** Load saved port coordinates with `read_saved_port_geometry`, as shown above. You can batch-extract port coordinates across sessions beforehand with `extract_port_geometry` or `notebooks/Preparation/0_ports_from_h5.ipynb`.
- **Landmark SLEAP file (`port_reference_h5` and `port_nodes`):** Pass a SLEAP `.analysis.h5` file that tracks static port corners or centers in the same camera view, along with a `port_nodes` dictionary mapping `"center"`, `"choice_L"`, and `"choice_R"` to their SLEAP node names.

`process_session` returns a `ProcessedSession` object with four attributes:

| Attribute | Data Structure & Contents |
|---|---|
| `processed.scalars` | `pandas.DataFrame` with one row per retained trial, containing identity columns, behavioral CSV columns, and 44 standard trial measures (45 when `add_fda=True`). |
| `processed.continuous` | `pandas.DataFrame` with one row per video frame inside each retained trial's extraction window, containing pixel positions, calibrated speed (cm/s), choice-axis progress (port spacings), head and path angles (rad), and turning rates (rad/s). |
| `processed.trajectory_qc` | `pandas.DataFrame` with one row per retained trial and path metric, recording `"ok"` or `"undefined"` and the exact failure reason when a path metric cannot be evaluated. |
| `processed.session` | Dictionary containing retained trial records, whole-session kinematic arrays, port coordinates (px), `pixel_to_cm` calibration, `PoseQC` tables, source file paths, and `processing_config`. |

## Trial Quality Control and Retention Rules

When ERPA loads a full session to compute continuous velocities, it linearly interpolates across brief SLEAP dropouts. Because interpolated ramps look indistinguishable from real coordinates once filled, `process_session` runs `flag_pose_gaps` directly on the untouched SLEAP `.analysis.h5` file over each trial's decision window from center entry through choice entry, inclusive.

ERPA excludes a trial from the analysis outputs if any of three conditions occurs:

- **Raw tracking fails pose quality control (QC):** Any required body node in `posterior_nodes`, `centroid_nodes`, or `heading_node` (when set) violates the gap, missing-fraction, or boundary rules below.
- **Unmeasurable decision segment:** The trial window falls outside the video bounds or lacks valid geometry between center entry and choice entry (`invalid_decision_segment=True`).
- **Manual exclusion:** You listed the trial number in `exclude_trials`.

Every required body point must satisfy all three pose-QC rules simultaneously across the decision window:

| Tracking Rule | `process_session` Parameter | Default |
|---|---|---|
| Maximum consecutive missing frames allowed in one dropout run | `max_gap` | `2` frames |
| Maximum fraction of missing frames across the decision window | `max_missing_fraction` | `0.20` (20%) |
| Observed tracking required on both the center-entry frame and the choice-entry frame | Always enforced | Required |

You can also pass `min_score` (default `None`) to treat SLEAP point detections below a confidence threshold as missing frames. Choose `max_gap`, `max_missing_fraction`, and `min_score` to match your animal's movement speed, camera frame rate, and arena scale.

`*_PoseQC.csv` logs every behavioral trial, both retained and dropped, recording `keep` (pose-QC pass or fail), `fail_reason`, `excluded_by_user`, `invalid_decision_segment`, and `retained`.

## Saved Session Files

Calling `processed.save("processed")` writes five companion files prefixed with `<animal_id>_<session_id>` or a custom `stem`:

| File Name | Contents |
|---|---|
| `*_Scalars.csv` | Per-trial summary table for retained trials, containing identity columns `animal_id`, `session_id`, `trial`, `trial_uid`, and `idx`, task metadata, and 44 trial measures, comprising `sampling`, `rt`, and 42 kinematic, turning, reversal, and path metrics (45 with `lin_vel_lag`). |
| `*_Continuous.parquet` | Frame-by-frame kinematic time series for retained trials, preserving extraction metadata in Parquet attributes. |
| `*_ERPA.joblib` | Compressed session dictionary required by the interactive Viewer (`erpa-viewer`) and multi-session pooling (`merge_processed_sessions`). |
| `*_PoseQC.csv` | Raw SLEAP tracking audit across every trial in the behavioral CSV. |
| `*_TrajectoryQC.csv` | Per-trial calculation status (`ok` or `undefined`) for each of the 16 path metrics. |

See the [Measurement dictionary](../erpa/MEASUREMENTS.md) for every scalar column and [Trajectory analysis](trajectory_analysis.md) for the 16 path metrics.

By default (`overwrite=False`), `save` refuses to overwrite existing files so earlier processing runs remain intact. Write each run to a fresh directory, or pass `overwrite=True` when adding or updating a session inside a shared folder. Files belonging to other sessions in that folder remain untouched.

## Preprocessing Options

| Parameter | Behavioral & Signal Effect | Default |
|---|---|---|
| `drift_ppm` | Linear clock-rate correction between behavior and video clocks in parts per million (ppm). See [Frame rate and alignment](frame_rate_and_alignment.md). | `0.0` |
| `continuous_config` | `ContinuousMeasureConfig` setting extraction padding, Gaussian smoothing width, and linear units. When `None`, `process_session` uses `ContinuousMeasureConfig.display(smooth_sigma_s=0.025, linear_unit="cm")` (`pre_s=0.5` s before center entry and `post_s=1.0` s after choice entry). Calling `ContinuousMeasureConfig()` directly defaults to `linear_unit=None` (px/s), so pass `linear_unit="cm"` explicitly when supplying a custom instance. | 0.5 s pre, 1.0 s post, 0.025 s sigma, `"cm"` |
| `continuous_measures` | Column profile saved in `*_Continuous.parquet`: `"standard"` (39 kinematic signals plus metadata), `"all"` (all 100 signals), another named profile in `erpa_dynamics.schema.MEASURE_PROFILES`, or a sequence of column names. | `"standard"` |
| `reversal_config` | `ReversalConfig` specifying dead-band thresholds for counting choice-axis, heading, and radial direction reversals. | `ReversalConfig()` |
| `exclude_trials` | Sequence of integer `trial` numbers to exclude manually. | `()` |
| `add_fda` | Appends `lin_vel_lag`, measuring whether each trial's speed curve runs early or late relative to the session template (`fda_n_points=30` samples per curve). Uses `fdasrsf` when installed, or a built-in NumPy dynamic-programming solver otherwise. Because `lin_vel_lag` is measured relative to the fitted cohort's mean curve, adding or removing trials shifts every trial's value slightly. | `False` |
| `fda_where` | Dictionary filtering which trials enter the speed-registration fit when `add_fda=True` (e.g., `{"trial_type": 1}`). Excluded trials retain all other measures and receive `NaN` for `lin_vel_lag`. | `None` (all retained trials) |
| `trajectory_metrics` | Sequence of path-geometry metrics to compute (`SCALAR_METRICS` by default, or `()` to skip path metrics). | All 16 standard path metrics |
| `trajectory_resample_hz` | Block-averages raw trajectory frames down to a common sampling rate (Hz) before summing step-by-step path lengths and backtracking. Set to `25.0` for video recorded above 40 Hz. | `None` |
| `has_sampling` | Set to `False` when the behavioral task has no center-port hold interval. | `True` |

## Pooling Multiple Sessions and Animals

```python
from pathlib import Path
import tempfile
from erpa.preprocessing import merge_processed_sessions, select_session

# Point to a folder of processed *_ERPA.joblib files (here using data/ as an example):
session_joblib_paths = sorted(Path("data").glob("*_ERPA.joblib"))
pooled_dir = Path(tempfile.mkdtemp()) / "pooled"

pooled_output = merge_processed_sessions(
    session_joblib_paths,
    output_dir=pooled_dir,
    stem="AllAnimals",
)

pooled_scalars_df = pooled_output["scalars"]          # combined per-trial table
pooled_continuous_df = pooled_output["continuous"]    # combined frame-by-frame table

# Retrieve one individual session's port layout and calibration back from the pool:
mw02_session = select_session(pooled_output["session"], animal_id="MW02", session_id="2026-03-18")
mw02_ports_px = mw02_session["ports"]                 # dict of port (x_px, y_px) arrays
```

Each `*_ERPA.joblib` input must reside in the same folder as its matching `*_Scalars.csv` and `*_Continuous.parquet` companions. `merge_processed_sessions` verifies trial-identity consistency and frame-by-frame coverage against each session's saved `processing_config`. It then writes `AllAnimals_ERPA.joblib`, `AllAnimals_Scalars.csv`, and `AllAnimals_Continuous.parquet`.

Because camera mounting height and port pixel coordinates vary from session to session, the pooled record stores individual session dictionaries under `pooled_output["session"]["sessions"]` rather than a single shared port layout. Extract a single session with `select_session` whenever a downstream function or viewer expects one arena's port coordinates. In pooled tables, `trial` numbers repeat across sessions, so always group or merge on `["animal_id", "session_id", "trial"]` or `trial_uid`. Load `.joblib` files only from trusted sources because Python's `joblib` deserialization can execute arbitrary embedded code.

## Extracting Arc-Length Normalized Movement Paths

`process_session` omits resampled path files by default because some analyses require native-frame trajectories whereas shape analyses require equal-distance steps. Reconstruct task-frame paths from any single or pooled session with `trajectory_paths` and `resample_paths`:

```python
import joblib
import pandas as pd
from erpa.preprocessing import trajectory_paths
from erpa.trajectory_analysis import resample_paths

saved_session = joblib.load("data/MW02_2026-03-18_ERPA.joblib")
scalars_df = pd.read_csv(
    "data/MW02_2026-03-18_Scalars.csv",
    dtype={"animal_id": str, "session_id": str},
)
continuous_df = pd.read_parquet("data/MW02_2026-03-18_Continuous.parquet")

raw_paths_by_trial, port_frames = trajectory_paths(
    saved_session,
    scalars_df,
    continuous_df,
)

trial_keys = list(zip(
    scalars_df["animal_id"],
    scalars_df["session_id"],
    scalars_df["trial"],
))
resampled_paths = resample_paths(
    [raw_paths_by_trial[key] for key in trial_keys],
    n_points=30,
)  # shape: (n_trials, 30, 2) in port spacings
```

`raw_paths_by_trial` maps each `(animal_id, session_id, trial)` tuple to an `(n_frames, 2)` array of unsmoothed centroid positions from center entry through choice entry. Column 0 measures progress along the choice axis (0 at the center port, 1 at the chosen port), and column 1 measures perpendicular cross-track offset. Both columns are scaled in **port spacings** so trajectories from different cameras overlay directly. `resample_paths` places 30 points at uniform steps of distance traveled along each complete path.

## Batch Preparation Notebooks

For multi-animal experiments, the four notebooks in `notebooks/Preparation/` execute four steps in sequence: port landmark extraction in `0_ports_from_h5.ipynb`, batch session preprocessing in `1_process_sessions.ipynb`, multi-session pooling in `2_merge_sessions.ipynb`, and within-animal outlier screening in `3_screen_outliers.ipynb`. See [notebooks/README.md](../notebooks/README.md).

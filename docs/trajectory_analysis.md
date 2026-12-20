# Trajectory Analysis

Choice accuracy and reaction time (`rt`) summarize *what* the animal chose and *how long* it took to make a choice. These measures ignore the spatial path taken by the animal. ERPA's `erpa.trajectory_analysis` module quantifies each trial's 2D trajectory from center-port entry through choice-port entry using per-trial path metrics and whole-path elastic shape alignment:

- **16 per-trial path measures:** Scalar summaries of path length, tortuosity, choice-axis timing, lateral weaving, and backward travel, computed automatically by `process_session`.
- **Elastic shape analysis:** Whole-path geometric comparison that isolates trajectory curvature and shape from movement speed.

Companion plotting helpers are located in `erpa.plotting.trajectory_analysis` and `erpa.plotting`.

## Task-Frame Path Coordinates

Path metrics and elastic shape analysis share one standardized spatial representation of the decision trajectory:

- **Time window:** Runs from the `center_entry` frame through the `choice_entry` frame, inclusive.
- **Unsmoothed coordinates:** Uses raw tracked centroid positions (`x_raw`, `y_raw`) without Gaussian smoothing so sharp turns and brief reversals remain intact.
- **Choice-mirrored axes:** Coordinate 0 measures progress along the choice axis, with 0 at the center port, +1 at the chosen port, and negative values toward the unchosen port. Coordinate 1 measures perpendicular cross-track distance from the choice axis.
- **Port-spacing normalization:** Divides both axes by the projected center-to-chosen-port distance, expressing all lengths in **port spacings** so sessions recorded at different camera magnifications overlay without rescaling.
- **No bridging across tracking gaps:** Sums frame-to-frame steps strictly within contiguous runs of observed frames, skipping `NaN` dropouts.

## The 16 Standard Path Measures

### Path Geometry and Winding

| Measure | Behavioral & Geometric Meaning | Unit |
|---|---|---|
| `decision_path_len` | Total 2D distance $L$ traveled from center entry to choice entry, summed over adjacent tracked frames. | `port spacings` |
| `decision_excess_path_len` | Extra distance traveled beyond a straight line ($L - D$, where $D$ is the start-to-end straight-line chord; 0 for a straight path). | `port spacings` |
| `straightness` | Ratio of straight-line displacement to total path length ($D / L$; 1 for a straight line, decreasing toward 0 as the path winds). | `dimensionless` |
| `sinuosity` | Winding intensity per unit distance on a constant-step rediscretized path (0.15 port spacings per step), following Benhamou (2004). | `port spacings^-0.5` |
| `chord_bow_signed` | Maximum signed perpendicular arc away from the start-to-end straight line (`+` bowing toward the port wall, `-` bowing out into the open arena). | `port spacings` |
| `mean_sin_turn_rd` | Mean sine of turning angles along the 0.15-port-spacing rediscretized path (near 0 when left and right turns balance). | `dimensionless` |
| `pathdir_std_filt` | Circular standard deviation of frame-to-frame movement directions across steps faster than 0.375 port spacings/s, requiring at least 5 fast steps. | `rad` |

### Progress Along the Choice Axis

| Measure | Behavioral & Geometric Meaning | Unit |
|---|---|---|
| `choice_t50` | Fraction of decision-window time elapsed when the animal first reaches 50% of its net choice-axis progress. | `fraction of window` |
| `choice_skew` | Skewness of choice-axis positions across frames (`+` when the animal lingers near center and commits late; `-` when it approaches the chosen port early and lingers before entry). | `dimensionless` |
| `choice_oversamp_eta_norm` | Choice-axis monotonicity index, $\eta = \text{span}(u) / \sum |\Delta u|$. Equals 1 when the animal never steps backward away from the chosen port, and drops toward 0 with repeated backtracking. | `dimensionless` |
| `xtrack_mean_crossings` | Number of times the trajectory crosses its own trial-mean cross-track position, counting side-to-side oscillations. | `count` |

### Trial Phases and Backtracking

| Measure | Behavioral & Geometric Meaning | Unit |
|---|---|---|
| `pre_leave_time_s` | Time elapsed from center entry until the animal first crosses 0.25 port spacings toward the chosen port. | `s` |
| `slow_frac` | Proportion of valid frame-to-frame steps slower than 1.0 port spacing/s. | `proportion of steps` |
| `post_straight` | Straightness ($D / L$) of the remaining path after the animal first exits the 0.25-port-spacing center zone. | `dimensionless` |
| `active_unchosen` | Deepest excursion past the starting position toward the unchosen port ($\max(0, u_0 - \min u)$; 0 if the animal never moves past its start toward the unchosen side). | `port spacings` |
| `neg_dx` | Total backward distance traveled away from the chosen port along the choice axis ($\sum \max(-\Delta u, 0)$). | `port spacings` |

Straightness, rediscretized turning, and sinuosity follow standard animal-movement formulations:

- Batschelet, E. (1981). *Circular Statistics in Biology*. Academic Press.
- Benhamou, S. (2004). How to reliably estimate the tortuosity of an animal's path: straightness, sinuosity, or fractal dimension? *Journal of Theoretical Biology*, 229(2), 209–220. `doi:10.1016/j.jtbi.2004.03.016`
- McLean, D. J., & Skowron Volponi, M. A. (2018). trajr: An R package for characterisation of animal trajectories. *Ethology*, 124(6), 440–448. `doi:10.1111/eth.12739`

Inspect the full programmatic catalog from Python with `metric_catalog`:

```python
from erpa.trajectory_analysis import metric_catalog

path_catalog_df = metric_catalog()
print(path_catalog_df[["metric", "unit", "description"]])
```

### Handling Undefined Measures and High Frame Rates

- **Diagnostic logging (`*_TrajectoryQC.csv`):** A metric evaluates to `NaN` when a trajectory segment is too short to support its geometric definition, such as fewer than 5 fast steps for `pathdir_std_filt` or a path too short to place 0.15-port-spacing steps for `sinuosity`. `*_TrajectoryQC.csv` records one row per trial and metric with `status` (`"ok"` or `"undefined"`) and a plain-language `reason`.
- **High-speed camera jitter (> 40 Hz):** Step-summed measures, especially `decision_path_len`, `choice_oversamp_eta_norm`, `neg_dx`, and `slow_frac`, accumulate sub-pixel pose jitter on every frame transition. Expressing coordinates in port spacings removes spatial magnification differences, not frame-count differences. For video recorded faster than ~40 Hz, pass `trajectory_resample_hz=25.0` to `process_session` or `resample_hz=25.0` to `compute_metric_table` to block-average adjacent frames onto a shared 25 Hz time base before summing steps. Compare step-summed metrics across rigs only when they share an effective sampling rate.

### Recomputing Path Measures With Custom Thresholds

Call `trajectory_paths` and `compute_metric_table` on a saved session, passing `keys=("animal_id", "session_id", "trial")` and `animal_col="animal_id"` explicitly to override the function's legacy column defaults:

```python
import joblib
import pandas as pd
from erpa.preprocessing import trajectory_paths
from erpa.trajectory_analysis import compute_metric_table

saved_session = joblib.load("data/MW02_2026-03-18_ERPA.joblib")
scalars_df = pd.read_csv(
    "data/MW02_2026-03-18_Scalars.csv",
    dtype={"animal_id": str, "session_id": str},
)
continuous_df = pd.read_parquet("data/MW02_2026-03-18_Continuous.parquet")

paths_by_trial, _ = trajectory_paths(saved_session, scalars_df, continuous_df)

recomputed_metrics_df, path_qc_df = compute_metric_table(
    scalars_df,
    paths_by_trial,
    keys=("animal_id", "session_id", "trial"),
    animal_col="animal_id",
    fps=25.0,
    center_leave_threshold=0.20,    # custom center-zone radius in port spacings
    return_qc=True,
)
```

## Whole-Path Elastic Shape Analysis

**Elastic shape analysis** compares whole 2D trajectories after resampling each path to equal distance steps and sliding points along the curve using **square-root velocity functions (SRVFs)**, a velocity-based curve representation that measures pure geometric bending regardless of travel speed. `fit_shape_space` finds the **Karcher mean** (the average 2D path shape at the center of the trial distribution), extracts principal shape-variation components such as `shape_pc1` and `shape_pc2`, and computes each trial's angular shape distance (`shape_dist`, in rad) from the mean trajectory.

`fit_shape_space` uses `fdasrsf` (`pip install -e ".[trajectory]"`) when installed and falls back to a built-in NumPy SRVF solver when `rotation=False`. Setting `rotation=True` requires `fdasrsf`.

```python
import joblib
import pandas as pd
from erpa.preprocessing import trajectory_paths
from erpa.trajectory_analysis import fit_shape_space, group_summary, resample_paths

saved_session = joblib.load("data/MW02_2026-03-18_ERPA.joblib")
scalars_df = pd.read_csv(
    "data/MW02_2026-03-18_Scalars.csv",
    dtype={"animal_id": str, "session_id": str},
)
continuous_df = pd.read_parquet("data/MW02_2026-03-18_Continuous.parquet")

paths_by_trial, _ = trajectory_paths(saved_session, scalars_df, continuous_df)
trial_keys = list(zip(scalars_df["animal_id"], scalars_df["session_id"], scalars_df["trial"]))
arc_paths = resample_paths([paths_by_trial[key] for key in trial_keys], n_points=30)

shape_scores_df = fit_shape_space(arc_paths, n_components=3)
print(group_summary(
    scalars_df["trial_type"].astype(str).to_numpy(),
    shape_dist_rad=shape_scores_df["shape_dist"].to_numpy(),
))
```

- **`resample_paths`:** Places 30 equally spaced distance landmarks along each complete finite trajectory, removing instantaneous speed variation.
- **`orient_cross_track_wall_positive` (and `continuous_paths` / `load_animal_paths`):** When pooling sessions filmed from opposite camera orientations, orient the cross-track axis toward the port wall per session (`wall_positive=True`) before calling `fit_shape_space` so arcs into the arena never cancel across cameras.
- **`fit_shape_space`:** Keeps each trajectory's orientation locked to the arena ports by default (`rotation=False`). Pass `reference_mask`, a boolean array marking baseline or control trials, to add `shape_dist_ref`, which measures every trial's shape departure from that reference subset.
- **`group_summary`:** Tabulates trial count, mean, and median of any numeric vector across group labels. For nonparametric hypothesis tests on shape component scores, see [Functional data analysis](fda.md).

## Related Guides

- [Preprocessing](preprocessing.md): How `process_session` calibrates ports and computes the 16 path measures.
- [Functional data analysis](fda.md): Testing shape and curve component scores across experimental conditions.
- [Measurement dictionary](../erpa/MEASUREMENTS.md): Complete table of per-trial windows and physical units.

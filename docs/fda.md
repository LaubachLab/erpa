# Functional Data Analysis of Trial Curves

Single-number summaries such as `peak_lin_vel` collapse an entire movement trajectory into one number. They discard when acceleration occurred and how the trajectory evolved between ports. **Functional data analysis (FDA)** treats an entire resampled trial time series, such as a speed profile or choice-axis position trace, as a single continuous curve. In Event-Related Pose Analysis (ERPA), FDA addresses three experimental goals:

- **Movement timing (curve registration):** Separate how early or late each trial's speed profile unfolds relative to the typical trial.
- **Modes of curve variation (functional principal component analysis, fPCA):** Identify the dominant whole-curve patterns of trial-to-trial variability and quantify how strongly each trial expresses them.
- **Condition comparisons:** Test whether curve-variation or 2D path-shape scores differ systematically across task conditions, outcomes, or trial groups.

Analysis functions are located in `erpa.fda`, and companion visualizations are located in `erpa.plotting`.

## Core Concepts Anchored to Physical Motion

| Term | Physical Meaning on a Behavioral Trial |
|---|---|
| **Curve** | One continuous kinematic trace from one trial (for example, speed in `cm/s`), resampled onto a uniform `0`-to-`1` fraction of elapsed time or distance traveled. |
| **Curve registration** | Stretching and compressing each trial's normalized time axis so features such as peak speed align onto a shared template curve, separating when the animal accelerated from how fast it moved. |
| **Warping function (`gam`) and lag (`lag`)** | The time-stretch map that aligns one trial to the template. Its signed area relative to unwarped time (`lag`) is positive when the movement profile runs late and negative when it runs early. |
| **Functional principal component analysis (fPCA)** | Principal component analysis applied to whole curves or 2D paths rather than scalar columns, extracting orthogonal modes that capture the largest shares of trial-to-trial variance around the mean trajectory. |
| **Component score** | A single number per trial measuring how strongly that trial's curve or path deflects along one principal component. Component signs (`+` versus `-`) are mathematically arbitrary until you inspect `result["modes"]`. |

## Extracting Trial Curves and 2D Paths From a Processed Session

| Function and Module | Extracted Kinematic Signal | Horizontal Grid (`0` to `1` or Equal Arc Steps) |
|---|---|---|
| `movement_curves` (`erpa.spatiotemporal.curves`) | Centroid linear speed (`lin_vel`, in `cm/s`) from `center_exit` to `choice_entry`. | Fraction of elapsed movement time (`0` at center exit, `1` at choice entry). |
| `deviation_curves` (`erpa.spatiotemporal.spatial`) | Choice-axis position (`+` toward chosen port, normalized to port spacing by default) from `center_exit` to `choice_entry`. | Fraction of cumulative path length traveled (`0` to `1`). |
| `decision_frame_paths` (`erpa.fda`) | Two-dimensional (2D) trajectory `(choice_axis, cross_track)` in `px * pix` (`px` by default; `cm` when `pix=session["series"]["pixel_to_cm"]`) across `window` (`("center_exit", "choice_entry")` by default, or `("center_entry", "choice_entry")`). | `n_points` equal steps of 2D arc-length distance traveled. |

By default, all three functions span the **movement window** (`center_exit` to `choice_entry`). Passing `window=("center_entry", "choice_entry")` to `decision_frame_paths` extracts full **decision-window** 2D trajectories matching the epoch of the 16 path metrics in `erpa.trajectory_analysis`.

## Separating Speed Timing From Speed Amplitude (`register_all`)

```python
import joblib
from erpa.fda import register_all
from erpa.spatiotemporal.curves import movement_curves

saved_session = joblib.load("data/MW02_2026-03-18_ERPA.joblib")
norm_time_grid, speed_curves_cm_s, curve_meta_df = movement_curves(
    saved_session["trials"],
    n_points=30,
)
reg_result = register_all(norm_time_grid, speed_curves_cm_s, phase_joint=False)

speed_lag = reg_result["lag"]            # 1D array (n_trials,): + runs late, - runs early
aligned_speeds_cm_s = reg_result["fn"]   # 2D array (n_trials, 30) after time alignment
```

`register_all` aligns curves under the Fisher-Rao square-root velocity metric. It uses `fdasrsf` (`pip install -e ".[fda]"`) when installed, or a built-in pure-NumPy dynamic-programming solver otherwise. Load `.joblib` files only from trusted sources. By default (`phase_joint=True`, `n_comp=3`, `max_iter=10`), `register_all` returns aligned curves (`fn`), warping functions (`gam`), signed timing lag on the `0`-to-`1` grid (`lag`), the mean aligned curve (`template`), vertical amplitude fPCA scores and variances (`amp` and `amp_latent`), and `phase` and `joint` scores. Passing `phase_joint=False` skips phase and joint fPCA for faster execution when you need only `lag`, `fn`, and `amp`. To map the template speed peak back into physical elapsed seconds (`s`) on each trial, pass `norm_time_grid`, `reg_result["gam"]`, `reg_result["template"]`, and per-trial `rt` to `physical_peak_times_s`.

Enabling `process_session(..., add_fda=True)` runs this exact registration (`max_iter=8, phase_joint=False`) and saves `lag` in `*_Scalars.csv` as `lin_vel_lag`.

**Cohort-dependence warning:** Because the template is the iterative mean of all aligned curves in `Y`, adding or excluding trials shifts the template and slightly alters every trial's `lag`. Lock and report your trial-inclusion filter before computing `lag`.

## Finding Dominant Curve Shapes With Functional PCA (`fpca_summary`)

```python
import joblib
from erpa.fda import fpca_summary
from erpa.plotting import plot_fpca_modes
from erpa.spatiotemporal.spatial import deviation_curves

saved_session = joblib.load("data/MW02_2026-03-18_ERPA.joblib")
arc_grid, dev_curves, dev_meta_df = deviation_curves(
    saved_session["trials"],
    saved_session["ports"],
    n_points=30,
)

fpca_out = fpca_summary(
    arc_grid,
    dev_curves,
    dev_meta_df,
    n_components=3,       # default is 4
    groupby="error",
    continuous="rt",
)
print(fpca_out["var_ratio"])     # fraction of total curve variance per PC
print(fpca_out["table"])         # nonparametric group comparison per PC

fpca_fig = plot_fpca_modes(
    arc_grid,
    fpca_out["mean"],
    fpca_out["modes"],
    fpca_out["scores"],
    fpca_out["var_ratio"],
    ylabel="Choice-axis progress (port spacings)",
    meta=fpca_out["meta"],
    groupby="error",
)
```

`fpca_summary` requires only `numpy`, `pandas`, and `scipy`, and returns a dictionary with 10 keys:

| Dictionary Key | Contents |
|---|---|
| `mean` | Mean curve across all fitted trials, shape `(n_points,)`. |
| `components` | Principal component basis curves, shape `(n_components, n_points)`. |
| `scores` | Per-trial component scores, shape `(n_trials, n_components)`. |
| `var_ratio` | Fraction of total variance across all singular values explained by each kept component (`0` to `1`). |
| `modes` | List of `(mean + n_sd * sd * pc, mean - n_sd * sd * pc)` curve pairs (`n_sd=1.5` by default) for plotting. |
| `table` | DataFrame with one row per principal component (PC) and `groupby` column, containing `PC`, `var`, `grouping`, `n_groups`, `n`, `test`, `statistic`, `pvalue`, `group1`, `group2`, and `mean_difference`. |
| `group_summary` | DataFrame with `n`, `mean`, `median`, and `std` of scores in each category. |
| `correlations` | DataFrame of Spearman rank correlations (`rho`, `pvalue`, and `n`) against each column named in `continuous`. |
| `group_columns` | List of validated `groupby` column names. |
| `meta` | Filtered, identity-aligned metadata DataFrame matching the exact row order of `scores`. |

## Filtering the Fit Population (`where`) vs. Comparing Subgroups (`groupby`)

- **`where` selects the trials that enter the singular value decomposition (SVD) or elastic shape fit:** Passing `where={"trial_type": 1}`, or lists of allowed values across multiple columns that must all match, subsets the input trials and `meta` before computing the mean trajectory and principal components.
- **`groupby` compares categories within the fitted population:** Every selected trial contributes to one shared coordinate system. Then `groupby` tests whether scores on those shared components differ across categories, such as `groupby="error"`.

```python
import joblib
from erpa.fda import fpca_summary, register_all, select_trials
from erpa.spatiotemporal.curves import movement_curves
from erpa.spatiotemporal.spatial import deviation_curves

saved_session = joblib.load("data/MW02_2026-03-18_ERPA.joblib")
trials = saved_session["trials"]
ports_px = saved_session["ports"]

# Fit fPCA only on trial_type == 1, then compare correct vs. error trials
arc_grid, dev_curves, dev_meta_df = deviation_curves(trials, ports_px, n_points=30)
subset_fpca_out = fpca_summary(
    arc_grid,
    dev_curves,
    dev_meta_df,
    n_components=3,
    where={"trial_type": 1},
    groupby="error",
)

# Filter trials with select_trials before speed-curve registration
type1_trials = select_trials(trials, where={"trial_type": 1})
grid_sub, speed_sub_cm_s, _ = movement_curves(type1_trials, n_points=30)
reg_sub = register_all(grid_sub, speed_sub_cm_s, phase_joint=False)
```

`groupby` accepts text strings, booleans, integers, or ordered `pandas.Categorical` columns without assuming any task-specific coding. Trials with a missing (`NaN`) label in one `groupby` column remain in the fit and drop out of that specific comparison only. Multiple columns, such as `groupby=["error", "cue"]`, are tested one column at a time. Create an explicit interaction column first if you want joint-cell comparisons. Both `plot_fpca_modes` and `plot_shape_modes` display up to two `groupby` columns at once.

## Joining Post-Hoc Labels From the Scalar Table

Attach new categorical columns to `scalars_df` and pass `scalars=scalars_df` alongside `on=["trial"]` for one session or `on=["animal_id", "session_id", "trial"]` for pooled sessions. `align_scalar_metadata` matches rows strictly by trial identity rather than row index. It raises an error on missing matches, duplicate keys, or conflicting shared columns while ignoring extra unselected rows in `scalars_df`.

```python
import joblib
import numpy as np
import pandas as pd
from erpa.fda import fpca_summary
from erpa.spatiotemporal.spatial import deviation_curves

saved_session = joblib.load("data/MW02_2026-03-18_ERPA.joblib")
scalars_df = pd.read_csv(
    "data/MW02_2026-03-18_Scalars.csv",
    dtype={"animal_id": str, "session_id": str},
)

# Illustrative median split on center-sampling head rotation
scalars_df["head_scan"] = pd.Categorical(
    np.where(
        scalars_df["cum_head_turn_exit"] > scalars_df["cum_head_turn_exit"].median(),
        "high",
        "low",
    ),
    categories=["low", "high"],
    ordered=True,
)

arc_grid, dev_curves, dev_meta_df = deviation_curves(
    saved_session["trials"],
    saved_session["ports"],
    n_points=30,
)
scan_fpca_out = fpca_summary(
    arc_grid,
    dev_curves,
    dev_meta_df,
    n_components=3,
    scalars=scalars_df,
    on=["trial"],
    groupby=["head_scan", "error"],
    continuous="rt",
)
```

## Comparing 2D Elastic Path Shapes Across Groups (`shape_summary`)

Combine `decision_frame_paths`, `shape_summary`, and `plot_shape_modes` to compare 2D trajectory shapes independently of movement speed. `shape_summary` calls `fit_shape_space` (using `fdasrsf` when installed or ERPA's pure-NumPy SRVF solver otherwise, with iteration stdout suppressed by default), reconstructs the Karcher mean and `+/- n_sd` geodesic mode trajectories in the spatial units of `paths`, and runs `score_summary` across your `groupby` and `continuous` columns:

```python
import joblib
import numpy as np
import pandas as pd
from erpa.fda import decision_frame_paths, shape_summary
from erpa.plotting import plot_shape_modes

saved_session = joblib.load("data/MW02_2026-03-18_ERPA.joblib")
scalars_df = pd.read_csv(
    "data/MW02_2026-03-18_Scalars.csv",
    dtype={"animal_id": str, "session_id": str},
)
scalars_df["head_scan"] = pd.Categorical(
    np.where(
        scalars_df["cum_head_turn_exit"] > scalars_df["cum_head_turn_exit"].median(),
        "high",
        "low",
    ),
    categories=["low", "high"],
    ordered=True,
)
cm_per_px = saved_session["series"]["pixel_to_cm"]

exit_paths_cm, path_meta_df = decision_frame_paths(
    saved_session["trials"],
    saved_session["ports"],
    n_points=30,
    pix=cm_per_px,
    scalars=scalars_df,
    on=["trial"],
)

shape_out = shape_summary(
    exit_paths_cm,
    path_meta_df,
    n_components=3,
    groupby=["head_scan", "error"],
    continuous=["cum_head_turn_exit", "t_peak_lin_vel", "rt"],
)
print(shape_out["table"])

shape_fig = plot_shape_modes(
    shape_out["mean"],
    shape_out["modes"],
    shape_out["scores"],
    shape_out["var_ratio"],
    unit="cm",
    meta=shape_out["meta"],
    groupby=["head_scan", "error"],
)
```

`plot_shape_modes` arranges up to three components (`Shape PC1`, `Shape PC2`, and `Shape PC3`) in a column-aligned grid. The top row plots the Karcher mean trajectory in solid blue (`o` at start, `x` at end) and the `+/- SD` mode trajectories in dashed sky blue with `Choice axis` on the horizontal axis and `Cross-track` on the vertical axis (port wall toward the top). Each `groupby` column adds a matching row of trial-score strip plots directly beneath its component column.

## Statistical Scope and Inference Caveats

- **Nonparametric rank tests:** Binary comparisons use a two-sided Mann-Whitney $U$ test (`mannwhitneyu`), reporting `mean_difference` as `mean(group1) - mean(group2)` in the category order shown in `table`. Comparisons across three or more categories use a Kruskal-Wallis test (`kruskal`).
- **Unadjusted $p$-values:** Raw `pvalue` columns are unadjusted for multiple comparisons across components and grouping variables.
- **Independent-trial assumption:** These tests treat trials as independent observations and omit nesting within `animal_id` or `session_id`. Use them as exploratory within-session or descriptive summaries. For population inference across animals, export `scores` alongside `["animal_id", "session_id", "trial"]` from `result["meta"]` into a hierarchical or linear mixed-effects model.
- **Arbitrary component polarity:** Flipping the sign of both a component mode and its trial scores leaves the reconstruction unchanged. Both `plot_fpca_modes` and `plot_shape_modes` draw the mean trajectory in solid blue and both `+/- SD` perturbations in dashed sky blue; inspect `result["modes"][j]` (which stores `(plus_curve, minus_curve)`) when mapping the sign of `mean_difference` or Spearman `rho` to a specific perturbation branch.
- **Explicit numeric correlations only:** ERPA correlates integer category codes, such as `cue` or `trial_type`, numerically only when you explicitly list them in `continuous`.

## Related Guides

- [Preprocessing](preprocessing.md): Computing `lin_vel_lag` automatically via `add_fda` and `fda_where` in `process_session`.
- [Trajectory analysis](trajectory_analysis.md): Decision-window path metrics and square-root velocity function (SRVF) elastic shape analysis details.
- [Input formats](input_formats.md): Passing custom experimental condition columns through the trial CSV for `where` and `groupby`.

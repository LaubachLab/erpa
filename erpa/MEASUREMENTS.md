# Trial Measurement Dictionary

This dictionary defines every trial-level behavioral measure written to `*_Scalars.csv`. `process_session` writes 44 base kinematic, geometric, and timing measures per trial. It writes 45 measures when functional data analysis is enabled with `add_fda=True`. The file also includes trial identity and task metadata columns: `animal_id`, `session_id`, `trial`, `trial_uid`, `idx`, `trial_type`, `cue`, `target`, `choice`, and `error`.

Adjacent columns in `*_Scalars.csv` can span different behavioral epochs or use different smoothing filters. Check the trial window and computation rules below before comparing or modeling measures together.

## Coordinate Frame, Epochs, and Units

- **Events and windows:** Three task timestamps divide each trial into overlapping behavioral epochs: **center entry**, **center exit**, and **choice entry**.

| Window | Starts at | Ends at | Behavioral epoch |
|---|---|---|---|
| Sampling | Center entry | Center exit | Nose-poke hold and stimulus sampling at the center port |
| Movement | Center exit | Choice entry | Outbound transit from center port to chosen response port |
| Decision | Center entry | Choice entry | Combined center-port sampling and outbound choice transit |
| Entry frame | Center entry | Center entry | Single video frame at center-port arrival (`_init` measures) |

- **Choice axis:** The straight line connecting the left and right choice ports. Position along this axis is $0$ at the center port, positive toward the port the animal chose, and negative toward the unchosen port.
- **Port spacing:** The projected distance along the choice axis from the center port to the chosen port ($1.0\text{ port spacing}$, typically $4.0\text{ cm}$). Expressing displacements and path lengths in port spacings aligns sessions recorded at different camera heights or focal lengths.
- **Centroid speed:** Instantaneous two-dimensional (2D) speed of the body centroid in $\text{cm/s}$. `process_session` calibrates this speed per session from the pixel distance between the two choice ports and `RigConfig.port_spacing_cm` (default $4.0\text{ cm}$).
- **Chosen versus target angles:** Angles containing `chosen` set positive rotation toward the port the animal entered. Angles containing `target` set positive rotation toward the rewarded port. Both measure $0\text{ rad}$ (radians) straight toward the port wall, perpendicular to the choice axis. See [Head and path angles](../docs/angles.md).

## Trial Timing

| Measure | Behavioral meaning | Window | Unit |
|---|---|---|---|
| `sampling` | Duration spent holding in the center port, copied directly from the behavioral log. | Sampling | s |
| `rt` | Response time from leaving the center port to entering a choice port, copied from the behavioral log. | Movement | s |
| `t_choice` | Outbound movement duration counted in video frames (`(choice_entry - center_exit) / framerate`). Disagreement with `rt` beyond roughly one video frame ($0.04\text{ s}$ at $25\text{ Hz}$) flags a clock-synchronization error. | Movement | s |

## Posture and Kinematics at Center Entry

| Measure | Behavioral meaning | Window | Unit |
|---|---|---|---|
| `vel_init` | Centroid speed at the center-entry video frame. | Entry frame | cm/s |
| `dev_unc_init` | Position along the choice axis at center entry ($0$ at center port, positive toward chosen port, negative toward unchosen port). | Entry frame | port spacings |
| `head_angle_chosen_rad_init` | Head angle from the port-wall perpendicular at center entry (positive toward chosen port). | Entry frame | rad |
| `path_angle_chosen_rad_init` | Movement-direction angle from the port-wall perpendicular at center entry (positive toward chosen port). | Entry frame | rad |
| `head_angle_target_rad_init` | Head angle from the port-wall perpendicular at center entry (positive toward rewarded port). | Entry frame | rad |
| `path_angle_target_rad_init` | Movement-direction angle from the port-wall perpendicular at center entry (positive toward rewarded port). | Entry frame | rad |
| `heading_error_chosen_rad_init` | Signed angle from the direct animal-to-chosen-port line of sight to the head ($0\text{ rad}$ means aimed directly at the chosen port; unmirrored video-frame sign). | Entry frame | rad |
| `head_path_alignment_init` | Cosine of the angle between head direction and movement direction: $+1$ when moving forward where the head points, $0$ when perpendicular, and $-1$ when backing up. | Entry frame | dimensionless ($[-1, +1]$) |

**Stationary-frame caveat:** Movement direction requires physical displacement across video frames. When centroid speed at center entry is below `min_path_speed_px_s` (default $2.0\text{ px/s}$), `path_angle_chosen_rad_init`, `path_angle_target_rad_init`, and `head_path_alignment_init` are `NaN`.

## Outbound Speed and Head-Turn Coupling

| Measure | Behavioral meaning | Window | Unit |
|---|---|---|---|
| `vel_choice` | Centroid speed at the choice-entry video frame. | Choice-entry frame | cm/s |
| `peak_lin_vel` | Maximum centroid speed between center exit and choice entry. | Movement | cm/s |
| `t_peak_lin_vel` | Elapsed time from center exit to `peak_lin_vel`. | Movement | s |
| `peak_ang_vel` | Signed head angular velocity with the largest magnitude within $\pm 0.12\text{ s}$ (`round(0.12 * framerate)` frames) of the `peak_lin_vel` frame. Sign follows the unmirrored video coordinate frame. | $\pm 0.12\text{ s}$ around speed peak | rad/s |
| `ang_peak_lag` | Time of `peak_ang_vel` minus time of `peak_lin_vel`, bounded to $[-0.12, +0.12]\text{ s}$. Negative values indicate that peak head rotation preceded peak linear speed. | $\pm 0.12\text{ s}$ around speed peak | s |
| `lin_vel_lag` | Timing shift of the trial's speed profile relative to the cohort template curve from elastic curve registration (`add_fda=True` only). A warping lag measures how much earlier (negative) or later (positive) the trial accelerates as a fraction of normalized movement duration. Values depend on the cohort of trials registered together; see [Functional data analysis](../docs/fda.md). | Movement | fraction of movement duration |

**Boundary note for `peak_ang_vel`:** The $\pm 0.12\text{ s}$ search window centers on the peak-speed frame inside the full trial buffer. Consequently, when peak speed occurs near an event boundary, the window can extend up to `round(0.12 * framerate)` frames before center exit or after choice entry.

## Unchosen-Side Deviation and Early Heading

| Measure | Behavioral meaning | Window | Unit |
|---|---|---|---|
| `dev_unc_max` | Minimum position along the choice axis during outbound movement. Negative values indicate an excursion past the center port toward the unchosen port. | Movement | port spacings |
| `t_dev` | Elapsed time from center exit to `dev_unc_max`. A value of $0.0\text{ s}$ means the animal remained at or toward the chosen side of its center-exit position. | Movement | s |
| `head_to_chosen` | Projection of the head-direction unit vector onto the choice axis at the frame where cumulative smoothed movement distance reaches $20\%$ of total outbound path length (`landmark_frac=0.2`). Equals $+1$ when pointing parallel to the wall toward the chosen port, $0$ when pointing straight at or away from the wall, and $-1$ when pointing toward the unchosen port. | Single frame at $20\%$ outbound path length | dimensionless ($[-1, +1]$) |

**Sign warning for `dev_unc_max`:** Despite `_max` in the name, `dev_unc_max` records the *minimum* signed coordinate along the chosen-directed choice axis. More negative values represent larger excursions toward the unchosen port.

## Cumulative Head and Path Turning

Each measure integrates absolute frame-to-frame angular changes ($|\Delta\theta|$), so clockwise and counterclockwise rotations both add to the total.

| Measure | Behavioral meaning | Start of integration | End of integration | Unit |
|---|---|---|---|---|
| `cum_head_turn` | Total absolute head rotation strictly across the decision window. | Center entry | Choice entry | rad |
| `cum_head_turn_exit` | Total absolute head rotation strictly across center-port sampling. | Center entry | Center exit | rad |
| `cum_path_turn_exit` | Total absolute path-direction rotation strictly across center-port sampling, summed over moving frames above `min_path_speed_px_s`. | Center entry | Center exit | rad |

**Window invariance:** In `process_session`, the frame-by-frame continuous window defaults to `pre_s=0.5` ($0.5\text{ s}$) before center entry and `post_s=1.0` ($1.0\text{ s}$) after choice entry (`ContinuousMeasureConfig.display(smooth_sigma_s=0.025, linear_unit="cm")`). Because `cumulative_abs_head_turn_rad` and `cumulative_abs_path_turn_rad` integrate strictly from center entry through choice entry, `cum_head_turn`, `cum_head_turn_exit`, and `cum_path_turn_exit` remain invariant to `pre_s` and `post_s`.

## Direction Reversal Counts

Each count records confirmed sign switches across the **Decision** window from center entry through choice entry.

| Measure | Underlying continuous signal | Default dead band (`ReversalConfig`) | Behavioral switch counted |
|---|---|---|---|
| `choice_ax_rev_count` | `choice_axis_velocity_norm_s` | `0.05` port spacings/s | Velocity along the choice axis switches between moving toward and moving away from the chosen port. |
| `mov_dir_rev_count` | `movement_choice_contrast` | `0.10` contrast units ($[-2, +2]$) | Movement direction switches between favoring the chosen port and favoring the unchosen port. |
| `rad_unc_rev_count` | `radial_speed_unchosen_norm_s` | `0.05` port spacings/s (speed-gated at $2.0\text{ px/s}$) | Radial speed switches between approaching and retreating from the unchosen port. |
| `head_yaw_rev_count` | `head_yaw_rate` | `0.10` rad/s | Signed head angular velocity switches rotation direction (clockwise versus counterclockwise). |
| `head_dir_rev_count` | `heading_choice_contrast` | `0.10` contrast units ($[-2, +2]$) | Head orientation switches between favoring the chosen port and favoring the unchosen port. |

Three quality rules govern every reversal count:

- **Dead-band confirmation suppresses tracking jitter:** A dead band is a threshold zone around zero that filters minor posture tremor out of directional motion. A reversal counts only when the signal exits the dead band on the opposite side for at least `min_run_samples` consecutive frames (default `1`).
- **Tracking gaps reset directional state:** Any missing sample or inter-frame gap larger than `max_gap_frames` frame intervals (default `1.5`) resets the directional state instead of bridging across unknown motion.
- **Incomplete coverage yields `NaN`:** By default (`min_valid_fraction=1.0`), every decision-window frame must contain a valid sample, and `rad_unc_rev_count` also requires speed above `min_path_speed_px_s=2.0` ($2.0\text{ px/s}$). Trials with incomplete coverage record a nullable integer missing value (`NaN` or `<NA>`) to separate unmeasured intervals from zero reversals.

The default `ReversalConfig` dead bands are working engineering defaults rather than psychophysically calibrated cutoffs. Adjust `ReversalConfig` if your camera resolution or tracking noise differs markedly.

## Unsmoothed Decision-Path Metrics

These 16 measures operate on **unsmoothed** 2D centroid coordinates `(choice_axis, cross_track)` in port spacings across the **Decision** window from center entry through choice entry. Tracking gaps split the path into tracked runs, and the pipeline keeps non-adjacent frames separate across `NaN` gaps.

### Spatial Path Geometry

| Measure | Behavioral meaning | Unit |
|---|---|---|
| `decision_path_len` | Total 2D distance $L$ traveled across adjacent tracked frames from center entry to choice entry. | port spacings |
| `decision_excess_path_len` | Extra distance traveled beyond a straight line ($L - D$, where $D$ is the start-to-end straight-line chord). Equals $0$ for a straight path. | port spacings |
| `straightness` | Ratio of straight-line chord distance to total path length ($D / L$). Ranges from near $0$ (winding) to $1$ (straight line). | dimensionless |
| `sinuosity` | Path tortuosity per unit distance after Benhamou (2004, *Journal of Theoretical Biology*, 229(2), 209), computed after redrawing the trajectory in equal spatial steps of `redisc_step=0.15` port spacings to prevent pauses from inflating turning. | $\text{port spacings}^{-0.5}$ |
| `chord_bow_signed` | Maximum signed perpendicular distance from the start-to-end straight chord to the trajectory (positive bows toward the port wall; negative bows deeper into the arena). | port spacings |
| `mean_sin_turn_rd` | Mean sine of turning angles along the equal-step (`0.15` port spacings) redrawn path. Near $0$ when left and right turns balance. | dimensionless |
| `pathdir_std_filt` | Circular standard deviation (directional spread around the unit circle, where $0\text{ rad}$ means constant heading) of step directions across steps faster than `min_speed=0.375` port spacings/s ($\approx 1.5\text{ cm/s}$ at $4\text{ cm}$ spacing; requires at least `min_dir_steps=5` fast steps). | rad |

### Progress Dynamics Along the Choice Axis

| Measure | Behavioral meaning | Unit |
|---|---|---|
| `choice_t50` | Fraction of decision-window time elapsed when the animal first reaches $50\%$ of its net choice-axis displacement. | fraction of window |
| `choice_skew` | Sample skewness (asymmetry of time spent along the choice axis) of choice-axis positions. Positive values mean the animal lingered near the center port and sprinted late; negative values mean it approached the choice port early and lingered near it. | dimensionless |
| `choice_oversamp_eta_norm` | Monotonicity ratio $\text{span}(u) / \sum |\Delta u|$ along the choice axis. Equals $1.0$ when the animal moves monotonically toward the chosen side and drops toward $0$ with repeated back-and-forth motion. | dimensionless |
| `xtrack_mean_crossings` | Number of times the trajectory crosses its own trial-mean cross-track position perpendicular to the choice axis (side-to-side weaving). | count |

### Trial-Phase and Backtracking Measures

| Measure | Behavioral meaning | Unit |
|---|---|---|
| `pre_leave_time_s` | Elapsed time from center entry until choice-axis progress first reaches `center_leave_threshold=0.25` port spacings toward the chosen port. | s |
| `slow_frac` | Proportion of tracked frame-to-frame steps slower than `slow_speed=1.0` port spacing/s ($\approx 4.0\text{ cm/s}$ at $4\text{ cm}$ spacing). | proportion |
| `post_straight` | Straightness ($D / L$) of the trajectory after first crossing `0.25` port spacings toward the chosen port. | dimensionless |
| `active_unchosen` | Maximum excursion backward toward the unchosen port relative to the animal's starting choice-axis position $u_0$: $\max(0, u_0 - \min(u))$. Equals $0$ when the animal stays at or toward the chosen side of $u_0$. | port spacings |
| `neg_dx` | Total cumulative backward travel along the choice axis ($\sum \max(-\Delta u, 0)$ across adjacent tracked frames). | port spacings |

See [Trajectory analysis](../docs/trajectory_analysis.md) for frame-rate sensitivity notes and common-time-base resampling (`trajectory_resample_hz`).

## Signal Filtering Summary

- **Behavioral versus video clocks:** `sampling` and `rt` come directly from the behavioral controller timestamps. All other durations count video frames divided by `framerate`, including `t_choice`, `t_peak_lin_vel`, `ang_peak_lag`, `t_dev`, and `pre_leave_time_s`.
- **Linear speed:** For `vel_init`, `vel_choice`, and `peak_lin_vel`, `process_session` differentiates whole-session centroid `(x, y)` coordinates with a Savitzky-Golay filter (`RigConfig.smoothing_window=6`, promoted internally to an odd **7-frame** window, polynomial order `poly_order=3`) and multiplies the result by `pixel_to_cm * framerate`.
- **Continuous angles and cumulative turning:** The pipeline smooths centroid position and head unit vectors across the full saved trial buffer with a Gaussian kernel of `smooth_sigma_s=0.025` ($0.025\text{ s}$) before computing angles, turning rates, or window slices.
- **Deviation and early heading:** `dev_unc_max` and `t_dev` evaluate raw, unsmoothed movement-window positions. By contrast, `head_to_chosen` smooths the movement-window `(x, y)` path with a Gaussian kernel of `smooth_sigma=1.5` video frames to locate the $20\%$ distance landmark before reading `head_angle`.
- **Decision-path metrics (16 columns):** All 16 `trajectory_analysis` columns evaluate raw, unsmoothed centroid positions without bridging missing frames.

## Inspecting Frame-by-Frame Signals

`*_Continuous.parquet` stores one row per video frame per trial. Query `continuous_measure_catalog` to list every saved signal with its unit and behavioral description:

```python
import pandas as pd
from erpa_dynamics.schema import continuous_measure_catalog

continuous_df = pd.read_parquet("data/MW02_2026-03-18_Continuous.parquet")
catalog_df = continuous_measure_catalog(continuous_df, available_only=True)
print(catalog_df[["measure", "unit", "description"]])
```

When `pre_s > 0`, saved `decision_cumulative_*` and `decision_time_*` columns in `*_Continuous.parquet` include the single step into the `center_entry` frame (`time_s == 0`). For visual clarity, `erpa-viewer` and `plot_erpa_trial` shift those plotted traces to start at `0` at `center_entry` while leaving saved Parquet and scalar values unchanged.

See [Head and path angles](../docs/angles.md) and [The eight movement signals](../erpa_dynamics/analysis/MOVEMENT_MEASURES.md) for orientation coordinate conventions.

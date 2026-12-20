# Head and Path Angles

In freely moving decision tasks, where the head points (**head direction**) and where the body moves (**path direction**) often diverge. For example, an animal may sweep its head toward an alternative port before redirecting its body, or it may back out of the center port. This guide defines the angular reference frames, frame-by-frame orientation time series, center-entry (`_init`) trial snapshots, and gap-safe Gaussian smoothing rules in Event-Related Pose Analysis (ERPA). Read the [Angle guide](../erpa/extras/angle_explorer/README.md) first for an illustrated visual primer.

## Head Direction, Path Direction, and Alignment

- **Head direction:** Angle of the head vector computed from the tracked head keypoints specified in `RigConfig`. ERPA computes this vector from the midpoint of `posterior_nodes` toward `heading_node`, or perpendicular to the ordered left-to-right ear line when `heading_node=None`.
- **Path direction:** Angle of the instantaneous velocity vector of the body centroid. Because movement direction is physically undefined when the animal sits still, ERPA sets path direction to `NaN` rather than `0` on frames where smoothed centroid speed falls below `min_path_speed_px_s` (default 2.0 px/s).
- **Head-path alignment (`head_path_alignment`):** Cosine of the angular difference between head direction and path direction. It equals `+1` when the animal looks straight along its travel path, `0` when the head points perpendicular to travel, and `-1` when the animal backs up.

ERPA reports all wrapped angles in radians (`rad`) within the half-open interval $[-\pi, \pi)$.

## Angular Reference Frames: Where Zero Points

An angle requires both a zero-reference ray and a sign convention. ERPA expresses head and path directions in five reference frames, each indicated by a column suffix:

| Reference Frame | Column Pattern | `0` rad Points | Positive Angle (`+`) Rotates |
|---|---|---|---|
| **Image** | `head_angle`, `path_angle` | Along the video image $+x$ axis (rightward) | Toward image $+y$ (downward on screen, clockwise) |
| **Axis** | `*_axis_rad` | Perpendicular to the choice axis, straight toward the port wall | Toward the right choice port (`choice_R`) |
| **Chosen** | `*_chosen_rad` | Perpendicular to the choice axis, straight toward the port wall | Toward the port the animal chose on that trial |
| **Target** | `*_target_rad` | Perpendicular to the choice axis, straight toward the port wall | Toward the rewarded (`target`) port on that trial |
| **Port bearing** | `heading_error_chosen_rad`, `path_error_chosen_rad` | Along the instantaneous line of sight from the animal's centroid to the chosen port | Clockwise in image coordinates, without mirroring by choice side |

The **choice axis** is the straight line running from `choice_L` to `choice_R`, and the **port-wall direction** is the fixed arena vector perpendicular to that line. Port positions alone determine this wall reference. The animal's location and choice do not shift it.

Keep two geometric distinctions clear:

- **In `*_chosen_rad`, `0` rad points at the port wall rather than the chosen port:** A value of `0` in `head_angle_chosen_rad` indicates that the animal faces straight toward the wall parallel to the center port, whereas positive values indicate that the head angles toward the chosen side. Use `heading_error_chosen_rad`, where `0` rad points straight at the chosen port, to test whether the animal aims directly at the chosen port from its current location.
- **Target-frame columns require a valid `target`:** If `target` is missing (`NaN`), `*_target_rad` columns evaluate to `NaN`.

## Frame-by-Frame Orientation Columns

By default, `process_session` saves the `"standard"` profile, which includes 39 kinematic columns plus trial and time metadata. Pass `continuous_measures="all"` to retain all 100 continuous measure columns, including raw image-frame, axis-frame, and target-frame angles.

| Column(s) | Behavioral Meaning and Sign Convention | Saved Profile |
|---|---|---|
| `head_angle_chosen_rad`, `path_angle_chosen_rad` | Head direction and path direction relative to the port wall (`+` toward chosen port), in `rad`. | `"standard"` |
| `head_path_misalignment_chosen_rad` | Wrapped difference (head direction minus path direction) mirrored by choice side, in `rad`. | `"standard"` |
| `head_path_alignment` | Cosine of head-minus-path difference (`-1` to `+1`, identical across all coordinate frames). | `"standard"` |
| `heading_error_chosen_rad`, `path_error_chosen_rad` | Wrapped angular offset from the direct line to the chosen port, in `rad` (image sign, unmirrored). | `"standard"` |
| `head_to_chosen_cos`, `head_to_chosen_sin`, `path_to_chosen_cos`, `path_to_chosen_sin` | Cosine and sine of `head_angle_chosen_rad` and `path_angle_chosen_rad` (`-1` to `+1`), avoiding $\pm\pi$ wrap jumps. | `"standard"` |
| `head_yaw_rate`, `path_turn_rate` | Signed angular velocity of head and path in image coordinates, in `rad/s`. | `"standard"` |
| `abs_head_yaw_rate`, `abs_path_turn_rate` | Unsigned turning speeds (`>= 0`), in `rad/s`, used in choice-symmetric motif searches. | `"standard"` |
| `head_angle`, `path_angle`, `head_path_misalignment` | Head direction, path direction, and head-minus-path difference in raw image coordinates, in `rad`. | `"all"` |
| `*_axis_rad`, `*_target_rad` | Head direction, path direction, and misalignment in the fixed right-positive (`axis`) and reward-positive (`target`) frames, in `rad`. | `"all"` |

Query `continuous_measure_catalog` to list the exact unit and description of every column in a saved Parquet file:

```python
import pandas as pd
from erpa_dynamics.schema import continuous_measure_catalog

continuous_df = pd.read_parquet("data/MW02_2026-03-18_Continuous.parquet")
catalog_df = continuous_measure_catalog(continuous_df, available_only=True)
print(catalog_df[["measure", "unit", "description"]])
```

## Posture and Velocity at Center-Port Entry (`_init`)

Eight scalar measures in `*_Scalars.csv`, each ending in `_init`, are obtained from the continuous signals on the exact video frame of center-port entry. These measures capture arrival speed, lateral offset, and head and body orientation before stimulus sampling or choice movement begins:

| Per-Trial Column | Physical Meaning at Center Entry | Unit / Range |
|---|---|---|
| `head_angle_chosen_rad_init` | Head direction (`0` at port wall, `+` toward chosen port). | `rad` |
| `path_angle_chosen_rad_init` | Movement direction (`0` at port wall, `+` toward chosen port; `NaN` if stationary). | `rad` |
| `head_angle_target_rad_init` | Head direction (`0` at port wall, `+` toward rewarded port). | `rad` |
| `path_angle_target_rad_init` | Movement direction (`0` at port wall, `+` toward rewarded port; `NaN` if stationary). | `rad` |
| `heading_error_chosen_rad_init` | Angular offset between head direction and the direct line to the chosen port. | `rad` |
| `head_path_alignment_init` | Cosine of head-minus-path angle (`+1` forward, `-1` backing in; `NaN` if stationary). | `-1` to `+1` |
| `vel_init` | Centroid linear speed (Savitzky-Golay derivative). | `cm/s` |
| `dev_unc_init` | Centroid position along the choice axis (`0` at center port, `+` toward chosen port). | `port spacings` |

See the [Measurement dictionary](../erpa/MEASUREMENTS.md) for all 44 standard per-trial measures.

## How ERPA Smooths Angles and Handles Tracking Gaps

`EntryMeasureConfig` and `ContinuousMeasureConfig` enforce five signal-processing rules across both the scalar and continuous tables:

1. **Unwrap before smoothing head angle:** ERPA unwraps raw head angles into a continuous radian trace, smooths the trace with a symmetric one-dimensional (1D) Gaussian kernel (default `smooth_sigma_s = 0.025` s), and wraps the result back to $[-\pi, \pi)$. ERPA skips smoothing when a trial contains fewer than 5 frames.
2. **Differentiate smoothed centroid coordinates for path angle:** ERPA smooths centroid `(x, y)` coordinates with the same 0.025 s Gaussian kernel and differentiates them with respect to frame time using `np.gradient` to obtain velocity and `path_angle`.
3. **Gate path direction by pixel speed:** Whenever smoothed centroid speed falls below `min_path_speed_px_s` (default 2.0 px/s, evaluated in raw `px/s` rather than `cm/s`), ERPA sets `path_angle`, `path_turn_rate`, and `head_path_alignment` to `NaN`.
4. **Split trajectories at tracking gaps:** Any missing (`NaN`) coordinate or frame-time jump exceeding `max_gap_frames` (default 1.5 frame intervals) splits the trajectory into separate contiguous runs. Gaussian smoothing, unwrapping, and angular derivatives stay strictly within each run.
5. **Compute over the full saved trial before slicing:** ERPA smooths and differentiates across the entire saved trial buffer first, then slices the requested `pre_s` and `post_s` output window. Consequently, adjusting `pre_s` or `post_s` preserves the exact numerical value at every video frame.

**Causal-inference caveat:** Because Gaussian smoothing is symmetric in time, the angle reported at frame $t$ blends pose coordinates from a brief neighborhood before and after frame $t$ ($\sigma = 25$ ms, roughly $\pm 1$–$2$ frames at 25 Hz). To test whether posture strictly before an event predicts a subsequent choice, set `smooth_sigma_s=None` or step back clear of the smoothing kernel width. Similarly, `*_chosen_rad` columns mirror signs using the choice the animal eventually made, so they describe choice-relative kinematics rather than choice-blind predictors.

## Rebuilding Tables With Custom Smoothing Settings

`process_session` shares angular settings between both tables automatically via `continuous_config.entry_config()`. To test custom smoothing on a saved session without re-reading the raw SLEAP HDF5 (`.h5`) file, pass `pix=session["series"]["pixel_to_cm"]` and `linear_unit="cm"` so both rebuilt tables keep identical physical units. Load `.joblib` files only from trusted sources:

```python
import joblib
from erpa.spatiotemporal.measures import build_measure_table
from erpa_dynamics.continuous import ContinuousMeasureConfig, build_continuous_measure_table

saved_session = joblib.load("data/MW02_2026-03-18_ERPA.joblib")
trials = saved_session["trials"]
ports_px = saved_session["ports"]
cm_per_px = saved_session["series"]["pixel_to_cm"]
port_spacing_cm = saved_session["processing_config"]["rig"]["port_spacing_cm"]

custom_cont_config = ContinuousMeasureConfig.display(
    pre_s=0.1,
    post_s=0.1,
    smooth_sigma_s=0.05,    # wider 50 ms Gaussian smoothing
    linear_unit="cm",
)
continuous_df = build_continuous_measure_table(
    trials,
    ports_px,
    config=custom_cont_config,
    measures="all",
)
scalars_df = build_measure_table(
    trials,
    ports_px,
    pix=cm_per_px,
    port_spacing_cm=port_spacing_cm,
    entry_config=custom_cont_config.entry_config(),
)
```

`build_measure_table` computes the core trial kinematics and `_init` measures. In addition, `process_session` appends reversal counts, cumulative turning snapshots, and the 16 path metrics.

## Verifying Consistency Between Scalar and Continuous Tables

Use `sample_continuous_at_events` with `method="exact"` to read the continuous traces at `center_entry_time_s` and verify bit-level agreement with `*_Scalars.csv`. This example uses the `"standard"` angle columns saved in `data/`:

```python
import numpy as np
import pandas as pd
from erpa_dynamics.continuous import sample_continuous_at_events

scalars_df = pd.read_csv(
    "data/MW02_2026-03-18_Scalars.csv",
    dtype={"animal_id": str, "session_id": str},
)
continuous_df = pd.read_parquet("data/MW02_2026-03-18_Continuous.parquet")

angle_names = [
    "head_angle_chosen_rad",
    "path_angle_chosen_rad",
    "heading_error_chosen_rad",
    "head_path_alignment",
]
trial_keys = ["animal_id", "session_id", "trial"]

entry_samples_df = sample_continuous_at_events(
    continuous_df,
    angle_names,
    group_cols=trial_keys,
    events={"center_entry": "center_entry_time_s"},
    method="exact",
)
merged_check_df = scalars_df.merge(entry_samples_df, on=trial_keys, validate="one_to_one")
assert len(merged_check_df) == len(scalars_df), "Trial coverage differs"
for col_name in angle_names:
    np.testing.assert_allclose(
        merged_check_df[f"{col_name}_init"],
        merged_check_df[f"{col_name}__center_entry"],
        rtol=0,
        atol=1e-12,
        equal_nan=True,
    )
```

When you build `continuous_df` with `measures="all"`, you can also include `"head_angle_target_rad"` and `"path_angle_target_rad"` in `angle_names`. Passing `group_cols=["animal_id", "session_id", "trial"]` works for both single-session and pooled multi-session tables where `trial` numbers repeat.

`sample_continuous_at_events` extracts any continuous signal at arbitrary trial timestamps using one of three `method` options:

- **`"exact"`:** Reads only a video frame whose timestamp coincides with the event timestamp.
- **`"nearest"`:** Selects the closest video frame, optionally bounded by `max_gap_s`.
- **`"linear"` (default):** Interpolates linearly between the two bracketing frames. It interpolates wrapped angles along the shortest circular arc and leaves `NaN` gaps unbridged.

## Provenance Stored With Saved Tables

Both `scalars_df.attrs` and `continuous_df.attrs` store the exact angular settings under `"angular_algorithm"`, `"angular_config"`, and `"angular_context"`. Parquet files (`*_Continuous.parquet`) preserve `DataFrame.attrs` on disk, whereas CSV files (`*_Scalars.csv`) discard attributes. Instead, the companion `*_ERPA.joblib` file preserves the complete session configuration under `session["processing_config"]`. Existing files on disk remain unchanged when you edit code settings, so re-run `process_session` to regenerate consistent outputs.

## Related Guides

- [Angle guide](../erpa/extras/angle_explorer/README.md): Illustrated geometry of cosines, sines, and reference frames with the interactive `erpa-angle-explorer`.
- [The eight movement signals](../erpa_dynamics/analysis/MOVEMENT_MEASURES.md): Continuous angle signals and `"chosen_axis"` vs. `"chosen_port"` conventions for motif searches.
- [Measurement dictionary](../erpa/MEASUREMENTS.md): Definitions, windows, and units for all per-trial scalar measures.
- [Validation](validation.md): Synthetic ground-truth tests verifying angular conventions and mirroring.

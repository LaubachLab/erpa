# The Eight Frame-by-Frame Movement Signals

## Signal Definitions and Physical Units

ERPA summarizes frame-by-frame movement dynamics across eight continuous channels (`MOVEMENT_SIGNALS`): two head-orientation components, two path-direction components, one head-path coordination measure, two unsigned turning speeds, and one linear centroid speed.

`process_session` writes all eight signals, or their underlying radian and signed-rate sources, to `*_Continuous.parquet` in physical or trigonometric units without z-scoring. The motif discovery functions `prepare_movement_trials` and `load_movement_trials` extract these eight channels across the decision epoch, from center entry through choice entry, and standardize them separately for search.

| Signal (`MOVEMENT_SIGNALS`) | Behavioral meaning | Range or unit |
|---|---|---|
| `head_to_chosen_cos` | Cosine of head direction relative to the selected `angle_reference`. | $[-1, +1]$ (dimensionless) |
| `head_to_chosen_sin` | Sine of head direction relative to the selected `angle_reference`. | $[-1, +1]$ (dimensionless) |
| `path_to_chosen_cos` | Cosine of centroid movement direction relative to the selected `angle_reference`. | $[-1, +1]$ (dimensionless) |
| `path_to_chosen_sin` | Sine of centroid movement direction relative to the selected `angle_reference`. | $[-1, +1]$ (dimensionless) |
| `head_path_alignment` | Cosine of the angle between head direction and movement direction: $+1$ indicates looking ahead while moving forward, $0$ indicates perpendicular alignment, and $-1$ indicates backing up. | $[-1, +1]$ (dimensionless) |
| `abs_head_yaw_rate` | Unsigned head rotational speed, regardless of turn direction. | $\text{rad/s}$ ($\ge 0$) |
| `abs_path_turn_rate` | Unsigned turning speed of the travel trajectory (`abs(path_turn_rate)`), regardless of turn direction. | $\text{rad/s}$ ($\ge 0$) |
| `lin_speed` | Instantaneous two-dimensional (2D) linear speed of the body centroid. | $\text{cm/s}$ ($\ge 0$) |

ERPA stores directions as `(cos, sin)` pairs rather than raw angles so that rotations across $\pm \pi\text{ rad}$ ($\pm 180^\circ$) avoid artificial wrap-around jumps. See the [Angle Explorer illustrated guide](../../erpa/extras/angle_explorer/README.md) for visual examples.

## Choosing the Orientation Reference (`angle_reference`)

`angle_reference` selects the zero-radian reference direction for the four `*_to_chosen_cos` and `*_to_chosen_sin` channels. Because both options return the same four dictionary keys with different geometric meanings, always record the selected `angle_reference`.

### `"chosen_axis"` (Arena Reference, Default)

Zero radians points straight at the port wall, perpendicular to the choice axis. ERPA mirrors lateral angles per trial so that the chosen port always sits on the positive side ($+\pi/2\text{ rad}$). `movement_metrics` computes the four trigonometric channels from `head_angle_chosen_rad` and `path_angle_chosen_rad`. These channels match the `head_to_chosen_*` and `path_to_chosen_*` columns that `process_session` saves directly.

| Signal value | Physical orientation in the arena |
|---|---|
| `*_cos = +1` | Pointing or moving straight toward the port wall |
| `*_cos = -1` | Pointing or moving straight away from the port wall into the arena |
| `*_sin = +1` | Pointing or moving parallel to the port wall toward the chosen port |
| `*_sin = -1` | Pointing or moving parallel to the port wall toward the unchosen port |

**Naming note:** Although the channel names contain `to_chosen`, a cosine of $+1$ under `"chosen_axis"` means facing the port wall rather than aiming at the chosen port. Commitment toward the chosen side appears in `*_to_chosen_sin`.

### `"chosen_port"` (Moving Port-Bearing Reference)

Zero radians points along the instantaneous line from the animal's current centroid to the chosen port. As the animal moves, this reference vector rotates with it. `movement_metrics` computes the four trigonometric channels dynamically from `heading_error_chosen_rad` and `path_error_chosen_rad`.

| Signal value | Physical orientation relative to the chosen port |
|---|---|
| `*_cos = +1` | Aimed or moving straight toward the chosen port at that instant |
| `*_cos = -1` | Aimed or moving straight away from the chosen port |
| `*_sin` ($\pm 1$) | Turned $90^\circ$ laterally off the line to the chosen port; sign follows the unmirrored video coordinate frame |

**Stratify `"chosen_port"` motif searches by choice side and rig:** Because `"chosen_port"` sines retain unmirrored video-image signs, pooling left and right choices, or pooling rigs with different port geometries, can yield motifs driven purely by port location rather than shared movement dynamics. Run left and right choices separately with `choice_side="left"` and `choice_side="right"` unless spatial side differences are your explicit target.

## Reference-Invariant Channels

`head_path_alignment`, `abs_head_yaw_rate`, `abs_path_turn_rate`, and `lin_speed` take identical values under `"chosen_axis"` and `"chosen_port"`. Taking unsigned magnitudes for head yaw rate and path turn rate ensures that mirror-image turns toward the left and right choice ports produce matching kinematic profiles.

`*_Continuous.parquet` also stores the signed unmirrored rates `head_yaw_rate` and `path_turn_rate` for inspection and reversal counting. However, motif discovery excludes them so that opposite-side turns remain comparable rather than appearing as opposite waveforms. To search a subset of the eight signals, pass `search_signals=[...]` to `prepare_movement_trials` or `load_movement_trials`.

## Analytical Constraints and Missing Frames

- **Path direction requires movement:** When centroid speed falls below `min_path_speed_px_s` (default $2.0\text{ px/s}$), travel direction is physically undefined. Consequently, `path_to_chosen_cos`, `path_to_chosen_sin`, `abs_path_turn_rate`, and `head_path_alignment` are `NaN` (not a number) on those frames.
- **Missing frames remain uninterpolated:** `movement_metrics` and trial packing preserve `NaN` gaps verbatim without filling, smoothing, or time-warping.
- **Functional redundancy across channels:** The eight channels represent fewer than eight independent degrees of freedom. Each `(cos, sin)` pair lies on the unit circle ($\cos^2\theta + \sin^2\theta = 1$), and `head_path_alignment` equals $\cos(\theta_{\text{head}} - \theta_{\text{path}})$.

## Extracting the Eight Signals for One Trial

```python
import pandas as pd
from erpa_dynamics.analysis import movement_metrics

continuous_df = pd.read_parquet("data/MW02_2026-03-18_Continuous.parquet")
first_trial_id = continuous_df["trial"].iloc[0]
trial_df = continuous_df[continuous_df["trial"] == first_trial_id]

axis_signals = movement_metrics(trial_df, angle_reference="chosen_axis")
port_signals = movement_metrics(trial_df, angle_reference="chosen_port")
print(sorted(axis_signals), len(axis_signals["lin_speed"]))
```

Each call returns a dictionary mapping signal names to one-dimensional (1D) `numpy.ndarray` vectors with one float value per video frame in `trial_df`.

## Related Documentation

- [Movement motifs](../../docs/movement_motifs.md): Discovering recurring multi-channel movement patterns with LAMA and STUMPY.
- [PACKED_TO_VIEWER.md](PACKED_TO_VIEWER.md): Exporting packed motif trials back to session files for visual inspection in `erpa-viewer`.
- [Head and path angles](../../docs/angles.md): Mathematical definitions of ERPA's arena and port-bearing angle frames.

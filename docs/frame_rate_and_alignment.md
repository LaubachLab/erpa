# Frame Rate and Clock Alignment

Behavioral task controllers and overhead video cameras run on separate hardware clocks. Even after accurate synchronization on the first trial, a small rate mismatch between the two crystals accumulates over a session. Late-session events then shift away from the video frames where the animal actually reached the ports. This guide explains how ERPA maps behavioral timestamps onto video frames, how to detect and measure linear clock drift from tracked port approaches, and how to apply the correction without double-counting it.

## Tying the Behavior Clock to Video Frames

Two synchronization timestamps lock the clocks together at a single verified physical event, typically the center-port entry of an early trial inspected directly in the video:

- **`sync_time_s`:** Timestamp of the reference event on the behavioral controller clock (s).
- **`frame0_time`:** Timestamp of that same event in the video recording (s).

Every behavioral event timestamp $T$ (s) converts to video time (s) and a zero-based video frame index through two equations:

```text
video_time_s = (T - sync_time_s) * (1 + drift_ppm * 1e-6) + frame0_time
frame_idx    = floor(video_time_s * framerate_hz)
```

Here, `framerate_hz` is the camera's frame rate (Hz), and `drift_ppm` is the relative clock-rate difference in parts per million (ppm; `0.0` unless specified). Because ERPA references every timestamp to `sync_time_s`, removing trials from the CSV preserves the frame mapping of remaining trials.

ERPA requires an explicit `frame0_time` during preprocessing rather than estimating it automatically. An exploratory helper, `estimate_frame0_time`, scans whole-session speed around trial events to suggest an approximate value. Always verify `frame0_time` visually against the video before running final analyses.

## Why Small Clock Drift Corrupts Late-Session Kinematics

Independent oscillators commonly differ by 50 to 150 ppm. At 100 ppm, a 1-hour (3,600 s) session accumulates 0.36 s of timing error, which equals 9 frames at 25 Hz or 36 frames at 100 Hz. Trials near the synchronization event remain aligned, whereas late-session port entries land on frames when the animal is still mid-flight or already retreating. ERPA then evaluates every event-locked measure on those late trials, including entry heading (`_init`), reaction-window peak speed, and decision-window trajectory length, over the wrong video frames.

## Estimating Clock Drift From Port Approaches

When event alignment is accurate, the animal's tracked centroid sits close to the center port at every center-entry timestamp and close to the chosen port at every choice-entry timestamp. When the clocks drift, that animal-to-port distance grows systematically across the session. `estimate_frame_rate` searches a grid of small start offsets and linear drift rates (ppm) on the raw, uninterpolated SLEAP coordinates. It selects the `(offset_s, drift_ppm)` pair that minimizes the median animal-to-port distance across center and choice entries.

```python
from erpa import RigConfig, estimate_frame_rate
from erpa.core.ports import read_saved_port_geometry

# Pass the camera's nominal frame rate in Hz here, not an already-adjusted rate.
nominal_rig_config = RigConfig(
    posterior_nodes=("leftear", "rightear"),
    centroid_nodes=("leftear", "rightear"),
    heading_node=None,
    framerate=25.0,
    port_spacing_cm=4.0,
)
saved_ports = read_saved_port_geometry(
    "data/MW02_2026-03-18_Ports.json",
    "data/MW02_2026-03-18_Port_Centers.csv",
)

drift_estimate = estimate_frame_rate(
    "data/MW02_2026-03-18_Pose.h5",
    "data/MW02_2026-03-18_Trials.csv",
    frame0_time=4.0,
    sync_time_s=5.984,
    config=nominal_rig_config,
    ports_record=saved_ports[("MW02", "2026-03-18")],
    n_boot=200,
    random_state=0,
)
print(drift_estimate)
```

`estimate_frame_rate` reads one session's raw pose and trial files without modifying any file on disk. You must supply independently measured port coordinates through `ports_record`, or through `port_reference_h5` with `port_nodes`. ERPA omits event-aligned animal positions when estimating port locations during drift fitting because those positions contain the timing error being measured.

On the `MW02` recording, `estimate_frame_rate` found +86 ppm (bootstrap 95% confidence interval: 80 to 102 ppm), corresponding to an effective rate of 25.0022 Hz (+90 ppm from center entries alone and +92 ppm from choice entries alone). Applying this rate reduced the median animal-to-port distance at port entries from 107 px to 69 px and corrected an 8-frame lag by the end of the hour.

## Interpreting the Drift Report

`print(drift_estimate)` formats a diagnostic summary from the returned `ClockDriftEstimate` object. `drift_estimate.as_dict()` exports a flat dictionary suitable for a multi-session quality control (QC) table:

| Attribute / Property | Meaning & Units |
|---|---|
| `drift_ppm` | Fitted relative clock-rate difference (ppm). Positive values indicate that behavioral events occur progressively later in the video than `framerate` predicts. |
| `drift_ppm_ci` | Bootstrap 95% confidence interval `(low, high)` for `drift_ppm` (ppm; `None` when `n_boot=0`). |
| `effective_framerate` | Video frames per behavior-clock second (`framerate * (1 + drift_ppm * 1e-6)`, in Hz). |
| `drift_frames` | Total accumulated shift from the first trial to the last (`drift_ppm * 1e-6 * span_s * framerate`), in video frames. |
| `offset_s` | Fitted constant time shift at the anchor event (s). Use it only as a sanity check on `frame0_time`; do not add it blindly to `frame0_time`. |
| `cost_nominal_px`, `cost_px` | Median distance from centroid to port at scored events before (0 ppm, 0 s offset) and after fitting (px). |
| `drift_ppm_center`, `drift_ppm_choice` | Independent drift fits using only center entries or only choice entries (ppm). |
| `block_slope_ppm`, `block_r2` | Linear trend slope (ppm) and $R^2$ across `n_blocks` (default `10`) sequential trial blocks, testing whether drift accrued at a steady rate. |
| `flags` | Tuple of plain-language warning strings (empty when every diagnostic check passes). |

Inspect `drift_estimate.flags` first, and apply a drift correction only when all four checks agree:

1. **Nonzero confidence interval:** `drift_estimate.ci_excludes_zero` is `True`, and `abs(drift_frames)` exceeds roughly 1 frame.
2. **Event consistency:** `drift_ppm_center` and `drift_ppm_choice` agree closely (within ~30 ppm).
3. **Clear spatial improvement:** `cost_px` drops substantially below `cost_nominal_px`.
4. **Visual confirmation:** Spot-checking several late-session port entries in the video confirms that the corrected frames match physical port entry.

Keep two physical interpretations in mind:

- **`effective_framerate` calibrates the relative rate between two clocks, not the camera alone:** Behavioral data alone cannot distinguish whether the camera ran slightly fast or the controller ran slightly slow.
- **Avoid applying `offset_s` automatically:** An animal's tracked ear or head centroid often reaches minimum distance to the port slightly after its nose breaks the photobeam. Because `offset_s` absorbs that biological approach geometry, shifting `frame0_time` by `offset_s` misaligns beam-break onset.

## Applying the Drift Correction Without Double-Counting

ERPA supports two equivalent ways to apply the calibration. **Choose one route, never both:**

| Calibration Route | `RigConfig.framerate` | `drift_ppm` Argument | Kinematic Effect |
|---|---|---|---|
| **`drift_ppm`** | Nominal camera rate (e.g., 25.0 Hz) | Fitted drift (e.g., 86.0 ppm) | Shifts event-to-frame mapping only; frame-to-frame speeds (cm/s) and turning rates (rad/s) stay on the camera's native time base. |
| **`effective_framerate`** | Effective rate (e.g., 25.0022 Hz) | `0.0` | Shifts event-to-frame mapping and scales video-derived speeds and turning rates by `1 + drift_ppm * 1e-6`. |

The code below demonstrates how to apply drift correction using the nominal camera frame rate and passing `drift_ppm`. The ERPA Tutorial instead uses the `effective_framerate` approach.

```python
from erpa import RigConfig
from erpa.core.ports import read_saved_port_geometry
from erpa.preprocessing import process_session

nominal_rig_config = RigConfig(
    posterior_nodes=("leftear", "rightear"),
    centroid_nodes=("leftear", "rightear"),
    heading_node=None,
    framerate=25.0,         # nominal camera rate in Hz
    port_spacing_cm=4.0,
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
    frame0_time=4.0,
    sync_time_s=5.984,
    config=nominal_rig_config,
    ports_record=saved_ports[("MW02", "2026-03-18")],
    drift_ppm=86.0,         # fitted drift rate in ppm from estimate_frame_rate
)
```

**Warning:** Setting `RigConfig(framerate=25.0022)` *and* passing `drift_ppm=86.0` applies the drift correction twice. Under either route, `sampling` and `rt` in `*_Scalars.csv` come directly from the behavioral CSV and remain unchanged. Whenever you update `drift_ppm` or `frame0_time`, rerun `process_session` and resave all five session files together so pose QC, scalar metrics, and continuous traces share the updated windows.

## Verifying Residual Drift on a Loaded Session

Use `load_session` with `estimate_clock_drift` to check the remaining clock error (`residual_drift_ppm`) on in-memory session arrays:

```python
from erpa import RigConfig, estimate_clock_drift, load_session
from erpa.core.ports import read_saved_port_geometry

nominal_rig_config = RigConfig(
    posterior_nodes=("leftear", "rightear"),
    centroid_nodes=("leftear", "rightear"),
    heading_node=None,
    framerate=25.0,
    port_spacing_cm=4.0,
)
saved_ports = read_saved_port_geometry(
    "data/MW02_2026-03-18_Ports.json",
    "data/MW02_2026-03-18_Port_Centers.csv",
)

trials, behavior_df, session_series, ports_px, anchor_video_s = load_session(
    "data/MW02_2026-03-18_Pose.h5",
    "data/MW02_2026-03-18_Trials.csv",
    frame0_time=4.0,
    sync_time_s=5.984,
    config=nominal_rig_config,
    ports_record=saved_ports[("MW02", "2026-03-18")],
    drift_ppm=86.0,
)

drift_check = estimate_clock_drift(
    behavior_df,
    session_series,
    ports_px,
    anchor_video_s,
    sync_time_s=5.984,
    n_boot=0,
)
print(drift_check.applied_drift_ppm, drift_check.residual_drift_ppm)
```

`residual_drift_ppm` equals `drift_ppm - applied_drift_ppm` and sits near 0 ppm when the correction is applied. Because `load_session` operates on interpolated session centroid series rather than raw SLEAP tracks, `estimate_clock_drift` can differ by a few ppm from `estimate_frame_rate`. This check verifies that your parameter propagated correctly rather than providing an independent validation dataset.

## Methodological Limits

- **Constant camera frame rate required:** Linear `drift_ppm` applies only to constant-frame-rate recordings and cannot correct variable-frame-rate recordings, such as USB webcams that drop frames dynamically without hardware frame timestamps.
- **Stable port-approach posture assumed:** If satiety or fatigue systematically alters how deeply the animal enters the ports late in the session, the fit can confound postural shift with clock drift.
- **Hardware transistor-transistor logic (TTL) synchronization preferred:** Behavioral drift calibration rescues recordings that lack frame-level hardware sync pulses; it complements rather than replaces a hardware trigger.
- **Bounded grid search:** By default, the search spans `max_abs_drift_ppm=400.0` (ppm) and `max_abs_offset_s=1.0` (s). Your nominal `framerate` and `frame0_time` must already fall within those bounds; estimates that reach a boundary trigger a warning in `flags`.
- **Minimum event count and uniform scoring envelope:** At least `min_trials=30` center entries or 30 choice entries must have complete tracking across every frame that any candidate `(offset_s, drift_ppm)` pair in the search grid can visit. Excluded event counts appear in `n_center_excluded` and `n_choice_excluded`.
- **Local bootstrap uncertainty:** `drift_ppm_ci` quantifies variability around the best grid minimum. It cannot rule out an aliased match several trials away if `frame0_time` was matched to the wrong trial.

See [Validation](validation.md) for synthetic drift-recovery tests.

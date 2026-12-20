# Inputs: Behavioral data over trials

Event-Related Pose Analysis (ERPA) reads one comma-separated values (CSV) file per behavioral session. Each file contains one row per trial and omits any saved row-index column; export from `pandas` with `index=False`. `load_behavior_csv` checks every column against strict timing and coding rules. Verify the required column names before passing data to ERPA.

## Trial Table Columns

| Column | Required | Behavioral Meaning and Units |
|---|---|---|
| `animal_id` | Yes | Subject identifier read as text so `"001"` remains distinct from `"1"`. Every row in one file must carry the same value, matching `animal_id` in `process_session`. |
| `trial` | Yes | Original integer trial number, unique within the session file. ERPA preserves this number unchanged in every output table. |
| `time` | Yes | Center-port entry timestamp on the behavioral controller clock (`s`). Values must increase strictly from row to row. In tasks without a sampling hold (`has_sampling=False`), `time` marks center-port exit. |
| `sampling` | Yes | Stimulus-sampling or hold duration from center entry to center exit (`s`). Values must be finite and nonnegative; omit this column only when `has_sampling=False`. |
| `rt` | Yes | Reaction (movement) time from center exit to choice-port entry (`s`). Values must be finite and nonnegative. |
| `target` | Yes | Rewarded choice side (`0` for left, `1` for right). In two-offer value tasks, record the side offering the higher reward value. |
| `choice` | Yes | Chosen port side (`0` for left, `1` for right). |
| `error` | Yes | Choice outcome flag: `1` when `choice` differs from `target`, and `0` when `choice` equals `target`. |
| `trial_type` | No | Experimenter-defined trial category code. ERPA passes this column through without interpretation. |
| `cue` | No | Experimenter-defined sensory cue code. ERPA passes this column through without interpretation. |
| `retrieval` | No | Elapsed time from choice entry to reward-port entry (`s`). Finite nonnegative values add a `reward_entry` event at `time + sampling + rt + retrieval`, whereas blank (`NaN`) cells omit `reward_entry` on that trial. |

Any additional columns pass straight through into the saved session record and `*_Scalars.csv` table, where they are available for group comparisons in functional data analysis and motif summaries. Custom columns cannot overwrite ERPA's computed scalar measure names or reuse these internal trial-record field names: `idx`, `centroid`, `head_angle`, `lin_vel`, `ang_vel`, `nodes`, `t`, `events`, `event_times`, `quant_error`, `window`, `framerate`, `node_names`, `timestamps`, `frame_times`, `behavior_time_s`, and `decision_segment_valid`.

When reading or editing a trial CSV in `pandas`, always pass `dtype={"animal_id": str}` to preserve leading zeros in subject identifiers. For example, the first two rows of `data/MW02_2026-03-18_Trials.csv` appear as follows:

```text
animal_id,trial,time,sampling,rt,trial_type,cue,target,choice,error
MW02,0,5.984,0.164,0.496,0,1,1,1,0
MW02,1,13.778,0.125999999999999,0.222,0,1,1,1,0
```

## Automated File Checks

`load_behavior_csv` validates the entire CSV on load and reports column and trial numbers when any check fails:

- **Missing, unnamed, or duplicate columns:** A required column is absent, an `Unnamed:` column appears (typically from saving a `pandas` index without `index=False`), a column name repeats, or the file contains zero trials.
- **Invalid trial identifiers:** `trial` values are non-integer or duplicated, or `animal_id` is blank, varies across rows, or disagrees with the `animal_id` argument.
- **Non-increasing or invalid timestamps:** `time` contains missing or non-finite values, or fails to increase strictly from one row to the next.
- **Invalid intervals:** `sampling` or `rt` is missing, non-numeric, infinite, or negative, or `retrieval` is negative or infinite where provided.

```python
from erpa import load_behavior_csv

trials_df = load_behavior_csv(
    "data/MW02_2026-03-18_Trials.csv",
    animal_id="MW02",
)
print(len(trials_df), "validated trials")
```

For more details on this function, see `erpa/core/load_behavior_csv.md`.

## Synchronizing Behavioral Timestamps to Video Time

Two synchronization parameters tie the behavioral controller clock to the video clock at a single verified event, typically the center-port entry of one early trial inspected directly in the video:

- **`sync_time_s`:** Timestamp of the reference event on the behavioral controller clock (`s`). For `MW02`, this value is 5.984 s, corresponding to the center entry of trial `0`.
- **`frame0_time`:** Timestamp of that exact same physical event in the video recording (`s`). For `MW02`, this value is 4.0 s.

Every behavioral timestamp $T$ (`s`) converts to video time (`s`) through a linear clock mapping:

```text
video_time_s = (T - sync_time_s) * (1 + drift_ppm * 1e-6) + frame0_time
```

Here `drift_ppm` is the relative clock-rate drift in parts per million (`ppm`; default `0.0`). Because this equation anchors directly to `sync_time_s` rather than row position, excluding early trials from the CSV leaves the video alignment of later trials unchanged. `load_session`, `process_session`, `estimate_frame_rate`, and `estimate_clock_drift` all accept `frame0_time`, `sync_time_s`, and `drift_ppm`. See [Frame rate and alignment](frame_rate_and_alignment.md) for estimating and verifying clock drift.

## Tasks Without a Stimulus-Sampling Period

If your task has no distinct center-port hold period, center entry and center exit occur at the same instant. In this case, pass `has_sampling=False` to `load_behavior_csv`, `load_session`, `process_session`, or `estimate_frame_rate`:

- **`time` marks departure:** Record the center-exit timestamp (`s`) in the `time` column. Center entry and center exit then map to the same video time.
- **`sampling` is omitted or all zeros:** Omit the `sampling` column altogether or set every row to `0`. ERPA populates `sampling = 0.0` in memory. If any row contains a nonzero or missing `sampling` value when `has_sampling=False`, `load_behavior_csv` raises a `ValueError` to prevent silently overwriting an unmeasured hold duration with zero.

```python
import pandas as pd
from pathlib import Path
import tempfile
from erpa import load_behavior_csv

temp_csv_path = Path(tempfile.gettempdir()) / "no_hold_trials.csv"
pd.DataFrame({
    "animal_id": ["R01", "R01"],
    "trial": [1, 2],
    "time": [10.250, 18.600],
    "rt": [0.420, 0.510],
    "target": [0, 1],
    "choice": [0, 1],
    "error": [0, 0],
}).to_csv(temp_csv_path, index=False)

behavior_no_hold_df = load_behavior_csv(temp_csv_path, has_sampling=False)
print(behavior_no_hold_df[["trial", "time", "sampling", "rt"]])
```

## Selecting Trial Subsets for Curve Registration

Any custom categorical column included in your trial CSV can filter the trials used to build the speed-registration template (`lin_vel_lag`) when `add_fda=True`. Pass a dictionary such as `fda_where={"trial_type": 1}` or `fda_where={"condition": "control"}` to `process_session`, or set `FDA_WHERE` in `notebooks/Preparation/1_process_sessions.ipynb`. Unselected trials remain in all output tables with `NaN` for `lin_vel_lag`. By default (`fda_where=None`), all retained trials enter the registration fit. See [Functional data analysis](fda.md) for curve-fitting and group-comparison details.

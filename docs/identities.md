# Trial Identities Across Animals and Sessions

Event-Related Pose Analysis (ERPA) identifies every behavioral trial using a three-column composite key shared across the input trial CSV and all five outputs of `process_session`.

| Column | Role in Experimental Datasets |
|---|---|
| `animal_id` | Subject identifier containing one unique text label per session trial file, such as `"MW02"` or `"001"`. |
| `session_id` | Recording session identifier, such as an International Organization for Standardization (ISO) date `"2026-03-18"` or session code `"day_04"`. |
| `trial` | Original integer trial number from the behavioral controller log, preserved without renumbering. |

These identifiers act strictly as labels and impose no species or naming-format assumptions.

## Rules for Joining and Pooling Trial Tables

- **Combine all three columns in multi-session datasets:** Because `trial` numbers restart in every session (for example, trial `0` appears in every recording), `trial` is unique only within a single session. Whenever you pool sessions or animals, group and merge tables on `["animal_id", "session_id", "trial"]`.
- **Keep identifiers as strings:** ERPA stores `animal_id` and `session_id` as text so subject `"001"` remains distinct from `"1"` and `"NA"` stays a literal string rather than a missing value. When loading `*_Scalars.csv` with `pandas.read_csv`, pass `dtype={"animal_id": str, "session_id": str}` or use `erpa._identity.read_identity_csv`. Parquet files preserve string types automatically.
- **Alternative subject column names remain ordinary metadata:** Columns named `rat`, `mouse`, `subject`, or `participant` pass through as trial metadata rather than ERPA identity keys.

Processed tables also include two convenience columns:

- **`idx`:** Zero-based row position of the trial in the session's original behavioral CSV file (`0, 1, 2, ...`). Like `trial`, `idx` repeats across sessions.
- **`trial_uid`:** A single JSON-encoded text string combining all three identifiers, such as `'["MW02","2026-03-18",0]'`. This key guarantees uniqueness across pooled sessions even when animal or session names contain underscores or hyphens.

## Functions That Default to Legacy Column Names

Earlier ERPA releases named the identity columns `animal`, `session`, and `absolute_trial`. Several standalone analysis and plotting functions retain those legacy names as default parameter values for backward compatibility. When calling these functions directly on tables written by `process_session` or `merge_processed_sessions`, pass the modern column names explicitly:

| Function and Module | Legacy Default(s) | Arguments to Pass for `process_session` Tables |
|---|---|---|
| `compute_metric_table` (`erpa.trajectory_analysis`) | `keys=("animal", "session", "trial")`, `animal_col="animal"` | `keys=("animal_id", "session_id", "trial")`, `animal_col="animal_id"` |
| `compare_groups` (`erpa.trajectory_analysis`) | `animal_col="animal"` | `animal_col="animal_id"` |
| `continuous_paths` (`erpa.trajectory_analysis`) | `trial_keys=("animal", "session", "absolute_trial")` | `trial_keys=("animal_id", "session_id", "trial")` |
| `continuous_curves` (`erpa.spatiotemporal.curves`) | `trial_keys=("animal", "session", "absolute_trial")` | `trial_keys=("animal_id", "session_id", "trial")` |
| `register_signals` (`erpa.fda`) | `trial_keys=("animal", "session", "absolute_trial")`, `group_by="animal"` | `trial_keys=("animal_id", "session_id", "trial")`, `group_by="animal_id"` (or `group_by=None`) |
| `sample_continuous_at_events` (`erpa_dynamics.continuous`) | `trial_col="idx"`, `group_cols=None` | `group_cols=["animal_id", "session_id", "trial"]` |
| `select_extremes`, `plot_extremes`, `take_continuous_paths`, `assign_tertiles`, `select_tertiles`, `plot_tertiles`, `make_port_frames` (`erpa.plotting.trajectory_analysis`) | `keys=("animal", "session", "trial")`, `animal_col="animal"`, `session_cols=("animal", "session")`, `by=("animal",)` | `keys=("animal_id", "session_id", "trial")`, `animal_col="animal_id"`, `session_cols=("animal_id", "session_id")`, `by=("animal_id",)` |

Four high-level functions in `erpa.fda` detect shared identity columns automatically: `fpca_summary`, `select_trials`, `decision_frame_paths`, and `align_scalar_metadata`. Each accepts `on=["animal_id", "session_id", "trial"]` to enforce explicit multi-session key matching. Similarly, `prepare_movement_trials` and `load_movement_trials` in `erpa_dynamics.analysis` detect `animal_id`, `session_id`, and `trial` automatically and also accept `group_cols=["animal_id", "session_id", "trial"]`.

```python
import pandas as pd
from erpa_dynamics.continuous import sample_continuous_at_events

continuous_df = pd.read_parquet("data/MW02_2026-03-18_Continuous.parquet")
trial_keys = ["animal_id", "session_id", "trial"]

exit_speed_df = sample_continuous_at_events(
    continuous_df,
    measures=["lin_speed"],
    group_cols=trial_keys,
    events={"center_exit": "center_exit_time_s"},
    method="linear",
)
print(exit_speed_df[[*trial_keys, "lin_speed__center_exit"]].head(3))
```

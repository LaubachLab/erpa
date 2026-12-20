## `load_behavior_csv`

`load_behavior_csv(behavioral_csv, *, has_sampling=True, animal_id=None, drop_bad_trials=False, renumber_trials=False, write_trial_log=True, log_csv=None)` reads and validates a single session's behavioral trial CSV and returns a clean `pandas.DataFrame` with one row per trial.

### Expected Format
- **Required columns:** `animal_id`, `trial`, `time`, `sampling`, `rt`, `target`, `choice`, and `error`, with no saved row index.
- **Optional columns:** `trial_type`, `cue`, and `retrieval`. The function also retains any additional metadata columns unchanged.
- **Task without sampling:** Set `has_sampling=False` when `time` marks center exit. In that mode, `sampling` must be absent or zero, and the function populates it with `0.0`.
- **Animal check:** Pass `animal_id` to verify that rows match a specific subject.

### Validation
1. **File-level checks (stop immediately):** The function immediately rejects empty files, unnamed index columns, duplicate or missing required columns, collisions with computed ERPA fields, session-wide `animal_id` mismatches, and non-integer or duplicate `trial` numbers.
2. **Trial-level checks (two-pass):**
   - **Pass 1 (single-row):** The function collects all rows with missing or mismatched `animal_id`, non-numeric values, non-finite `time`, negative or non-finite `sampling` or `rt`, `target`, `choice`, or `error` outside `{0, 1}`, or negative or infinite `retrieval`.
   - **Pass 2 (time order):** The function checks that `time` strictly increases across the rows that passed Pass 1, preventing a single corrupt timestamp from falsely flagging the next trial.

When the function detects trial-level issues, it prints a summary listing affected trials by condition alongside the combined list of problematic trials.

### Handling Problematic Trials
- **Default (`drop_bad_trials=False`):** The function prints the full issue report and raises a `ValueError` so the user can inspect and fix the source CSV.
- **Drop and continue (`drop_bad_trials=True`):** The function removes flagged rows and returns the remaining valid trials with standardized data types (dtypes): `str` for `animal_id`; `int64` for `trial`, `target`, `choice`, and `error`; and `float` for time columns.
- **Renumbering (`renumber_trials=True`):** The function overwrites `trial` with consecutive integers (`1..N`).
- **Trial log:** Whenever the function drops or renumbers trials and `write_trial_log=True`, it writes `<behavioral_csv_stem>_trial_log.csv` (or `log_csv` if specified). The log file contains the columns `original_trial`, `revised_trial`, and `reason`, with semicolon-separated failed rules for dropped rows and blank entries for kept rows.

### Return Value
The function returns a `pandas.DataFrame` with reset integer indices. It stores session metadata in `df.attrs["behavior_config"]` under the keys `has_sampling`, `dropped_trials`, and `renumbered`.

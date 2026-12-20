# Exporting Packed Motif Trials to the Session Viewer

Motif searches operate on `MovementTrials` objects, which trim trials to the decision window from center entry through choice entry and lay them end to end with not-a-number (`NaN`) separator columns. Because `erpa-viewer` requires standard session files, `save_packed_for_viewer` and `packed_to_viewer_frame` in `erpa_dynamics.analysis` unpack those trials back into ERPA session files or frame-by-frame tables in their recorded physical units. Read [The eight movement signals](MOVEMENT_MEASURES.md) first for signal definitions and `angle_reference` conventions.

## What `save_packed_for_viewer` Writes

`save_packed_for_viewer` writes a self-contained three-file session bundle with a new stem suffix (default `suffix="_Motifs"`):

- **`<stem><suffix>_Continuous.parquet`:** A new frame-by-frame table covering center entry (`time_s = 0.0` s) through choice entry (`time_s = decision_duration_s`), containing all eight movement signals in their recorded units of `cosine`, `sine`, `rad/s`, and `cm/s`, plus any extra display measures. The exporter strips between-trial `NaN` separators, while missing tracking frames inside a trial remain `NaN`.
- **`<stem><suffix>_ERPA.joblib`:** An unmodified copy of the source session's `*_ERPA.joblib` file so full two-dimensional (2D) trajectories remain available in the arena panel.
- **`<stem><suffix>_Scalars.csv`:** An unmodified copy of the source session's `*_Scalars.csv` table.

The exporter preserves source files without modification. It validates every export with the Viewer's session loader before installation, and `erpa-viewer` displays the intersection of trials present across all three files.

## Exporting a Single Session for `erpa-viewer`

```python
import tempfile
from pathlib import Path
from erpa_dynamics.analysis import load_movement_trials, save_packed_for_viewer

source_parquet = Path("data/MW02_2026-03-18_Continuous.parquet")
sampling_rate_hz = 25.0
packed_trials = load_movement_trials(
    source_parquet,
    fs=sampling_rate_hz,
    angle_reference="chosen_axis",
)

export_dir = Path(tempfile.mkdtemp(prefix="viewer_exports_"))
exported_parquet = save_packed_for_viewer(
    packed_trials,
    source_parquet,
    output_dir=export_dir,
    suffix="_MotifsAxis",
)
print(exported_parquet.name)
```

Open `exported_parquet` in `erpa-viewer`, or pass it to `plot_erpa_trial(exported_parquet, trial=...)` for a static publication figure. The top time-series panels display the eight movement signals with labels stating the active `angle_reference` and physical units.

- **Suffix and overwrite safety:** `suffix` must begin with `"_"` and contain no path separators. The exporter preserves existing exports unless you pass `overwrite=True` or choose a new `suffix`.
- **Always export to a dedicated `output_dir`:** When `output_dir=None`, `save_packed_for_viewer` writes the three `_Motifs` files next to the source files. A subsequent glob such as `Path("data").glob("*_Continuous.parquet")` then matches both the original session and the exported session, causing pooled loaders to fail on duplicate trials.

## Overlaying Additional Continuous Measures (`include_measures`)

Pass `include_measures` to append extra numeric columns from the source `*_Continuous.parquet` table into the Viewer export. The exporter aligns extra measures strictly by trial identity and exact entry-relative timestamp (`time_s - center_entry_time_s` within $10^{-8}\text{ s}$) rather than by row position. It copies these values verbatim without re-smoothing, mirroring, or altering the motif search.

`COMPARISON_MEASURES` groups three useful diagnostic traces:

| Measure | Behavioral meaning | Continuous profile required |
|---|---|---|
| `heading_choice_contrast` | Cosine alignment of the head toward the chosen port minus alignment toward the unchosen port ($[-2, +2]$). | `"standard"` or `"all"` |
| `movement_choice_contrast` | Cosine alignment of movement direction toward the chosen port minus alignment toward the unchosen port ($[-2, +2]$). | `"standard"` or `"all"` |
| `deviation_from_center_entry_norm` | Change in choice-axis position relative to the animal's position at center entry ($0$ at center entry, in port spacings). | `"all"` (`process_session(..., continuous_measures="all")`) |

For sessions saved with the default `"standard"` profile, both `heading_choice_contrast` and `movement_choice_contrast` are available immediately. Pass `include_measures="all"` to include every saved numeric signal. For sessions processed with `continuous_measures="all"`, you can pass `include_measures=COMPARISON_MEASURES`:

```python
import tempfile
from pathlib import Path
from erpa_dynamics.analysis import load_movement_trials, save_packed_for_viewer

source_parquet = Path("data/MW02_2026-03-18_Continuous.parquet")
sampling_rate_hz = 25.0
packed_trials = load_movement_trials(
    source_parquet,
    fs=sampling_rate_hz,
    angle_reference="chosen_axis",
)

export_dir = Path(tempfile.mkdtemp(prefix="viewer_compare_"))
exported_compare = save_packed_for_viewer(
    packed_trials,
    source_parquet,
    output_dir=export_dir,
    suffix="_MotifsCompare",
    include_measures=["heading_choice_contrast", "movement_choice_contrast"],
)
print(exported_compare.name)
```

Requesting a column name absent from the source file raises a `ValueError`.

## Searching a Signal Subset While Exporting All Eight Channels

`search_signals` selects which channels determine window eligibility, standardization, and motif distances. In contrast, `context_signals` carries unselected channels inside `MovementTrials.context` for `plot_motif`. Even when `search_signals` contains only two channels, `save_packed_for_viewer` always writes all eight movement signals. It recovers any omitted channels from `packed.context` or `source_session` and verifies that packed values match the source file:

```python
import tempfile
from pathlib import Path
from erpa_dynamics.analysis import (
    MOVEMENT_SIGNALS,
    discover_lama,
    load_movement_trials,
    plot_motif,
    save_packed_for_viewer,
)

source_parquet = Path("data/MW02_2026-03-18_Continuous.parquet")
sampling_rate_hz = 25.0
packed_head = load_movement_trials(
    source_parquet,
    fs=sampling_rate_hz,
    angle_reference="chosen_axis",
    search_signals=["head_to_chosen_cos", "head_to_chosen_sin"],
    context_signals=[*MOVEMENT_SIGNALS, "heading_choice_contrast"],
)

# Run LAMA with a 5-frame (0.20 s at 25 Hz) motif window (requires .[motifs])
motif_window_frames = 5
result = discover_lama(packed_head, m=motif_window_frames, n_jobs=1, progress=False)
k_members = min(result.candidates)  # placeholder set size; choose k via surrogate test
fig = plot_motif(
    result,
    k_members,
    signals=[*MOVEMENT_SIGNALS, "heading_choice_contrast"],
)

export_dir = Path(tempfile.mkdtemp(prefix="viewer_head_"))
exported_head = save_packed_for_viewer(
    result.packed,
    source_parquet,
    output_dir=export_dir,
    suffix="_HeadSearch",
    include_measures=["heading_choice_contrast"],
)
```

## Building an In-Memory DataFrame Without Session Companions

To unpack `MovementTrials` into a tidy frame-by-frame `pandas.DataFrame` without copying `*_ERPA.joblib` and `*_Scalars.csv`, call `packed_to_viewer_frame` directly:

```python
from pathlib import Path
from erpa_dynamics.analysis import load_movement_trials, packed_to_viewer_frame

source_parquet = Path("data/MW02_2026-03-18_Continuous.parquet")
sampling_rate_hz = 25.0
packed_trials = load_movement_trials(
    source_parquet,
    fs=sampling_rate_hz,
    angle_reference="chosen_axis",
)

viewer_df = packed_to_viewer_frame(
    packed_trials,
    continuous=source_parquet,
    include_measures=["heading_choice_contrast"],
)
print(viewer_df[["trial", "motif_trial_row", "time_s", "lin_speed"]].head(3))
```

`motif_trial_row` maps every frame row back to its trial index in `packed_trials.meta`. `viewer_df.attrs["erpa_movement_export"]` stores export provenance, including `angle_reference`, `search_signals`, `fs`, and preparation parameters. Saving with `viewer_df.to_parquet(...)` preserves these attributes, whereas saving to CSV discards them.

## Reloading an Exported Session for Motif Search

You can pass an exported `*_Motifs_Continuous.parquet` file back into `load_movement_trials`, provided you request the **same** `angle_reference` recorded in the file's Parquet metadata:

```python
import tempfile
from pathlib import Path
from erpa_dynamics.analysis import (
    MOVEMENT_SIGNALS,
    load_movement_trials,
    save_packed_for_viewer,
)

source_parquet = Path("data/MW02_2026-03-18_Continuous.parquet")
sampling_rate_hz = 25.0
packed_trials = load_movement_trials(
    source_parquet,
    fs=sampling_rate_hz,
    angle_reference="chosen_axis",
)
export_dir = Path(tempfile.mkdtemp(prefix="viewer_reopen_"))
exported_parquet = save_packed_for_viewer(
    packed_trials,
    source_parquet,
    output_dir=export_dir,
)

reopened_trials = load_movement_trials(
    exported_parquet,
    fs=sampling_rate_hz,
    angle_reference="chosen_axis",
    search_signals=MOVEMENT_SIGNALS,
)
print(reopened_trials.raw.shape)
```

Requesting `angle_reference="chosen_port"` on a `"chosen_axis"` export raises a `ValueError` because the saved cosines and sines cannot be rotated into the animal-to-port bearing frame without the original radian error columns. Always return to the original `*_Continuous.parquet` file to switch `angle_reference`.

## Exporting Multi-Session Pooled Motif Searches

Because each `erpa-viewer` bundle represents one recorded session (`*_ERPA.joblib`), export pooled `MovementTrials` one source session per call. When `pooled_trials` is loaded from file paths, `save_packed_for_viewer` automatically selects the trials matching each `source_file`:

```python
import tempfile
from pathlib import Path
from erpa_dynamics.analysis import load_movement_trials, save_packed_for_viewer

continuous_files = sorted(Path("data").glob("*_Continuous.parquet"))
sampling_rate_hz = 25.0
pooled_trials = load_movement_trials(
    continuous_files,
    fs=sampling_rate_hz,
    angle_reference="chosen_axis",
)

export_dir = Path(tempfile.mkdtemp(prefix="viewer_pooled_"))
kept_sources = set(pooled_trials.meta["source_file"])
for session_file in continuous_files:
    if str(session_file.resolve()) in kept_sources:
        save_packed_for_viewer(pooled_trials, session_file, output_dir=export_dir)
```

- **In-memory pooled tables (`prepare_movement_trials`):** When trials are packed from an in-memory `DataFrame` without `source_file` paths, select one session per export call via `session_filter={"animal_id": "MW02", "session_id": "2026-03-18"}`. Filter by both animal and session rather than by `trial` number alone, because trial numbers repeat across sessions.
- **Pooled DataFrame export:** `packed_to_viewer_frame` accepts multi-session `MovementTrials` directly without `session_filter`, retaining `animal_id`, `session_id`, and `trial` across all pooled trials.

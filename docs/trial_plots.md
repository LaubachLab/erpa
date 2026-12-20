# Single-Trial Trajectory and Movement Signals

`plot_erpa_trial` renders a single behavioral trial using the exact layout and colorblind-safe Okabe-Ito styling of the interactive ERPA Viewer. It places the 2D arena path with port markers and head-orientation vectors on the left, paired with stacked frame-by-frame time-series panels and vertical event markers for `center_entry`, `center_exit`, and `choice_entry` on the right.

The function reads saved session files directly without recomputing kinematic signals. At display time, it shifts decision-anchored `decision_cumulative_*` and `decision_time_*` curves so they start at 0 at `center_entry`, matching `erpa-viewer` while leaving saved tables unchanged. It requires only `matplotlib` and `seaborn` (`pip install -e ".[plotting]"`), with no Qt (`PySide6`) graphical user interface (GUI) dependency.

## Plotting One Trial From Python

```python
import matplotlib.pyplot as plt
import pandas as pd
from erpa.plotting.plot_erpa_trial import plot_erpa_trial

scalars_df = pd.read_csv(
    "data/MW02_2026-03-18_Scalars.csv",
    dtype={"animal_id": str, "session_id": str},
)
first_trial_num = int(scalars_df["trial"].iloc[0])

trial_fig = plot_erpa_trial(
    "data/MW02_2026-03-18_ERPA.joblib",
    trial=first_trial_num,
    trajectory_range="decision",    # draw path from center entry through choice entry
)
trial_fig.savefig(f"trial_{first_trial_num}.svg", bbox_inches="tight")
plt.close(trial_fig)
```

Pass the path to *any* companion file of a saved single session, whether `*_ERPA.joblib`, `*_Scalars.csv`, or `*_Continuous.parquet`. `plot_erpa_trial` automatically locates the remaining companion files in the same folder. The requested `trial` must be a retained trial present across all three files. Call `plt.show()` in an interactive script or notebook to display the returned `matplotlib.figure.Figure`.

## Figure Customization Options

| Parameter | Visual & Alignment Effect | Default |
|---|---|---|
| `measures` | Sequence of continuous column names to plot from top to bottom; every named column must exist in `*_Continuous.parquet`. When `None`, plots the Viewer's 5 standard signals present in the table: `choice_axis_progress_norm`, `lin_speed`, `choice_axis_velocity_norm_s`, `cross_track_velocity_norm_s`, and `heading_choice_contrast`; or it plots the 8 motif-discovery signals on sessions exported by `save_packed_for_viewer`. | `None` (Viewer defaults) |
| `trajectory_range` | Spatial path segment drawn in the arena panel. `"full"` draws the entire saved trial window, whereas `"decision"` crops the 2D path to center entry through choice entry; time-series panels remain uncropped unless `xlim` is set. | `"full"` |
| `align` | Event placed at 0.0 s on the time-series horizontal axis: `"saved"`, `"center_entry"`, `"center_exit"`, or `"choice_entry"`. | `"saved"` |
| `xlim` | `(t_min_s, t_max_s)` tuple restricting the visible time range of the signal panels (s). | `None` (full saved window) |
| `xtick_step` | Spacing between major time-axis ticks (s). | `None` (automatic) |
| `heading_every` | Stride in video frames between drawn head-direction markers along the trajectory. `1` draws every frame; raise to `3` or `5` for high-speed video. | `1` |
| `compact_labels` | `True` shows concise human-readable panel titles; `False` appends exact `*_Continuous.parquet` column names. | `True` |
| `figsize` | `(width_in, height_in)` figure dimensions, in inches. | `None` (Viewer default layout) |
| `trial_column` | Column in `*_Scalars.csv` used to match `trial`, such as `"trial"`, `"idx"`, or `"trial_uid"`. | `"trial"` |

Requesting a signal name absent from `*_Continuous.parquet` raises a `KeyError` rather than silently substituting another column. Sessions exported by `save_packed_for_viewer` automatically label the active `angle_reference` (`"chosen_axis"` or `"chosen_port"`) and physical units on each panel. See [Show motif signals in the Viewer](../erpa_dynamics/analysis/PACKED_TO_VIEWER.md).

## Batch-Rendering Multiple Trials Without Reloading Disk Files

Because `plot_erpa_trial` reloads the `.joblib`, `.csv`, and `.parquet` files on every call, load the session once with `resolve_session` and `load_viewer_session`, then call `figure_for_trial` for each trial:

```python
import matplotlib.pyplot as plt
from erpa.extras.viewer.viewer_core import load_viewer_session, resolve_session
from erpa.plotting.plot_erpa_trial import figure_for_trial

session_files = resolve_session("data/MW02_2026-03-18_ERPA.joblib")
viewer_data = load_viewer_session(session_files)

for trial_num in viewer_data.scalars["trial"].head(3):
    batch_fig = figure_for_trial(
        viewer_data,
        int(trial_num),
        align="center_exit",
        trajectory_range="decision",
    )
    batch_fig.savefig(f"trial_{int(trial_num)}.png", dpi=200, bbox_inches="tight")
    plt.close(batch_fig)
```

## Generating Figures From the Command Line (`erpa-plot-trial`)

Installing ERPA registers the `erpa-plot-trial` command-line entry point:

```bash
# List every plottable continuous signal stored in the session:
erpa-plot-trial data/MW02_2026-03-18_ERPA.joblib --list-measures

# Export a retained trial aligned to center exit with full column labels:
erpa-plot-trial data/MW02_2026-03-18_ERPA.joblib --trial 12 \
  --trajectory-range decision --align center_exit \
  --full-labels --output trial_12.svg --no-show
```

`--list-measures` prints all plottable continuous signal columns and exits without requiring `--trial`. `--output` writes `.svg` with editable text via `svg.fonttype="none"`, `.pdf` with TrueType fonts via `pdf.fonttype=42`, or `.png` at 300 dots per inch (DPI) according to the file extension. `--no-show` suppresses the interactive plot window for headless servers.

# ERPA: Event-Related Pose Analysis

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![tests](https://github.com/LaubachLab/erpa/actions/workflows/tests.yml/badge.svg)](https://github.com/LaubachLab/erpa/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21109635.svg)](https://doi.org/10.5281/zenodo.21109635)

How should we represent, quantify, and analyze physical movement during an operant decision-making task?

Most behavioral neuroscience studies reduce every trial to the chosen option and the reaction time. These measures ignore the physical trajectory through which the decision unfolds. In freely moving animals, choices might reflect how the animal entered the response ports, where its head pointed as it sampled the stimuli, when and how it turned in choosing an option, and whether it reversed course while making a choice.

To address these issues, ERPA aligns overhead pose-tracking coordinates to trial events, much as event-related potential analysis aligns electrophysiology to task timestamps, and quantifies both per-trial movement summaries and frame-by-frame geometric and kinematic time series. We developed the package for our studies that use a two-alternative forced-choice task with collinear ports and pose estimation using SLEA. However, ERPA applies to any species, camera setup, or pose tracker (via SLEAP `.analysis.h5` exports) in a task with a center port and two choice ports.

## Behavioral Task Geometry and Movement Signals

<img src="docs/Measures.png" alt="An animal moves from the center port to the right choice port. Keypoints are shown for its ears (green dots). Heading and movement direction are shown as arrows." width="640">

How do head orientation and body movement separate a direct, committed choice from a mid-trial change of mind? ERPA models an arena with a center port flanked by two collinear choice ports. On each trial, the animal enters the center port, samples a stimulus, exits the center port, and travels to one of the two choice ports. On every video frame, ERPA separates **head direction** (where the tracked head points) from **path direction** (where the tracked centroid is traveling).

<img src="docs/Examples.png" alt="Two examples of movement in the task. Panel A shows a canonical trial, with a direct movement from the center port to the chosen port. Panel B shows an abnormal trial, with movement towards the unchosen port and a twisting path to the chosen port." width="1280">

The two example trials above come from the `MW02` recording in `data/` (rendered with the integrated ERPA Viewer). In **Panel A**, the animal enters the center port straight-on and moves directly to the chosen port. In **Panel B**, the animal enters at an offset angle, launches toward the unchosen port after center exit, and turns back along a curved route to the chosen port. The time-series panels beneath each path show two core continuous signals: choice-axis progress (position along the line connecting the two choice ports) and signed velocity toward the chosen port.

## Analysis Pipeline

<img src="docs/Pipeline.png" alt="The analysis pipeline used in the ERPA package." width="1280">

ERPA turns raw pose coordinates and behavioral timestamps into event-related movement data in five steps:

1. **Inputs:** Three files are used. They include the tracked body keypoints (`.analysis.h5`), measured port coordinates (`px`), and behavioral event timestamps (`.csv`). See `erpa/core/load_behavior_csv.md` for information about how to load the behavioral event timestamps.
2. **Alignment:** Behavioral controller timestamps are mapped onto video frames using a verified synchronization event (`sync_time_s` and `frame0_time`) and an optional linear clock-drift correction (`drift_ppm`).
3. **Quality control:** Audits the SLEAP file from center entry through choice entry, flagging missing frames or long dropouts so poorly tracked trials can be excluded or re-tracked before assembly and analysis.
4. **Movement measures:** Computes frame-by-frame time series (calibrated speed in `cm/s`, choice-axis progress in `port spacings`, head and path angles in `rad`, and turning rates in `rad/s`) alongside `45` per-trial scalar summaries of movement timing, geometry, and kinematics.
5. **Outputs:** Files are saved that contain per-trial scalars (`*_Scalars.csv`), frame-by-frame signals (`*_Continuous.parquet`), quality-control logs (`*_PoseQC.csv` and `*_TrajectoryQC.csv`), and a complete session record (`*_ERPA.joblib`) preserving each session's port coordinates and `cm/px` scale. Equal-distance resampled paths can then be extracted on demand for trajectory shape analysis.

### Spatial and Temporal Terms

| Term | Physical Definition in ERPA |
|---|---|
| **Center entry** | Timestamp when the animal enters the center port, initiating the trial. |
| **Sampling (`sampling`)** | Hold duration from center entry to center exit, in `s` (`0` s in tasks without a sampling hold). |
| **Center exit** | Timestamp when the animal leaves the center port. |
| **Choice entry** | Timestamp when the animal enters the left (`0`) or right (`1`) choice port. |
| **Reaction time (`rt`)** | Movement duration from center exit to choice entry, in `s`. |
| **Decision window** | Full decision epoch from center entry through choice entry, inclusive. |
| **Movement window** | Locomotor transit epoch from center exit through choice entry, inclusive. |
| **Target and choice** | `target` is the rewarded side (`0` left, `1` right); `choice` is the port the animal entered. `"chosen"` and `"unchosen"` columns always reference `choice`. |
| **Choice axis** | Straight line through the left and right choice ports (`0` at the center port, `+1` at the chosen port, and negative toward the unchosen port). |
| **Cross-track offset** | Perpendicular distance from the choice axis. |
| **Port spacing** | Center-to-chosen-port distance projected along the choice axis, normalizing trajectory lengths across different camera magnifications. |
| **Head-path alignment** | Cosine of the angle between head direction and path direction (`+1` looking along travel, `0` perpendicular, and `-1` backing up). |

## Behavioral Analyses and Interactive Tools

What scientific questions can you ask once sessions are preprocessed and pooled?

- **Path geometry and elastic shape analysis (`erpa.trajectory_analysis`):** Quantifies decision trajectories with geometric, choice-progress, and backtracking metrics, and compares whole 2D path shapes independently of travel speed using square-root velocity function (SRVF) alignment.
- **Functional data analysis (`erpa.fda`):** Separates movement timing (`lin_vel_lag`) from amplitude via Fisher-Rao curve registration, extracts dominant waveform modes via functional principal component analysis (fPCA), and compares scores across experimental conditions.
- **Multivariate movement motifs (`erpa_dynamics.analysis`):** Searches continuous decision-window signals for brief, repeating multi-channel micro-movements across trials using LAMA motif sets and STUMPY MASS distance profiles, calibrated against phase-randomized and PC-shuffled surrogate searches.

### Interactive Viewers and Exploratory Workflows (`erpa.extras`)

- **Single-trial Viewer (`erpa-viewer`):** Interactive desktop viewer displaying each trial's 2D trajectory, head-orientation vectors, and stacked continuous signals (static publication figures are also available headlessly via `plot_erpa_trial` and `erpa-plot-trial`).
- **Trajectory extremes browser (`erpa-extremes-viewer`):** Interactive browser comparing trajectories at the upper and lower tails or tertiles of any scalar measure, or across custom trial labels.
- **Angle explorer (`erpa-angle-explorer`):** Draggable posture widget demonstrating how head and path directions map onto cosine, sine, and head-path alignment traces.
- **Within-animal outlier screen (`erpa.extras.outlier_screen`):** Ranks unusual trials using Isolation Forest and Local Outlier Factor consensus scores for visual inspection in the Viewer, without deleting data automatically.
- **Tabular and time-series workflows:** Reference implementations for gradient-boosting trial classification with SHAP explanations, PaCMAP + HDBSCAN clustering, varimax PCA ordination, and MultiRocket time-series classification.

## Package Architecture

Installing ERPA provides two coordinated Python namespaces, `erpa` and `erpa_dynamics`:

| Module | Functionality |
|---|---|
| `erpa.core` | `RigConfig`, SLEAP and trial-CSV loading, port landmark geometry, frame alignment, clock-drift estimation, and raw pose quality control. |
| `erpa.preprocessing` | Single-session pipeline (`process_session`), port batch extraction (`extract_port_geometry`), multi-session pooling (`merge_processed_sessions`), and task-frame paths (`trajectory_paths`). |
| `erpa.spatiotemporal` | Per-trial kinematic summary tables (`build_measure_table`) and event-related speed or deviation curves. |
| `erpa.trajectory_analysis` | Decision-path metrics and elastic 2D shape analysis. |
| `erpa.fda` | Fisher-Rao curve registration, functional PCA (`fpca_summary`), and nonparametric group comparisons (`score_summary`). |
| `erpa.plotting` | Static single-trial figures (`plot_erpa_trial`), trajectory grids, fPCA/shape mode plots, and Okabe-Ito palettes. |
| `erpa.extras` | Interactive Qt/Matplotlib viewers, outlier screening, and machine-learning workflow templates. |
| `erpa_dynamics.continuous` | Frame-by-frame orientation, propulsion, and trajectory signals, event sampling (`sample_continuous_at_events`), and reversal counts. |
| `erpa_dynamics.analysis` | Eight-signal motif packing, LAMA and STUMPY discovery, surrogate-search hypothesis tests, motif generality metrics, and Viewer exports. |

## Data Requirements: Will ERPA Work With Your Rig?

Which experimental recordings and measurements are required to run the pipeline?

- **Single-animal pose file:** One SLEAP analysis HDF5 file (`.analysis.h5`) containing `tracks` of shape `(1, 2, n_nodes, n_frames)` and `node_names`. Pose data from DeepLabCut or other methods can be converted to SLEAP HDF5 format via the [movement](https://github.com/neuroinformatics-unit/movement) package ([Sirmpilatze and colleagues](https://zenodo.org/doi/10.5281/zenodo.12755724)).
- **Head keypoints:** Tracked points marking the back of the head (such as `leftear` and `rightear`), plus an optional anterior point (such as `nose` or `snout`).
- **Three-port task geometry:** A center port and two choice ports measured in pixels within the same camera view as the animal, with center entry, center exit, and choice entry logged per trial (`has_sampling=False` supports tasks without a center hold; reward entry is optional).
- **Validated trial CSV:** One CSV file per session matching [docs/input_formats.md](docs/input_formats.md).
- **Constant-rate video and one verified sync event:** Fixed-frame-rate video (variable-frame-rate recordings without hardware frame timestamps are not supported) plus one trial event (`sync_time_s`) whose video timestamp (`frame0_time`) you have verified visually in the recording (`estimate_frame0_time` provides an exploratory check only).

ERPA was developed on rats performing a visually guided two-alternative forced-choice task ([White et al., 2024](https://www.eneuro.org/content/11/5/ENEURO.0142-24.2024.abstract); [Palmer et al., 2024](https://www.jneurosci.org/content/44/46/e0550242024.abstract)). Adjust `framerate`, `port_spacing_cm`, and velocity thresholds in `RigConfig` when adapting the pipeline to another arena size or species.

## Installation

ERPA requires Python `3.10` or newer. Clone the repository and install with `mamba` (or `conda`) and `pip`:

```bash
git clone https://github.com/LaubachLab/erpa.git
cd erpa
mamba create -n erpa -c conda-forge python=3.12 pip
mamba activate erpa
mamba install -c conda-forge jupyterlab ipywidgets
pip install -e ".[test,viewer,motifs,trajectory,extras,notebooks]"
```

The `-e` flag installs ERPA in editable mode from the local repository folder (omit `-e` for a standard copy install). Running `pip install -e .` installs the lightweight core (`numpy`, `pandas`, `scipy`, `h5py`, `joblib`, and `pyarrow`), while optional extras enable specialized modules:

| Extra Group | Installed Packages | Capabilities |
|---|---|---|
| `plotting` | `matplotlib`, `seaborn` | Static trial, trajectory, and curve figures (`erpa-plot-trial`, `erpa-angle-explorer`) |
| `viewer` | `PySide6`, `matplotlib`, `seaborn` | Interactive desktop Viewer (`erpa-viewer`) and extremes browser (`erpa-extremes-viewer`) |
| `fda` | `fdasrsf` | Accelerated Fisher-Rao curve registration and elastic shape alignment |
| `trajectory` | `fdasrsf`, `matplotlib`, `seaborn` | Elastic shape analysis and trajectory summary figures |
| `motifs` | `numba`, `stumpy`, `threadpoolctl`, `tqdm`, `matplotlib`, `seaborn` | LAMA and STUMPY motif searches, surrogate tests, and motif figures |
| `outliers` | `scikit-learn`, `matplotlib` | Within-animal outlier screening (`erpa.extras.outlier_screen`) |
| `extras` | `scikit-learn`, `shap`, `pacmap`, `fast-hdbscan`, `aeon`, `matplotlib`, `seaborn` | Classification, clustering, ordination, and MultiRocket time-series workflows |
| `notebooks` | `jupyterlab`, `ipykernel`, `matplotlib`, `seaborn`, `fdasrsf` | Preparation and tutorial Jupyter notebooks |
| `test` | `pytest`, `matplotlib`, `seaborn` | Automated unit and doctest test suite |

## Quick Start

Run the snippet below from the repository root to process `data/MW02_2026-03-18_*` and write all five session outputs to a new `processed/` directory:

```python
from erpa.core.config import RigConfig
from erpa.core.ports import read_saved_port_geometry
from erpa.preprocessing import process_session

# Tracked ear keypoints, effective video frame rate in Hz, and port spacing in cm:
rig_config = RigConfig(
    posterior_nodes=("leftear", "rightear"),
    centroid_nodes=("leftear", "rightear"),
    heading_node=None,
    framerate=25.0022,
    port_spacing_cm=4.0,
)

# Measured center, left, and right port coordinates in video pixels:
saved_ports = read_saved_port_geometry(
    "data/MW02_2026-03-18_Ports.json",
    "data/MW02_2026-03-18_Port_Centers.csv",
)

processed = process_session(
    "data/MW02_2026-03-18_Pose.h5",
    "data/MW02_2026-03-18_Trials.csv",
    animal_id="MW02",
    session_id="2026-03-18",
    frame0_time=4.0,      # video timestamp in s of the synchronizing center entry
    sync_time_s=5.984,    # behavior-clock timestamp in s of that same event
    config=rig_config,
    ports_record=saved_ports[("MW02", "2026-03-18")],
)
processed.save("processed")
```

The overhead camera recorded nominally at `25.0` Hz; `25.0022` Hz is this recording's drift-calibrated effective rate matching the reference files in `data/`. For new datasets, we recommend keeping nominal `framerate=25.0` Hz in `RigConfig` and passing `drift_ppm` to `process_session` (see [Frame rate and alignment](docs/frame_rate_and_alignment.md)).

Walk through the `MW02` recording interactively via [tutorial/erpa_tutorial.ipynb](tutorial/erpa_tutorial.ipynb), or batch-process multi-animal cohorts using the four sequential notebooks in [notebooks/Preparation](notebooks/README.md).

## Summary of Inputs and Outputs

### Inputs

| Input | Specification |
|---|---|
| **Pose file** | Single-animal SLEAP `.analysis.h5` file containing `tracks` and `node_names`. |
| **Trial file** | One CSV per session with `animal_id`, `trial`, `time`, `sampling`, `rt`, `target`, `choice`, and `error` (plus optional metadata columns), in behavior-clock seconds (`s`). Validated without modification; see [docs/input_formats.md](docs/input_formats.md). |
| **Port geometry** | Pixel coordinates `(x_px, y_px)` of `"center"`, `"choice_L"`, and `"choice_R"`, either loaded from saved port files (`read_saved_port_geometry`) or measured from tracked landmarks (`port_reference_h5`). |
| **Rig configuration** | `RigConfig` declaring tracked head/centroid node names, `framerate` (`Hz`), and `port_spacing_cm` (`cm`). |
| **Clock synchronization** | `sync_time_s` (behavior clock, `s`), `frame0_time` (matching video time, `s`), and optional `drift_ppm` (`ppm`), mapping timestamps via `video_time_s = (T - sync_time_s) * (1 + drift_ppm * 1e-6) + frame0_time`. See [docs/frame_rate_and_alignment.md](docs/frame_rate_and_alignment.md). |

### Outputs

| Output File | Contents & Physical Units |
|---|---|
| `*_Scalars.csv` | One row per retained trial: identity keys (`animal_id`, `session_id`, `trial`, `trial_uid`, `idx`), task columns, and `44` per-trial kinematic, turning, reversal, and path measures (`45` with `lin_vel_lag`). |
| `*_Continuous.parquet` | One row per video frame inside each retained trial's extraction window (`cm/s` speeds, `port spacings` progress, `rad` angles, and `rad/s` turning rates), with extraction metadata stored in Parquet attributes. |
| `*_ERPA.joblib` | Complete session dictionary (retained trial records, port coordinates, `cm/px` scale, pose-QC tables, and `processing_config`) read by `erpa-viewer` and `merge_processed_sessions`. |
| `*_PoseQC.csv` | Raw SLEAP tracking audit across every behavioral trial, logging dropout counts, gap lengths, and retention status. |
| `*_TrajectoryQC.csv` | Per-trial calculation status (`ok` or `undefined`) and diagnostic reason for each of the decision-path measures. |

See the [Measurement dictionary](erpa/MEASUREMENTS.md) for every scalar definition and unit.

## Validation and Experimental Caveats

Run the automated test suite from the repository root:

```bash
pytest                  # full suite
pytest -m "not slow"    # fast synthetic ground-truth and doctest checks only
```

Tested Python environments and numerical tolerances appear in [docs/validation.md](docs/validation.md). Keep three experimental boundaries in mind on your own data:

- **Synchronization accuracy depends on visual verification:** Kinematic alignment is only as accurate as `frame0_time` and `sync_time_s`; verify both directly against video frames.
- **Rig and frame-rate sensitivity:** Step-summed path metrics above `40` Hz accumulate pose jitter with frame rate; review [docs/trajectory_analysis.md](docs/trajectory_analysis.md) before comparing recordings across cameras.
- **Software tests do not replace dataset QC:** Always inspect clock drift, port landmark stability, cross-track sign orientation, and pose-QC drop rates on every new cohort.

## Documentation Map

- **Start here:** [Angle guide](erpa/extras/angle_explorer/README.md) (illustrated head/path orientation primer) and [Measurement dictionary](erpa/MEASUREMENTS.md) (every trial measure's window, reference, and unit).
- **In-depth technical guides:** [docs/README.md](docs/README.md) indexes all guides covering input formats, identities, preprocessing, clock alignment, angles, trajectory analysis, functional data analysis, movement motifs, trial plotting, and validation.
- **Release history:** [CHANGELOG.md](CHANGELOG.md) details breaking changes from the July and August 2026 releases (files saved by those early versions are incompatible with `2026.12.21`; reprocess raw sessions directly).

## Citation, Upstream Methods, and License

If you use ERPA in published work, please cite the software archive (see [CITATION.cff](CITATION.cff); a companion methods manuscript is in preparation):

> Blackmer J, Chavez Lopez K, Katz S, Laubach M (2026). ERPA: Event-Related Pose Analysis, version 2026.12.21. Zenodo. https://doi.org/10.5281/zenodo.21109635

### Methods and Libraries ERPA Builds Upon

| Method | Role in ERPA | Upstream Source |
|---|---|---|
| Markerless pose estimation | Raw animal and port keypoint tracking (`.analysis.h5`) | SLEAP |
| Fisher-Rao SRVF elastic registration | Speed-curve time alignment and 2D trajectory shape fPCA | `fdasrsf` (with built-in NumPy dynamic-programming fallback) |
| LAMA multidimensional motif sets | Trial-constrained sub-trial motif discovery | Bundled from [leitmotifs](https://github.com/patrickzib/leitmotifs) (Schäfer & Leser, 2023) |
| MASS distance profiles | Multi-family cross-trial motif discovery | [STUMPY](https://stumpy.readthedocs.io) (Law, 2019) |
| Path straightness and sinuosity | Decision-trajectory tortuosity metrics | Batschelet (1981), Benhamou (2004), and `trajr` (McLean & Skowron Volponi, 2018) |
| Isolation Forest & Local Outlier Factor | Within-animal consensus outlier ranking | `scikit-learn` |
| MultiRocket | Multivariate time-series classification workflow | `aeon` |

### Support, License, and Acknowledgments

Report issues or ask questions on [GitHub Issues](https://github.com/LaubachLab/erpa/issues) or email `laubach.lab@gmail.com`.

ERPA (`2026.12.21`) is distributed under the **GPL-3.0** license ([LICENSE](LICENSE)); the bundled LAMA implementation in `erpa_dynamics/analysis/` has a **GPL-3.0-only** notice documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (original July and August 2026 ERPA releases remain available under BSD 3-Clause).

ERPA began as a single Python module by Jason Blackmer for data structures, plotting routines, and velocity-curve analysis, and was expanded by Mark Laubach to include event-related pose analysis, geometric trajectory metrics, functional data analysis, motif discovery, and classifier-ready outputs. Kevin Chavez Lopez collected the behavioral video datasets used during development, Sarah Katz processed the recordings in SLEAP, and both tested early releases in the Department of Neuroscience at American University. Claude (Anthropic), ChatGPT (OpenAI), and Gemini (Google) assisted with code drafting, package refactoring, documentation editing, test design, and algorithmic review; all final code and documentation were written, reviewed, and edited by the human authors.

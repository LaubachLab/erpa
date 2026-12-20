# MW02 tutorial data

This folder contains data from one animal, MW02, recorded on 2026-03-18.

The tutorial and some of the docs use these files.

## Raw inputs

| File | Contents |
|---|---|
| `MW02_2026-03-18_Pose.h5` | SLEAP analysis export. Two body points, `leftear` and `rightear`. 90,001 frames, about 60 minutes at 25 Hz. |
| `MW02_2026-03-18_Trials.csv` | Trial-level behavioral data in the schema of [docs/input_formats.md](../docs/input_formats.md). |
| `MW02_2026-03-18_Ports.json` | Port positions measured from landmarks in the video, with the method used. |
| `MW02_2026-03-18_Port_Centers.csv` | Center, left, and right port positions in px. |

This folder omits the raw video file.

## Processing settings

The session file, `MW02_2026-03-18_ERPA.joblib`, stores every setting below.

| Setting | Value |
|---|---|
| Frame rate entered | 25.0022 Hz, the effective rate of this session. The camera runs at 25 Hz. |
| Distance between adjacent ports | 4.0 cm |
| Pixel scale from the measured ports | 0.0236 cm per pixel |
| `sync_time_s` | 5.984 s, the center entry of trial 0, the first trial |
| `frame0_time` | 4.0 s |
| Trial window | 2 s before center entry to 2 s after choice entry, set by `pre_s` and `post_s` in `RigConfig` |
| Trials excluded by number | 35, for long reaction times or tracking errors |
| Tracking check | At most 2 missing frames in a row and 20% missing overall, in each decision window |
| Continuous window | 0.1 s before center entry to 0.1 s after choice entry |
| Continuous smoothing | Gaussian, sigma 0.025 s |
| Functional data measures | On, 30 points per curve |

Please note that if there are trials with reward retrieval times longer than 2 s, then the trajectories for those trials will appear as partial paths in the trajectory viewing figures.

## ERPA outputs

| File | Contents |
|---|---|
| `MW02_2026-03-18_ERPA.joblib` | The processed session: retained trials, ports, pixel scale, tracking checks and settings. |
| `MW02_2026-03-18_Scalars.csv` | Identity and task columns, plus the geometric and kinematic scalars. |
| `MW02_2026-03-18_Continuous.parquet` | The full set of continuous measures. |
| `MW02_2026-03-18_PoseQC.csv` | The tracking check for all trials. |
| `MW02_2026-03-18_TrajectoryQC.csv` | Status of each path measures for each trial. |
| `MW02_2026-03-18_Paths.parquet` | Each trial's path from center entry to choice entry, resampled to 30 points at equal steps of distance traveled. Coordinates are in port spacings. `process_session` does not write this file. It was built with `trajectory_paths` and `resample_paths`. |

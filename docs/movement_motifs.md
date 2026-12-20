# Movement Motifs

Event-locked averages blur brief behavioral patterns whenever those patterns shift in onset time from trial to trial. A **movement motif** is a short, fixed-duration window, such as 6 to 12 video frames (0.24 to 0.48 s at 25 Hz), in which several continuous kinematic signals evolve together with nearly the same waveform across multiple trials. ERPA's `erpa_dynamics.analysis` module provides two complementary motif-discovery algorithms and a formal surrogate-data hypothesis test:

- **LAMA (`discover_lama`):** Searches for the single tightest set of matching windows across trials, allowing at most one window per trial by default, for every candidate set size $k$ from 2 up to `k_max`, while simultaneously selecting the best `n_dims` subset of signals.
- **STUMPY distance profiles (`discover_stumpy`):** Seeds multiple non-overlapping motif families from the closest cross-trial window pairs using **MASS distance profiles** (fast sliding-window Euclidean distance scans across every valid trial position) and gathers matching trials within a radius `max_distance`.
- **Surrogate-search hypothesis test (`surrogate_search`):** Repeats the full motif discovery pipeline on randomized surrogates to test whether the discovered motif is tighter than expected by chance and to determine how many trials belong to the motif (`k_selected`).

Motif discovery operates read-only on saved `*_Continuous.parquet` tables and leaves all session files on disk unchanged.

## Prerequisites and Angle-Reference Choice

Install the `motifs` dependency group, which includes `numba`, `stumpy`, `threadpoolctl`, `tqdm`, `matplotlib`, and `seaborn`, from the repository root:

```bash
python -m pip install -e ".[motifs]"
```

The first LAMA run in a fresh environment takes extra time while Numba compiles its native machine-code kernels, which are cached thereafter.

By default, motif searches read eight continuous movement signals over each trial's decision window from `center_entry` through `choice_entry`: `head_to_chosen_cos`, `head_to_chosen_sin`, `path_to_chosen_cos`, `path_to_chosen_sin`, `head_path_alignment`, `abs_head_yaw_rate`, `abs_path_turn_rate`, and `lin_speed`. Read [The eight movement signals](../erpa_dynamics/analysis/MOVEMENT_MEASURES.md) first, and keep two geometric rules in mind:

- **Default `angle_reference="chosen_axis"` measures orientation relative to the port wall:** Under `"chosen_axis"`, a cosine of +1 indicates pointing straight at the port wall, and a sine of +1 indicates pointing parallel to the wall toward the chosen port. Switch to `angle_reference="chosen_port"` when you want a cosine of +1 to indicate aiming straight along the instantaneous line of sight to the chosen port.
- **Split `"chosen_port"` searches by choice side:** Because `"chosen_port"` sine signs are defined in unmirrored video coordinates, run left and right choices separately (`choice_side="left"` and `choice_side="right"`). Keep different camera layouts separate so discovered motifs reflect animal kinematics rather than static port geometry.

## 1. Packing Decision-Window Trials (`load_movement_trials`)

```python
from pathlib import Path
from erpa_dynamics.analysis import load_movement_trials

parquet_files = sorted(Path("data").glob("*_Continuous.parquet"))

packed_trials = load_movement_trials(
    parquet_files,
    fs=25.0,                         # sampling rate in Hz (must match video frame spacing)
    angle_reference="chosen_axis",   # "chosen_axis" or "chosen_port"
    choice_side="all",               # "all", "left", or "right"
    extra_filters=None,              # optional dict, e.g. {"trial_type": 1}
)
print(len(packed_trials.meta), "trials packed;", len(packed_trials.rejected), "rejected")
```

`load_movement_trials` slices every trial strictly from `center_entry_time_s` through `choice_entry_time_s` on its native video frames. It applies **no** interpolation, resampling, extra smoothing, or time warping. Dropped frames become `NaN` frame slots, and a `NaN` barrier slot separates adjacent trials so no sliding window can straddle two trials.

- **`packed_trials.meta`:** Contains one row per packed trial, including trials shorter than your chosen motif length `m`. Each row records identity keys, `start` and `stop` indices in the packed array, `decision_duration_s`, `frame_slots`, and `finite_frames`.
- **`packed_trials.rejected`:** Lists trials excluded before packing because event timestamps were invalid or saved continuous rows did not cover the full decision window within `1.05 / fs` s.
- **`packed_trials.config`:** Stores the full provenance dictionary recording `angle_reference`, `signals`, `fs`, filters, and source angular smoothing settings.

If you already have a continuous `DataFrame` in memory, call `prepare_movement_trials` directly and pass all three identity columns in `group_cols` when pooling sessions:

```python
import pandas as pd
from erpa_dynamics.analysis import prepare_movement_trials

continuous_df = pd.read_parquet("data/MW02_2026-03-18_Continuous.parquet")
packed_single = prepare_movement_trials(
    continuous_df,
    fs=25.0,
    group_cols=["animal_id", "session_id", "trial"],
    angle_reference="chosen_axis",
)
```

When loading files that lack `session_id` or `animal_id` columns, `load_movement_trials` infers `session_id` from the filename stem before `_Continuous.parquet` and `animal_id` from the prefix before the first underscore. Columns present inside the file always take precedence. Pass `search_signals` to search a subset of the eight signals, and pass `context_signals` to carry extra saved columns solely for plotting without affecting window eligibility or distances.

## 2. Discovering Motif Sets With LAMA (`discover_lama`)

```python
from erpa_dynamics.analysis import discover_lama, load_movement_trials

packed_trials = load_movement_trials(
    "data/MW02_2026-03-18_Continuous.parquet",
    fs=25.0,
    angle_reference="chosen_axis",
)
lama_result = discover_lama(
    packed_trials,
    m=10,              # motif length in frames (0.40 s nominal, 0.36 s span at 25 Hz; default 5)
    n_dims=8,          # number of signals required to match (None defaults to all packed signals)
    k_max=30,          # largest set size k to evaluate (default 30)
    normalize=True,
    n_jobs=4,
    progress=True,
)
print(lama_result.curve[["k", "extent_rms", "n_trials", "coverage", "channels"]].head())
```

`discover_lama` evaluates every set size `k` from 2 up to `k_max` and returns a `LAMAResult`:

- **`k` counts member trials in one motif set, not distinct motif types:** Candidate sets across adjacent values of `k` typically grow outward around the same underlying movement pattern.
- **`extent_rms` measures set tightness:** This metric is the root-mean-square (RMS) pairwise distance between the *two farthest apart* member windows in the selected `n_dims` signals ($\sqrt{\text{extent}^2 / (m \cdot n_{\text{dims}})}$). Smaller values indicate tighter waveform agreement.
- **At most one window per trial (`one_per_trial=True` by default):** This constraint prevents a single repetitive trial from filling the motif set alone.

Because adding another trial can only maintain or widen the maximum pairwise spread, the monotone `extent_rms` envelope rises with `k`. Instead of eyeballing `k` from `lama_result.curve` alone, use `surrogate_search` in Step 5 to test statistical significance and select `k`.

## 3. Discovering Multiple Motif Families With STUMPY (`discover_stumpy`)

```python
from erpa_dynamics.analysis import discover_stumpy, load_movement_trials

packed_trials = load_movement_trials(
    "data/MW02_2026-03-18_Continuous.parquet",
    fs=25.0,
    angle_reference="chosen_axis",
)
stumpy_families = discover_stumpy(
    packed_trials,
    m=10,                  # motif length in frames (default 5)
    n_dims=8,              # signals per family (None defaults to all packed signals)
    max_motifs=3,          # maximum number of non-overlapping families to extract
    max_matches=30,        # cap on member trials per family (None retains all qualifying trials)
    min_trials=3,          # fewest matching trials required to keep a family
    max_distance=0.60,     # match radius around seed (or "auto" for 5th-percentile null calibration)
    normalize=True,
    n_jobs=4,
    progress=True,
)
print(stumpy_families.curve[["motif_id", "nearest_pair_distance", "n_trials", "capped"]])
```

`discover_stumpy` computes per-channel STUMPY `mass` distance profiles rather than calling unconstrained `mstump` or `mmotifs`. It enforces cross-trial boundaries and extracts greedy seed-radius families:

- **Cross-trial seed pair:** The closest pair of windows belonging to two *different* trials seeds `motif_id = 1` and locks in its best `n_dims` channel subset.
- **Radius recruitment:** Every trial's closest eligible window joins the family if its mean per-channel RMS distance to the seed window is at or below `max_distance`. Pass `max_distance="auto"` to calibrate this radius at `null_quantile=0.05` of random cross-trial window pairs via `null_distance_cutoff`.
- **Non-overlapping families:** Each trial contributes at most one window per family. Before seeding the next family, ERPA masks out windows recruited into earlier families along with their overlapping $\pm(m - 1)$ frame neighborhoods. Unlike LAMA's pairwise-extent guarantee, STUMPY members lie within `max_distance` of the *seed* and need not lie within `max_distance` of one another.

`discover_stumpy` returns a `LAMAResult` container with the same downstream interface as `discover_lama`, indexed by `motif_id` (`1, 2, ...`) instead of set size `k`.

## 4. Matching All Trials to a Motif Medoid (`best_trial_matches`)

```python
from erpa_dynamics.analysis import (
    best_trial_matches,
    discover_lama,
    load_movement_trials,
    motif_members,
    plot_motif,
    plot_trial_match,
    summarize_matches,
)

packed_trials = load_movement_trials("data/MW02_2026-03-18_Continuous.parquet", fs=25.0)
lama_result = discover_lama(packed_trials, m=10, n_dims=8, k_max=30, progress=False)

candidate_key = min(lama_result.candidates)   # illustrative key; select k via Step 5 in real analyses
members_df = motif_members(lama_result, candidate_key)
best_matches_df, medoid_packed_idx = best_trial_matches(
    lama_result,
    candidate_key,
    max_distance=0.60,                        # or "auto", or cutoff_dist from Step 5
)
match_summary_df = summarize_matches(best_matches_df, exclude_discovery=True)

motif_fig = plot_motif(lama_result, candidate_key)
single_trial_fig = plot_trial_match(lama_result, best_matches_df, trial_row=0)
```

`best_trial_matches` identifies the motif's **medoid**, which is the single member window with the smallest total distance to all other members of the set. It then scans every packed trial for the closest eligible window to that medoid:

- **`members_df`:** Lists only the discovery windows that formed candidate `k`, with `start_s` and `end_s` measured in s from center entry.
- **`best_matches_df`:** Lists one row for *every* packed trial, recording `eligible_windows`, minimum `distance` to the medoid, boolean `match` (`distance <= max_distance`), `start_s`, `end_s`, `is_discovery_trial`, and `is_medoid_trial`.
- **`match_summary_df`:** Tabulates `trials`, `eligible_trials`, `eligible_windows`, `matched_trials`, and `matched_fraction` per group (`animal_id` by default) without running a hypothesis test.

Always inspect both raw physical units and z-scored waveforms in `plot_motif` to verify that normalized shape matches correspond to biologically meaningful movement amplitudes.

## 5. Testing Significance Against Surrogate Searches (`surrogate_search`)

Because any exhaustive search finds *some* tightest subset even in pure noise, comparing discovered members against randomly chosen windows inflates false positives. `surrogate_search` addresses this bias by generating `n_surrogates` randomized recordings and running the *full* `discover_lama` search on each one:

```python
import json
from erpa_dynamics.analysis import (
    best_trial_matches,
    load_movement_trials,
    surrogate_search,
    surrogate_trial_cutoff,
)

packed_trials = load_movement_trials("data/MW02_2026-03-18_Continuous.parquet", fs=25.0)
surr_test = surrogate_search(
    packed_trials,
    m=6,
    n_dims=3,
    n_surrogates=20,     # must satisfy 1 / (n_surrogates + 1) <= alpha (at least 19 for alpha=0.05)
    alpha=0.05,
    k_max=30,
)
print(surr_test.p_value, surr_test.k_selected, surr_test.boundary_jump, surr_test.reaches_k_max)

if surr_test.k_selected is not None:
    cutoff_dist = surrogate_trial_cutoff(surr_test, surr_test.k_selected, quantile=0.05)
    calibrated_matches_df, medoid_idx = best_trial_matches(
        surr_test.result,
        surr_test.k_selected,
        max_distance=cutoff_dist,
    )
    calibrated_matches_df.to_csv("lama_trial_matches.csv", index=False)
    with open("lama_settings.json", "w") as settings_file:
        json.dump(
            {
                **surr_test.result.analysis_config,
                "selected_k": surr_test.k_selected,
                "match_cutoff": cutoff_dist,
            },
            settings_file,
            indent=2,
            default=str,
        )
```

- **`p_value` (global family-wise test):** Divides observed `extent_rms` by median surrogate `extent_rms` at every set size $k \ge k_{\min}$ (`k_min=4` by default) and takes the minimum ratio across all `k` as the global test statistic, correcting automatically for scanning across set sizes. With `n_surrogates=20`, total runtime equals 21 LAMA searches and the smallest attainable `p_value` is $1 / 21 \approx 0.0476$. `surrogate_search` raises a `ValueError` if $1 / (n_{\text{surrogates}} + 1) > \alpha$.
- **`k_selected`:** Identifies the set size immediately preceding the sharpest multiplicative jump in observed-to-surrogate tightness ratio up to `k_upper`. It evaluates to `None` when `p_value > alpha`; report **no motif** in that case.
- **`boundary_jump`:** Gives the multiplicative jump factor at `k_selected`. Large values (> 1.5–2.0) indicate a crisp boundary between motif-bearing and non-motif trials, whereas values near 1.0 indicate smooth continuum variation without a discrete motif count.
- **`reaches_k_max`:** Evaluates to `True` when statistically significant tightness extends to `k_max`, indicating either a ubiquitous stereotyped movement or the need to rerun with a larger `k_max`.
- **`surrogate_trial_cutoff`:** Scores every surrogate trial's best window against the observed medoid and returns the `quantile` (`0.05` by default) distance threshold, bounding the per-trial false-match rate on motif-free trials to ~5%.
- **Saving settings beside CSV exports:** Because `to_csv` discards `DataFrame.attrs["motif_analysis"]`, writing `analysis_config`, `selected_k`, and `match_cutoff` to a companion `.json` file preserves full search provenance.

Choose between two built-in surrogate null models (`method`) depending on your scientific question, or pass a custom callable `fn(packed, seed=...) -> MovementTrials`:

| `method` | Signal Properties Preserved | Signal Properties Randomized | Biological Null Question |
|---|---|---|---|
| `"phase"` (default) | Per-trial start-to-end linear ramp, power spectrum of every signal, and cross-signal linear phase timing (via shared Fourier random phases within each complete run) | Specific transient waveform shapes | Do trials share a repeatable multi-signal waveform transient beyond smooth spectral autocorrelation and cross-channel lag? |
| `"pc_shuffle"` | Exact frame-by-frame mean trial waveform and variance of every multi-channel principal component across trials | Which principal component scores co-occur on the same trial | Does a discrete sub-trial motif exist beyond the session's average stereotyped trajectory and its continuous linear modes of variation? |

Because `"pc_shuffle"` stacks trials frame by frame, slice trials to a uniform, gap-free frame count with `fixed_length_trials` first and run the test on that sliced cohort:

```python
from erpa_dynamics.analysis import fixed_length_trials, load_movement_trials, surrogate_search

packed_trials = load_movement_trials("data/MW02_2026-03-18_Continuous.parquet", fs=25.0)
fixed_10f = fixed_length_trials(packed_trials, n_frames=10, align="start")
pc_surr_test = surrogate_search(
    fixed_10f,
    m=6,
    n_dims=3,
    method="pc_shuffle",
    n_surrogates=20,
    k_max=30,
)
```

**Redundant trigonometric channel caveat:** Neither `"phase"` nor `"pc_shuffle"` enforces the nonlinear unit-circle identity $\cos^2\theta + \sin^2\theta = 1$ on paired cosine and sine traces. Tightness ratios on panels containing both cosine and sine of the same angle can therefore be slightly optimistic; confirm borderline $p$-values on a non-redundant signal subset.

## Window Eligibility, Normalization, and Statistical Controls

- **Complete within-trial windows only:** Every searched signal must be finite on all `m` frames of a candidate window. Because path direction is `NaN` when centroid speed falls below 2.0 px/s, ERPA excludes stationary pauses automatically rather than filling them with zeros.
- **Minimum within-window variation (`min_window_sd=0.02`):** Expressed in units of each signal's pooled standard deviation across all complete frames. ERPA marks windows flatter than `min_window_sd` in a signal as ineligible for that signal so near-constant postures cannot form trivial zero-distance motifs. Always inspect `eligible_trials` before comparing groups, and avoid lowering `min_window_sd` merely to force matches.
- **Duration, `stride`, and `max_windows`:** Window length `m` is an integer frame count; for example, `m=10` at 25 Hz spans `m / fs = 0.40` s nominally and `(m - 1) / fs = 0.36` s from first to last sample. Increasing `stride` (default `1`) steps candidate start positions without downsampling frame rate. Because pairwise work grows quadratically with candidate windows, `max_windows` (20,000 for LAMA and 5,000 for STUMPY) halts oversized runs with an explicit error.
- **Shape-only (`normalize=True`) vs. amplitude-aware (`normalize=False`) distances:** `normalize=True` z-scores each signal *within each `m`-frame window*, matching pure waveform shape regardless of offset or amplitude. `normalize=False` divides each signal once by its pooled cohort standard deviation, retaining amplitude and baseline differences; distances remain dimensionless and depend on the supplied cohort. LAMA combines channels via global RMS ($\sqrt{\frac{1}{d}\sum_c \text{MSE}_c}$), whereas STUMPY averages per-channel RMS ($\frac{1}{d}\sum_c \sqrt{\text{MSE}_c}$), so distance cutoffs are not interchangeable between backends.
- **Subdimensional trigonometric pairs (`n_dims < len(measures)`):** When searching a subset of channels, ERPA treats the cosine and sine of an angle independently rather than locking them together as an atomic pair.
- **Trial-length and post-hoc choice caveats:** Longer trials contain more `eligible_windows` and accumulate slightly more chance matches, so include `eligible_windows` as a covariate when modeling match rates across conditions. Setting `exclude_discovery=True` in `summarize_matches` omits discovery members descriptively rather than providing an independent hold-out test, because every trial was visible during discovery. Finally, `"chosen_axis"` and `"chosen_port"` signals condition on the animal's eventual choice, describing decision execution retrospectively rather than acting as choice-blind predictors.

Report all nine specification parameters with any motif result: `angle_reference`, epoch (`center_entry` to `choice_entry`), `fs` (Hz), `m` (frames and s), `n_dims`, `normalize`, `min_window_sd`, trial-inclusion filters, and backend or surrogate `method`.

## Additional Motif Evaluation Metrics

`erpa_dynamics.analysis` exports nine diagnostic functions that operate identically on `discover_lama` and `discover_stumpy` results:

| Function | Behavioral & Statistical Diagnostic |
|---|---|
| `null_distance_cutoff` | Calibrates a cross-trial match cutoff at `null_quantile` (`0.05`) of random cross-trial window distances. |
| `null_tightness` | Compares member-to-medoid RMS spread against random unsearched window draws (descriptive tightness index, not a search-corrected $p$-value). |
| `motif_separation` | Measures the distance margin separating motif members from the nearest non-member trials. |
| `animal_generality` | Computes Shannon entropy and effective animal count ($\exp(H)$) to distinguish cohort-wide motifs from single-animal idiosyncrasies. |
| `loo_generalization` | Recomputes the motif medoid with leave-one-animal-out (LOO) cross-validation and tests match recovery in the held-out animal. |
| `behavioral_specificity` | Quantifies event-phase locking relative to `center_exit` or `choice_entry` and Fisher-exact enrichment across `error` and an optional `label_col` trial category. |
| `evaluate_motif` | Runs tightness, separation, animal generality, LOO generalization, and behavioral specificity on a single candidate `k`. |
| `evaluate_motif_curve` | Runs `evaluate_motif` across a sequence of candidate `k` values and returns a comparison DataFrame. |
| `compare_motif_backends` | Evaluates LAMA and STUMPY candidates side by side on the same packed trials. |

## Inspecting Motif Signals in the Interactive ERPA Viewer

Export the packed cohort to a dedicated output folder with `save_packed_for_viewer`. Keep exports out of your raw `processed/` folder so globbing `*_Continuous.parquet` later avoids duplicate sessions:

```python
from pathlib import Path
from erpa_dynamics.analysis import load_movement_trials, save_packed_for_viewer

source_parquet = Path("data/MW02_2026-03-18_Continuous.parquet")
packed_trials = load_movement_trials(source_parquet, fs=25.0, angle_reference="chosen_axis")

viewer_parquet_path = save_packed_for_viewer(
    packed_trials,
    source_parquet,
    output_dir="viewer_exports",
)
```

Pass `include_measures=["heading_choice_contrast", "movement_choice_contrast"]` on `"standard"` sessions, or pass `include_measures=COMPARISON_MEASURES` on sessions processed with `continuous_measures="all"` to include `deviation_from_center_entry_norm`, displaying port-choice contrasts and choice-axis deviation beside the eight motif signals. See [Show motif signals in the Viewer](../erpa_dynamics/analysis/PACKED_TO_VIEWER.md) for multi-session exports.

## Upstream Algorithms, Citations, and Licensing

- **LAMA (*leitmotifs*):** Bundled from Patrick Schäfer and Ulf Leser's [leitmotifs](https://github.com/patrickzib/leitmotifs) repository at commit `9c8ab639ecd4e8bac182311bd624109fcec1550e` (Schäfer, P., & Leser, U., 2025, *Discovering Leitmotifs in Multidimensional Time Series*, *Proceedings of the VLDB Endowment*, 18(2): 377) with unmodified upstream function bodies in `_lama_upstream.py` and ERPA's trial-boundary neighbor constraints in `_motif_lama.py`, distributed under `GPL-3.0-only` (`erpa_dynamics/analysis/_motif_licenses/`).
- **STUMPY & MASS:** Uses public `stumpy.mass` distance profiles from [STUMPY](https://stumpy.readthedocs.io) (Law, S. M., 2019, *STUMPY: A powerful and scalable Python library for time series data mining*, *Journal of Open Source Software*, 4(39), 1504). Matrix-profile and MASS foundations in STUMPY are based on Yeh et al., 2016, *Matrix profile III: the matrix profile allows visualization of salient subsequences in massive time series*, ICDM, Dec 12, pp. 579-588). We follow an idea from the Shapelet Discovery tutorial in the STUMPY docs, and separate concatenated trials with `NaN` values so sliding windows never cross trial boundaries.

See [Validation](validation.md) for synthetic planted-motif and pure-noise null tests.

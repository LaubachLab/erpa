# Outlier Review Screen (`erpa.extras.outlier_screen`)

`erpa.extras.outlier_screen` ranks trials whose kinematic and geometric measures stand out relative to each animal's own baseline behavior. The module produces a short, prioritized queue for inspection in `erpa-viewer`. Two algorithms are used *IsolationForest* (Liu et al., 2008) and *local outlier factor (LOF)* (Breunig et al., 2000).

**The output is a video-review queue rather than an automated exclusion rule.** Unsupervised anomaly detectors flag both tracking failures and genuine rare maneuvers, such as sharp mid-course reversals or pauses. Exclude a trial only after video or trajectory inspection confirms a tracking artifact. This module leaves all files and trials intact.

Install the required dependencies from the repository root with `python -m pip install -e ".[outliers]"`. Notebook 3 in [notebooks/Preparation](../../notebooks/README.md) demonstrates the workflow on pooled multi-animal tables.

## How Within-Animal Consensus Screening Works

Animals differ in baseline running speed and vigor, so a normal fast trial for one animal can look extreme for another. Within each animal (`group_col="animal_id"`), `screen_outliers` applies three steps:

1. **Magnitude, log, and robust scaling:** `screen_outliers` converts signed measures in `abs_features` to magnitudes (`abs_<name>`). It then $\log_{10}$-transforms strictly positive magnitude measures in `log_features` so values $10\times$ too high and $10\times$ too low count as equally extreme. Finally, it centers every measure on the animal's median and divides by $\text{IQR} / 1.349$, where IQR is the interquartile range. This robust spread estimator equals $1\text{ SD}$ (standard deviation) for Gaussian data and resists inflation from extreme tracking spikes.
2. **Dual-detector scoring:**
   - **Isolation Forest** (`n_trees=2000`) measures global extremeness by counting how few random feature splits isolate a trial from the rest of the animal's trials.
   - **Local Outlier Factor (LOF)** (`lof_k_range=(10, 20, 30, 40)`) measures local isolation by comparing how far a trial sits from its $k$ nearest neighbor trials relative to how tightly packed those neighbors are, taking the maximum score across neighborhood sizes.
3. **Consensus flagging:** The module converts raw scores to within-animal percentile ranks (`if_pct` and `lof_pct`). Trials falling in the top `flag_fraction` (default `0.02`, or top $2\%$) of **both** detectors receive `consensus=True` and populate `result.review`, ordered by mean percentile (`priority`). Trials flagged by only one detector appear in `result.single_method`.

## Running the Screen

```python
import matplotlib.pyplot as plt
import pandas as pd
from erpa.extras import outlier_screen as osc

scalars_df = pd.read_csv(
    "data/MW02_2026-03-18_Scalars.csv",
    dtype={"animal_id": str, "session_id": str},
)

config = osc.ScreenConfig.erpa_defaults(missing="drop")
result = osc.screen_outliers(scalars_df, config)

print(result.review[["group", "session_id", "trial", "rank", "drivers"]])
print(f"{len(result.dropped)} trials skipped for missing feature values")

scores_fig = osc.plot_scores(result)
drivers_fig = osc.plot_drivers(result)
result.save("outlier_review", overwrite=True)
plt.close("all")
```

`result.save("outlier_review")` writes three files into the target folder:

- `outlier_review_list.csv`: Consensus-flagged trials sorted from highest to lowest priority, including the top `n_drivers=3` scaled measures driving each flag (`drivers`).
- `outlier_scores_all_trials.csv`: Every screened trial with its raw scores, within-animal percentiles, flags, `edge` marker for trials within `edge_window=5` trials of the start or end of an animal's series, and driving measures.
- `outlier_screen_config.json`: Complete `ScreenConfig` parameters, trial counts, and indices of rows skipped for missing values.

## Default 19-Measure Feature Set and Common Adjustments

`ScreenConfig.erpa_defaults()` screens 19 measures (`ERPA_FEATURES`) spanning timing, speeds, path geometry, cumulative head turning, entry posture, unchosen-side deviation, and reversal counts:

| Transform applied | Measures included |
|---|---|
| Magnitude + $\log_{10}$ (`ERPA_ABS_FEATURES` $\cap$ `ERPA_LOG_FEATURES`) | `peak_ang_vel` (screened as `abs_peak_ang_vel`) |
| Strictly positive $\log_{10}$ (`ERPA_LOG_FEATURES` only) | `rt`, `peak_lin_vel`, `vel_init`, `vel_choice`, `decision_path_len`, `cum_head_turn_exit`, `cum_head_turn` |
| Magnitude, linear scale (`ERPA_ABS_FEATURES` only) | `head_angle_chosen_rad_init` (screened as `abs_head_angle_chosen_rad_init`) |
| Signed or bounded, linear scale | `decision_excess_path_len`, `straightness`, `sinuosity`, `sampling`, `dev_unc_init`, `head_path_alignment_init`, `dev_unc_max`, `lin_vel_lag`, `choice_ax_rev_count`, `head_yaw_rev_count` |

Two strict checks halt `screen_outliers` unless configured explicitly, and custom feature sets require one domain constraint:

- **`lin_vel_lag` requires `add_fda=True`:** `process_session` writes `lin_vel_lag` only when functional data analysis is enabled (`add_fda=True`). If your scalar table omits `lin_vel_lag`, remove it from `features`:

```python
import pandas as pd
from erpa.extras import outlier_screen as osc

scalars_df = pd.read_csv(
    "data/MW02_2026-03-18_Scalars.csv",
    dtype={"animal_id": str, "session_id": str},
)
features_no_fda = tuple(
    m for m in osc.ERPA_FEATURES if m != "lin_vel_lag"
)
config_no_fda = osc.ScreenConfig.erpa_defaults(
    features=features_no_fda,
    missing="drop",
)
result_no_fda = osc.screen_outliers(scalars_df, config_no_fda)
print(len(result_no_fda.review))
```

- **Missing values raise an error by default (`missing="raise"`):** Measures such as `head_path_alignment_init` or reversal counts are `NaN` on trials where the animal was stationary at center entry or had tracking gaps. Pass `missing="drop"` to exclude incomplete rows from multivariate scoring while recording their input indices in `result.dropped`.
- **Custom feature lists:** When building a custom `ScreenConfig(features=..., log_features=..., abs_features=...)`, place only strictly positive measures ($> 0$) in `log_features`. Exclude any measure that can legitimately equal $0$, such as `decision_excess_path_len` or reversal counts, from `log_features`.

## Trial Identity, Positive Controls, and Failure Signatures

- **Composite trial identity:** Trial numbers (`1, 2, ...`) repeat across sessions, so `result.scores` and `result.review` preserve `animal_id`, `session_id`, `trial`, and `trial_uid` whenever present. Load CSV files with `dtype={"animal_id": str, "session_id": str}` or `erpa._identity.read_identity_csv` to preserve leading zeros in identifiers (IDs).
- **Known-bad positive controls (`known_bad`):** Pass verified tracking-failure trials to `ScreenConfig(..., known_bad=[("MW02", "2026-03-18", 17)])`. Use `(animal_id, session_id, trial)` whenever trial numbers repeat across sessions, or `(animal_id, trial)` within a single session. Then call `result.known_bad_ranks()` to confirm that both detectors rank them near rank 1.
- **Targeted error signatures (`result.signature`):** Call `result.signature(["peak_lin_vel", "abs_peak_ang_vel"], threshold=3.0)` to find trials exceeding $3.0$ robust standard deviations simultaneously on specific measure combinations characteristic of a single-frame keypoint jump.

## Sensitivity and Whole-Animal Calibration Checks

- **Parameter stability (`osc.stability(scalars_df, config)`):** This function reruns the screen across multiple Isolation Forest seeds (`seeds=(1, 2, 3, 4, 5)`), individual LOF neighborhood sizes, and `use_log=False`. It returns `(summary_df, flags_df)` with Jaccard overlap against the main list. Trials flagged across every rerun (`flags_df.sum(axis=1)`) are robust anomalies.
- **Cross-animal calibration check (`osc.group_level_check(scalars_df, config, threshold=3.5)`):** Because `screen_outliers` standardizes within each animal, it cannot detect an error that shifts every trial of one animal together, such as an incorrect camera pixel-to-cm scale. Instead, `group_level_check` compares each animal's transformed feature medians against the other animals using a median-absolute-deviation $z$-score (`|z| > 3.5`). It requires a multi-animal table; with very few animals, inspect any flag alongside the raw animal medians.

## References

- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. *2008 Eighth IEEE International Conference on Data Mining*, 413–422.
- Breunig, M. M., Kriegel, H.-P., Ng, R. T., & Sander, J. (2000). LOF: Identifying density-based local outliers. *Proceedings of the 2000 ACM SIGMOD International Conference on Management of Data*, 93–104.

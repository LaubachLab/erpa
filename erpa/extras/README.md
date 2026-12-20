# Optional Interactive Tools and Analysis Workflows (`erpa.extras`)

`erpa.extras` provides interactive desktop browsers, an unsupervised tracking-error screen, and reference workflows for analyzing `*_Scalars.csv` and trial trajectory curves. Each tool requires an optional dependency group listed in the root `README.md`, such as `python -m pip install -e ".[viewer]"`. ERPA provides these modules as interactive utilities and workflow templates rather than core unit-tested pipeline stages.

## Interactive Inspection Apps

| Application | Behavioral question it answers | Command-line interface (CLI) command | Python module invocation | Dependency group |
|---|---|---|---|---|
| Session Viewer | What do the animal's two-dimensional (2D) trajectory, head orientation, and continuous time series look like on a single trial? | `erpa-viewer` | `python -m erpa.extras.viewer` | `viewer` |
| Trajectory Extremes Browser | How do spatial trajectories compare across metric extremes, tertiles, or categorical trial labels? | `erpa-extremes-viewer` | `python -m erpa.extras.extremes_viewer` | `viewer` |
| Angle Explorer | How do head and movement directions translate into ERPA's five cosine and sine orientation signals? ([Illustrated guide](angle_explorer/README.md)) | `erpa-angle-explorer` | `python -m erpa.extras.angle_explorer` | `plotting` |

In `erpa-viewer`, the **Trajectory range** selector toggles the spatial arena panel between the full saved trial buffer and the decision window from center entry through choice entry. Meanwhile, the time-series panels retain their full saved time range. Use **Save viewing figure (SVG / PNG)…** to export the active trial view as an editable-text Scalable Vector Graphics (SVG) file or a $300\text{ DPI}$ (dots per inch) Portable Network Graphics (PNG) file. The viewer shifts decision-anchored cumulative traces (`decision_cumulative_*` and `decision_time_*`) at display time so they start at zero at center entry while leaving saved Parquet values unchanged.

## Tracking-Artifact Outlier Review

`erpa.extras.outlier_screen` flags trials whose combination of kinematic and geometric measures is unusual for that individual animal using both Isolation Forest and Local Outlier Factor detectors. It outputs a ranked review table for inspection in `erpa-viewer` and leaves all rows and session files unchanged. Install the `outliers` dependency group (`python -m pip install -e ".[outliers]"`). See [OUTLIER_SCREEN.md](OUTLIER_SCREEN.md) and Notebook 3 in `notebooks/Preparation/`.

## Downstream Analysis Templates

Install the `extras` dependency group (`python -m pip install -e ".[extras]"`) to run these four modules:

| Submodule | Public functions | Behavioral analysis |
|---|---|---|
| `erpa.extras.classification.classification` | `build_feature_matrix`, `classifier_importance`, `cross_val_score` | Predicts task variables such as `choice`, `target`, or `error` from per-trial scalar measures using `HistGradientBoostingClassifier`, stratified cross-validation, and held-out SHapley Additive exPlanations (SHAP) feature importance. |
| `erpa.extras.clustering.clustering` | `cluster_measures`, `plot_clusters` | Projects standardized scalar measures onto a 2D Pairwise Controlled Manifold Approximation (PaCMAP) layout (a neighbor-preserving 2D map of multi-measure trial similarity) and groups dense movement clusters with Hierarchical Density-Based Spatial Clustering of Applications with Noise (HDBSCAN) without pre-specifying cluster count. |
| `erpa.extras.dimensionality_reduction.pca_ordination` | `pca_ordination` | Summarizes correlated scalar measures along orthogonal principal components and applies varimax rotation (an axis rotation so each factor loads onto a distinct subset of movement metrics) to components with eigenvalues $> 1$. |
| `erpa.extras.tsc.tsc` | `assemble_channels`, `multirocket_transform` | Stacks time-normalized (`time:lin_vel`, `time:ang_vel`) and distance-resampled (`space:deviation`, `space:speed`) movement curves into a `(n_trials, n_channels, n_points)` array and extracts MultiRocket convolutional features for time-series classification. |

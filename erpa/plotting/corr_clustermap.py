"""Correlation clustermap for ERPA scalar measure tables."""

from typing import Dict, List, Optional, Sequence, Tuple, TypedDict, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
import seaborn as sns
from matplotlib.colors import Colormap, LinearSegmentedColormap
from erpa.colors import OKABE_ITO
from erpa.spatiotemporal.measures import measure_columns
from erpa.spatiotemporal.schema import LABEL_COLUMNS as SCALAR_LABEL_COLUMNS
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

# Diverging Okabe-Ito map: blue for negative correlations, vermilion for
# positive correlations, and white at zero.
OKABE_ITO_DIVERGING: LinearSegmentedColormap = LinearSegmentedColormap.from_list(
    "OkabeIto", [OKABE_ITO["blue"], "#FFFFFF", OKABE_ITO["vermilion"]]
)

# Columns that describe trials or sessions rather than scalar measures. The
# clustermap also leaves out the cue code, reaction time and treatment labels.
LABEL_COLUMNS = {*SCALAR_LABEL_COLUMNS, "cue", "rt", "treatment"}


class ClustermapInfo(TypedDict):
    """Details returned by ``corr_clustermap``.

    Attributes
    ----------
    order : list of str
        Measures in the order drawn, after clustering.
    linkage : numpy.ndarray
        The clustering tree, as returned by ``scipy.cluster.hierarchy.linkage``.
    measures : list of str
        Measures included in the plot.
    groups : dict of str to int or None
        Cluster number of each measure when ``n_groups`` was given, else
        None.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa import build_trials, compute_session_series
    >>> rng = np.random.default_rng(1)
    >>> ports = {"center": np.array([900.0, 350.0]),                 # pixels
    ...          "choice_L": np.array([900.0, 180.0]),
    ...          "choice_R": np.array([900.0, 520.0])}
    >>> behavior = pd.DataFrame({"trial": np.arange(1, 13),
    ...     "time": 10.0 + 6.0 * np.arange(12), "sampling": 0.3,
    ...     "rt": rng.uniform(0.4, 0.7, 12).round(3), "target": np.arange(12) % 2})
    >>> behavior["choice"] = np.where(behavior.trial.isin([4, 9]),
    ...                               1 - behavior.target, behavior.target)
    >>> behavior["error"] = (behavior.choice != behavior.target).astype(int)
    >>> keys, x, y, head = [0.0], [820.0], [350.0], [0.0]
    >>> for row in behavior.itertuples():
    ...     enter = (row.time - 6.0) * 25.0          # video frame of center entry
    ...     leave = enter + row.sampling * 25.0
    ...     arrive = leave + row.rt * 25.0
    ...     s = 1 if row.choice else -1              # +1 for the right port
    ...     dip, bow = rng.uniform(0.0, 30.0), rng.uniform(10.0, 40.0)   # pixels
    ...     keys += [enter - 15, enter, leave, leave + 4, (leave + arrive) / 2, arrive, arrive + 40]
    ...     x += [820.0, 860.0, 860.0, 855.0, 860.0 - bow, 860.0, 820.0]
    ...     y += [350.0, 350.0, 350.0, 350.0 - s * dip, 350.0 + s * 85.0, 350.0 + s * 170.0, 350.0]
    ...     head += [0.0, 0.0, 0.0, -s * 0.3, s * 0.8, s * 0.5, 0.0]       # radians
    >>> frame = np.arange(int(keys[-1]) + 50)
    >>> cx, cy, h = (np.interp(frame, keys, v) for v in (x, y, head))
    >>> ear = 8.0 * np.c_[np.sin(h), -np.cos(h)]          # half the ear-to-ear line
    >>> pose = {"leftear": (np.c_[cx, cy] + ear)[:, :, None],
    ...         "rightear": (np.c_[cx, cy] - ear)[:, :, None]}
    >>> series = compute_session_series(pose, framerate=25.0,
    ...     posterior_nodes=("leftear", "rightear"), heading_node=None,
    ...     pixel_to_cm=4.0 / 170.0)
    >>> trials = build_trials(behavior, series, frame0_time=4.0, sync_time_s=10.0)
    >>> import matplotlib.pyplot as plt
    >>> from erpa.plotting import corr_clustermap
    >>> from erpa.spatiotemporal.measures import build_measure_table
    >>> table = build_measure_table(trials, ports, pix=series["pixel_to_cm"])
    >>> fig, info = corr_clustermap(table, ["peak_lin_vel", "vel_choice",
    ...                             "t_peak_lin_vel", "t_choice", "dev_unc_max"])
    >>> sorted(info)
    ['groups', 'linkage', 'measures', 'order']
    >>> plt.close(fig)
    """

    order: List[str]
    linkage: np.ndarray
    measures: List[str]
    groups: Optional[Dict[str, int]]


def _resolve_cmap(cmap: Union[str, Colormap]) -> Colormap:
    """Resolve a colormap name or return an existing colormap.

    Parameters
    ----------
    cmap : str or matplotlib.colors.Colormap
        Colormap name or object. ``"okabe_ito"`` selects the package
        diverging map. ``"vlag"`` selects seaborn's diverging map. Other
        strings are passed to Matplotlib.

    Returns
    -------
    matplotlib.colors.Colormap
        Resolved colormap.
    """
    if isinstance(cmap, Colormap):
        return cmap
    if cmap in {"okabe_ito", "OkabeIto"}:
        return OKABE_ITO_DIVERGING
    if cmap == "vlag":
        return sns.color_palette("vlag", as_cmap=True)
    return plt.get_cmap(cmap)


def _correlation_distance(
    corr: np.ndarray,
    distance: str,
    method: str,
) -> Tuple[np.ndarray, str]:
    """Convert a correlation matrix to a symmetric distance matrix.

    Parameters
    ----------
    corr : numpy.ndarray
        Square Spearman correlation matrix with ones on the diagonal.
    distance : {"auto", "abs", "chord"}
        Distance formula. ``"auto"`` uses ``"chord"`` (``sqrt(1 - r^2)``) for
        Ward linkage and ``"abs"`` (``1 - |r|``) for all other linkage methods.
    method : str
        Linkage method name passed to ``scipy.cluster.hierarchy.linkage``.

    Returns
    -------
    dist : numpy.ndarray
        Symmetric distance matrix with zeros on the diagonal.
    label : str
        Short formula string for the plot title.
    """
    mode = ("chord" if method == "ward" else "abs") if distance == "auto" else distance
    if mode == "abs":
        dist = 1.0 - np.abs(corr)
        label = "1 - |r|"
    elif mode == "chord":
        dist = np.sqrt(np.clip(1.0 - corr**2, 0.0, None))
        label = "sqrt(1 - r^2)"
    else:
        raise ValueError(
            f"Unknown distance {distance!r}; expected 'auto', 'abs', or 'chord'."
        )
    np.fill_diagonal(dist, 0.0)
    dist = 0.5 * (dist + dist.T)
    return dist, label


def _adaptive_cut_eig2(
    linkage: np.ndarray,
    corr: np.ndarray,
    eig2_thresh: float = 1.0,
) -> np.ndarray:
    """Split dendrogram branches until every cluster is unidimensional.

    Walks the clustering tree top-down and splits any branch whose correlation
    submatrix has a second eigenvalue above ``eig2_thresh`` (the Kaiser
    unidimensionality criterion at ``1.0``). This prevents weakly correlated
    singleton measures from forcing a single flat cut to lump distinct
    sub-clusters together.

    Parameters
    ----------
    linkage : numpy.ndarray
        Clustering tree from ``scipy.cluster.hierarchy.linkage``.
    corr : numpy.ndarray
        Square correlation matrix matching the leaves of ``linkage``.
    eig2_thresh : float, optional
        Maximum allowed second eigenvalue within a cluster. Default is ``1.0``.

    Returns
    -------
    cluster_ids : numpy.ndarray
        1-based integer cluster ID for each measure.
    """
    clusters: List[List[int]] = []

    def _split(node: sch.ClusterNode) -> None:
        indices = node.pre_order()
        if len(indices) == 1:
            clusters.append(indices)
            return
        eigvals = np.linalg.eigvalsh(corr[np.ix_(indices, indices)])
        if eigvals[-2] > eig2_thresh:
            _split(node.left)
            _split(node.right)
        else:
            clusters.append(indices)

    _split(sch.to_tree(linkage, rd=False))
    cluster_ids = np.empty(len(corr), dtype=int)
    for cluster_id, indices in enumerate(clusters, start=1):
        cluster_ids[indices] = cluster_id
    return cluster_ids


def corr_clustermap(
    table: pd.DataFrame,
    measures: Optional[Sequence[str]] = None,
    method: str = "average",
    distance: str = "auto",
    n_groups: Optional[Union[int, str]] = None,
    eig2_thresh: float = 1.0,
    cmap: Union[str, Colormap] = "okabe_ito",
    figsize: Optional[Tuple[float, float]] = None,
) -> Tuple[plt.Figure, ClustermapInfo]:
    """Plot how strongly trial measures correlate, with similar measures grouped.

    Spearman correlations between every pair of measures are drawn as a
    heat map. Measures are ordered by hierarchical clustering on unsigned
    correlation distance so measures that rise and fall together sit side by
    side, regardless of sign. A dendrogram shows the clustering. Correlations
    with p above 0.05 are drawn as zero.

    Parameters
    ----------
    table : pandas.DataFrame
        Trial table, one row per trial, such as from
        ``build_measure_table``.
    measures : sequence of str or None, optional
        Columns to include. None uses every column except trial labels,
        the cue code, ``rt``, and ``treatment``.
    method : str, optional
        Clustering method passed to ``scipy.cluster.hierarchy.linkage``.
        Default is ``"average"``. Use ``"ward"`` for balanced flat-cut
        clusters that resist chaining.
    distance : {"auto", "abs", "chord"}, optional
        Unsigned distance derived from Spearman ``r``. ``"auto"`` uses
        ``sqrt(1 - r^2)`` (Euclidean chordal distance) when ``method="ward"``
        and ``1 - |r|`` otherwise.
    n_groups : int, {"auto", "adaptive"}, or None, optional
        How to outline clusters on the diagonal. An integer cuts the tree at a
        fixed number of clusters. ``"auto"`` (or ``"adaptive"``) cuts branches
        adaptively so every cluster is unidimensional (second eigenvalue at or
        below ``eig2_thresh``), outlining singletons with dashed lines. None
        draws no outlines.
    eig2_thresh : float, optional
        Second-eigenvalue threshold used when ``n_groups="auto"``. Default is
        ``1.0`` (Kaiser criterion). Lower values (such as ``0.9``) split
        borderline clusters more finely.
    cmap : str or matplotlib.colors.Colormap, optional
        Colors of the heat map. The default runs blue, white, vermilion from
        the Okabe-Ito palette.
    figsize : tuple of float or None, optional
        Figure size, in inches. None sizes it to the number of measures.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure, not shown or saved.
    info : ClustermapInfo
        The drawn order, the clustering tree, the measures used, and the
        cluster of each measure.

    Raises
    ------
    ValueError
        If fewer than three usable measures remain, or if ``distance`` or
        ``n_groups`` is invalid.

    Notes
    -----
    ``peak_ang_vel`` is made positive before correlation. Its sign only
    gives the direction of the turn.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa import build_trials, compute_session_series
    >>> rng = np.random.default_rng(1)
    >>> ports = {"center": np.array([900.0, 350.0]),                 # pixels
    ...          "choice_L": np.array([900.0, 180.0]),
    ...          "choice_R": np.array([900.0, 520.0])}
    >>> behavior = pd.DataFrame({"trial": np.arange(1, 13),
    ...     "time": 10.0 + 6.0 * np.arange(12), "sampling": 0.3,
    ...     "rt": rng.uniform(0.4, 0.7, 12).round(3), "target": np.arange(12) % 2})
    >>> behavior["choice"] = np.where(behavior.trial.isin([4, 9]),
    ...                               1 - behavior.target, behavior.target)
    >>> behavior["error"] = (behavior.choice != behavior.target).astype(int)
    >>> keys, x, y, head = [0.0], [820.0], [350.0], [0.0]
    >>> for row in behavior.itertuples():
    ...     enter = (row.time - 6.0) * 25.0          # video frame of center entry
    ...     leave = enter + row.sampling * 25.0
    ...     arrive = leave + row.rt * 25.0
    ...     s = 1 if row.choice else -1              # +1 for the right port
    ...     dip, bow = rng.uniform(0.0, 30.0), rng.uniform(10.0, 40.0)   # pixels
    ...     keys += [enter - 15, enter, leave, leave + 4, (leave + arrive) / 2, arrive, arrive + 40]
    ...     x += [820.0, 860.0, 860.0, 855.0, 860.0 - bow, 860.0, 820.0]
    ...     y += [350.0, 350.0, 350.0, 350.0 - s * dip, 350.0 + s * 85.0, 350.0 + s * 170.0, 350.0]
    ...     head += [0.0, 0.0, 0.0, -s * 0.3, s * 0.8, s * 0.5, 0.0]       # radians
    >>> frame = np.arange(int(keys[-1]) + 50)
    >>> cx, cy, h = (np.interp(frame, keys, v) for v in (x, y, head))
    >>> ear = 8.0 * np.c_[np.sin(h), -np.cos(h)]          # half the ear-to-ear line
    >>> pose = {"leftear": (np.c_[cx, cy] + ear)[:, :, None],
    ...         "rightear": (np.c_[cx, cy] - ear)[:, :, None]}
    >>> series = compute_session_series(pose, framerate=25.0,
    ...     posterior_nodes=("leftear", "rightear"), heading_node=None,
    ...     pixel_to_cm=4.0 / 170.0)
    >>> trials = build_trials(behavior, series, frame0_time=4.0, sync_time_s=10.0)
    >>> import matplotlib.pyplot as plt
    >>> from erpa.plotting import corr_clustermap
    >>> from erpa.spatiotemporal.measures import build_measure_table
    >>> table = build_measure_table(trials, ports, pix=series["pixel_to_cm"])
    >>> fig, info = corr_clustermap(table, ["peak_lin_vel", "vel_choice",
    ...                             "t_peak_lin_vel", "t_choice", "dev_unc_max"],
    ...                             n_groups=2)
    >>> sorted(info["measures"])
    ['dev_unc_max', 'peak_lin_vel', 't_choice', 't_peak_lin_vel', 'vel_choice']
    >>> sorted(set(info["groups"].values()))
    [1, 2]
    >>> plt.close(fig)
    """
    data = table.copy()
    if "peak_ang_vel" in data.columns:
        data["peak_ang_vel"] = np.abs(data["peak_ang_vel"])

    if measures is None:
        columns = [c for c in measure_columns(data) if c not in LABEL_COLUMNS]
    else:
        columns = list(measures)

    matrix = data[columns].dropna()
    columns = [column for column in columns if matrix[column].std() > 0]
    matrix = matrix[columns]
    n_measures = len(columns)
    if n_measures < 3:
        raise ValueError("At least three usable measures are required.")

    corr, p_values = spearmanr(matrix)
    corr = np.asarray(corr, dtype=float)
    p_values = np.asarray(p_values, dtype=float)

    # ``spearmanr`` can return scalars for two-variable inputs.
    if corr.ndim == 0:
        corr_value = float(corr)
        p_value = float(p_values)
        corr = np.array([[1.0, corr_value], [corr_value, 1.0]])
        p_values = np.array([[0.0, p_value], [p_value, 0.0]])

    np.fill_diagonal(corr, 1.0)

    dist_matrix, dist_label = _correlation_distance(
        corr, distance=distance, method=method
    )
    condensed = squareform(dist_matrix, checks=False)

    linkage = sch.linkage(condensed, method=method)
    linkage = sch.optimal_leaf_ordering(linkage, condensed)

    if figsize is None:
        figsize = (0.5 * n_measures + 3.0, 0.5 * n_measures + 3.0)

    fig = plt.figure(figsize=figsize)
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[1, 5],
        width_ratios=[1, 0.045],
        hspace=0.03,
        wspace=0.03,
    )
    dendrogram_ax = fig.add_subplot(grid[0, 0])
    heatmap_ax = fig.add_subplot(grid[1, 0])
    colorbar_ax = fig.add_subplot(grid[1, 1])

    dendrogram = sch.dendrogram(
        linkage,
        ax=dendrogram_ax,
        no_labels=True,
        color_threshold=0,
        above_threshold_color="0.4",
        count_sort="ascending",
    )
    dendrogram_ax.set_xlim(0, 10 * n_measures)
    dendrogram_ax.axis("off")

    order = [int(index) for index in dendrogram["leaves"]]
    ordered_columns = [columns[index] for index in order]

    displayed_corr = np.where(p_values > 0.05, 0.0, corr)
    ordered_corr = displayed_corr[np.ix_(order, order)]

    image = heatmap_ax.imshow(
        ordered_corr,
        extent=[0, 10 * n_measures, 10 * n_measures, 0],
        aspect="auto",
        cmap=_resolve_cmap(cmap),
        vmin=-1,
        vmax=1,
    )
    ticks = [10 * position + 5 for position in range(n_measures)]
    heatmap_ax.set_xticks(ticks)
    heatmap_ax.set_xticklabels(ordered_columns, rotation=90, fontsize=8)
    heatmap_ax.set_yticks(ticks)
    heatmap_ax.set_yticklabels(ordered_columns, fontsize=8)
    heatmap_ax.set_xlim(0, 10 * n_measures)
    heatmap_ax.set_ylim(10 * n_measures, 0)
    fig.colorbar(image, cax=colorbar_ax, label="Spearman r (p < 0.05)")

    groups: Optional[Dict[str, int]] = None
    if n_groups is not None:
        if isinstance(n_groups, str):
            if n_groups not in {"auto", "adaptive"}:
                raise ValueError(
                    f"Unknown n_groups {n_groups!r}; expected an int, 'auto', 'adaptive', or None."
                )
            raw_ids = _adaptive_cut_eig2(linkage, corr, eig2_thresh=eig2_thresh)
            # Renumber clusters 1..K in displayed top-to-bottom leaf order.
            seen: Dict[int, int] = {}
            cluster_ids = np.empty_like(raw_ids)
            for idx in order:
                cid = int(raw_ids[idx])
                if cid not in seen:
                    seen[cid] = len(seen) + 1
                cluster_ids[idx] = seen[cid]
            dash_singletons = True
        else:
            cluster_ids = sch.fcluster(linkage, t=n_groups, criterion="maxclust")
            dash_singletons = False

        ordered_cluster_ids = cluster_ids[order]
        start = 0
        for stop in range(1, n_measures + 1):
            if (
                stop == n_measures
                or ordered_cluster_ids[stop] != ordered_cluster_ids[start]
            ):
                lower = 10 * start
                upper = 10 * stop
                is_singleton = (stop - start) == 1
                heatmap_ax.add_patch(
                    plt.Rectangle(
                        (lower, lower),
                        upper - lower,
                        upper - lower,
                        fill=False,
                        edgecolor="black",
                        linewidth=1.2 if (dash_singletons and is_singleton) else 1.6,
                        linestyle="--" if (dash_singletons and is_singleton) else "-",
                    )
                )
                start = stop
        groups = {
            columns[index]: int(cluster_ids[index]) for index in range(n_measures)
        }

    dendrogram_ax.set_title(
        f"Correlation clustermap "
        f"(order by {dist_label}; color = signed r; p > 0.05 masked)",
        fontsize=9,
    )

    info: ClustermapInfo = {
        "order": ordered_columns,
        "linkage": linkage,
        "measures": columns,
        "groups": groups,
    }
    return fig, info

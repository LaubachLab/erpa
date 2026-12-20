"""
Density clustering of ERPA measure tables.

This module embeds per-trial scalar measures with PaCMAP and clusters the
embedding with HDBSCAN. The analysis groups trials by similarity in the measure
space without specifying the number of clusters.
"""

from erpa.colors import OKABE_ITO, OKABE_ITO_COLORS

import numpy as np

from erpa.spatiotemporal.measures import measure_columns


def cluster_measures(table, measures=None, n_neighbors=None, n_components=2,
                     min_cluster_size=10, min_samples=None, standardize=True,
                     random_state=0):
    """Group trials by the similarity of their measures, without setting the number of groups.

    Each trial's measures are mapped to a low-dimensional layout with
    PaCMAP. Dense regions of that layout are then found with HDBSCAN.
    Trials with a missing value in a chosen measure are dropped first. Needs
    the optional ``pacmap``, ``fast_hdbscan``, and ``scikit-learn`` packages.

    Parameters
    ----------
    table : pandas.DataFrame
        Trial table from ``build_measure_table``.
    measures : list of str or None, optional
        Measures to use. None uses every numeric measure.
    n_neighbors : int or None, optional
        Number of neighbors PaCMAP uses. None lets PaCMAP choose from the
        number of trials.
    n_components : int, optional
        Number of layout dimensions. Default is 2.
    min_cluster_size : int, optional
        Fewest trials in a group. Default is 10.
    min_samples : int or None, optional
        How strict HDBSCAN is about density. None uses
        ``min_cluster_size``.
    standardize : bool, optional
        Rescale each measure to mean 0 and standard deviation 1 first.
        Default is True.
    random_state : int, optional
        Seed for PaCMAP. Default is 0.

    Returns
    -------
    dict
        ``embedding``: the layout, one row per kept trial. ``labels``: the
        group of each trial, with -1 for trials in no group. ``table``: the
        kept rows. ``measures``: the measures used. ``rows``: the index of
        the kept rows.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> # Sixty trials from two movement styles: fast direct runs and slow,
    >>> # curved runs. Times in seconds, speeds in cm/s.
    >>> slow = np.repeat([0, 1], 30)
    >>> table = pd.DataFrame({"trial": np.arange(1, 61), "error": slow,
    ...     "rt": rng.normal(0.35 + 0.30 * slow, 0.04),
    ...     "peak_lin_vel": rng.normal(30.0 - 12.0 * slow, 2.0),
    ...     "t_peak_lin_vel": rng.normal(0.15 + 0.15 * slow, 0.02),
    ...     "dev_unc_max": rng.normal(-0.02 - 0.10 * slow, 0.02),
    ...     "head_to_chosen": rng.normal(0.8 - 0.5 * slow, 0.05)})
    >>> from erpa.extras.clustering.clustering import cluster_measures
    >>> result = cluster_measures(table, ["rt", "peak_lin_vel", "t_peak_lin_vel",
    ...                                   "dev_unc_max", "head_to_chosen"])
    >>> result["embedding"].shape
    (60, 2)
    >>> sorted(set(result["labels"].tolist()))       # two groups, no noise
    [0, 1]
    """
    import pacmap
    import fast_hdbscan
    from sklearn.preprocessing import StandardScaler

    cols = measures if measures is not None else measure_columns(table)
    sub = table.dropna(subset=cols).copy()
    X = sub[cols].to_numpy(dtype=float)
    if standardize:
        X = StandardScaler().fit_transform(X)

    emb = pacmap.PaCMAP(
        n_components=n_components, n_neighbors=n_neighbors,
        random_state=random_state,
    ).fit_transform(X)

    if min_samples is None:
        min_samples = min_cluster_size
    labels = fast_hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size, min_samples=min_samples,
    ).fit_predict(emb)

    for j in range(emb.shape[1]):
        sub[f"emb_{j + 1}"] = emb[:, j]
    sub["cluster"] = labels

    return dict(
        embedding=emb,
        labels=labels,
        table=sub,
        measures=list(cols),
        rows=sub["idx"].to_numpy() if "idx" in sub else np.arange(len(sub)),
    )


def plot_clusters(result, ax=None):
    """Plot the two-dimensional layout of trials, colored by group.

    Trials in no group, label -1, are drawn as noise.

    Parameters
    ----------
    result : dict
        Output of ``cluster_measures``.
    ax : matplotlib.axes.Axes or None, optional
        Panel to draw on. None makes a new figure.

    Returns
    -------
    matplotlib.axes.Axes
        The panel with the plot.

    Raises
    ------
    ValueError
        If the layout has fewer than two dimensions.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> # Sixty trials from two movement styles: fast direct runs and slow,
    >>> # curved runs. Times in seconds, speeds in cm/s.
    >>> slow = np.repeat([0, 1], 30)
    >>> table = pd.DataFrame({"trial": np.arange(1, 61), "error": slow,
    ...     "rt": rng.normal(0.35 + 0.30 * slow, 0.04),
    ...     "peak_lin_vel": rng.normal(30.0 - 12.0 * slow, 2.0),
    ...     "t_peak_lin_vel": rng.normal(0.15 + 0.15 * slow, 0.02),
    ...     "dev_unc_max": rng.normal(-0.02 - 0.10 * slow, 0.02),
    ...     "head_to_chosen": rng.normal(0.8 - 0.5 * slow, 0.05)})
    >>> import matplotlib.pyplot as plt
    >>> from erpa.extras.clustering.clustering import cluster_measures, plot_clusters
    >>> result = cluster_measures(table, ["rt", "peak_lin_vel", "t_peak_lin_vel",
    ...                                   "dev_unc_max", "head_to_chosen"])
    >>> ax = plot_clusters(result)
    >>> type(ax).__name__
    'Axes'
    >>> plt.close("all")
    """
    import matplotlib.pyplot as plt

    emb = result["embedding"]
    labels = np.asarray(result["labels"])
    if emb.shape[1] < 2:
        raise ValueError("plot_clusters needs a 2D embedding.")
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))

    noise = labels == -1
    if noise.any():
        ax.scatter(emb[noise, 0], emb[noise, 1], s=12, c=OKABE_ITO["silver"], label="noise")
    for j, c in enumerate(sorted(set(labels[~noise].tolist()))):
        m = labels == c
        ax.scatter(emb[m, 0], emb[m, 1], s=16, color=OKABE_ITO_COLORS[j % len(OKABE_ITO_COLORS)], label=f"cluster {c}")
    ax.set_xlabel("PaCMAP 1")
    ax.set_ylabel("PaCMAP 2")
    ax.legend(loc="best", fontsize=8, frameon=False)
    return ax

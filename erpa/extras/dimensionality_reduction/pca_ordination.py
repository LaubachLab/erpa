"""
PCA ordination of ERPA measure tables.

This module applies PCA to per-trial scalar measures and optionally applies a
varimax rotation to retained components. The analysis summarizes how trials vary
across the measure space.
"""

import numpy as np

from erpa.spatiotemporal.measures import measure_columns


def _varimax(L, max_iter=100, tol=1e-6):
    """
    Rotate a loading matrix with varimax.

    Parameters
    ----------
    L : numpy.ndarray
        Loading matrix with shape ``(n_measures, n_components)``.
    max_iter : int, optional
        Maximum number of rotation iterations.
    tol : float, optional
        Relative convergence tolerance.

    Returns
    -------
    L_rot : numpy.ndarray
        Varimax-rotated loading matrix.
    R : numpy.ndarray
        Orthogonal rotation matrix.

    Notes
    -----
    This implementation uses orthogonal varimax rotation without Kaiser
    normalization.
    """
    L = np.asarray(L, dtype=float)
    p, k = L.shape
    if k < 2:
        return L.copy(), np.eye(k)
    R = np.eye(k)
    d = 0.0
    for _ in range(max_iter):
        d_old = d
        Lr = L @ R
        u, s, vt = np.linalg.svd(
            L.T @ (Lr ** 3 - (1.0 / p) * Lr @ np.diag(np.diag(Lr.T @ Lr)))
        )
        R = u @ vt
        d = float(np.sum(s))
        if d_old != 0.0 and d / d_old < 1.0 + tol:
            break
    return L @ R, R


def pca_ordination(table, measures=None, n_components=4, standardize=True):
    """Summarize how trials vary across many measures with principal components.

    Trials with a missing value in a chosen measure are dropped first. By
    default each measure is rescaled to mean 0 and standard deviation 1, so
    measures with large numbers do not dominate. The components with an
    eigenvalue above 1 are also rotated with varimax, which makes each
    component load on fewer measures. The unrotated results are kept.

    Parameters
    ----------
    table : pandas.DataFrame
        Trial table from ``build_measure_table``.
    measures : list of str or None, optional
        Measures to use. None uses every numeric measure.
    n_components : int, optional
        Number of unrotated components returned. Default is 4.
    standardize : bool, optional
        Rescale each measure first. Default is True.

    Returns
    -------
    dict
        ``scores``: component scores, one row per kept trial. ``loadings``:
        how much each measure contributes to each component.
        ``eigenvalues`` and ``explained_variance``, a fraction from 0 to 1.
        ``varimax_loadings`` and ``varimax_scores``: the rotated results.
        ``n_rotated``: the number of rotated components, at least 1.
        ``measures`` and ``rows``: the measures and rows used.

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
    >>> from erpa.extras.dimensionality_reduction.pca_ordination import pca_ordination
    >>> out = pca_ordination(table, ["rt", "peak_lin_vel", "t_peak_lin_vel",
    ...                              "dev_unc_max", "head_to_chosen"], n_components=2)
    >>> round(float(out["explained_variance"][0]), 2)     # one style axis dominates
    0.94
    >>> out["n_rotated"]
    1
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    cols = measures if measures is not None else measure_columns(table)
    sub = table.dropna(subset=cols)
    X = sub[cols].to_numpy(dtype=float)
    if standardize:
        X = StandardScaler().fit_transform(X)

    # Fit the full spectrum so the Kaiser rule sees every eigenvalue.
    full = min(X.shape[1], max(1, X.shape[0] - 1))
    pca = PCA(n_components=full)
    scores = pca.fit_transform(X)
    eig = pca.explained_variance_                          # eigenvalues
    evr = pca.explained_variance_ratio_
    k_show = min(n_components, full)

    # Varimax rotation of the Kaiser-retained components. This is additive. The
    # unrotated PCA outputs are returned unchanged alongside it. Rotation pushes
    # each measure toward one component, which aids reading the axes.
    k_rot = int(max(1, int((eig > 1).sum())))
    L = pca.components_[:k_rot].T * np.sqrt(eig[:k_rot])    # (n_measures, k_rot)
    L_rot, R = _varimax(L)
    Z = scores[:, :k_rot] / np.sqrt(eig[:k_rot])            # unit-variance scores
    Z_rot = Z @ R

    return dict(
        scores=scores[:, :k_show],
        loadings=pca.components_[:k_show],
        eigenvalues=eig,
        explained_variance=evr[:k_show],
        varimax_loadings=L_rot,
        varimax_scores=Z_rot,
        n_rotated=k_rot,
        measures=list(cols),
        rows=sub["idx"].to_numpy() if "idx" in sub else np.arange(len(sub)),
    )

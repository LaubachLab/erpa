# Copyright: upstream leitmotifs contributors (Patrick Schaefer et al.).
# GPL-3.0; see LICENSE. Extracted without function-body edits from:
# https://github.com/patrickzib/leitmotifs/blob/9c8ab639ecd4e8bac182311bd624109fcec1550e/leitmotifs/lama.py
# This private module supplies only the upstream search/extent/elbow functions.
# ERPA-specific preprocessing and constraints are in erpa_lama.py.
import numpy as np
from numba import njit

UPSTREAM_COMMIT = "9c8ab639ecd4e8bac182311bd624109fcec1550e"

@njit(cache=True)
def get_pairwise_extent(D_full, motifset_pos, dims, upperbound=np.inf):
    """Computes the extent of the motifset.

    Parameters
    ----------
    D_full : 2d array-like
        The distance matrix
    motifset_pos : array-like
        The motif set start-offsets
    dims : array-like
        The sub-dimension to use
    upperbound : float, default: np.inf
        Upper bound on the distances. If passed, will apply admissible pruning
        on distance computations, and only return the actual extent, if it is lower
        than `upperbound`

    Returns
    -------
    motifset_extent : float
        The extent of the motif set, if smaller than `upperbound`, else np.inf
    """

    if -1 in motifset_pos:
        return np.inf

    motifset_extent = np.float64(0.0)

    for ii in np.arange(len(motifset_pos) - 1):
        i = motifset_pos[ii]

        for jj in range(ii + 1, len(motifset_pos)):
            j = motifset_pos[jj]

            extent = np.float64(0.0)
            for kk in range(len(dims)):
                extent += D_full[dims[kk]][i][j]

            motifset_extent = max(motifset_extent, extent)
            if motifset_extent > upperbound:
                return np.inf

    return motifset_extent


@njit(cache=True, nogil=True)
def get_pairwise_extent_raw(
        series, motifset_pos, dims, motif_length,
        distance_single, preprocessing, upperbound=np.inf):
    """Computes the extent of the motifset via pairwise comparisons.

    Parameters
    ----------
    series : array-like
        The time series
    motifset_pos : array-like
        The motif set start-offsets
    dims : array-like
        The sub-dimension to use
    motif_length : int
        The motif length
    upperbound : float, default: np.inf
        Upper bound on the distances. If passed, will apply admissible pruning
        on distance computations, and only return the actual extent, if it is lower
        than `upperbound`

    Returns
    -------
    motifset_extent : float
        The extent of the motif set, if smaller than `upperbound`, else np.inf
    """

    if -1 in motifset_pos:
        return np.inf

    motifset_extent = np.float64(0.0)

    for ii in np.arange(len(motifset_pos) - 1):
        i = motifset_pos[ii]
        a = series[:, i:i + motif_length]

        for jj in np.arange(ii + 1, len(motifset_pos)):
            j = motifset_pos[jj]
            b = series[:, j:j + motif_length]

            extent = np.float64(0.0)
            for dim in dims:
                extent += distance_single(a[dim], b[dim], i, j, preprocessing[dim])

            motifset_extent = max(motifset_extent, extent)
            if motifset_extent > upperbound:
                return np.inf

    return motifset_extent


@njit(cache=True)
def run_LAMA(
        ts, m, k, D, knns, dim_index,
        distance_single=None,
        preprocessing=None,
        use_D_full=True,
        upper_bound=np.inf
):
    """Compute the approximate leitmotif using LAMA.

    Details are given within the paper Section 3.3
    LAtent leitMotif discovery Algorithm (LAMA).

    Parameters
    ----------
    ts : array-like
        The raw time seres
    m : int
        The motif length
    k : int
        The size k of the leitmotif
    D : 2d array-like
        The distance matrix
    knns : 2d array-like
        The k-nns for each subsequence
    dim_index : 2d array-like
        The best dimensions
    use_D_full : bool
        If True, uses the full distance matrix D for computing the extent of the motiflet.
        If False, uses pairwise distances computed from the time series.
    upper_bound : float (default=np.inf)
        Used for admissible pruning

    Returns
    -------
    Tuple
        leitmotif_candidate : np.array
            The (approximate) best leitmotif found
        leitmotif_dist:
            The candidate_extent of the leitmotif found
    """
    n = ts.shape[-1] - m + 1
    leitmotif_dist = upper_bound
    leitmotif_dims = None
    leitmotif_candidate = None

    for order in range(n):
        # Use the first (best) dimension for ordering of k-NNs
        order_dims = dim_index[order]
        knn_idx = knns[order_dims[0], order]
        if np.any(knn_idx[:k] == -1):
            continue

        kth = knn_idx[k - 1]

        # sum over the knns from the best dimensions
        knn_distance = np.float64(0.0)
        for d in order_dims:
            if use_D_full:
                knn_distance += D[d][order][kth]
            else:
                a = ts[d, order:order + m]
                b = ts[d, kth:kth + m]
                knn_distance += distance_single(a, b, order, kth, preprocessing[d])

            if knn_distance > leitmotif_dist:
                break

        if knn_distance <= leitmotif_dist:
            # dimension chosen based on "first to k-th entry" order
            candidate = knn_idx[:k]
            candidate_dims = dim_index[candidate[-1]]
            if use_D_full:
                candidate_extent = get_pairwise_extent(
                    D, candidate, candidate_dims, leitmotif_dist)
            else:
                candidate_extent = get_pairwise_extent_raw(
                    ts, candidate, candidate_dims,
                    m, distance_single, preprocessing, leitmotif_dist)

            if candidate_extent <= leitmotif_dist:
                leitmotif_dist = candidate_extent
                leitmotif_candidate = candidate
                leitmotif_dims = candidate_dims

    return leitmotif_candidate, leitmotif_dist, leitmotif_dims


@njit(cache=True)
def find_elbow_points(dists, alpha=2, elbow_deviation=1.00):
    """Finds elbow-points in the elbow-plot (extent over each k).

    Parameters
    ----------
    dists : array-like
        The extends for each k.
    alpha : float
        A threshold used to detect an elbow-point in the distances.
        It measures the relative change in deviation from k-1 to k to k+1.
    elbow_deviation : float, default=1.00
        The minimal absolute deviation needed to detect an elbow.
        It measures the absolute change in deviation from k to k+1.
        1.05 corresponds to 5% increase in deviation.

    Returns
    -------
    elbow_points : the elbow-points in the extent-function
    """
    elbow_points = set()
    elbow_points.add(2)  # required for numba to have a type
    elbow_points.clear()

    peaks = np.zeros(len(dists))
    for i in range(3, len(peaks) - 1):
        if (dists[i] != np.inf and
                dists[i + 1] != np.inf and
                dists[i - 1] != np.inf):

            m1 = (dists[i + 1] - dists[i]) + 0.00001
            m2 = (dists[i] - dists[i - 1]) + 0.00001

            # avoid detecting elbows in near constant data
            if dists[i - 1] == dists[i]:
                m2 = 1.0  # peaks[i] = 0

            if (dists[i] > 0) and (dists[i + 1] / dists[i] > elbow_deviation):
                peaks[i] = (m1 / m2)

    elbow_points = []
    while True:
        p = np.argmax(peaks)
        if peaks[p] > alpha:
            elbow_points.append(p)
            peaks[p - 1:p + 2] = 0
        else:
            break

    if len(elbow_points) == 0:
        elbow_points.append(2)

    return np.sort(np.array(list(set(elbow_points))))

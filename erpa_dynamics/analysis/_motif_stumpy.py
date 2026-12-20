"""STUMPY MASS distances with explicit ERPA trial boundaries.

This is a trial-constrained nearest-neighbor motif search, NOT a direct call to
mstump/mmotifs. STUMPY supplies public MASS distance profiles. NumPy selects the
best channel subset and enforces cross-trial neighbors and one member per trial.
The shared loader, window checks, and plots use the ERPA motif helpers.
"""

from importlib import metadata

import numpy as np
import pandas as pd
from numba import get_num_threads, set_num_threads
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from erpa import _validate as check

from ._motif_lama import (
    LAMAResult,
    _prepare_windows,
)


def _mass_profiles(stumpy, data, query, m, eligible, normalize):
    """Per-channel Euclidean distance / sqrt(M); invalid windows remain inf."""
    n = data.shape[1] - m + 1
    distances = np.full((data.shape[0], n), np.inf)
    for channel in range(data.shape[0]):
        if not eligible[channel, query]:
            continue
        values = stumpy.mass(
            data[channel, query : query + m],
            data[channel],
            normalize=normalize,
            query_idx=int(query),
        )
        values = np.asarray(values, dtype=float) / np.sqrt(m)
        values[~eligible[channel]] = np.inf
        values[~np.isfinite(values)] = np.inf
        distances[channel] = values
    return distances


def discover_stumpy(
    packed,
    m=5,
    n_dims=2,
    max_motifs=3,
    max_matches=30,
    min_trials=3,
    max_distance=0.60,
    null_quantile=0.05,
    normalize=True,
    min_window_sd=0.02,
    stride=1,
    max_windows=5000,
    n_jobs=4,
    progress=True,
):
    """Find tight cross-trial pairs, then collect their fixed-subspace matches.

    For each query and candidate, the N_DIMS smallest channel distances are
    averaged, as in the multidimensional matrix-profile metric. All channels
    share one temporal offset. The result is divided by sqrt(M) for readability.

    Motif families are seeded in nearest-pair order. Matches use the seed pair's
    fixed channel subset. No trial contributes more than one occurrence to a
    family. Accepted occurrences cannot overlap across returned families.
    This is a greedy seed-radius search using public STUMPY MASS distance
    profiles, not ``mstump``/``mmotifs`` or a minimum-extent motif-set search.
    Set max_matches=None to retain all qualifying trial members. Finite caps
    remain supported; curve reports n_qualifying, n_omitted, and capped.
    A higher cap can change the medoid and later families; it is not a plot limit.
    Other members need not be mutually within ``max_distance``. Nearest-pair
    distances refer to the initial profile before prior families are excluded.
    There is no significance test, DTW, or automatic selection of M/N_DIMS.

    ``normalize=True`` compares per-window z-normalized shapes. False retains
    window levels and amplitudes after pooled per-channel scaling; distances
    are not in raw physical units and scales depend on the supplied trial set.
    ``min_window_sd`` is expressed in pooled channel-SD units in either mode.
    Candidate windows must be finite across all packed channels, stay inside
    one trial, and satisfy the variation threshold in the selected channels.
    """
    m = check.integer(m, "m", minimum=3)
    n_dims = check.integer(n_dims, "n_dims")
    max_motifs = check.integer(max_motifs, "max_motifs")
    if max_matches is not None:
        max_matches = check.integer(max_matches, "max_matches", minimum=2)
    min_trials = check.integer(min_trials, "min_trials", minimum=2)
    stride = check.integer(stride, "stride")
    max_windows = check.integer(max_windows, "max_windows")
    n_jobs = check.integer(n_jobs, "n_jobs")
    auto_cutoff = max_distance is None or max_distance == "auto"
    if not auto_cutoff:
        max_distance = check.nonnegative(max_distance, "max_distance")
    min_window_sd = check.nonnegative(min_window_sd, "min_window_sd")
    if not isinstance(normalize, (bool, np.bool_)):
        raise ValueError("normalize must be boolean.")
    if not isinstance(progress, (bool, np.bool_)):
        raise ValueError("progress must be boolean.")
    normalize, progress = bool(normalize), bool(progress)
    d = len(packed.measures)
    if not 1 <= n_dims <= d or (max_matches is not None and min_trials > max_matches):
        raise ValueError(
            "Use 1 <= N_DIMS <= channel count and MIN_TRIALS <= MAX_MATCHES when a cap is set."
        )
    try:
        import stumpy
    except ImportError as exc:
        raise ImportError(
            "STUMPY is required for discover_stumpy; install stumpy in the analysis environment."
        ) from exc

    data, prep, complete, eligible, positions, _ = _prepare_windows(
        packed, m, normalize, min_window_sd, stride
    )
    positions = positions[eligible[:, positions].sum(axis=0) >= n_dims]
    if len(positions) > max_windows:
        raise ValueError(
            f"{len(positions):,} windows exceeds MAX_WINDOWS={max_windows:,}. "
            "Use fewer sessions or raise START_STRIDE. Samples are never downsampled."
        )
    if len(np.unique(packed.owner[positions])) < min_trials:
        raise ValueError("Too few eligible trials for MIN_TRIALS at this motif length.")

    n = len(complete)
    owner = packed.owner[:n]
    profile = np.full(n, np.inf)
    neighbor = np.full(n, -1, dtype=int)
    subspace = np.full((n, n_dims), -1, dtype=int)
    old_threads = get_num_threads()
    set_num_threads(min(n_jobs, old_threads))
    try:
        with threadpool_limits(limits=n_jobs):
            for query in tqdm(
                positions, desc="STUMPY cross-trial profiles", disable=not progress
            ):
                distances = _mass_profiles(stumpy, data, query, m, eligible, normalize)
                order = np.argsort(distances, axis=0, kind="stable")
                sorted_distances = np.take_along_axis(distances, order, axis=0)
                mean_distance = sorted_distances[:n_dims].mean(axis=0)
                mean_distance[owner == owner[query]] = np.inf
                match = int(np.argmin(mean_distance))
                if np.isfinite(mean_distance[match]):
                    profile[query] = mean_distance[match]
                    neighbor[query] = match
                    subspace[query] = order[:n_dims, match]

            if auto_cutoff:
                from .motif_metrics import null_distance_cutoff
                max_distance = null_distance_cutoff(
                    data, prep, eligible, owner, m, n_dims,
                    distance_metric="mean_channel_rms",
                    null_quantile=null_quantile,
                )
            available = complete.copy()
            candidates, dimensions, rows = {}, {}, []
            for query in np.argsort(profile, kind="stable"):
                if len(candidates) >= max_motifs or profile[query] > max_distance:
                    break
                if not available[query] or neighbor[query] < 0:
                    continue
                dims = subspace[query]
                distances = _mass_profiles(stumpy, data, query, m, eligible, normalize)
                score = distances[dims].mean(axis=0)
                allowed = available & eligible[dims].all(axis=0)
                score[~allowed] = np.inf
                starts, values = [], []
                for trial in range(len(packed.meta)):
                    trial_positions = np.flatnonzero(allowed & (owner == trial))
                    if not len(trial_positions):
                        continue
                    # Keep the seed itself rather than another window in its trial.
                    if trial == owner[query]:
                        best = int(query)
                    else:
                        best = int(trial_positions[np.argmin(score[trial_positions])])
                    if score[best] <= max_distance:
                        starts.append(best)
                        values.append(float(score[best]))
                if len(starts) < min_trials:
                    continue
                n_qualifying = len(starts)
                order = np.argsort(values, kind="stable")[:max_matches]
                starts = np.asarray(starts, dtype=int)[order]
                # Numerical ties must never remove the seed when capping matches.
                if query not in starts:
                    starts[-1] = query
                motif = len(candidates) + 1
                candidates[motif] = starts
                dimensions[motif] = dims.copy()
                rows.append(
                    dict(
                        motif_id=motif,
                        seed_start=int(query),
                        nearest_pair_distance=float(profile[query]),
                        n_trials=len(starts),
                        n_qualifying=n_qualifying,
                        n_omitted=n_qualifying - len(starts),
                        capped=n_qualifying > len(starts),
                        discovery_cap=max_matches,
                        channels=", ".join(packed.measures[j] for j in dims),
                    )
                )
                for start in starts:
                    overlap = (owner == owner[start]) & (
                        np.abs(np.arange(n) - start) < m
                    )
                    available[overlap] = False
    finally:
        set_num_threads(old_threads)

    if not candidates:
        raise ValueError(
            "No motif met MIN_TRIALS and MAX_DISTANCE. Inspect the window length, "
            "selected trial count, or try a less restrictive distance cutoff."
        )
    result = LAMAResult(
        packed,
        m,
        n_dims,
        normalize,
        min_window_sd,
        True,
        stride,
        data,
        prep,
        complete,
        eligible,
        pd.DataFrame(rows),
        candidates,
        dimensions,
        np.array([], dtype=int),
        method="STUMPY/MASS",
        distance_metric="mean_channel_rms",
    )
    result.profile = profile
    result.neighbor = neighbor
    result.subspace = subspace
    result.max_distance = float(max_distance)
    try:
        result.stumpy_version = metadata.version("stumpy")
    except metadata.PackageNotFoundError:
        result.stumpy_version = getattr(stumpy, "__version__", "unknown")
    return result

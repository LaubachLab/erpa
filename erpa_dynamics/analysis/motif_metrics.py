"""Principled motif evaluation metrics for LAMA and STUMPY results.

Replaces outlier-sensitive max-pair ``extent``, uncalibrated elbow picking, and
hardcoded ``max_distance=0.60`` thresholds with four scale-free evaluation
pillars that work identically on ``discover_lama`` and ``discover_stumpy``
outputs:

1. **Null-calibrated tightness**: medoid-to-member RMS distance normalized
   against a one-per-trial permutation null from the same eligible subspace,
   plus a null-quantile cutoff for ``best_trial_matches``.
2. **Separation & leave-one-out (LOO) generalization**: margin between
   in-motif medoid distance and nearest non-member trials, plus held-out animal
   matching against medoids recomputed without that animal.
3. **Animal generality**: Shannon entropy and effective number of animals
   (``exp(H)``) to distinguish cohort-general motifs from single-animal stereotypes.
4. **Behavioral & temporal specificity**: event-phase locking relative to
   ``center_exit`` / ``choice_entry`` and enrichment across trial categories and
   choice error (log-odds ratios and Fisher exact p-values).
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
from scipy.stats import fisher_exact

from erpa._identity import ANIMAL_COLUMNS


def _resolve_animal_col(frame: pd.DataFrame, animal_col: Optional[str]) -> Optional[str]:
    if animal_col is not None:
        return animal_col if animal_col in frame.columns else None
    for col in (*ANIMAL_COLUMNS, "animal"):
        if col in frame.columns:
            return col
    return None


def _normalized_windows(result, dims: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Return preprocessed windows of shape (n_dims, n_pos, m) for ``positions``."""
    m = result.m
    prep = result.preprocessing
    w = sliding_window_view(result.scaled, m, axis=1)[dims][:, positions, :]
    return (w - prep[dims, 0][:, positions, None]) / prep[dims, 1][:, positions, None]


def _dist_to_query(windows: np.ndarray, query: np.ndarray, distance_metric: str) -> np.ndarray:
    """Distance from each window in (n_dims, N, m) to query (n_dims, m)."""
    channel_mse = np.mean((windows - query[:, None, :]) ** 2, axis=2)
    if distance_metric == "mean_channel_rms":
        return np.sqrt(channel_mse).mean(axis=0)
    return np.sqrt(channel_mse.mean(axis=0))


def _pairwise_dist(windows: np.ndarray, distance_metric: str) -> np.ndarray:
    """Pairwise distance matrix (N, N) for windows of shape (n_dims, N, m)."""
    delta = windows[:, :, None, :] - windows[:, None, :, :]
    if distance_metric == "mean_channel_rms":
        return np.sqrt(np.mean(delta ** 2, axis=3)).mean(axis=0)
    return np.sqrt(np.mean(delta ** 2, axis=(0, 3)))


def _medoid_stats(windows: np.ndarray, distance_metric: str) -> Tuple[int, np.ndarray, float]:
    """Return (medoid_local_idx, dists_to_medoid, mean_rms_excl_self)."""
    pw = _pairwise_dist(windows, distance_metric)
    med_idx = int(np.argmin(pw.sum(axis=1)))
    dists = pw[med_idx]
    other = np.delete(dists, med_idx)
    mean_rms = float(np.mean(other)) if other.size else 0.0
    return med_idx, dists, mean_rms


def _eligible_positions_by_trial(result, dims: np.ndarray) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """Return all eligible window indices in fixed subspace ``dims`` grouped by trial."""
    eligible = result.eligible_by_dim[dims].all(axis=0)
    positions = np.flatnonzero(eligible)
    owner = result.packed.owner[positions]
    by_trial: Dict[int, np.ndarray] = {}
    for tr in np.unique(owner):
        by_trial[int(tr)] = positions[owner == tr]
    return positions, by_trial


def null_distance_cutoff(
    scaled: np.ndarray,
    preprocessing: np.ndarray,
    eligible_by_dim: np.ndarray,
    owner: np.ndarray,
    m: int,
    n_dims: int,
    *,
    distance_metric: str = "rms",
    null_quantile: float = 0.05,
    n_pairs: int = 2000,
    seed: int = 0,
) -> float:
    """Set a match cutoff from the distances between random windows of different trials.

    Random pairs of windows are drawn from different trials. The cutoff is a
    low quantile of their distances, so only windows closer than almost all
    random pairs count as matches. ``discover_stumpy(..., max_distance="auto")``
    and the motif evaluations use the same rule, so LAMA and STUMPY results
    are judged on one scale.

    Parameters
    ----------
    scaled : numpy.ndarray, shape (n_channels, n_samples)
        Packed signals as used in the search, ``result.scaled``.
    preprocessing : numpy.ndarray
        Per-window mean and spread used to normalize each window,
        ``result.preprocessing``.
    eligible_by_dim : numpy.ndarray of bool
        Which windows are usable in each channel, ``result.eligible_by_dim``.
    owner : numpy.ndarray
        Trial number of each packed sample, ``packed.owner``.
    m : int
        Window length, in frames.
    n_dims : int
        Number of channels compared. The closest ``n_dims`` channels of each
        pair are used.
    distance_metric : {"rms", "mean_channel_rms"}, optional
        How channel distances are combined. Default is ``"rms"``.
    null_quantile : float, optional
        Quantile of the random distances used as the cutoff, from 0 to 1.
        Default is 0.05.
    n_pairs : int, optional
        Number of random pairs. Default is 2000.
    seed : int, optional
        Seed for the random draw. Default is 0.

    Returns
    -------
    float
        The cutoff, in normalized distance units.

    Raises
    ------
    ValueError
        If too few usable windows or trials are available.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import pack_trials
    >>> rng = np.random.default_rng(0)
    >>> # Forty trials of three channels, 14 frames each at 25 Hz. Three trials
    >>> # of every animal share one 6-frame pattern; the rest is noise.
    >>> s = np.linspace(0.0, 1.0, 6)
    >>> pattern = 3 * np.vstack([np.sin(np.pi * s), np.cos(2 * np.pi * s), s ** 2])
    >>> signals = []
    >>> for i in range(40):
    ...     x = rng.normal(size=(3, 14))
    ...     if i % 10 < 3:
    ...         x[:, 4:10] = pattern + rng.normal(0.0, 0.05, (3, 6))
    ...     signals.append(x)
    >>> meta = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03", "R04"], 10),
    ...                      "trial": np.tile(np.arange(1, 11), 4),
    ...                      "error": (np.arange(40) % 4 == 0).astype(int)})
    >>> packed = pack_trials(signals, [np.arange(14) / 25.0] * 40, meta,
    ...                      ("speed", "yaw_rate", "progress"))
    >>> from erpa_dynamics.analysis import discover_lama
    >>> from erpa_dynamics.analysis.motif_metrics import null_distance_cutoff
    >>> result = discover_lama(packed, m=6, n_dims=3, k_max=20, progress=False)
    >>> cutoff = null_distance_cutoff(result.scaled, result.preprocessing,
    ...                               result.eligible_by_dim, packed.owner, m=6, n_dims=3)
    >>> bool(0.5 < cutoff < 1.5)
    True
    """
    complete = eligible_by_dim.all(axis=0)
    positions = np.flatnonzero(complete)
    if len(positions) < 2:
        raise ValueError("Not enough complete windows to calibrate max_distance.")
    owners = owner[positions]
    if len(np.unique(owners)) < 2:
        raise ValueError("Need at least two trials to calibrate cross-trial max_distance.")

    n_channels = scaled.shape[0]
    n_dims = min(int(n_dims), n_channels)
    all_w = sliding_window_view(scaled, m, axis=1)[:, positions, :]
    norm_w = (all_w - preprocessing[:, 0][:, positions, None]) / preprocessing[:, 1][:, positions, None]

    rng = np.random.default_rng(seed)
    n_pos = len(positions)
    idx_a = rng.integers(0, n_pos, size=n_pairs * 2)
    idx_b = rng.integers(0, n_pos, size=n_pairs * 2)
    diff_trial = owners[idx_a] != owners[idx_b]
    idx_a, idx_b = idx_a[diff_trial][:n_pairs], idx_b[diff_trial][:n_pairs]
    if len(idx_a) == 0:
        raise ValueError("Could not sample cross-trial window pairs for null calibration.")

    # (n_channels, n_sampled, m) -> per-channel MSE (n_channels, n_sampled)
    diff = norm_w[:, idx_a, :] - norm_w[:, idx_b, :]
    ch_mse = np.mean(diff ** 2, axis=2)
    if n_dims < n_channels:
        ch_mse = np.sort(ch_mse, axis=0)[:n_dims, :]
    if distance_metric == "mean_channel_rms":
        dists = np.sqrt(ch_mse).mean(axis=0)
    else:
        dists = np.sqrt(ch_mse.mean(axis=0))
    finite = dists[np.isfinite(dists)]
    if not len(finite):
        raise ValueError("No finite cross-trial distances found to calibrate max_distance.")
    return float(np.quantile(finite, null_quantile))


def null_tightness(
    result,
    k: int,
    *,
    n_perm: int = 500,
    null_quantile: float = 0.05,
    seed: int = 0,
) -> Dict[str, float]:
    """Compare how tight a motif set is with sets of random windows.

    Tightness is the root-mean-square distance from each member to the
    medoid, the member closest to all others. The same measure is computed
    for random sets of windows, one per trial, drawn from the same usable
    windows. A ratio well below 1 means the motif set is much tighter than
    chance.

    This compares a searched set with unsearched random sets. It does not
    correct for the search itself, which always finds the tightest set, and
    it can look significant even in pure noise. For a formal test, use
    ``surrogate_search`` and ``surrogate_trial_cutoff``.

    Parameters
    ----------
    result : LAMAResult
        Output of ``discover_lama`` or ``discover_stumpy``.
    k : int
        Set size, for LAMA, or family number, for STUMPY.
    n_perm : int, optional
        Number of random sets. Default is 500.
    null_quantile : float, optional
        Quantile of non-member distances to the medoid returned as
        ``null_cutoff``, from 0 to 1. Default is 0.05.
    seed : int, optional
        Seed for the random draws. Default is 0.

    Returns
    -------
    dict
        ``medoid_rms``, ``medoid_median_rms``, and ``medoid_iqr_rms``: the
        member-to-medoid distances. ``null_medoid_rms``: the same for random
        sets. ``tightness_ratio``: observed over random. ``tightness_p``: the
        share of random sets at least as tight. ``null_cutoff``: a match
        cutoff for ``best_trial_matches``. Distances are in normalized
        units.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import pack_trials
    >>> rng = np.random.default_rng(0)
    >>> # Forty trials of three channels, 14 frames each at 25 Hz. Three trials
    >>> # of every animal share one 6-frame pattern; the rest is noise.
    >>> s = np.linspace(0.0, 1.0, 6)
    >>> pattern = 3 * np.vstack([np.sin(np.pi * s), np.cos(2 * np.pi * s), s ** 2])
    >>> signals = []
    >>> for i in range(40):
    ...     x = rng.normal(size=(3, 14))
    ...     if i % 10 < 3:
    ...         x[:, 4:10] = pattern + rng.normal(0.0, 0.05, (3, 6))
    ...     signals.append(x)
    >>> meta = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03", "R04"], 10),
    ...                      "trial": np.tile(np.arange(1, 11), 4),
    ...                      "error": (np.arange(40) % 4 == 0).astype(int)})
    >>> packed = pack_trials(signals, [np.arange(14) / 25.0] * 40, meta,
    ...                      ("speed", "yaw_rate", "progress"))
    >>> from erpa_dynamics.analysis import discover_lama
    >>> from erpa_dynamics.analysis.motif_metrics import null_tightness
    >>> result = discover_lama(packed, m=6, n_dims=3, k_max=20, progress=False)
    >>> out = null_tightness(result, 12, n_perm=100)
    >>> round(out["tightness_ratio"], 3), round(out["tightness_p"], 3)
    (0.029, 0.01)
    """
    starts = np.asarray(result.candidates[k], dtype=int)
    dims = np.asarray(result.dimensions[k], dtype=int)
    n_members = len(starts)
    member_w = _normalized_windows(result, dims, starts)
    med_local, med_dists, medoid_rms = _medoid_stats(member_w, result.distance_metric)
    other_dists = np.delete(med_dists, med_local)

    positions, by_trial = _eligible_positions_by_trial(result, dims)
    trial_ids = np.asarray(sorted(by_trial.keys()), dtype=int)
    rng = np.random.default_rng(seed)

    # 1. Permutation null for medoid-to-member RMS (one window per random trial)
    n_draw = min(n_members, len(trial_ids))
    null_rms = np.empty(n_perm, dtype=float)
    for b in range(n_perm):
        chosen_trials = rng.choice(trial_ids, size=n_draw, replace=False)
        rand_pos = np.array([int(rng.choice(by_trial[int(tr)])) for tr in chosen_trials], dtype=int)
        rand_w = _normalized_windows(result, dims, rand_pos)
        _, _, null_rms[b] = _medoid_stats(rand_w, result.distance_metric)

    null_med = float(np.median(null_rms))
    tightness_ratio = float(medoid_rms / null_med) if null_med > 1e-12 else np.nan
    tightness_p = float((1 + np.sum(null_rms <= medoid_rms)) / (n_perm + 1))

    # 2. Data-driven null quantile cutoff from per-trial best non-member distances
    query = member_w[:, med_local, :]
    member_trials = set(result.packed.owner[starts].tolist())
    non_member_pos = positions[~np.isin(result.packed.owner[positions], list(member_trials))]
    if len(non_member_pos) >= 10:
        nm_w = _normalized_windows(result, dims, non_member_pos)
        nm_dists = _dist_to_query(nm_w, query, result.distance_metric)
        nm_best = pd.Series(nm_dists).groupby(result.packed.owner[non_member_pos]).min().to_numpy()
        null_cutoff = float(np.quantile(nm_best, null_quantile))
    else:
        all_w = _normalized_windows(result, dims, positions)
        all_dists = _dist_to_query(all_w, query, result.distance_metric)
        all_best = pd.Series(all_dists).groupby(result.packed.owner[positions]).min().to_numpy()
        null_cutoff = float(np.quantile(all_best, null_quantile))

    q25, q75 = np.percentile(other_dists, [25, 75]) if other_dists.size else (0.0, 0.0)
    return {
        "medoid_rms": medoid_rms,
        "medoid_median_rms": float(np.median(other_dists)) if other_dists.size else 0.0,
        "medoid_iqr_rms": float(q75 - q25),
        "null_medoid_rms": null_med,
        "tightness_ratio": tightness_ratio,
        "tightness_p": tightness_p,
        "null_cutoff": null_cutoff,
    }


def motif_separation(result, k: int) -> Dict[str, float]:
    """Measure how far a motif's members stand from the closest other trials.

    ``a`` is the root-mean-square distance from the members to the medoid.
    ``b`` is the mean distance from the medoid to the ``k`` closest trials
    that are not members. The silhouette score ``(b - a) / max(a, b)`` runs
    from -1 to 1. Values near 1 mean a well-separated motif.

    Parameters
    ----------
    result : LAMAResult
        Output of ``discover_lama`` or ``discover_stumpy``.
    k : int
        Set size, for LAMA, or family number, for STUMPY.

    Returns
    -------
    dict
        ``medoid_rms``: ``a``. ``nonmember_top_k_rms``: ``b``.
        ``separation_margin``: ``b - a``. ``separation_ratio``: ``a / b``.
        ``silhouette_medoid``: the silhouette score. Distances are in
        normalized units.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import pack_trials
    >>> rng = np.random.default_rng(0)
    >>> # Forty trials of three channels, 14 frames each at 25 Hz. Three trials
    >>> # of every animal share one 6-frame pattern; the rest is noise.
    >>> s = np.linspace(0.0, 1.0, 6)
    >>> pattern = 3 * np.vstack([np.sin(np.pi * s), np.cos(2 * np.pi * s), s ** 2])
    >>> signals = []
    >>> for i in range(40):
    ...     x = rng.normal(size=(3, 14))
    ...     if i % 10 < 3:
    ...         x[:, 4:10] = pattern + rng.normal(0.0, 0.05, (3, 6))
    ...     signals.append(x)
    >>> meta = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03", "R04"], 10),
    ...                      "trial": np.tile(np.arange(1, 11), 4),
    ...                      "error": (np.arange(40) % 4 == 0).astype(int)})
    >>> packed = pack_trials(signals, [np.arange(14) / 25.0] * 40, meta,
    ...                      ("speed", "yaw_rate", "progress"))
    >>> from erpa_dynamics.analysis import discover_lama
    >>> from erpa_dynamics.analysis.motif_metrics import motif_separation
    >>> result = discover_lama(packed, m=6, n_dims=3, k_max=20, progress=False)
    >>> round(motif_separation(result, 12)["silhouette_medoid"], 2)
    0.96
    """
    starts = np.asarray(result.candidates[k], dtype=int)
    dims = np.asarray(result.dimensions[k], dtype=int)
    member_w = _normalized_windows(result, dims, starts)
    med_local, _, medoid_rms = _medoid_stats(member_w, result.distance_metric)
    query = member_w[:, med_local, :]

    positions, by_trial = _eligible_positions_by_trial(result, dims)
    member_trials = set(result.packed.owner[starts].tolist())
    nm_trial_best = []
    all_w = _normalized_windows(result, dims, positions)
    all_dists = _dist_to_query(all_w, query, result.distance_metric)
    pos_to_dist = dict(zip(positions.tolist(), all_dists.tolist()))

    for tr, t_pos in by_trial.items():
        if tr in member_trials:
            continue
        nm_trial_best.append(min(pos_to_dist[int(p)] for p in t_pos))

    if not nm_trial_best:
        return {
            "medoid_rms": medoid_rms,
            "nonmember_top_k_rms": np.nan,
            "separation_margin": np.nan,
            "separation_ratio": np.nan,
            "silhouette_medoid": np.nan,
        }

    nm_sorted = np.sort(np.asarray(nm_trial_best, dtype=float))
    top_k = nm_sorted[: max(1, min(len(starts), len(nm_sorted)))]
    b_val = float(np.mean(top_k))
    denom = max(medoid_rms, b_val, 1e-12)
    return {
        "medoid_rms": medoid_rms,
        "nonmember_top_k_rms": b_val,
        "separation_margin": float(b_val - medoid_rms),
        "separation_ratio": float(medoid_rms / b_val) if b_val > 1e-12 else np.nan,
        "silhouette_medoid": float((b_val - medoid_rms) / denom),
    }


def animal_generality(
    table: pd.DataFrame,
    *,
    animal_col: Optional[str] = None,
    n_animals_total: Optional[int] = None,
) -> Dict[str, Any]:
    """Measure whether a motif comes from many animals or from one.

    The share of members from each animal gives a Shannon entropy ``H``.
    ``exp(H)`` is the effective number of animals. Divided by the log of the
    cohort size, ``H`` gives a generality score from 0, one animal, to 1,
    every animal equally.

    Parameters
    ----------
    table : pandas.DataFrame
        Motif members, or matched trials, with an animal column.
    animal_col : str or None, optional
        Animal column. None looks for ``animal_id``, ``animal``, and similar
        names.
    n_animals_total : int or None, optional
        Number of animals in the cohort, used for the generality score.
        None uses the number of animals in ``table``.

    Returns
    -------
    dict
        ``n_animals``, ``effective_animals``, ``generality`` from 0 to 1,
        ``max_animal_share`` from 0 to 1, ``dominant_animal``, and
        ``is_animal_specific``, True when one animal dominates.

    Examples
    --------
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis.motif_metrics import animal_generality
    >>> even = pd.DataFrame({"animal_id": ["R01", "R01", "R02", "R02", "R03", "R03"]})
    >>> out = animal_generality(even, n_animals_total=4)
    >>> round(out["effective_animals"], 2), round(out["generality"], 2)
    (3.0, 0.79)
    >>> one = pd.DataFrame({"animal_id": ["R01"] * 5 + ["R02"]})
    >>> animal_generality(one)["is_animal_specific"]
    True
    """
    col = _resolve_animal_col(table, animal_col)
    if col is None or table.empty:
        return {
            "n_animals": 0,
            "effective_animals": np.nan,
            "generality": np.nan,
            "max_animal_share": np.nan,
            "dominant_animal": "",
            "is_animal_specific": False,
        }
    counts = table[col].dropna().value_counts()
    if counts.empty:
        return {
            "n_animals": 0,
            "effective_animals": np.nan,
            "generality": np.nan,
            "max_animal_share": np.nan,
            "dominant_animal": "",
            "is_animal_specific": False,
        }
    probs = counts.to_numpy(dtype=float) / float(counts.sum())
    entropy = float(-np.sum(probs * np.log(np.maximum(probs, 1e-15))))
    eff = float(np.exp(entropy))
    denom_n = int(n_animals_total) if n_animals_total is not None else len(counts)
    gen = float(entropy / np.log(denom_n)) if denom_n > 1 else 1.0
    max_share = float(probs[0])
    return {
        "n_animals": int(len(counts)),
        "effective_animals": eff,
        "generality": gen,
        "max_animal_share": max_share,
        "dominant_animal": str(counts.index[0]),
        "is_animal_specific": bool(max_share > 0.50 or (denom_n >= 3 and eff < 2.0)),
    }


def loo_generalization(
    result,
    k: int,
    *,
    animal_col: Optional[str] = None,
    max_distance: float | str = "auto",
    null_quantile: float = 0.05,
    n_null: int = 200,
    seed: int = 0,
) -> Dict[str, Any]:
    """Test whether a motif found in some animals also appears in a held-out animal.

    For each animal, the medoid is rebuilt from the members of the other
    animals only. Every usable trial of the held-out animal is then scored
    against that medoid and compared with random windows from the same
    animal. A motif that generalizes is closer than chance in held-out
    animals.

    Parameters
    ----------
    result : LAMAResult
        Output of ``discover_lama`` or ``discover_stumpy``.
    k : int
        Set size, for LAMA, or family number, for STUMPY.
    animal_col : str or None, optional
        Animal column. None finds it automatically.
    max_distance : float or "auto", optional
        Match cutoff, in normalized distance units. ``"auto"`` sets it with
        ``null_distance_cutoff``. Default is ``"auto"``.
    null_quantile : float, optional
        Quantile used by ``"auto"``, from 0 to 1. Default is 0.05.
    n_null : int, optional
        Number of random windows per held-out animal. Default is 200.
    seed : int, optional
        Seed for the random draws. Default is 0.

    Returns
    -------
    dict
        ``loo_median_dist``: median distance of held-out trials to the
        held-out medoid. ``loo_null_median_dist``: the same for random
        windows. ``loo_null_ratio``: their ratio, below 1 when the motif
        generalizes. ``loo_match_rate``: share of held-out trials within the
        cutoff. ``n_animals_tested`` and ``n_animals_generalized``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import pack_trials
    >>> rng = np.random.default_rng(0)
    >>> # Forty trials of three channels, 14 frames each at 25 Hz. Three trials
    >>> # of every animal share one 6-frame pattern; the rest is noise.
    >>> s = np.linspace(0.0, 1.0, 6)
    >>> pattern = 3 * np.vstack([np.sin(np.pi * s), np.cos(2 * np.pi * s), s ** 2])
    >>> signals = []
    >>> for i in range(40):
    ...     x = rng.normal(size=(3, 14))
    ...     if i % 10 < 3:
    ...         x[:, 4:10] = pattern + rng.normal(0.0, 0.05, (3, 6))
    ...     signals.append(x)
    >>> meta = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03", "R04"], 10),
    ...                      "trial": np.tile(np.arange(1, 11), 4),
    ...                      "error": (np.arange(40) % 4 == 0).astype(int)})
    >>> packed = pack_trials(signals, [np.arange(14) / 25.0] * 40, meta,
    ...                      ("speed", "yaw_rate", "progress"))
    >>> from erpa_dynamics.analysis import discover_lama
    >>> from erpa_dynamics.analysis.motif_metrics import loo_generalization
    >>> result = discover_lama(packed, m=6, n_dims=3, k_max=20, progress=False)
    >>> out = loo_generalization(result, 12, n_null=50)
    >>> out["n_animals_tested"], out["n_animals_generalized"]
    (4, 4)
    """
    col = _resolve_animal_col(result.packed.meta, animal_col)
    if col is None:
        return {
            "loo_median_dist": np.nan,
            "loo_null_median_dist": np.nan,
            "loo_null_ratio": np.nan,
            "loo_match_rate": np.nan,
            "n_animals_tested": 0,
            "n_animals_generalized": 0,
        }

    starts = np.asarray(result.candidates[k], dtype=int)
    dims = np.asarray(result.dimensions[k], dtype=int)
    meta = result.packed.meta
    member_animals = meta[col].iloc[result.packed.owner[starts]].to_numpy()

    positions, by_trial = _eligible_positions_by_trial(result, dims)
    all_w = _normalized_windows(result, dims, positions)
    pos_to_idx = {int(p): i for i, p in enumerate(positions.tolist())}

    cutoff = (
        null_tightness(result, k, n_perm=100, null_quantile=null_quantile, seed=seed)["null_cutoff"]
        if max_distance == "auto" or max_distance is None
        else float(max_distance)
    )

    rng = np.random.default_rng(seed)
    held_best_dists, held_null_dists = [], []
    n_tested, n_gen = 0, 0

    for animal in pd.unique(meta[col].dropna()):
        train_starts = starts[member_animals != animal]
        if len(train_starts) < 2:
            continue
        train_w = _normalized_windows(result, dims, train_starts)
        med_local, _, _ = _medoid_stats(train_w, result.distance_metric)
        query = train_w[:, med_local, :]

        held_trials = meta.index[meta[col] == animal].to_numpy(dtype=int)
        held_pos_list = [by_trial[int(tr)] for tr in held_trials if int(tr) in by_trial]
        if not held_pos_list:
            continue
        held_all_pos = np.concatenate(held_pos_list)
        held_w = all_w[:, [pos_to_idx[int(p)] for p in held_all_pos], :]
        held_dists_all = _dist_to_query(held_w, query, result.distance_metric)
        pos_d = dict(zip(held_all_pos.tolist(), held_dists_all.tolist()))

        trial_best = np.array([min(pos_d[int(p)] for p in t_pos) for t_pos in held_pos_list], dtype=float)
        # Null: distance of random eligible windows from the held-out animal to the held-out medoid
        sample_idx = rng.choice(len(held_dists_all), size=min(n_null, len(held_dists_all)), replace=False)
        null_sample = held_dists_all[sample_idx]

        n_tested += 1
        if float(np.median(trial_best)) < float(np.median(null_sample)):
            n_gen += 1
        held_best_dists.append(trial_best)
        held_null_dists.append(null_sample)

    if not held_best_dists:
        return {
            "loo_median_dist": np.nan,
            "loo_null_median_dist": np.nan,
            "loo_null_ratio": np.nan,
            "loo_match_rate": np.nan,
            "n_animals_tested": 0,
            "n_animals_generalized": 0,
        }

    all_best = np.concatenate(held_best_dists)
    all_null = np.concatenate(held_null_dists)
    med_best = float(np.median(all_best))
    med_null = float(np.median(all_null))
    return {
        "loo_median_dist": med_best,
        "loo_null_median_dist": med_null,
        "loo_null_ratio": float(med_best / med_null) if med_null > 1e-12 else np.nan,
        "loo_match_rate": float(np.mean(all_best <= cutoff)),
        "n_animals_tested": int(n_tested),
        "n_animals_generalized": int(n_gen),
    }


def behavioral_specificity(
    best_matches: pd.DataFrame,
    *,
    label_col: Optional[str] = None,
    error_col: str = "error",
    exclude_discovery: bool = False,
) -> Dict[str, Any]:
    """Describe when matched trials show the motif and whether they differ in behavior.

    Timing is summarized as the spread, the interquartile range, of motif
    onset relative to center exit, to choice entry, and to the decision
    phase from 0 to 1. For each category of ``label_col`` and for errors,
    the share among matched and unmatched trials is compared with a Fisher
    exact test and a log odds ratio with a 0.5 correction.

    Parameters
    ----------
    best_matches : pandas.DataFrame
        Output of ``best_trial_matches``.
    label_col : str or None, optional
        Category column, for example trial type. Skipped when None or absent.
        Default is None.
    error_col : str, optional
        Column with 1 for error trials. Default is ``"error"``.
    exclude_discovery : bool, optional
        Leave out the trials that formed the motif. Default is False.

    Returns
    -------
    dict
        ``n_eligible_trials``, ``n_matched_trials``, ``matched_fraction``,
        onset ``start_s_median`` and ``start_s_iqr`` in seconds, timing
        spreads relative to events when event times are present,
        ``error_rate_matched``, ``error_rate_unmatched``,
        ``error_log_odds``, ``error_p``, and ``enrichment_table`` with one
        row per category.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import pack_trials
    >>> rng = np.random.default_rng(0)
    >>> # Forty trials of three channels, 14 frames each at 25 Hz. Three trials
    >>> # of every animal share one 6-frame pattern; the rest is noise.
    >>> s = np.linspace(0.0, 1.0, 6)
    >>> pattern = 3 * np.vstack([np.sin(np.pi * s), np.cos(2 * np.pi * s), s ** 2])
    >>> signals = []
    >>> for i in range(40):
    ...     x = rng.normal(size=(3, 14))
    ...     if i % 10 < 3:
    ...         x[:, 4:10] = pattern + rng.normal(0.0, 0.05, (3, 6))
    ...     signals.append(x)
    >>> meta = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03", "R04"], 10),
    ...                      "trial": np.tile(np.arange(1, 11), 4),
    ...                      "error": (np.arange(40) % 4 == 0).astype(int)})
    >>> packed = pack_trials(signals, [np.arange(14) / 25.0] * 40, meta,
    ...                      ("speed", "yaw_rate", "progress"))
    >>> from erpa_dynamics.analysis import best_trial_matches, discover_lama
    >>> from erpa_dynamics.analysis.motif_metrics import behavioral_specificity
    >>> result = discover_lama(packed, m=6, n_dims=3, k_max=20, progress=False)
    >>> best, medoid = best_trial_matches(result, 12)
    >>> out = behavioral_specificity(best)
    >>> out["n_matched_trials"], out["start_s_median"], out["start_s_iqr"]
    (12, 0.16, 0.0)
    """
    frame = (
        best_matches.loc[~best_matches["is_discovery_trial"]].copy()
        if exclude_discovery and "is_discovery_trial" in best_matches.columns
        else best_matches.copy()
    )
    frame = frame[frame["eligible_windows"] > 0].copy()
    matched = frame[frame["match"]].copy()

    def _iqr(series: pd.Series) -> float:
        vals = series.dropna().to_numpy(dtype=float)
        if vals.size < 2:
            return np.nan
        q25, q75 = np.percentile(vals, [25, 75])
        return float(q75 - q25)

    out: Dict[str, Any] = {
        "n_eligible_trials": int(len(frame)),
        "n_matched_trials": int(len(matched)),
        "matched_fraction": float(len(matched) / len(frame)) if len(frame) else np.nan,
        "start_s_median": float(matched["start_s"].median()) if len(matched) else np.nan,
        "start_s_iqr": _iqr(matched["start_s"]),
    }

    if "center_exit_time_s" in matched.columns and "choice_entry_time_s" in matched.columns:
        t_exit = matched["start_s"] - matched["center_exit_time_s"]
        t_entry = matched["start_s"] - matched["choice_entry_time_s"]
        dur = (matched["choice_entry_time_s"] - matched["center_exit_time_s"]).replace(0.0, np.nan)
        phase = t_exit / dur
        out["exit_rel_median_s"] = float(t_exit.median()) if len(matched) else np.nan
        out["exit_rel_iqr_s"] = _iqr(t_exit)
        out["entry_rel_median_s"] = float(t_entry.median()) if len(matched) else np.nan
        out["entry_rel_iqr_s"] = _iqr(t_entry)
        out["phase_norm_median"] = float(phase.median()) if len(matched) else np.nan
        out["phase_norm_iqr"] = _iqr(phase)

    # Error enrichment (2x2 Fisher exact + Haldane log-odds)
    if error_col in frame.columns and len(matched) > 0 and len(matched) < len(frame):
        m_flag = frame["match"].to_numpy(dtype=bool)
        e_flag = frame[error_col].astype(bool).to_numpy()
        a = int(np.sum(m_flag & e_flag))
        b = int(np.sum(m_flag & ~e_flag))
        c = int(np.sum(~m_flag & e_flag))
        d = int(np.sum(~m_flag & ~e_flag))
        _, p_err = fisher_exact([[a, b], [c, d]])
        log_or = float(np.log(((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))))
        out.update(
            error_rate_matched=float(e_flag[m_flag].mean()),
            error_rate_unmatched=float(e_flag[~m_flag].mean()),
            error_log_odds=log_or,
            error_p=float(p_err),
        )

    # Category enrichment table
    enrich_rows = []
    if label_col is not None and label_col in frame.columns and len(matched) > 0:
        m_flag = frame["match"].to_numpy(dtype=bool)
        for cat, grp in frame.groupby(label_col, observed=True):
            c_flag = (frame[label_col] == cat).to_numpy()
            a = int(np.sum(m_flag & c_flag))
            b = int(np.sum(m_flag & ~c_flag))
            c = int(np.sum(~m_flag & c_flag))
            d = int(np.sum(~m_flag & ~c_flag))
            _, p_cat = fisher_exact([[a, b], [c, d]])
            log_or = float(np.log(((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))))
            enrich_rows.append({
                label_col: cat,
                "n_trials": int(len(grp)),
                "n_matched": a,
                "match_rate": float(a / len(grp)) if len(grp) else np.nan,
                "log_odds": log_or,
                "fisher_p": float(p_cat),
            })
    enrich_df = pd.DataFrame(enrich_rows)
    if not enrich_df.empty:
        top = enrich_df.sort_values(["log_odds", "fisher_p"], ascending=[False, True]).iloc[0]
        out["top_enriched_label"] = str(top[label_col])
        out["top_enriched_log_odds"] = float(top["log_odds"])
        out["top_enriched_p"] = float(top["fisher_p"])
    out["enrichment_table"] = enrich_df
    return out


def evaluate_motif(
    result,
    k: int,
    *,
    animal_col: Optional[str] = None,
    label_col: Optional[str] = None,
    error_col: str = "error",
    n_perm: int = 300,
    null_quantile: float = 0.05,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run every motif check on one candidate.

    Combines ``null_tightness``, ``motif_separation``,
    ``animal_generality``, ``loo_generalization``, and
    ``behavioral_specificity``. Matches use the cutoff set by
    ``null_tightness``.

    Parameters
    ----------
    result : LAMAResult
        Output of ``discover_lama`` or ``discover_stumpy``.
    k : int
        Set size, for LAMA, or family number, for STUMPY.
    animal_col : str or None, optional
        Animal column. None finds it automatically.
    label_col : str or None, optional
        Category column for enrichment. Default is None.
    error_col : str, optional
        Column with 1 for error trials. Default is ``"error"``.
    n_perm : int, optional
        Number of random sets for ``null_tightness``. Default is 300.
    null_quantile : float, optional
        Quantile for the match cutoff, from 0 to 1. Default is 0.05.
    seed : int, optional
        Seed for the random draws. Default is 0.

    Returns
    -------
    dict
        ``summary``: one record of all check values. ``members``: the
        motif's members. ``best_matches``: every trial's best match.
        ``enrichment``: the category table.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import pack_trials
    >>> rng = np.random.default_rng(0)
    >>> # Forty trials of three channels, 14 frames each at 25 Hz. Three trials
    >>> # of every animal share one 6-frame pattern; the rest is noise.
    >>> s = np.linspace(0.0, 1.0, 6)
    >>> pattern = 3 * np.vstack([np.sin(np.pi * s), np.cos(2 * np.pi * s), s ** 2])
    >>> signals = []
    >>> for i in range(40):
    ...     x = rng.normal(size=(3, 14))
    ...     if i % 10 < 3:
    ...         x[:, 4:10] = pattern + rng.normal(0.0, 0.05, (3, 6))
    ...     signals.append(x)
    >>> meta = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03", "R04"], 10),
    ...                      "trial": np.tile(np.arange(1, 11), 4),
    ...                      "error": (np.arange(40) % 4 == 0).astype(int)})
    >>> packed = pack_trials(signals, [np.arange(14) / 25.0] * 40, meta,
    ...                      ("speed", "yaw_rate", "progress"))
    >>> from erpa_dynamics.analysis import discover_lama
    >>> from erpa_dynamics.analysis.motif_metrics import evaluate_motif
    >>> result = discover_lama(packed, m=6, n_dims=3, k_max=20, progress=False)
    >>> report = evaluate_motif(result, 12, n_perm=100)
    >>> sorted(report)
    ['best_matches', 'enrichment', 'members', 'summary']
    >>> report["summary"]["effective_animals"]
    4.0
    """
    from ._motif_lama import best_trial_matches, motif_members

    tight = null_tightness(result, k, n_perm=n_perm, null_quantile=null_quantile, seed=seed)
    sep = motif_separation(result, k)
    members = motif_members(result, k)
    col = _resolve_animal_col(result.packed.meta, animal_col)
    n_tot = int(result.packed.meta[col].nunique()) if col is not None else None
    gen = animal_generality(members, animal_col=col, n_animals_total=n_tot)
    loo = loo_generalization(
        result, k, animal_col=col, max_distance=tight["null_cutoff"],
        null_quantile=null_quantile, seed=seed,
    )
    best, medoid = best_trial_matches(result, k, max_distance=tight["null_cutoff"])
    beh = behavioral_specificity(best, label_col=label_col, error_col=error_col)

    dims = np.asarray(result.dimensions[k], dtype=int)
    summary = {
        "k": int(k),
        "n_members": int(len(result.candidates[k])),
        "channels": ", ".join(result.packed.measures[j] for j in dims),
        "medoid_start": int(medoid),
        **tight,
        **{key: sep[key] for key in ("nonmember_top_k_rms", "separation_margin", "separation_ratio", "silhouette_medoid")},
        **gen,
        **loo,
        **{key: val for key, val in beh.items() if key != "enrichment_table"},
    }
    return {
        "summary": summary,
        "enrichment": beh["enrichment_table"],
        "best_matches": best,
        "members": members,
    }


def evaluate_motif_curve(
    result,
    *,
    ks: Optional[Sequence[int]] = None,
    animal_col: Optional[str] = None,
    label_col: Optional[str] = None,
    error_col: str = "error",
    n_perm: int = 300,
    null_quantile: float = 0.05,
    seed: int = 0,
) -> pd.DataFrame:
    """Run every motif check on each candidate set and collect the results.

    One row is made per candidate. ``recommended`` marks the candidate with
    the best ``quality_score`` among those that are tighter than chance,
    ``tightness_p`` below 0.05, and not specific to one animal. When none
    qualify, the best score overall is marked. One candidate is always
    marked, and ``tightness_p`` does not correct for the search. Use
    ``surrogate_search`` for a formal choice of set size that can return
    "no motif".

    Parameters
    ----------
    result : LAMAResult
        Output of ``discover_lama`` or ``discover_stumpy``.
    ks : sequence of int or None, optional
        Candidates to evaluate. None evaluates all.
    animal_col, label_col, error_col, n_perm, null_quantile, seed
        As in ``evaluate_motif``.

    Returns
    -------
    pandas.DataFrame
        One row per candidate, with ``k``, ``n_members``, every check value,
        ``quality_score``, and ``recommended``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import pack_trials
    >>> rng = np.random.default_rng(0)
    >>> # Forty trials of three channels, 14 frames each at 25 Hz. Three trials
    >>> # of every animal share one 6-frame pattern; the rest is noise.
    >>> s = np.linspace(0.0, 1.0, 6)
    >>> pattern = 3 * np.vstack([np.sin(np.pi * s), np.cos(2 * np.pi * s), s ** 2])
    >>> signals = []
    >>> for i in range(40):
    ...     x = rng.normal(size=(3, 14))
    ...     if i % 10 < 3:
    ...         x[:, 4:10] = pattern + rng.normal(0.0, 0.05, (3, 6))
    ...     signals.append(x)
    >>> meta = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03", "R04"], 10),
    ...                      "trial": np.tile(np.arange(1, 11), 4),
    ...                      "error": (np.arange(40) % 4 == 0).astype(int)})
    >>> packed = pack_trials(signals, [np.arange(14) / 25.0] * 40, meta,
    ...                      ("speed", "yaw_rate", "progress"))
    >>> from erpa_dynamics.analysis import discover_lama
    >>> from erpa_dynamics.analysis.motif_metrics import evaluate_motif_curve
    >>> result = discover_lama(packed, m=6, n_dims=3, k_max=20, progress=False)
    >>> curve = evaluate_motif_curve(result, ks=[8, 12, 16], n_perm=100)
    >>> curve[["k", "n_members", "recommended"]]
        k  n_members  recommended
    0   8          8        False
    1  12         12         True
    2  16         16        False
    """
    keys = sorted(result.candidates) if ks is None else [int(k) for k in ks if int(k) in result.candidates]
    rows = []
    for k in keys:
        ev = evaluate_motif(
            result, k, animal_col=animal_col, label_col=label_col,
            error_col=error_col, n_perm=n_perm, null_quantile=null_quantile, seed=seed + int(k),
        )
        rows.append(ev["summary"])
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["quality_score"] = (
        (1.0 - df["tightness_ratio"].clip(0.0, 1.0))
        * df["silhouette_medoid"].clip(0.0, 1.0)
        * df["generality"].fillna(1.0).clip(0.0, 1.0)
    )
    df["recommended"] = False
    qual = df[(df["tightness_p"] < 0.05) & (~df["is_animal_specific"])]
    pool = qual if not qual.empty else df
    best_idx = pool["quality_score"].idxmax()
    if pd.notna(best_idx):
        df.loc[best_idx, "recommended"] = True
    return df


def compare_motif_backends(
    lama_result,
    stumpy_result,
    *,
    lama_ks: Optional[Sequence[int]] = None,
    stumpy_ks: Optional[Sequence[int]] = None,
    animal_col: Optional[str] = None,
    label_col: Optional[str] = None,
    error_col: str = "error",
    n_perm: int = 300,
    null_quantile: float = 0.05,
    seed: int = 0,
) -> Dict[str, pd.DataFrame]:
    """Compare LAMA and STUMPY motifs found in the same trials.

    Both results are evaluated with ``evaluate_motif_curve`` on the same
    random-pair scale. Every LAMA candidate is then compared with every
    STUMPY family by the overlap of their trials and of their windows.

    Parameters
    ----------
    lama_result : LAMAResult
        Output of ``discover_lama``.
    stumpy_result : LAMAResult
        Output of ``discover_stumpy`` on the same packed trials.
    lama_ks, stumpy_ks : sequence of int or None, optional
        Candidates to evaluate from each search. None evaluates all.
    animal_col : str or None, optional
        Animal column. None finds it automatically.
    label_col : str or None, optional
        Category column for enrichment. Default is None.
    error_col : str, optional
        Column with 1 for error trials. Default is ``"error"``.
    n_perm : int, optional
        Number of random sets for the tightness check. Default is 300.
    null_quantile : float, optional
        Quantile for match cutoffs, from 0 to 1. Default is 0.05.
    seed : int, optional
        Seed for the random draws. Default is 0.

    Returns
    -------
    dict of str to pandas.DataFrame
        ``"summary"``: the check values of both searches, with a ``method``
        column. ``"overlap"``: for each pair, ``shared_trials`` and the
        Jaccard overlap of trials and of windows, from 0 to 1.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import pack_trials
    >>> rng = np.random.default_rng(0)
    >>> # Forty trials of three channels, 14 frames each at 25 Hz. Three trials
    >>> # of every animal share one 6-frame pattern; the rest is noise.
    >>> s = np.linspace(0.0, 1.0, 6)
    >>> pattern = 3 * np.vstack([np.sin(np.pi * s), np.cos(2 * np.pi * s), s ** 2])
    >>> signals = []
    >>> for i in range(40):
    ...     x = rng.normal(size=(3, 14))
    ...     if i % 10 < 3:
    ...         x[:, 4:10] = pattern + rng.normal(0.0, 0.05, (3, 6))
    ...     signals.append(x)
    >>> meta = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03", "R04"], 10),
    ...                      "trial": np.tile(np.arange(1, 11), 4),
    ...                      "error": (np.arange(40) % 4 == 0).astype(int)})
    >>> packed = pack_trials(signals, [np.arange(14) / 25.0] * 40, meta,
    ...                      ("speed", "yaw_rate", "progress"))
    >>> from erpa_dynamics.analysis import discover_lama, discover_stumpy
    >>> from erpa_dynamics.analysis.motif_metrics import compare_motif_backends
    >>> lama = discover_lama(packed, m=6, n_dims=3, k_max=20, progress=False)
    >>> stumpy = discover_stumpy(packed, m=6, n_dims=3, progress=False)
    >>> both = compare_motif_backends(lama, stumpy, lama_ks=[12], n_perm=100)
    >>> both["overlap"][["lama_k", "stumpy_k", "shared_trials", "trial_jaccard"]]
       lama_k  stumpy_k  shared_trials  trial_jaccard
    0      12         1             12            1.0
    """
    lama_df = evaluate_motif_curve(
        lama_result, ks=lama_ks, animal_col=animal_col, label_col=label_col,
        error_col=error_col, n_perm=n_perm, null_quantile=null_quantile, seed=seed,
    )
    if not lama_df.empty:
        lama_df.insert(0, "method", getattr(lama_result, "method", "LAMA"))

    stumpy_df = evaluate_motif_curve(
        stumpy_result, ks=stumpy_ks, animal_col=animal_col, label_col=label_col,
        error_col=error_col, n_perm=n_perm, null_quantile=null_quantile, seed=seed + 1000,
    )
    if not stumpy_df.empty:
        stumpy_df.insert(0, "method", getattr(stumpy_result, "method", "STUMPY/MASS"))

    summary = pd.concat([lama_df, stumpy_df], ignore_index=True)

    l_keys = sorted(lama_result.candidates) if lama_ks is None else [int(k) for k in lama_ks if int(k) in lama_result.candidates]
    s_keys = sorted(stumpy_result.candidates) if stumpy_ks is None else [int(k) for k in stumpy_ks if int(k) in stumpy_result.candidates]
    overlap_rows = []
    for lk in l_keys:
        l_starts = np.asarray(lama_result.candidates[lk], dtype=int)
        l_trials = set(lama_result.packed.owner[l_starts].tolist())
        l_win = set(l_starts.tolist())
        for sk in s_keys:
            s_starts = np.asarray(stumpy_result.candidates[sk], dtype=int)
            s_trials = set(stumpy_result.packed.owner[s_starts].tolist())
            s_win = set(s_starts.tolist())
            t_union = l_trials | s_trials
            w_union = l_win | s_win
            overlap_rows.append(
                {
                    "lama_k": int(lk),
                    "stumpy_k": int(sk),
                    "lama_n": len(l_starts),
                    "stumpy_n": len(s_starts),
                    "shared_trials": len(l_trials & s_trials),
                    "trial_jaccard": float(len(l_trials & s_trials) / len(t_union)) if t_union else 0.0,
                    "window_jaccard": float(len(l_win & s_win) / len(w_union)) if w_union else 0.0,
                }
            )
    overlap = pd.DataFrame(overlap_rows)
    return {"summary": summary, "overlap": overlap}

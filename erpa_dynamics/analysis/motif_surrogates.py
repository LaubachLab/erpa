# SPDX-License-Identifier: GPL-3.0-only
# Calls the bundled LAMA search; LAMA license and provenance: see _motif_licenses.
"""Surrogate-data null for LAMA motif search.

A motif search always returns a tightest set, even in noise. Comparing that
set with randomly drawn windows therefore always looks significant. The null
used here repeats the whole search on surrogate trials that keep chosen
properties of the recording and scramble the rest. The observed search is
then compared with searches that had the same chance to find a tight set.

Typical use::

    search = surrogate_search(packed, m=6, n_dims=3, k_max=60)
    search.p_value          # is any set tighter than the surrogate searches?
    search.k_selected       # where the motif set ends; None means no motif
    search.boundary_jump    # how sharp that end is; near 1 means no clear end
    cutoff = surrogate_trial_cutoff(search, search.k_selected)
    best, medoid = best_trial_matches(search.result, search.k_selected, max_distance=cutoff)

Two surrogate types are built in. ``"phase"`` keeps each trial's frequency
content and the timing relations between channels, and scrambles waveform
shape. ``"pc_shuffle"`` keeps the average trial and its main patterns of
trial-to-trial variation, and scrambles which patterns occur together.

Note that neither surrogate enforces nonlinear channel constraints such as
``sin^2(theta) + cos^2(theta) = 1`` on paired angle channels. On redundant
sin/cos panels, tightness ratios are therefore slightly optimistic; confirm
borderline results on a non-redundant channel subset.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .movement_motifs import MovementTrials, discover_lama, pack_trials

__all__ = [
    "SurrogateSearch",
    "fixed_length_trials",
    "phase_randomized_trials",
    "pc_shuffled_trials",
    "surrogate_search",
    "surrogate_trial_cutoff",
]


@dataclass
class SurrogateSearch:
    """A motif search on the recorded trials, with the same search on surrogate trials.

    ``surrogate_search`` returns this record. A motif search always finds a
    tightest set, even in noise. Comparing the recorded search with searches
    on surrogate trials tells whether the tightest set is tighter than
    chance, and where the motif set ends.

    Attributes
    ----------
    result : LAMAResult
        Search on the recorded trials.
    null_results : list of LAMAResult
        One search per set of surrogate trials.
    curve : pandas.DataFrame
        One row per set size ``k``. ``extent_rms`` is the recorded tightness,
        where lower is tighter. ``null_median`` and ``null_min`` summarize the
        surrogate searches. ``ratio`` is recorded over surrogate median.
    statistic : float
        Smallest ``ratio`` over all set sizes from ``k_min`` up.
    null_statistics : numpy.ndarray
        The same statistic for each surrogate, measured against the others.
    p_value : float
        Share of surrogate statistics at or below the recorded one, from 0
        to 1.
    critical_ratio : float
        The ``alpha`` quantile of ``null_statistics``.
    k_upper : int or None
        Largest set size whose ratio is below ``critical_ratio``. It is an
        upper bound on the motif set, because a motif set padded with a few
        unrelated windows is still tighter than a surrogate set. None when
        the search is not significant.
    k_selected : int or None
        Set size just before the largest rise in ``ratio``, among sizes up
        to ``k_upper``. This is where adding one more trial costs the most
        tightness, the end of the motif set. None when the search is not
        significant: report no motif.
    boundary_jump : float
        Factor by which ``ratio`` rises at that step. A large factor is a
        sharp end. A factor near 1 means the set grows smoothly and the
        number of occurrences is not well defined.
    reaches_k_max : bool
        True when ``k_upper`` is the largest size searched. The motif set
        has no end within ``k_max``. Raise ``k_max``, or treat the pattern as
        present in most trials.
    method : str
        Surrogate type.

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
    >>> from erpa_dynamics.analysis.motif_surrogates import surrogate_search
    >>> search = surrogate_search(packed, m=6, n_dims=3, n_surrogates=9,
    ...                           alpha=0.1, k_max=20)
    >>> type(search).__name__, search.method
    ('SurrogateSearch', 'phase')
    >>> search.k_selected, bool(search.boundary_jump > 2)
    (12, True)
    """

    result: object
    null_results: list
    curve: pd.DataFrame
    statistic: float
    null_statistics: np.ndarray
    p_value: float
    critical_ratio: float
    k_upper: int | None
    k_selected: int | None
    boundary_jump: float
    reaches_k_max: bool
    method: str


def _complete_runs(packed, min_frames):
    """Stretches of consecutive frames within one trial where every channel is finite."""
    complete = np.isfinite(packed.raw).all(axis=0) & (packed.owner >= 0)
    edges = np.flatnonzero(np.diff(np.r_[False, complete, False]))
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_frames]


def phase_randomized_trials(packed, *, seed=0, min_frames=4):
    """Scramble the shape of each trial's signals, keeping their frequency content.

    Each stretch of complete frames is treated separately. The straight line
    from its first to its last sample is set aside, so the net change over
    the stretch is kept. The rest is rebuilt from the same frequencies with
    random phases. All channels share the same random phases, so timing
    relations between channels are kept. What is lost is the particular
    sequence of rises and falls, which is what a motif is.

    Parameters
    ----------
    packed : MovementTrials
        Trials from ``pack_trials``, ``prepare_movement_trials``, or
        ``pack_continuous_trials``.
    seed : int, optional
        Seed for the random phases. Default is 0.
    min_frames : int, optional
        Shortest stretch of complete frames to scramble. Shorter stretches
        are kept as recorded, because they are too short to contain a motif
        window. Default is 4.

    Returns
    -------
    MovementTrials
        The same trials, lengths, and missing frames, with surrogate values.

    Examples
    --------
    One trial whose speed rises and falls at 2.5 Hz.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import pack_trials
    >>> from erpa_dynamics.analysis.motif_surrogates import phase_randomized_trials
    >>> t = np.arange(16) / 25.0                               # seconds
    >>> speed = 20 + 10 * np.sin(2 * np.pi * 2.5 * t)          # cm/s
    >>> packed = pack_trials([np.vstack([speed])], [t], pd.DataFrame({"trial": [1]}),
    ...                      ("lin_speed",))
    >>> surrogate = phase_randomized_trials(packed, seed=1)
    >>> surrogate.raw.shape == packed.raw.shape
    True
    >>> bool(np.allclose(surrogate.raw[0, :16], packed.raw[0, :16]))
    False
    """
    rng = np.random.default_rng(seed)
    raw = packed.raw.copy()
    for a, b in _complete_runs(packed, min_frames):
        x = raw[:, a:b]
        n = b - a
        line = x[:, :1] + (x[:, -1:] - x[:, :1]) * np.linspace(0.0, 1.0, n)
        spectrum = np.fft.rfft(x - line, axis=1)
        phases = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, spectrum.shape[1]))
        phases[0] = 1.0
        if n % 2 == 0:
            phases[-1] = 1.0
        raw[:, a:b] = np.fft.irfft(spectrum * phases, n=n, axis=1) + line
    return replace(packed, raw=raw)


def fixed_length_trials(packed, n_frames, *, align="start"):
    """Keep the first or last ``n_frames`` frames of every trial that has them.

    The principal-component surrogate compares trials frame by frame, so
    every trial must have the same length and no missing frames. Trials that
    are shorter, or that have a missing value in the kept frames, are
    dropped.

    Parameters
    ----------
    packed : MovementTrials
        Trials of any length.
    n_frames : int
        Number of frames to keep per trial.
    align : {"start", "end"}, optional
        Count the kept frames from the start or from the end of each trial.
        Default is ``"start"``.

    Returns
    -------
    MovementTrials
        Equal-length trials. ``meta`` keeps the rows of the kept trials.

    Examples
    --------
    Three trials of 12, 8, and 15 frames. Only two are long enough for 10.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import pack_trials
    >>> from erpa_dynamics.analysis.motif_surrogates import fixed_length_trials
    >>> lengths = (12, 8, 15)
    >>> packed = pack_trials([np.ones((1, n)) for n in lengths],
    ...                      [np.arange(n) / 25.0 for n in lengths],
    ...                      pd.DataFrame({"trial": [1, 2, 3]}), ("lin_speed",))
    >>> fixed = fixed_length_trials(packed, 10)
    >>> fixed.meta["trial"].tolist(), int((fixed.owner == 0).sum())
    ([1, 3], 10)
    """
    if align not in ("start", "end"):
        raise ValueError("align must be 'start' or 'end'.")
    trials, clocks, keep = [], [], []
    for i, row in enumerate(packed.meta.itertuples()):
        start, stop = int(row.start), int(row.stop)
        if stop - start < n_frames:
            continue
        a = start if align == "start" else stop - n_frames
        values = packed.raw[:, a:a + n_frames]
        if np.isfinite(values).all():
            trials.append(values)
            clocks.append(packed.clock[a:a + n_frames])
            keep.append(i)
    if len(keep) < 2:
        raise ValueError(f"Fewer than two trials have {n_frames} complete frames.")
    meta = packed.meta.iloc[keep].drop(columns=["start", "stop"])
    fixed = pack_trials(trials, clocks, meta, packed.measures, fs=packed.fs)
    fixed.config = {**packed.config, "fixed_length": {"n_frames": int(n_frames), "align": align}}
    return fixed


def pc_shuffled_trials(packed, *, seed=0):
    """Scramble which patterns of trial-to-trial variation occur together.

    Trials are stacked frame by frame and split into principal components.
    Each component's scores are shuffled across trials, separately for each
    component. The average trial and the spread of every component are kept
    exactly. The covariance between frames and channels is kept on average.
    A trial that combined particular components in the recording no longer
    does.

    Use this surrogate to ask whether a motif is more than the typical
    movement plus its main kinds of variation.

    Parameters
    ----------
    packed : MovementTrials
        Equal-length trials with no missing frames, from
        ``fixed_length_trials``.
    seed : int, optional
        Seed for the shuffle. Default is 0.

    Returns
    -------
    MovementTrials
        The same layout with surrogate values.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import pack_trials
    >>> from erpa_dynamics.analysis.motif_surrogates import pc_shuffled_trials
    >>> rng = np.random.default_rng(0)
    >>> trials = [rng.normal(size=(2, 10)) for _ in range(30)]
    >>> packed = pack_trials(trials, [np.arange(10) / 25.0] * 30,
    ...                      pd.DataFrame({"trial": range(30)}), ("lin_speed", "head_yaw_rate"))
    >>> surrogate = pc_shuffled_trials(packed, seed=1)
    >>> real = np.stack([packed.raw[:, s:s + 10] for s in packed.meta["start"]])
    >>> fake = np.stack([surrogate.raw[:, s:s + 10] for s in surrogate.meta["start"]])
    >>> bool(np.allclose(real.mean(axis=0), fake.mean(axis=0)))   # same average trial
    True
    """
    starts = packed.meta["start"].to_numpy(dtype=int)
    lengths = (packed.meta["stop"] - packed.meta["start"]).to_numpy(dtype=int)
    if len(set(lengths)) != 1:
        raise ValueError("Trials differ in length; call fixed_length_trials first.")
    n = int(lengths[0])
    stacked = np.stack([packed.raw[:, s:s + n] for s in starts])
    if not np.isfinite(stacked).all():
        raise ValueError("Trials have missing frames; call fixed_length_trials first.")
    flat = stacked.reshape(len(starts), -1)
    mean_trial = flat.mean(axis=0)
    u, s, vt = np.linalg.svd(flat - mean_trial, full_matrices=False)
    scores = u * s
    rng = np.random.default_rng(seed)
    for j in range(scores.shape[1]):
        scores[:, j] = rng.permutation(scores[:, j])
    surrogate = (scores @ vt + mean_trial).reshape(stacked.shape)
    raw = packed.raw.copy()
    for i, start in enumerate(starts):
        raw[:, start:start + n] = surrogate[i]
    return replace(packed, raw=raw)


_BUILT_IN = {"phase": phase_randomized_trials, "pc_shuffle": pc_shuffled_trials}


def _envelope_rms(result):
    """Tightness of the best set at each size, as RMS distance, non-decreasing in k."""
    curve = result.curve.set_index("k")
    return np.sqrt(curve["extent_envelope_squared"] / (result.m * result.n_dims))


def surrogate_search(
    packed,
    m,
    n_dims,
    *,
    method: str | Callable = "phase",
    n_surrogates=20,
    k_min=4,
    alpha=0.05,
    seed=0,
    **search_settings,
):
    """Test a LAMA motif search against the same search on surrogate trials.

    The search runs once on the recorded trials and once on each set of
    surrogate trials. At every set size ``k``, the recorded tightness is
    divided by the median surrogate tightness. The test statistic is the
    smallest such ratio over all set sizes. This accounts for looking at
    many set sizes. Each surrogate gets the same statistic, measured against
    the other surrogates.

    Parameters
    ----------
    packed : MovementTrials
        The recorded trials. For ``method="pc_shuffle"``, pass the output of
        ``fixed_length_trials``.
    m : int
        Motif length, in frames.
    n_dims : int
        Number of channels in the motif.
    method : {"phase", "pc_shuffle"} or callable, optional
        Surrogate type. A function takes ``(packed, seed=...)`` and returns
        surrogate trials with the same layout. Default is ``"phase"``.
    n_surrogates : int, optional
        Number of surrogate searches. The smallest possible p-value is
        ``1 / (n_surrogates + 1)``. Run time grows with
        ``n_surrogates + 1`` searches. Default is 20.
    k_min : int, optional
        Smallest set size used in the test. Pairs and triples vary a lot
        from one search to the next. Default is 4.
    alpha : float, optional
        Significance level for ``critical_ratio`` and ``k_selected``.
        Default is 0.05.
    seed : int, optional
        Seed for the surrogates. Default is 0.
    **search_settings
        Passed to ``discover_lama``, for example ``k_max``, ``normalize``,
        ``min_window_sd``, and ``one_per_trial``.

    Returns
    -------
    SurrogateSearch
        The recorded and surrogate searches, the ratio curve, the p-value,
        and the selected set size. ``k_selected`` is None when the recorded
        search is no tighter than the surrogates. Check ``boundary_jump``
        before reporting a set size.

    Examples
    --------
    Twelve of forty trials carry the same three-channel pattern.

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
    >>> from erpa_dynamics.analysis.motif_surrogates import surrogate_search
    >>> search = surrogate_search(packed, m=6, n_dims=3, n_surrogates=9,
    ...                           alpha=0.1, k_max=20)
    >>> search.p_value, search.k_selected
    (0.1, 12)
    """
    make = _BUILT_IN.get(method, method) if isinstance(method, str) else method
    if not callable(make):
        raise ValueError(f"method must be one of {sorted(_BUILT_IN)} or a callable.")
    if n_surrogates < 2:
        raise ValueError("Use at least two surrogates; each is measured against the others.")
    if 1.0 / (n_surrogates + 1) > alpha:
        raise ValueError(
            f"{n_surrogates} surrogates cannot reach alpha={alpha}: the smallest p-value is "
            f"{1.0 / (n_surrogates + 1):.3f}. Use more surrogates or a larger alpha."
        )
    search_settings.setdefault("progress", False)

    result = discover_lama(packed, m=m, n_dims=n_dims, **search_settings)
    null_results = [
        discover_lama(make(packed, seed=seed + 1 + i), m=m, n_dims=n_dims, **search_settings)
        for i in range(n_surrogates)
    ]

    nulls = pd.DataFrame({i: _envelope_rms(r) for i, r in enumerate(null_results)})
    curve = pd.DataFrame({"extent_rms": _envelope_rms(result)}).join(nulls, how="inner")
    curve = curve[np.isfinite(curve).all(axis=1)]
    nulls = curve[nulls.columns]
    curve = pd.DataFrame(
        {
            "extent_rms": curve["extent_rms"],
            "null_median": nulls.median(axis=1),
            "null_min": nulls.min(axis=1),
        }
    )
    curve["ratio"] = curve["extent_rms"] / curve["null_median"]

    tested = curve.index >= k_min
    if not tested.any():
        raise ValueError(f"No set size from k_min={k_min} up was found in every search.")
    statistic = float(curve.loc[tested, "ratio"].min())
    null_statistics = np.array(
        [
            float((nulls.loc[tested, i] / nulls.loc[tested].drop(columns=i).median(axis=1)).min())
            for i in nulls.columns
        ]
    )
    p_value = float((1 + np.sum(null_statistics <= statistic)) / (len(null_statistics) + 1))
    critical_ratio = float(np.quantile(null_statistics, alpha))

    k_upper, k_selected, boundary_jump = None, None, np.nan
    if p_value <= alpha:
        ratio = curve.loc[tested, "ratio"]
        below = ratio.index[ratio < critical_ratio]
        k_upper = int(below.max()) if len(below) else int(ratio.idxmin())
        k_selected = k_upper
        # Steps from one set size to the next, up to the step that leaves k_upper.
        sizes = ratio.index.to_numpy()
        rises = np.diff(np.log(np.maximum(ratio.to_numpy(), 1e-12)))
        in_range = sizes[:-1] <= k_upper
        if in_range.any():
            step = int(np.argmax(np.where(in_range, rises, -np.inf)))
            k_selected = int(sizes[step])
            boundary_jump = float(np.exp(rises[step]))

    return SurrogateSearch(
        result=result,
        null_results=null_results,
        curve=curve,
        statistic=statistic,
        null_statistics=null_statistics,
        p_value=p_value,
        critical_ratio=critical_ratio,
        k_upper=k_upper,
        k_selected=k_selected,
        boundary_jump=boundary_jump,
        reaches_k_max=bool(k_upper is not None and k_upper == int(curve.index.max())),
        method=method if isinstance(method, str) else getattr(method, "__name__", "custom"),
    )


def surrogate_trial_cutoff(search, k, *, quantile=0.05):
    """Set the match cutoff for single trials from surrogate trials.

    A trial matches a motif when its best window is close to the motif's
    medoid. The cutoff must therefore come from best-window distances, one
    per trial. Every surrogate trial is scored against the recorded medoid,
    and the cutoff is a low quantile of those best distances. About
    ``quantile`` of trials without the motif then match by chance.

    Longer trials have more windows and match by chance a little more often
    than short ones. Include the number of usable windows as a covariate
    when testing whether matches are more common in one kind of trial.

    Parameters
    ----------
    search : SurrogateSearch
        Output of ``surrogate_search``.
    k : int
        Set size of the motif, a key of ``search.result.candidates``.
    quantile : float, optional
        Share of motif-free trials allowed to match by chance, from 0 to 1.
        Default is 0.05.

    Returns
    -------
    float
        The cutoff, in normalized distance units. Pass it as
        ``max_distance`` to ``best_trial_matches``.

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
    >>> from erpa_dynamics.analysis import best_trial_matches
    >>> from erpa_dynamics.analysis.motif_surrogates import surrogate_search, surrogate_trial_cutoff
    >>> search = surrogate_search(packed, m=6, n_dims=3, n_surrogates=9,
    ...                           alpha=0.1, k_max=20)
    >>> cutoff = surrogate_trial_cutoff(search, 12)
    >>> best, medoid = best_trial_matches(search.result, 12, max_distance=cutoff)
    >>> planted = np.arange(40) % 10 < 3
    >>> int(best["match"][planted].sum()), int(best["match"][~planted].sum()) <= 3
    (12, True)
    """
    from .motif_metrics import _dist_to_query, _medoid_stats, _normalized_windows

    result = search.result
    starts = np.asarray(result.candidates[k], dtype=int)
    dims = np.asarray(result.dimensions[k], dtype=int)
    members = _normalized_windows(result, dims, starts)
    medoid, _, _ = _medoid_stats(members, result.distance_metric)
    query = members[:, medoid, :]

    best_per_trial = []
    for null in search.null_results:
        positions = np.flatnonzero(null.eligible_by_dim[dims].all(axis=0))
        if not len(positions):
            continue
        windows = _normalized_windows(null, dims, positions)
        distances = pd.Series(_dist_to_query(windows, query, result.distance_metric))
        best_per_trial.append(distances.groupby(null.packed.owner[positions]).min().to_numpy())
    if not best_per_trial:
        raise ValueError("No surrogate trial has an eligible window in the motif's channels.")
    return float(np.quantile(np.concatenate(best_per_trial), quantile))

"""Trial-aware ERPA adapter for the bundled, pinned LAMA search core.

GPL-3.0; see _motif_licenses/LICENSE and upstream_provenance.json there.
This module contains the search only. Inputs are MovementTrials from
movement_motifs.prepare_movement_trials or movement_motifs.pack_trials. Both
signed references, chosen_axis and chosen_port, reach the search unchanged.
Native samples only; no interpolation, smoothing, or time warping.
NaNs remain in the packed display array. Only explicitly eligible windows enter
neighbor selection. The upstream run_LAMA performs motif-set search.
"""

from erpa.colors import OKABE_ITO, OKABE_ITO_COLORS
from erpa import _validate as check
from erpa._identity import ANIMAL_COLUMNS, SESSION_COLUMNS

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from numba import njit, prange, get_num_threads, set_num_threads
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

from ._lama_upstream import run_LAMA, find_elbow_points
from .movement_motifs import MovementTrials
from ._lama_upstream import UPSTREAM_COMMIT  # noqa: F401  movement_motifs reads backend.UPSTREAM_COMMIT


@dataclass
class LAMAResult:
    packed: MovementTrials
    m: int
    n_dims: int
    normalize: bool
    min_window_sd: float
    one_per_trial: bool
    stride: int
    scaled: np.ndarray
    preprocessing: np.ndarray
    complete: np.ndarray
    eligible_by_dim: np.ndarray
    curve: pd.DataFrame
    candidates: dict
    dimensions: dict
    elbows: np.ndarray
    method: str = "LAMA"
    distance_metric: str = "rms"


@njit(cache=True)
def _window_distance(a, b, i, j, preprocessing):
    """Squared distance, with invalid/flat dimensions screened before comparison."""
    if preprocessing[1, i] <= 0 or preprocessing[1, j] <= 0:
        return np.inf
    value = 0.0
    for t in range(len(a)):
        delta = (a[t] - preprocessing[0, i]) / preprocessing[1, i] - (
            b[t] - preprocessing[0, j]
        ) / preprocessing[1, j]
        value += delta * delta
    return value


@njit(cache=True, parallel=True)
def _neighbors(
    distances, positions, owners, query_indices, k, m, one_per_trial, n_trials
):
    """Constrain neighbor selection itself; self is always the first member."""
    out = np.full((len(query_indices), k), -1, np.int32)
    values = np.full((len(query_indices), k), np.inf)
    for r in prange(len(query_indices)):
        q = query_indices[r]
        if not np.isfinite(distances[r, q]):
            continue
        out[r, 0], values[r, 0] = positions[q], 0.0
        if one_per_trial:
            best = np.full(n_trials, np.inf)
            best_pos = np.full(n_trials, -1, np.int32)
            for j in range(len(positions)):
                trial = owners[j]
                if trial != owners[q] and distances[r, j] < best[trial]:
                    best[trial], best_pos[trial] = distances[r, j], positions[j]
            for rank in range(1, k):
                trial = np.argmin(best)
                if not np.isfinite(best[trial]):
                    break
                out[r, rank], values[r, rank] = best_pos[trial], best[trial]
                best[trial] = np.inf
        else:
            work = distances[r].copy()
            for j in range(len(positions)):
                if owners[j] == owners[q] and abs(positions[j] - positions[q]) < m:
                    work[j] = np.inf
            for rank in range(1, k):
                j = np.argmin(work)
                if not np.isfinite(work[j]):
                    break
                out[r, rank], values[r, rank] = positions[j], work[j]
                for z in range(len(positions)):
                    if owners[z] == owners[j] and abs(positions[z] - positions[j]) < m:
                        work[z] = np.inf
    return out, values


def _prepare_windows(packed, m, normalize, min_window_sd, stride):
    m = check.integer(m, "m", minimum=3)
    stride = check.integer(stride, "stride")
    min_window_sd = check.nonnegative(min_window_sd, "min_window_sd")
    normalize = check.boolean(normalize, "normalize")
    raw, owner = packed.raw, packed.owner
    d, length = raw.shape
    if m > length:
        raise ValueError("M must be an integer >=3 within the packed series length.")
    shared = np.isfinite(raw).all(axis=0) & (owner >= 0)
    if shared.sum() < m:
        raise ValueError("Too few complete frames across the selected measures.")
    means = raw[:, shared].mean(axis=1)
    sds = raw[:, shared].std(axis=1)
    if not np.isfinite(sds).all() or (sds <= 1e-12).any():
        bad = [
            packed.measures[i]
            for i in np.flatnonzero(~np.isfinite(sds) | (sds <= 1e-12))
        ]
        raise ValueError(
            f"Channels with no usable variation: {bad}. Remove them from the panel."
        )
    scaled = (raw - means[:, None]) / sds[:, None]
    n = length - m + 1
    ow = sliding_window_view(owner, m)
    complete = sliding_window_view(shared, m).all(axis=1)
    complete &= (ow[:, 0] >= 0) & (ow == ow[:, :1]).all(axis=1)
    # Optional stride screens start positions only; it never downsamples signals.
    sampled = np.zeros(n, bool)
    for row in packed.meta.itertuples():
        sampled[
            int(row.start) : max(int(row.start), int(row.stop) - m + 1) : stride
        ] = True
    complete &= sampled
    positions = np.flatnonzero(complete)
    if len(positions) < 2:
        raise ValueError("Fewer than two complete within-trial windows for this M.")
    # No cumulative sums or FFTs operate on the NaN-bearing array.
    finite = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)
    windows = sliding_window_view(finite, m, axis=1)[:, positions, :].copy()
    local_mean, local_sd = windows.mean(axis=2), windows.std(axis=2)
    varied = local_sd > max(float(min_window_sd), 1e-8)
    eligible = np.zeros((d, n), bool)
    eligible[:, positions] = varied
    prep = np.zeros((d, 2, n), float)
    if normalize:
        prep[:, 0, positions] = local_mean
        prep[:, 1, positions] = np.where(varied, local_sd, 0.0)
        windows = (windows - local_mean[:, :, None]) / np.where(varied, local_sd, 1)[
            :, :, None
        ]
    else:
        prep[:, 1, positions] = varied.astype(float)
    return finite, prep, complete, eligible, positions, np.ascontiguousarray(windows)


def discover_lama(
    packed,
    m=5,
    n_dims=2,
    k_max=30,
    normalize=True,
    min_window_sd=0.02,
    one_per_trial=True,
    block_size=256,
    stride=1,
    max_windows=20000,
    n_jobs=4,
    progress=True,
):
    """Run the LAMA search with valid, trial-constrained neighbors.

    Subdimensional runs order neighbors per channel as upstream LAMA does.
    All-channel runs order by the sum of channel squared distances. Distances
    are calculated in blocks; no full windows x windows matrix is retained.
    Search remains the upstream heuristic, with the additional trial constraint.
    """
    m = check.integer(m, "m", minimum=3)
    n_dims = check.integer(n_dims, "n_dims")
    k_max = check.integer(k_max, "k_max", minimum=2)
    block_size = check.integer(block_size, "block_size")
    stride = check.integer(stride, "stride")
    max_windows = check.integer(max_windows, "max_windows")
    n_jobs = check.integer(n_jobs, "n_jobs")
    min_window_sd = check.nonnegative(min_window_sd, "min_window_sd")
    normalize = check.boolean(normalize, "normalize")
    one_per_trial = check.boolean(one_per_trial, "one_per_trial")
    progress = check.boolean(progress, "progress")
    d = len(packed.measures)
    if n_dims > d:
        raise ValueError("n_dims must not exceed the number of packed measures.")
    finite, prep, complete, eligible, pos, windows = _prepare_windows(
        packed, m, normalize, min_window_sd, stride
    )
    n, nv = len(complete), len(pos)
    if nv > max_windows:
        raise ValueError(
            f"{nv:,} candidate windows exceeds MAX_WINDOWS={max_windows:,}. "
            "Use fewer sessions, increase START_STRIDE, or explicitly raise the limit; work is quadratic."
        )
    all_dims = n_dims == d
    available = eligible.all(axis=0) if all_dims else eligible.any(axis=0)
    n_eligible_trials = len(np.unique(packed.owner[:n][available]))
    limit = n_eligible_trials if one_per_trial else int(available.sum())
    k_max = min(int(k_max), limit)
    if k_max < 2:
        raise ValueError(
            "Fewer than two eligible trials/windows after the variation screen."
        )
    knns = np.full((d, n, k_max), -1, np.int32)
    knn_distances = np.full((d, n, k_max), np.inf)
    own = packed.owner[pos]
    norm2 = np.sum(windows**2, axis=2)
    old_threads = get_num_threads()
    set_num_threads(min(n_jobs, old_threads))
    try:
        channels = [None] if all_dims else list(range(d))
        total = len(channels) * int(np.ceil(nv / block_size))
        with tqdm(
            total=total, desc="LAMA neighbors", disable=not progress
        ) as bar, threadpool_limits(limits=n_jobs):
            for channel in channels:
                selected = range(d) if channel is None else [channel]
                valid = (
                    eligible[:, pos].all(axis=0)
                    if channel is None
                    else eligible[channel, pos]
                )
                dest = 0 if channel is None else channel
                for begin in range(0, nv, block_size):
                    end = min(begin + block_size, nv)
                    dist = np.zeros((end - begin, nv), float)
                    for j in selected:
                        dist += (
                            norm2[j, begin:end, None]
                            + norm2[j, None, :]
                            - 2 * windows[j, begin:end] @ windows[j].T
                        )
                    np.maximum(dist, 0, out=dist)
                    dist[:, ~valid] = np.inf
                    dist[~valid[begin:end], :] = np.inf
                    query = np.arange(begin, end, dtype=np.int32)
                    neighbors, distances = _neighbors(
                        dist, pos, own, query, k_max, m, one_per_trial, len(packed.meta)
                    )
                    knns[dest, pos[begin:end]] = neighbors
                    knn_distances[dest, pos[begin:end]] = distances
                    bar.update(1)
        candidates, dimensions, rows = {}, {}, []
        dummy_D = np.empty((1, 1, 1), float)  # unused by upstream's raw-extent path
        for k in tqdm(
            range(2, k_max + 1), desc="LAMA motif sets", disable=not progress
        ):
            if all_dims:
                dim_index = np.tile(np.arange(d, dtype=np.int32), (n, 1))
            else:
                dim_index = np.argsort(
                    knn_distances[:, :, k - 1], axis=0, kind="stable"
                )[:n_dims].T.astype(np.int32)
            candidate, extent, dims = run_LAMA(
                finite,
                m,
                k,
                dummy_D,
                knns,
                dim_index,
                distance_single=_window_distance,
                preprocessing=prep,
                use_D_full=False,
            )
            if candidate is None or not np.isfinite(extent):
                rows.append(
                    dict(
                        k=k,
                        extent_squared=np.inf,
                        extent_rms=np.inf,
                        n_trials=0,
                        eligible_trials=0,
                        coverage=np.nan,
                        channels="",
                    )
                )
                continue
            candidate, dims = np.asarray(candidate, int), np.asarray(dims, int)
            assert complete[candidate].all()
            assert eligible[dims[:, None], candidate].all()
            if one_per_trial:
                assert len(np.unique(packed.owner[candidate])) == k
            candidates[k], dimensions[k] = candidate, dims
            possible = eligible[dims].all(axis=0)
            denom = len(np.unique(packed.owner[:n][possible]))
            count = len(np.unique(packed.owner[candidate]))
            rows.append(
                dict(
                    k=k,
                    extent_squared=float(extent),
                    extent_rms=np.sqrt(extent / (m * n_dims)),
                    n_trials=count,
                    eligible_trials=denom,
                    coverage=count / denom,
                    channels=", ".join(packed.measures[j] for j in dims),
                )
            )
    finally:
        set_num_threads(old_threads)
    curve = pd.DataFrame(rows)
    if not candidates:
        raise ValueError(
            "LAMA found no finite motif set; inspect variation, channel count, and trial counts."
        )
    # Upstream elbow convention uses a monotone envelope. Preserve raw extents
    # separately so a curve correction never changes a returned set's score.
    envelope = np.full(k_max + 1, np.inf)
    envelope[2:] = curve.extent_squared
    envelope = np.minimum.accumulate(envelope[::-1])[::-1]
    elbow_candidates = find_elbow_points(envelope)
    elbows = np.array([k for k in elbow_candidates if k in candidates], dtype=int)
    curve["extent_envelope_squared"] = envelope[2:]
    curve["elbow"] = curve.k.isin(elbows)
    return LAMAResult(
        packed,
        m,
        n_dims,
        normalize,
        min_window_sd,
        one_per_trial,
        stride,
        finite,
        prep,
        complete,
        eligible,
        curve,
        candidates,
        dimensions,
        elbows,
    )


def motif_members(result, k):
    """Occurrence table for the selected discovered set (one row per occurrence)."""
    if k not in result.candidates:
        raise ValueError(f"Choose a finite K from {sorted(result.candidates)}.")
    packed, starts = result.packed, result.candidates[k]
    rows = []
    for start in starts:
        row = packed.meta.iloc[int(packed.owner[start])].to_dict()
        row.update(
            k=k,
            packed_start=int(start),
            start_s=float(packed.clock[start]),
            end_s=float(packed.clock[start + result.m - 1]),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def best_trial_matches(result, k, max_distance=0.60, *, null_quantile=0.05):
    """Match the discovered set's medoid to each trial, in its fixed subspace.

    Distance = sqrt(sum of squared channel distances / (M * selected channels)).
    Pass ``max_distance="auto"`` (or ``None``) to calibrate the cutoff at
    ``null_quantile`` of the eligible non-member distance distribution instead
    of a fixed threshold.
    """
    auto_cutoff = max_distance is None or max_distance == "auto"
    if not auto_cutoff:
        max_distance = check.nonnegative(max_distance, "max_distance")
    if k not in result.candidates:
        raise ValueError(f"Choose a finite K from {sorted(result.candidates)}.")
    starts, dims = result.candidates[k], result.dimensions[k]
    m, packed, prep = result.m, result.packed, result.preprocessing

    def get_windows(positions):
        w = sliding_window_view(result.scaled, m, axis=1)[dims][:, positions, :]
        return (w - prep[dims, 0][:, positions, None]) / prep[dims, 1][
            :, positions, None
        ]

    member_windows = get_windows(starts)
    pairwise = np.sqrt(
        np.mean(
            (member_windows[:, :, None, :] - member_windows[:, None, :, :]) ** 2,
            axis=(0, 3),
        )
    )
    if result.distance_metric == "mean_channel_rms":
        delta = member_windows[:, :, None, :] - member_windows[:, None, :, :]
        pairwise = np.sqrt(np.mean(delta**2, axis=3)).mean(axis=0)
    medoid = int(starts[np.argmin(pairwise.sum(axis=1))])
    query = get_windows(np.array([medoid]))[:, 0, :]
    eligible = result.eligible_by_dim[dims].all(axis=0)
    positions = np.flatnonzero(eligible)
    distance = np.full(len(eligible), np.inf)
    w = get_windows(positions)
    channel_mse = np.mean((w - query[:, None, :]) ** 2, axis=2)
    if result.distance_metric == "mean_channel_rms":
        distance[positions] = np.sqrt(channel_mse).mean(axis=0)
    else:
        distance[positions] = np.sqrt(channel_mse.mean(axis=0))
    member_trials = set(packed.owner[starts].tolist())
    if auto_cutoff:
        nm_pos = positions[~np.isin(packed.owner[positions], list(member_trials))]
        ref_d = distance[nm_pos] if len(nm_pos) >= 10 else distance[positions]
        max_distance = float(np.quantile(ref_d[np.isfinite(ref_d)], null_quantile))
    rows = []
    for i, row in packed.meta.iterrows():
        trial_pos = np.arange(
            int(row.start), max(int(row.start), int(row.stop) - m + 1)
        )
        trial_pos = trial_pos[eligible[trial_pos]]
        item = row.to_dict()
        item.update(
            k=k,
            is_discovery_trial=i in member_trials,
            is_medoid_trial=i == packed.owner[medoid],
            eligible_windows=len(trial_pos),
            match=False,
            best_start=-1,
            distance=np.nan,
            start_s=np.nan,
            end_s=np.nan,
            motif_samples=m,
            motif_nominal_s=m / packed.fs,
            motif_span_s=(m - 1) / packed.fs,
            max_distance=max_distance,
            channels=", ".join(packed.measures[j] for j in dims),
        )
        if len(trial_pos):
            p = int(trial_pos[np.argmin(distance[trial_pos])])
            item.update(
                best_start=p,
                distance=float(distance[p]),
                match=bool(distance[p] <= max_distance),
                start_s=float(packed.clock[p]),
                end_s=float(packed.clock[p + m - 1]),
            )
        rows.append(item)
    return pd.DataFrame(rows), medoid


def summarize_matches(best, group_by=("animal_id",), exclude_discovery=True):
    """Descriptive trial coverage; denominators require an eligible window."""
    frame = (
        best.loc[~best.is_discovery_trial].copy() if exclude_discovery else best.copy()
    )
    for col in group_by:
        if col not in frame:
            raise ValueError(
                f"Missing {col}. Join the scalar metadata before grouping."
            )
    frame["eligible_trial"] = frame.eligible_windows > 0
    result = frame.groupby(list(group_by), dropna=False, observed=True).agg(
        trials=("match", "size"),
        eligible_trials=("eligible_trial", "sum"),
        eligible_windows=("eligible_windows", "sum"),
        matched_trials=("match", "sum"),
    )
    result["matched_fraction"] = result.matched_trials / result.eligible_trials.replace(
        0, np.nan
    )
    return result


def _motif_medoid(result, k):
    """The same native-metric medoid calculation used by best_trial_matches."""
    if k not in result.candidates:
        raise ValueError(f"Choose a motif key from {sorted(result.candidates)}.")
    starts, dims = result.candidates[k], result.dimensions[k]
    m, prep = result.m, result.preprocessing
    w = sliding_window_view(result.scaled, m, axis=1)[dims][:, starts, :]
    w = (w - prep[dims, 0][:, starts, None]) / prep[dims, 1][:, starts, None]
    delta = w[:, :, None, :] - w[:, None, :, :]
    if result.distance_metric == "mean_channel_rms":
        pairwise = np.sqrt(np.mean(delta**2, axis=3)).mean(axis=0)
    else:
        pairwise = np.sqrt(np.mean(delta**2, axis=(0, 3)))
    return int(starts[np.argmin(pairwise.sum(axis=1))]), pairwise


def _display_panel(result, signals, labels, units):
    """Resolve display arrays without changing search channels or eligibility."""
    from collections.abc import Mapping

    packed = result.packed
    base = tuple(packed.measures)
    names = (
        base
        if signals is None
        else ((signals,) if isinstance(signals, str) else tuple(signals))
    )
    if not names or len(set(names)) != len(names):
        raise ValueError("Choose at least one distinct display signal.")
    context = getattr(packed, "context", {})
    arrays = {}
    for name in names:
        if name in base:
            arrays[name] = packed.raw[base.index(name)]
        elif name in context:
            arrays[name] = context[name]
        else:
            raise ValueError(
                f"{name!r} was not loaded. Set context_signals before loading it for display."
            )

    def resolve(spec, default):
        if spec is None:
            return {name: default(name) for name in names}
        if isinstance(spec, Mapping):
            return {name: spec.get(name, default(name)) for name in names}
        spec = list(spec)
        if len(spec) == len(base):
            lookup = dict(zip(base, spec))
        elif len(spec) == len(names):
            lookup = dict(zip(names, spec))
        else:
            raise ValueError(
                "Labels/units must be a name mapping or match the panel length."
            )
        return {name: lookup.get(name, default(name)) for name in names}

    return (
        names,
        arrays,
        resolve(labels, lambda name: name),
        resolve(units, lambda name: "raw units"),
    )


def plot_motif(
    result, k, labels=None, units=None, max_members=12, *, signals=None, figsize=None
):
    """Overlay discovery occurrences on analysis and raw scales; include medoid.

    signals and max_members affect display only. Context channels are never
    search dimensions. Figure axes use a two-column arrangement.
    """
    import matplotlib.pyplot as plt

    names, arrays, labels, units = _display_panel(result, signals, labels, units)
    medoid, _ = _motif_medoid(result, k)
    starts = result.candidates[k]
    if max_members is not None:
        max_members = check.integer(max_members, "max_members")
    shown = list(starts[:max_members])
    if medoid not in shown:
        shown[-1] = medoid
    fig, axes = plt.subplots(
        len(names),
        2,
        figsize=figsize or (11, 2.5 * len(names) + 0.6),
        squeeze=False,
        constrained_layout=True,
    )
    t = np.arange(result.m) / result.packed.fs
    for row, name in enumerate(names):
        j = (
            result.packed.measures.index(name)
            if name in result.packed.measures
            else None
        )
        selected = j is not None and j in result.dimensions[k]
        for color_index, start in enumerate([s for s in shown if s != medoid] + [medoid]):
            y = arrays[name][int(start) : int(start) + result.m]
            if not np.isfinite(y).all():
                continue
            if result.normalize:
                z = (
                    (y - y.mean()) / y.std()
                    if y.std() > 1e-12
                    else np.full_like(y, np.nan)
                )
            elif j is not None:
                z = result.scaled[j, int(start) : int(start) + result.m]
            else:
                z = y  # Optional context has no search scaling.
            options = dict(
                color=OKABE_ITO_COLORS[color_index % len(OKABE_ITO_COLORS)],
                linewidth=2.4 if start == medoid else 0.9,
                alpha=1 if start == medoid else 0.4,
                label="Medoid" if start == medoid else None,
            )
            axes[row, 0].plot(t, z, **options)
            axes[row, 1].plot(t, y, **options)
        role = "selected" if selected else "context"
        scale = (
            "Window SD"
            if result.normalize
            else ("Pooled SD" if j is not None else units[name])
        )
        axes[row, 0].set(title=f"{labels[name]} ({role})", ylabel=scale)
        axes[row, 1].set(title=f"{labels[name]}: raw amplitude", ylabel=units[name])
    for ax in axes[-1]:
        ax.set_xlabel("Time from motif start (s)")
    axes[0, 1].legend(frameon=False, fontsize=9)
    fig.suptitle(
        f"{result.method} | key {k} | M={result.m} | showing {len(shown)}/{len(starts)} occurrences"
    )
    return fig


def plot_trial_match(
    result, best, trial_row=0, labels=None, units=None, *, signals=None, figsize=None
):
    """Show one row's best window in its complete prepared epoch.

    Single-channel and multi-channel figures use the same layout. The title is
    inside the figure, an absent session produces no leading comma, and the
    bottom axis keeps its time label. A failed match can still be inspected.
    """
    import matplotlib.pyplot as plt

    trial_row = check.integer(trial_row, "trial_row", minimum=0)
    if trial_row >= len(best):
        raise IndexError(f"trial_row must be smaller than {len(best)}.")
    hit, packed = best.iloc[trial_row], result.packed
    names, arrays, labels, units = _display_panel(result, signals, labels, units)
    start, stop = int(hit.start), int(hit.stop)
    if not 0 <= start < stop <= packed.raw.shape[1] or packed.owner[start] < 0:
        raise ValueError("The match row does not identify a valid prepared trial.")
    meta = packed.meta.iloc[int(packed.owner[start])]
    if int(meta.start) != start or int(meta.stop) != stop:
        raise ValueError("The match row belongs to a different packed dataset.")
    for name in (
        *ANIMAL_COLUMNS[::-1],  # prefer animal_id, then animal
        *SESSION_COLUMNS[::-1],
        "trial",
        "trial_uid",
        "idx",
    ):
        if (
            name in meta
            and name in hit
            and not (pd.isna(meta[name]) and pd.isna(hit[name]))
        ):
            if str(meta[name]) != str(hit[name]):
                raise ValueError(f"Match-table identity mismatch: {name}.")
    fig, axes = plt.subplots(
        len(names),
        1,
        figsize=figsize or (9, 2.25 * len(names) + 1.05),
        squeeze=False,
        constrained_layout=True,
    )
    eligible = int(hit.get("eligible_windows", 0)) > 0
    matched = bool(hit.get("match", False))
    label = "Best window (match)" if matched else "Best window (above cutoff)"
    clock = packed.clock[start:stop]
    left = min(0.0, float(clock[0]))
    right = float(hit.get("decision_duration_s", clock[-1]))
    if not np.isfinite(right) or right <= left:
        right = float(clock[-1])
    for name, ax in zip(names, axes[:, 0]):
        ax.plot(clock, arrays[name][start:stop], ".-", color=OKABE_ITO["blue"], markersize=3)
        if eligible and hit.best_start >= 0:
            ax.axvspan(float(hit.start_s), float(hit.end_s), color=OKABE_ITO["blue"], alpha=0.18, label=label)
        if np.isfinite(hit.get("center_exit_s", np.nan)):
            ax.axvline(float(hit.center_exit_s), color=OKABE_ITO["vermilion"], linestyle=":", label="Center exit")
        ax.set(title=labels[name], ylabel=units[name], xlim=(left, right))
    handles, legends = axes[0, 0].get_legend_handles_labels()
    if handles:
        axes[0, 0].legend(handles, legends, fontsize=8, frameon=True)
    axes[-1, 0].set_xlabel("Time from center entry (s)")
    identity = []
    for options in (ANIMAL_COLUMNS[::-1], SESSION_COLUMNS[::-1]):  # prefer the _id names
        value = next(
            (
                hit[name]
                for name in options
                if name in hit and pd.notna(hit[name]) and str(hit[name])
            ),
            None,
        )
        if value is not None:
            identity.append(str(value))
    trial = next(
        (
            hit[name]
            for name in ("trial", "trial_uid", "idx")
            if name in hit and pd.notna(hit[name])
        ),
        trial_row,
    )
    identity.append(f"Trial {trial}")
    identity.append(f"{result.method} | key {hit.get('k', '?')}")
    status = (
        (
            f"{'Match' if matched else 'Above cutoff'}: distance={float(hit.distance):.3g}, "
            f"cutoff={float(hit.get('max_distance', np.nan)):.3g}"
        )
        if eligible
        else "No eligible window"
    )
    fig.suptitle(" | ".join(identity) + "\n" + status, fontsize=11)
    return fig



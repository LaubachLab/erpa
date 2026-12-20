"""Decision-path geometry, axis dynamics, and phase-split metrics.

Paths are raw, unsmoothed task-frame centroid trajectories with columns
``[choice_axis, cross_track]`` over ``center_entry -> choice_entry`` in
projected center-to-chosen port-spacing units. Non-adjacent frames are never
stitched across NaN gaps.

References
----------
.. [1] Batschelet, E. (1981). Circular Statistics in Biology. Academic Press.
.. [2] Benhamou, S. (2004). How to reliably estimate the tortuosity of an
   animal's path: straightness, sinuosity, or fractal dimension? Journal of
   Theoretical Biology, 229(2), 209-220. doi:10.1016/j.jtbi.2004.03.016
.. [3] McLean, D. J., & Skowron Volponi, M. A. (2018). trajr: An R package
   for characterisation of animal trajectories. Ethology, 124(6), 440-448.
   doi:10.1111/eth.12739
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import circstd, skew, wilcoxon

from erpa import _validate as check

DEFAULT_MIN_SPEED = 0.375  # port spacings / s (~1.5 cm/s at 4 cm spacing)
DEFAULT_SLOW_SPEED = 1.0  # port spacings / s
DEFAULT_REDISC_STEP = 0.15  # port spacings
DEFAULT_CENTER_LEAVE_THRESHOLD = 0.25  # port spacings along choice axis

GEOMETRY_METRICS = (
    "decision_path_len",
    "decision_excess_path_len",
    "straightness",
    "sinuosity",
    "chord_bow_signed",
    "mean_sin_turn_rd",
    "pathdir_std_filt",
)

AXIS_METRICS = (
    "choice_t50",
    "choice_skew",
    "choice_oversamp_eta_norm",
    "xtrack_mean_crossings",
)

OPERATIONAL_METRICS = (
    "pre_leave_time_s",
    "slow_frac",
    "post_straight",
    "active_unchosen",
    "neg_dx",
)

SCALAR_METRICS = (*GEOMETRY_METRICS, *AXIS_METRICS, *OPERATIONAL_METRICS)
AVAILABLE_METRICS = SCALAR_METRICS
PATH_SCALAR_COLUMNS = SCALAR_METRICS

METRIC_LABELS = {
    "decision_path_len": "Decision path length",
    "decision_excess_path_len": "Excess path length",
    "straightness": "Straightness (D/L)",
    "sinuosity": "Sinuosity (Benhamou 2004)",
    "chord_bow_signed": "Signed chord bow",
    "mean_sin_turn_rd": "Mean sine turn (rediscretized)",
    "pathdir_std_filt": "Filtered path-direction SD",
    "choice_t50": "Normalized half-progress time",
    "choice_skew": "Choice-axis skewness",
    "choice_oversamp_eta_norm": "Choice-axis monotonicity (eta)",
    "xtrack_mean_crossings": "Cross-track mean crossings",
    "pre_leave_time_s": "Pre-leave center time",
    "slow_frac": "Slow-step fraction",
    "post_straight": "Post-leave straightness",
    "active_unchosen": "Active unchosen excursion",
    "neg_dx": "Choice-axis backtracking",
}

_UNITS = {
    "decision_path_len": "port spacings",
    "decision_excess_path_len": "port spacings",
    "straightness": "dimensionless",
    "sinuosity": "port spacings^-0.5",
    "chord_bow_signed": "port spacings",
    "mean_sin_turn_rd": "dimensionless",
    "pathdir_std_filt": "rad",
    "choice_t50": "fraction of window",
    "choice_skew": "dimensionless",
    "choice_oversamp_eta_norm": "dimensionless",
    "xtrack_mean_crossings": "count",
    "pre_leave_time_s": "s",
    "slow_frac": "proportion of steps",
    "post_straight": "dimensionless",
    "active_unchosen": "port spacings",
    "neg_dx": "port spacings",
}

_SOURCES = {
    "decision_path_len": "2D centroid path",
    "decision_excess_path_len": "2D centroid path",
    "straightness": "2D centroid path",
    "sinuosity": "rediscretized 2D centroid path",
    "chord_bow_signed": "2D centroid path",
    "mean_sin_turn_rd": "rediscretized 2D centroid path",
    "pathdir_std_filt": "speed-filtered step directions",
    "choice_t50": "choice-axis position",
    "choice_skew": "choice-axis position",
    "choice_oversamp_eta_norm": "choice-axis position",
    "xtrack_mean_crossings": "cross-track position",
    "pre_leave_time_s": "choice-axis position",
    "slow_frac": "2D step speeds",
    "post_straight": "post-leave 2D centroid path",
    "active_unchosen": "choice-axis position",
    "neg_dx": "choice-axis steps",
}

_DESCRIPTIONS = {
    "decision_path_len": "Unsmoothed summed step length L over the decision window.",
    "decision_excess_path_len": "L - D, where D is the start-to-end chord length.",
    "straightness": "Start-to-end chord over path length (D / L; Batschelet 1981; Benhamou 2004; trajr).",
    "sinuosity": "Benhamou (2004) sinuosity on constant-step rediscretized path (redisc_step=0.15; trajr).",
    "chord_bow_signed": "Max signed perpendicular distance from start-to-end chord (+ toward port wall, - into arena).",
    "mean_sin_turn_rd": "Mean sine of turning angles on the constant-step rediscretized path.",
    "pathdir_std_filt": "Circular SD of step directions faster than min_speed (port spacings/s).",
    "choice_t50": "Normalized elapsed time to first 50% of net choice-axis progress.",
    "choice_skew": "Fisher-Pearson skewness g1 (bias=True) of choice-axis position.",
    "choice_oversamp_eta_norm": "Monotonicity index span(u) / sum(|du|); 1 for strictly monotone paths.",
    "xtrack_mean_crossings": "Number of crossings of the trial mean cross-track position.",
    "pre_leave_time_s": "Elapsed time before first crossing choice_axis >= center_leave_threshold.",
    "slow_frac": "Fraction of valid steps slower than slow_speed (port spacings/s).",
    "post_straight": "Straightness (D / L) after first leaving the center zone.",
    "active_unchosen": "Maximum excursion below start toward the unchosen port: max(0, u_0 - min(u)).",
    "neg_dx": "Total choice-axis backtracking: sum(max(-du, 0)) over adjacent finite frames.",
}


def metric_catalog() -> pd.DataFrame:
    """List the 16 standard path-shape measures with their units and sources.

    Path positions are in port spacings, where one port spacing is the
    distance from the center port to the chosen port.

    Returns
    -------
    pandas.DataFrame
        One row per measure. ``metric`` is the column name. ``label`` is a
        short title for plots. ``unit`` is port spacings, seconds, radians,
        a count, a fraction, or no unit. ``source`` names the method.
        ``scalar_default`` marks measures added to the trial table by
        default. ``description`` explains the measure.

    Examples
    --------
    >>> from erpa.trajectory_analysis import metric_catalog
    >>> catalog = metric_catalog()
    >>> len(catalog)
    16
    >>> catalog.set_index("metric").loc[["straightness", "pre_leave_time_s"], "unit"].tolist()
    ['dimensionless', 's']
    """
    return pd.DataFrame(
        [
            dict(
                metric=m,
                label=METRIC_LABELS[m],
                unit=_UNITS[m],
                source=_SOURCES[m],
                scalar_default=True,
                description=_DESCRIPTIONS[m],
            )
            for m in AVAILABLE_METRICS
        ]
    )


def _resolve_metrics(metrics=None) -> tuple[str, ...]:
    if metrics is None:
        names = list(SCALAR_METRICS)
    elif isinstance(metrics, str):
        names = list(AVAILABLE_METRICS if metrics in ("all", "scalar") else (metrics,))
    else:
        names = list(metrics)
    if len(names) != len(set(names)) or set(names) - set(AVAILABLE_METRICS):
        raise ValueError(f"Choose unique metrics from {AVAILABLE_METRICS}.")
    return tuple(names)


def _finite_spans(ok: np.ndarray):
    edges = np.flatnonzero(np.diff(np.r_[False, ok, False]))
    return list(zip(edges[::2], edges[1::2]))


def _frames_per_block(fps: float, resample_hz: float | None) -> int:
    """Number of native frames averaged into one sample of the common time base."""
    if resample_hz is None:
        return 1
    if not (np.isfinite(resample_hz) and resample_hz > 0):
        raise ValueError(f"resample_hz must be positive and finite, got {resample_hz!r}.")
    return max(1, int(round(fps / resample_hz)))


def _block_average(arr: np.ndarray, n: int) -> np.ndarray:
    """Average ``n`` consecutive frames within each finite run of rows.

    Runs are never bridged. A gap keeps its duration in blocks (at least one
    NaN row). A trailing partial block is kept when it contains at least half a
    block of frames, so the last position before choice entry is retained.
    """
    arr = np.asarray(arr, dtype=float)
    if n <= 1 or arr.size == 0:
        return arr
    ok = np.isfinite(arr).all(axis=1)
    gap_row = np.full((1, arr.shape[1]), np.nan)
    out, prev_end = [], 0
    for a, b in _finite_spans(ok):
        run = arr[a:b]
        n_full = (len(run) // n) * n
        blocks = []
        if n_full:
            blocks.append(run[:n_full].reshape(-1, n, arr.shape[1]).mean(axis=1))
        if 2 * (len(run) - n_full) >= n:
            blocks.append(run[n_full:].mean(axis=0, keepdims=True))
        if not blocks:
            continue
        n_gap = int(round((a - prev_end) / n))
        if out:
            n_gap = max(1, n_gap)
        out.extend([gap_row] * n_gap)
        out.extend(blocks)
        prev_end = b
    return np.vstack(out) if out else np.empty((0, arr.shape[1]))


def _weighted_mean(values, weights) -> float:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    good = np.isfinite(values) & (weights > 0)
    return float(np.average(values[good], weights=weights[good])) if good.any() else np.nan


def split_segments(path: np.ndarray, min_len: int = 3) -> list[np.ndarray]:
    """Split a path into runs of tracked frames.

    A missing frame breaks the path. Frames on either side of a gap are
    never joined, because the animal's movement during the gap is unknown.

    Parameters
    ----------
    path : array_like, shape (n_frames, 2)
        Positions along the choice axis and across it, in port spacings.
        Missing frames are NaN.
    min_len : int, optional
        Fewest frames a run needs to be kept. Default is 3.

    Returns
    -------
    list of numpy.ndarray
        The tracked runs, in time order.

    Examples
    --------
    Eight frames with frame 3 missing.

    >>> import numpy as np
    >>> from erpa.trajectory_analysis import split_segments
    >>> path = np.column_stack([np.linspace(0.0, 1.0, 8), np.full(8, 0.4)])
    >>> path[3] = np.nan
    >>> [len(run) for run in split_segments(path, min_len=3)]
    [3, 4]
    """
    min_len = check.integer(min_len, "min_len", 2, exact_type=True)
    arr = np.asarray(path, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("path must have shape (N, 2): [choice_axis, cross_track].")
    ok = np.isfinite(arr).all(axis=1)
    return [arr[a:b] for a, b in _finite_spans(ok) if b - a >= min_len]


def _wrap_angle(angles: np.ndarray) -> np.ndarray:
    wrapped = np.mod(np.asarray(angles, dtype=float) + np.pi, 2.0 * np.pi) - np.pi
    return np.where(wrapped == -np.pi, np.pi, wrapped)


def path_directions(segment: np.ndarray) -> np.ndarray:
    """Return the direction of each step along a path, in radians.

    Steps where the animal did not move, or where a position is missing,
    have no direction and are NaN.

    Parameters
    ----------
    segment : array_like, shape (n_frames, 2)
        Positions along the path, in any unit.

    Returns
    -------
    numpy.ndarray, shape (n_frames - 1,)
        Direction of each step, in radians, from -pi to pi. Zero points
        along the first coordinate.

    Examples
    --------
    A step along the choice axis, a pause, then a step across it.

    >>> import numpy as np
    >>> from erpa.trajectory_analysis import path_directions
    >>> steps = path_directions([[0, 0], [1, 0], [1, 0], [1, 1]])
    >>> np.rad2deg(steps).round(1).tolist()
    [0.0, nan, 90.0]
    """
    seg = np.asarray(segment, dtype=float)
    if seg.ndim != 2 or seg.shape[1] != 2:
        raise ValueError("segment must have shape (N, 2).")
    delta = np.diff(seg, axis=0)
    theta = np.full(len(delta), np.nan)
    good = np.isfinite(delta).all(axis=1) & np.any(delta != 0.0, axis=1)
    theta[good] = np.arctan2(delta[good, 1], delta[good, 0])
    return theta


def _step_geometry(segment: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    deltas = np.diff(np.asarray(segment, dtype=float), axis=0)
    lengths = np.hypot(deltas[:, 0], deltas[:, 1])
    directions = np.where(lengths > 0.0, np.arctan2(deltas[:, 1], deltas[:, 0]), np.nan)
    turns = _wrap_angle(np.diff(directions))
    return lengths, directions, turns


def rediscretize_segment(segment: np.ndarray, step: float) -> np.ndarray:
    """Redraw a path with steps of equal length.

    Starting at the first point, each new point is placed where the path
    first leaves a circle of radius ``step`` around the previous new point.
    Any final step shorter than ``step`` is dropped. This removes the effect
    of speed and frame rate on turning measures (Benhamou 2004; the R
    package trajr).

    Parameters
    ----------
    segment : array_like, shape (n_frames, 2)
        A tracked path with no missing frames, usually in port spacings.
    step : float
        Length of each new step, in the units of ``segment``.

    Returns
    -------
    numpy.ndarray, shape (n_steps + 1, 2)
        The redrawn path, in the units of ``segment``.

    Examples
    --------
    A straight run of one port spacing, redrawn in quarter steps.

    >>> import numpy as np
    >>> from erpa.trajectory_analysis.metrics import rediscretize_segment
    >>> line = np.column_stack([np.linspace(0.0, 1.0, 11), np.zeros(11)])
    >>> rediscretize_segment(line, 0.25)[:, 0].round(3).tolist()
    [0.0, 0.25, 0.5, 0.75, 1.0]
    """
    pts = np.asarray(segment, dtype=float) @ np.array([1.0, 1.0j])
    out = [pts[0]]
    j = 1
    while j < len(pts):
        far = np.flatnonzero(np.abs(pts[j:] - out[-1]) >= step)
        if not far.size:
            break
        k = j + int(far[0])
        j = k
        lam = np.angle(pts[k] - pts[k - 1])
        rel = out[-1] - pts[k - 1]
        u = rel.real * np.cos(lam) + rel.imag * np.sin(lam)
        v = rel.imag * np.cos(lam) - rel.real * np.sin(lam)
        h = u + np.sqrt(abs(step**2 - v**2))
        out.append(pts[k - 1] + h * np.exp(1.0j * lam))
    arr = np.asarray(out)
    return np.column_stack([arr.real, arr.imag])


def _infer_wall_side(cross_track_values: np.ndarray) -> float:
    """Infer cross-track sign pointing toward the port wall (+1 or -1).

    The rat's body centroid sits inside the arena, on the opposite side of
    the port line from the wall. If median cross-track is positive (as on
    MW02 where ``perp`` points into the arena), the port wall lies in the
    ``-1`` direction; if negative, the port wall lies in the ``+1`` direction.
    """
    finite = cross_track_values[np.isfinite(cross_track_values)]
    if finite.size == 0:
        return -1.0
    med = float(np.median(finite))
    return 1.0 if med < 0.0 else -1.0


def _chord_bow_signed(segment: np.ndarray, wall_side: float) -> float:
    """Max signed perpendicular distance from start-to-end chord.

    Positive values indicate bowing toward the port wall; negative values
    indicate bowing away from the port wall (into the arena).
    """
    chord = segment[-1] - segment[0]
    chord_len = float(np.hypot(chord[0], chord[1]))
    if not chord_len > 1e-12:
        return np.nan
    normal = np.array([-chord[1], chord[0]], dtype=float) / chord_len
    if normal[1] * wall_side < 0.0:
        normal = -normal
    elif normal[1] == 0.0 and wall_side < 0.0:
        normal = -normal
    proj = (segment - segment[0]) @ normal
    idx = int(np.argmax(np.abs(proj)))
    return float(proj[idx])


def _halfway_time(choice_axis: np.ndarray) -> float:
    """Normalized elapsed time to first 50% of net choice-axis progress."""
    u = np.asarray(choice_axis, dtype=float).ravel()
    n = u.size
    ok = np.flatnonzero(np.isfinite(u))
    if ok.size < 2 or n < 2:
        return np.nan
    net = u[ok[-1]] - u[ok[0]]
    if not abs(net) > 1e-12:
        return np.nan
    prog = (u[ok] - u[ok[0]]) / net
    k = int(np.argmax(prog >= 0.5))
    if k == 0:
        return float(ok[0] / (n - 1))
    frac = (0.5 - prog[k - 1]) / (prog[k] - prog[k - 1])
    frame = ok[k - 1] + frac * (ok[k] - ok[k - 1])
    return float(frame / (n - 1))


def _post_leave_straightness(path: np.ndarray, leave_idx: int) -> float:
    """Straightness (D / L) after leaving the center zone without bridging gaps."""
    post = path[leave_idx:]
    ok = np.isfinite(post).all(axis=1)
    spans = [(a, b) for a, b in _finite_spans(ok) if b - a >= 2]
    if not spans:
        return np.nan
    if len(spans) == 1:
        a, b = spans[0]
        seg = post[a:b]
        length = float(np.hypot(*np.diff(seg, axis=0).T).sum())
        chord = float(np.hypot(*(seg[-1] - seg[0])))
        return chord / length if length > 0.0 else np.nan
    vals, weights = [], []
    for a, b in spans:
        seg = post[a:b]
        length = float(np.hypot(*np.diff(seg, axis=0).T).sum())
        chord = float(np.hypot(*(seg[-1] - seg[0])))
        vals.append(chord / length if length > 0.0 else np.nan)
        weights.append(b - a)
    return _weighted_mean(vals, weights)


def _compute_segment_all(
    segment: np.ndarray,
    *,
    fps: float,
    min_speed: float,
    slow_speed: float,
    redisc_step: float,
    min_dir_steps: int,
    center_leave_threshold: float,
    wall_side: float,
) -> dict[str, float]:
    out = dict.fromkeys(SCALAR_METRICS, np.nan)
    if len(segment) < 3:
        return out

    lengths, dirs, _ = _step_geometry(segment)
    path_len = float(lengths.sum())
    beeline = float(np.hypot(*(segment[-1] - segment[0])))
    out["decision_path_len"] = path_len
    out["decision_excess_path_len"] = max(path_len - beeline, 0.0)
    out["straightness"] = beeline / path_len if path_len > 0.0 else np.nan
    out["chord_bow_signed"] = _chord_bow_signed(segment, wall_side)

    filt_ok = np.isfinite(dirs) & (lengths > min_speed / fps)
    if int(filt_ok.sum()) >= min_dir_steps:
        out["pathdir_std_filt"] = float(circstd(dirs[filt_ok], low=-np.pi, high=np.pi))

    if path_len > redisc_step:
        redrawn = rediscretize_segment(segment, redisc_step)
        if len(redrawn) >= 4:
            rl, _, rturns = _step_geometry(redrawn)
            ok_t = np.isfinite(rturns)
            if int(ok_t.sum()) >= 2:
                mc = float(np.mean(np.cos(rturns[ok_t])))
                ms = float(np.mean(np.sin(rturns[ok_t])))
                p = float(np.mean(rl))
                cv = float(np.std(rl, ddof=1) / p) if len(rl) > 1 and p > 0.0 else 0.0
                if p > 0.0 and mc < 1.0:
                    out["sinuosity"] = float(
                        2.0 / np.sqrt(p * ((1.0 + mc) / (1.0 - mc) + cv**2))
                    )
                out["mean_sin_turn_rd"] = ms

    u = segment[:, 0]
    v = segment[:, 1]
    out["choice_t50"] = _halfway_time(u)
    if np.ptp(u) > 0.0:
        out["choice_skew"] = float(skew(u, bias=True))
    du = np.diff(u)
    total_du = float(np.abs(du).sum())
    if total_du > 0.0:
        out["choice_oversamp_eta_norm"] = float(np.ptp(u) / total_du)

    if np.ptp(v) > 0.0:
        vc = v - v.mean()
        pos = vc[:-1] >= 0.0
        n_cross = int(np.sum(pos & (vc[1:] < 0.0)) + np.sum((~pos) & (vc[1:] >= 0.0)))
        out["xtrack_mean_crossings"] = float(n_cross)

    above = np.flatnonzero(u >= center_leave_threshold)
    if above.size:
        leave_idx = int(above[0])
        out["pre_leave_time_s"] = float(leave_idx / fps)
        out["post_straight"] = _post_leave_straightness(segment, leave_idx)

    if lengths.size:
        out["slow_frac"] = float(np.mean(lengths < slow_speed / fps))
    out["active_unchosen"] = float(max(0.0, u[0] - u.min()))
    out["neg_dx"] = float(np.maximum(-du, 0.0).sum())
    return out


def segment_metrics(
    segment: np.ndarray,
    *,
    fps: float = 25.0,
    metrics=None,
    min_speed: float = DEFAULT_MIN_SPEED,
    slow_speed: float = DEFAULT_SLOW_SPEED,
    redisc_step: float = DEFAULT_REDISC_STEP,
    min_dir_steps: int = 5,
    center_leave_threshold: float = DEFAULT_CENTER_LEAVE_THRESHOLD,
    wall_side: float | None = None,
    resample_hz: float | None = None,
    return_qc: bool = False,
):
    """Compute path-shape measures for one tracked run of a path.

    Parameters
    ----------
    segment : array_like, shape (n_frames, 2)
        Positions along the choice axis and across it, in port spacings,
        with no missing frames.
    fps : float, optional
        Video frame rate, in Hz. Default is 25.0.
    metrics : sequence of str or {"all", "scalar"} or None, optional
        Measures to compute. None computes the 16 standard measures listed
        by ``metric_catalog``.
    min_speed : float, optional
        Slowest step, in port spacings per second, used for
        ``pathdir_std_filt``. Default is 0.375, about 1.5 cm/s at a 4-cm
        port spacing.
    slow_speed : float, optional
        Speed below which a step counts as slow for ``slow_frac``, in port
        spacings per second. Default is 1.0.
    redisc_step : float, optional
        Step length for ``sinuosity`` and ``mean_sin_turn_rd``, in port
        spacings. Default is 0.15.
    min_dir_steps : int, optional
        Fewest fast steps needed for ``pathdir_std_filt``. Default is 5.
    center_leave_threshold : float, optional
        Progress along the choice axis that marks leaving the center zone,
        in port spacings. Default is 0.25.
    wall_side : {1, -1} or None, optional
        Sign of the cross-axis direction that points toward the port wall,
        used for ``chord_bow_signed``. None infers it from the median
        cross-axis position.
    resample_hz : float or None, optional
        Common time base, in Hz. See ``trial_metrics``.
    return_qc : bool, optional
        Also return notes on measures that could not be computed.
        Default is False.

    Returns
    -------
    dict of str to float
        One value per measure, NaN where a measure is undefined. Units are
        listed by ``metric_catalog``. With ``return_qc`` a list of notes is
        returned as well.

    Examples
    --------
    A path that bows 0.15 port spacings away from the port wall on its way
    to the chosen port.

    >>> import numpy as np
    >>> from erpa.trajectory_analysis import segment_metrics
    >>> t = np.linspace(0.0, 1.0, 15)
    >>> path = np.column_stack([t, 0.4 - 0.15 * np.sin(np.pi * t)])
    >>> m = segment_metrics(path, fps=25.0)
    >>> round(m["straightness"], 3), round(m["chord_bow_signed"], 3)
    (0.95, 0.15)
    >>> round(m["decision_path_len"], 3)              # port spacings
    1.053
    """
    names = _resolve_metrics(metrics)
    if not (np.isfinite(fps) and fps > 0):
        raise ValueError(f"fps must be positive and finite, got {fps!r}.")
    seg = np.asarray(segment, dtype=float)
    if seg.ndim != 2 or seg.shape[1] != 2 or not np.isfinite(seg).all():
        raise ValueError("Use trial_metrics for gapped paths; segment must be finite (N, 2).")
    n_block = _frames_per_block(fps, resample_hz)
    seg, fps = _block_average(seg, n_block), fps / n_block
    resolved_wall = _infer_wall_side(seg[:, 1]) if wall_side is None else (1.0 if wall_side > 0 else -1.0)
    if len(seg) < 3:
        result = (dict.fromkeys(names, np.nan), ["fewer than three path points"])
    else:
        full = _compute_segment_all(
            seg,
            fps=fps,
            min_speed=min_speed,
            slow_speed=slow_speed,
            redisc_step=redisc_step,
            min_dir_steps=min_dir_steps,
            center_leave_threshold=center_leave_threshold,
            wall_side=resolved_wall,
        )
        result = ({k: full[k] for k in names}, [])
    return result if return_qc else result[0]


def trial_metrics(
    path: np.ndarray,
    min_len: int = 3,
    *,
    fps: float = 25.0,
    metrics=None,
    min_speed: float = DEFAULT_MIN_SPEED,
    slow_speed: float = DEFAULT_SLOW_SPEED,
    redisc_step: float = DEFAULT_REDISC_STEP,
    min_dir_steps: int = 5,
    center_leave_threshold: float = DEFAULT_CENTER_LEAVE_THRESHOLD,
    wall_side: float | None = None,
    resample_hz: float | None = None,
    return_qc: bool = False,
):
    """Compute the standard path-shape measures for one trial.

    The path runs from center entry to choice entry. Missing frames split
    it into tracked runs. Frames on either side of a gap are never joined.

    Parameters
    ----------
    path : array_like, shape (n_frames, 2)
        Positions along the choice axis and across it, in port spacings.
        Missing frames are NaN.
    min_len : int, optional
        Fewest frames a tracked run needs to be used. Default is 3.
    fps : float, optional
        Video frame rate, in Hz. Default is 25.0.
    metrics : sequence of str or {"all", "scalar"} or None, optional
        Measures to compute. None computes the 16 standard measures.
    min_speed, slow_speed, redisc_step, min_dir_steps, center_leave_threshold, wall_side
        Settings passed to ``segment_metrics``. Speeds are in port spacings
        per second and distances in port spacings.
    resample_hz : float or None, optional
        Common time base, in Hz. When given, ``round(fps / resample_hz)``
        frames are averaged together before any measure is computed. Use it
        for video faster than about 40 Hz. Otherwise measures that add up
        small steps, such as ``choice_oversamp_eta_norm``, ``neg_dx``, and
        ``slow_frac``, grow with tracking jitter and frame rate. Then values
        from different cameras cannot be compared. None keeps every frame.
    return_qc : bool, optional
        Also return a table of measures that could not be computed, with
        reasons. Default is False.

    Returns
    -------
    dict of str to float
        ``n_seg``, the number of tracked runs used, ``n_pts``, the number of
        frames used, and one value per measure. Units are listed by
        ``metric_catalog``.

    Examples
    --------
    A path with one missing frame splits into two runs.

    >>> import numpy as np
    >>> from erpa.trajectory_analysis import trial_metrics
    >>> t = np.linspace(0.0, 1.0, 15)
    >>> path = np.column_stack([t, 0.4 + 0.1 * np.sin(np.pi * t)])
    >>> path[7] = np.nan
    >>> m = trial_metrics(path, fps=25.0)
    >>> m["n_seg"], m["n_pts"], round(m["neg_dx"], 4)
    (2, 14, 0.0)

    The same straight run filmed at 200 Hz with tracking jitter looks like
    it backtracks. A 25-Hz time base removes that.

    >>> rng = np.random.default_rng(0)
    >>> fast = np.column_stack([np.linspace(0.0, 1.0, 100), np.full(100, 0.4)])
    >>> fast = fast + rng.normal(0.0, 0.01, fast.shape)
    >>> native = trial_metrics(fast, fps=200.0)["choice_oversamp_eta_norm"]
    >>> common = trial_metrics(fast, fps=200.0, resample_hz=25.0)["choice_oversamp_eta_norm"]
    >>> bool(native < 0.9), bool(common > 0.98)
    (True, True)
    """
    names = _resolve_metrics(metrics)
    if not (np.isfinite(fps) and fps > 0):
        raise ValueError(f"fps must be positive and finite, got {fps!r}.")
    arr = np.asarray(path, dtype=float)
    n_block = _frames_per_block(fps, resample_hz)
    arr, fps = _block_average(arr, n_block), fps / n_block
    segments = split_segments(arr, min_len=min_len)
    weights = [len(s) for s in segments]
    resolved_wall = (
        _infer_wall_side(arr[:, 1])
        if wall_side is None
        else (1.0 if wall_side > 0 else -1.0)
    )

    out: dict[str, float | int] = {"n_seg": len(segments), "n_pts": int(sum(weights))}
    if not segments:
        out.update(dict.fromkeys(names, np.nan))
        qc = pd.DataFrame(
            [
                dict(
                    metric=name,
                    n_segments=0,
                    valid_segments=0,
                    status="undefined",
                    reason="No segment meets length requirements.",
                )
                for name in names
            ]
        )
        return (out, qc) if return_qc else out

    per_seg = [
        _compute_segment_all(
            s,
            fps=fps,
            min_speed=min_speed,
            slow_speed=slow_speed,
            redisc_step=redisc_step,
            min_dir_steps=min_dir_steps,
            center_leave_threshold=center_leave_threshold,
            wall_side=resolved_wall,
        )
        for s in segments
    ]

    # Whole-trial quantities that do not stitch across NaN gaps
    ok_rows = np.isfinite(arr).all(axis=1)
    adj_ok = ok_rows[:-1] & ok_rows[1:]
    adj_deltas = np.diff(arr, axis=0)[adj_ok]
    adj_lengths = np.hypot(adj_deltas[:, 0], adj_deltas[:, 1]) if len(adj_deltas) else np.empty(0)
    u_all = arr[:, 0]
    u_fin = u_all[np.isfinite(u_all)]
    v_all = arr[:, 1]
    v_fin = v_all[np.isfinite(v_all)]

    total_path_len = float(sum(r["decision_path_len"] for r in per_seg if np.isfinite(r["decision_path_len"])))
    beeline = float(np.hypot(*(segments[-1][-1] - segments[0][0])))

    whole_trial: dict[str, float] = {
        "decision_path_len": total_path_len if len(segments) else np.nan,
        "decision_excess_path_len": max(total_path_len - beeline, 0.0) if np.isfinite(total_path_len) else np.nan,
        "choice_t50": _halfway_time(u_all),
        "choice_skew": float(skew(u_fin, bias=True)) if u_fin.size >= 3 and np.ptp(u_fin) > 0.0 else np.nan,
        "slow_frac": float(np.mean(adj_lengths < slow_speed / fps)) if adj_lengths.size else np.nan,
        "active_unchosen": float(max(0.0, u_fin[0] - u_fin.min())) if u_fin.size >= 2 else np.nan,
        "neg_dx": float(np.maximum(-adj_deltas[:, 0], 0.0).sum()) if len(adj_deltas) else np.nan,
    }
    if v_fin.size >= 3 and np.ptp(v_fin) > 0.0 and adj_ok.any():
        vc = v_all - v_fin.mean()
        v0, v1 = vc[:-1][adj_ok], vc[1:][adj_ok]
        pos = v0 >= 0.0
        whole_trial["xtrack_mean_crossings"] = float(
            int(np.sum(pos & (v1 < 0.0)) + np.sum((~pos) & (v1 >= 0.0)))
        )
    else:
        whole_trial["xtrack_mean_crossings"] = np.nan

    above = np.flatnonzero(np.isfinite(u_all) & (u_all >= center_leave_threshold))
    if above.size:
        leave_idx = int(above[0])
        whole_trial["pre_leave_time_s"] = float(leave_idx / fps)
        whole_trial["post_straight"] = _post_leave_straightness(arr, leave_idx)
    else:
        whole_trial["pre_leave_time_s"] = np.nan
        whole_trial["post_straight"] = np.nan

    qc_rows = []
    for name in names:
        seg_vals = [r[name] for r in per_seg]
        count = int(np.isfinite(seg_vals).sum())
        if name in whole_trial:
            out[name] = whole_trial[name]
            valid_now = np.isfinite(out[name])
            status = "ok" if valid_now else "undefined"
        else:
            out[name] = _weighted_mean(seg_vals, weights)
            status = "ok" if count and count == len(segments) else "partial" if count else "undefined"
        qc_rows.append(
            dict(
                metric=name,
                n_segments=len(segments),
                valid_segments=count,
                status=status,
                reason="" if status != "undefined" else "Segment length or variation requirement not met.",
            )
        )
    return (out, pd.DataFrame(qc_rows)) if return_qc else out


def compute_metric_table(
    selected: pd.DataFrame,
    trajectories: dict,
    measure: str | None = None,
    keys=("animal", "session", "trial"),
    animal_col: str = "animal",
    min_len: int = 3,
    *,
    fps: float = 25.0,
    wall_side: float | None = None,
    resample_hz: float | None = None,
    return_qc: bool = False,
    **kwargs,
):
    """Compute path-shape measures for every trial in a table.

    Parameters
    ----------
    selected : pandas.DataFrame
        Trials to measure, one row per trial, named uniquely by ``keys``.
    trajectories : dict
        Paths keyed by ``(animal, session, trial)`` tuples. Each path has
        shape (n_frames, 2), with positions along and across the choice axis
        in port spacings.
    measure : str or None, optional
        A column of ``selected`` to copy into the result unchanged, for
        example the measure used to pick extreme trials. Default is None.
    keys : sequence of str, optional
        Columns that name each trial. Default is
        ``("animal", "session", "trial")``.
    animal_col : str, optional
        Column that names the animal. Default is ``"animal"``.
    min_len : int, optional
        Fewest frames a tracked run needs to be used. Default is 3.
    fps : float, optional
        Video frame rate, in Hz. Default is 25.0.
    wall_side : {1, -1} or None, optional
        Sign of the cross-axis direction toward the port wall. None infers
        one value from all paths together.
    resample_hz : float or None, optional
        Common time base, in Hz, passed to ``trial_metrics``. Default is
        None.
    return_qc : bool, optional
        Also return a table of measures that could not be computed, with
        reasons. Default is False.
    **kwargs
        Other settings passed to ``trial_metrics``.

    Returns
    -------
    pandas.DataFrame
        One row per trial with the identity columns and one column per
        measure. Units are listed by ``metric_catalog``. With ``return_qc``,
        a second table gives the status of each measure for each trial.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> # Paths from center entry to choice entry for two animals. Columns are
    >>> # progress along the choice axis and distance across it, both in port
    >>> # spacings: 0 is the center port and 1 is the chosen port.
    >>> t = np.linspace(0.0, 1.0, 21)
    >>> rows, paths = [], {}
    >>> for animal in ("R01", "R02"):
    ...     for trial in range(1, 9):
    ...         bow = 0.05 * trial                       # wider arcs in later trials
    ...         paths[(animal, "s1", trial)] = np.c_[t, 0.4 - bow * np.sin(np.pi * t)]
    ...         rows.append({"animal": animal, "session": "s1", "trial": trial,
    ...                      "rt": 0.35 + 0.03 * trial})  # seconds
    >>> scalars = pd.DataFrame(rows)
    >>> from erpa.trajectory_analysis import compute_metric_table
    >>> table = compute_metric_table(scalars, paths, fps=25.0,
    ...                              metrics=["straightness", "chord_bow_signed"])
    >>> table[["animal", "trial", "straightness", "chord_bow_signed"]].head(3).round(3)
      animal  trial  straightness  chord_bow_signed
    0    R01      1         0.994              0.05
    1    R01      2         0.976              0.10
    2    R01      3         0.949              0.15
    """
    keys = list(keys)
    if not isinstance(selected, pd.DataFrame) or not selected.columns.is_unique:
        raise ValueError("selected must be a DataFrame with unique columns.")
    if not keys or len(set(keys)) != len(keys) or not set(keys) <= set(selected):
        raise ValueError("Provide distinct identity columns present in selected.")
    if selected[keys].isna().any().any() or selected.duplicated(keys).any():
        raise ValueError("Trial keys must be complete and unique; include animal and session.")
    if measure is not None and measure not in selected:
        raise ValueError(f"Selection measure {measure!r} is absent from selected.")

    # Infer a single consistent wall_side across the session/cohort when omitted.
    if wall_side is None and len(selected) > 0:
        cross_samples = [
            np.asarray(trajectories[tuple(row[c] for c in keys)], dtype=float)[:, 1]
            for _, row in selected.iterrows()
            if tuple(row[c] for c in keys) in trajectories
        ]
        if cross_samples:
            wall_side = _infer_wall_side(np.concatenate(cross_samples))

    metadata = list(
        dict.fromkeys(
            keys
            + [
                c
                for c in (animal_col, "extreme_group", "extreme_rank", "tertile", measure)
                if c is not None and c in selected
            ]
        )
    )
    template = trial_metrics(np.empty((0, 2)), min_len=min_len, fps=fps, wall_side=wall_side,
                             resample_hz=resample_hz, **kwargs)
    collisions = (set(metadata) & set(template)) - ({measure} if measure else set())
    if collisions:
        raise ValueError(f"Metadata collides with computed features: {sorted(collisions)}")

    rows, qc_rows = [], []
    for _, row in selected.iterrows():
        key = tuple(row[c] for c in keys)
        if key not in trajectories:
            raise ValueError(f"Missing trajectory {key}; no trial was skipped.")
        metrics, qc = trial_metrics(
            trajectories[key],
            min_len=min_len,
            fps=fps,
            wall_side=wall_side,
            resample_hz=resample_hz,
            return_qc=True,
            **kwargs,
        )
        if measure in metrics:
            original = float(row[measure]) if pd.notna(row[measure]) else np.nan
            if not np.isclose(original, metrics[measure], rtol=1e-10, atol=1e-12, equal_nan=True):
                raise ValueError(f"Selection scalar {measure} differs from recomputed value for {key}.")
            metrics[measure] = row[measure]
        rows.append({**{c: row[c] for c in metadata}, **metrics})
        for record in qc.to_dict("records"):
            qc_rows.append({**{c: row[c] for c in keys}, **record})

    columns = list(dict.fromkeys(metadata + list(template)))
    out = pd.DataFrame(rows, columns=columns)
    feature_columns = [c for c in template if c not in ("n_seg", "n_pts", measure)]
    out.attrs["metric_columns"] = feature_columns
    out.attrs["trajectory_analysis"] = dict(
        keys=keys,
        metrics=feature_columns,
        min_len=min_len,
        fps=float(fps),
        wall_side=wall_side,
        resample_hz=resample_hz,
        coordinate_order=["choice_axis", "cross_track"],
        representation="raw_native_frames" if resample_hz is None else "raw_block_averaged",
        settings=kwargs,
    )
    qc_table = pd.DataFrame(
        qc_rows,
        columns=[*keys, "metric", "n_segments", "valid_segments", "status", "reason"],
    )
    return (out, qc_table) if return_qc else out


def order_path_scalars(table: pd.DataFrame) -> pd.DataFrame:
    """Move the path-shape columns of a trial table next to each other.

    The values do not change. The path-shape columns are placed together
    where the first of them appeared.

    Parameters
    ----------
    table : pandas.DataFrame
        Trial table.

    Returns
    -------
    pandas.DataFrame
        A copy of ``table`` with the columns reordered.

    Examples
    --------
    >>> import pandas as pd
    >>> from erpa.trajectory_analysis import order_path_scalars
    >>> table = pd.DataFrame(columns=["trial", "straightness", "rt",
    ...                               "sinuosity", "peak_lin_vel"])
    >>> order_path_scalars(table).columns.tolist()
    ['trial', 'straightness', 'sinuosity', 'rt', 'peak_lin_vel']
    """
    present = [c for c in PATH_SCALAR_COLUMNS if c in table]
    if not present:
        return table.copy()
    first = min(table.columns.get_loc(c) for c in present)
    before = [c for c in table.columns[:first] if c not in present]
    after = [c for c in table if c not in present and c not in before]
    return table.loc[:, before + present + after].copy()


def append_trajectory_scalars(
    scalars: pd.DataFrame,
    features: pd.DataFrame,
    *,
    on=None,
    metrics=SCALAR_METRICS,
) -> pd.DataFrame:
    """Add path-shape measures to a trial table, matching trials one to one.

    Every trial in ``scalars`` must have exactly one row in ``features``.
    The row order and index of ``scalars`` are kept. Columns that already
    exist are not overwritten.

    Parameters
    ----------
    scalars : pandas.DataFrame
        Trial table.
    features : pandas.DataFrame
        Path-shape measures from ``compute_metric_table``.
    on : list of str or None, optional
        Columns that name each trial. None uses the keys saved by
        ``compute_metric_table``.
    metrics : sequence of str, optional
        Measures to add. Defaults to the 16 standard measures.

    Returns
    -------
    pandas.DataFrame
        ``scalars`` with the measures added and grouped together.

    Raises
    ------
    ValueError
        If a trial has no matching row, if keys repeat, or if a measure
        column already exists.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> # Paths from center entry to choice entry for two animals. Columns are
    >>> # progress along the choice axis and distance across it, both in port
    >>> # spacings: 0 is the center port and 1 is the chosen port.
    >>> t = np.linspace(0.0, 1.0, 21)
    >>> rows, paths = [], {}
    >>> for animal in ("R01", "R02"):
    ...     for trial in range(1, 9):
    ...         bow = 0.05 * trial                       # wider arcs in later trials
    ...         paths[(animal, "s1", trial)] = np.c_[t, 0.4 - bow * np.sin(np.pi * t)]
    ...         rows.append({"animal": animal, "session": "s1", "trial": trial,
    ...                      "rt": 0.35 + 0.03 * trial})  # seconds
    >>> scalars = pd.DataFrame(rows)
    >>> from erpa.trajectory_analysis import append_trajectory_scalars, compute_metric_table
    >>> features = compute_metric_table(scalars, paths, fps=25.0)
    >>> combined = append_trajectory_scalars(scalars, features,
    ...                                      metrics=["straightness"])
    >>> combined.columns.tolist()
    ['animal', 'session', 'trial', 'rt', 'straightness']
    """
    keys = list(on or features.attrs.get("trajectory_analysis", {}).get("keys", []))
    names = [metrics] if isinstance(metrics, str) else list(metrics)
    if not keys or len(set(keys)) != len(keys) or not names or len(set(names)) != len(names):
        raise ValueError("Provide distinct join keys and metric names.")
    for table in (scalars, features):
        if (
            not table.columns.is_unique
            or not set(keys) <= set(table)
            or table[keys].isna().any().any()
            or table.duplicated(keys).any()
        ):
            raise ValueError("Scalar and feature tables must have complete unique trial keys.")
    if set(names) - set(features):
        raise ValueError(f"Missing computed features: {set(names) - set(features)}")
    if set(names) & set(scalars):
        raise ValueError("Requested feature columns already exist; remove them explicitly before recomputation.")
    if set(names) & set(keys) or "__trajectory_join" in scalars or "__trajectory_join" in features:
        raise ValueError("Feature names cannot be join keys; '__trajectory_join' is reserved.")
    out = scalars.merge(
        features[keys + names],
        on=keys,
        how="left",
        sort=False,
        validate="one_to_one",
        indicator="__trajectory_join",
    )
    if not out.pop("__trajectory_join").eq("both").all():
        raise ValueError("Some scalar trials have no feature row; compute their features before joining.")
    out.index = scalars.index.copy()
    out.attrs.update(scalars.attrs)
    out.attrs["trajectory_analysis"] = features.attrs.get("trajectory_analysis", {}).copy()
    return order_path_scalars(out)


def cliffs_delta(x, y) -> float:
    """Compute Cliff's delta, a rank-based effect size for two groups.

    Cliff's delta is the probability that a value from ``x`` exceeds a value
    from ``y``, minus the probability of the reverse. It runs from -1 to 1.
    Zero means the two groups overlap completely. Missing values are
    ignored.

    Parameters
    ----------
    x, y : array_like
        Values of the two groups.

    Returns
    -------
    float
        Cliff's delta, from -1 to 1. NaN if either group is empty.

    Examples
    --------
    >>> from erpa.trajectory_analysis import cliffs_delta
    >>> cliffs_delta([0.95, 0.97, 0.99], [0.80, 0.85, 0.90])   # straightness
    1.0
    >>> round(cliffs_delta([1, 2, 3], [2, 3, 4]), 3)
    -0.556
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    x = x[np.isfinite(x)]
    y = np.sort(y[np.isfinite(y)])
    if not len(x) or not len(y):
        return np.nan
    greater = np.searchsorted(y, x, side="left").sum()
    less = (len(y) - np.searchsorted(y, x, side="right")).sum()
    return float((greater - less) / (len(x) * len(y)))


_COMPARISON_COLUMNS = (
    "metric",
    "cliffs_delta",
    "ci_low",
    "ci_high",
    "median_smallest",
    "median_largest",
    "n_animals",
    "p_wilcoxon_animal",
)


def compare_groups(
    metric_table: pd.DataFrame,
    metrics=None,
    animal_col: str = "animal",
    group_col: str = "extreme_group",
    n_boot: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Compare path measures between the Smallest and Largest trials of each animal.

    Animals, not trials, are the independent units. The effect size is
    Cliff's delta, Largest minus Smallest, over pooled trials. Its 95%
    interval comes from resampling animals. The p-value is a two-sided
    Wilcoxon signed-rank test on each animal's Largest-minus-Smallest
    difference in means.

    Parameters
    ----------
    metric_table : pandas.DataFrame
        One row per trial with the measures and a group column, for example
        from ``compute_metric_table`` on the result of ``select_extremes``.
    metrics : str or list of str or None, optional
        Measures to compare. None uses every measure in the table.
    animal_col : str, optional
        Column that names the animal. Default is ``"animal"``.
    group_col : str, optional
        Column containing ``"Smallest"`` or ``"Largest"``. Case is ignored.
        Default is ``"extreme_group"``.
    n_boot : int, optional
        Number of resamples of animals for the interval. 0 skips it.
        Default is 2000.
    seed : int, optional
        Seed for the resampling. Default is 0.

    Returns
    -------
    pandas.DataFrame
        One row per measure with ``cliffs_delta``, its interval ``ci_low``
        and ``ci_high``, the median of each group, ``n_animals``, and
        ``p_wilcoxon_animal``.

    Raises
    ------
    ValueError
        If the group column contains anything other than Smallest or Largest.

    Examples
    --------
    Straightness of the two fastest and two slowest trials of three animals.

    >>> import pandas as pd
    >>> from erpa.trajectory_analysis import compare_groups
    >>> table = pd.DataFrame({"animal": ["R01"] * 4 + ["R02"] * 4 + ["R03"] * 4,
    ...     "extreme_group": ["Smallest", "Smallest", "Largest", "Largest"] * 3,
    ...     "straightness": [0.97, 0.96, 0.88, 0.90, 0.98, 0.95, 0.91, 0.86,
    ...                      0.96, 0.97, 0.89, 0.92]})
    >>> out = compare_groups(table, metrics="straightness", n_boot=200)
    >>> out[["metric", "cliffs_delta", "n_animals"]]
             metric  cliffs_delta  n_animals
    0  straightness          -1.0          3
    """
    n_boot = check.integer(n_boot, "n_boot", minimum=0, exact_type=True)
    if metrics is None:
        metrics = [
            c
            for c in metric_table.attrs.get("metric_columns", AVAILABLE_METRICS)
            if c in metric_table.columns
        ]
    elif isinstance(metrics, str):
        metrics = [metrics]
    labels = metric_table[group_col].astype("string").str.strip().str.lower()
    unknown = labels.dropna()[~labels.dropna().isin(["smallest", "largest"])]
    if not unknown.empty:
        raise ValueError("extreme groups must be Smallest and Largest (case-insensitive).")
    rng = np.random.default_rng(seed)
    results = []
    for name in metrics:
        data = pd.DataFrame(
            {
                "animal": metric_table[animal_col].to_numpy(),
                "group": labels.to_numpy(),
                "value": metric_table[name].to_numpy(dtype=float, na_value=np.nan),
            }
        )
        data = data.loc[np.isfinite(data["value"])].dropna(subset=["animal", "group"])
        per_animal = data.pivot_table(
            index="animal", columns="group", values="value", aggfunc="mean"
        )
        per_animal = per_animal.reindex(columns=["smallest", "largest"]).dropna()
        data = data.loc[data["animal"].isin(per_animal.index)]
        small = data.loc[data["group"].eq("smallest"), "value"].to_numpy()
        large = data.loc[data["group"].eq("largest"), "value"].to_numpy()
        delta = cliffs_delta(large, small)
        n_animals = len(per_animal)
        ci_low = ci_high = p = np.nan
        if n_animals >= 2:
            if n_boot:
                clusters = []
                for animal in per_animal.index:
                    animal_data = data.loc[data["animal"].eq(animal)]
                    clusters.append(
                        (
                            animal_data.loc[animal_data["group"].eq("smallest"), "value"].to_numpy(),
                            animal_data.loc[animal_data["group"].eq("largest"), "value"].to_numpy(),
                        )
                    )
                deltas = np.empty(n_boot)
                for b in range(n_boot):
                    sampled = rng.integers(n_animals, size=n_animals)
                    bs = np.concatenate([clusters[i][0] for i in sampled])
                    bl = np.concatenate([clusters[i][1] for i in sampled])
                    deltas[b] = cliffs_delta(bl, bs)
                ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
            differences = (per_animal["largest"] - per_animal["smallest"]).to_numpy()
            p = (
                float(wilcoxon(differences, alternative="two-sided", method="auto").pvalue)
                if np.any(differences != 0)
                else 1.0
            )
        results.append(
            {
                "metric": name,
                "cliffs_delta": delta,
                "ci_low": float(ci_low),
                "ci_high": float(ci_high),
                "median_smallest": float(np.median(small)) if small.size else np.nan,
                "median_largest": float(np.median(large)) if large.size else np.nan,
                "n_animals": n_animals,
                "p_wilcoxon_animal": p,
            }
        )
    return pd.DataFrame(results, columns=_COMPARISON_COLUMNS)

"""Continuous orientation, trajectory, and propulsion measures.

The numerical layer computes the registered continuous measures. Public return
values are selected through named profiles in :mod:`erpa_dynamics.schema`.
Choice-dependent signals use canonical signs across left and right choices.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence
import warnings

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.ndimage import gaussian_filter1d

from erpa.core.angular_frames import wrap

from ..geometry import (
    as_point as _as_point,
    diagnose_port_geometry,
    safe_unit as _safe_unit,
)
from ..schema import (
    METADATA_COLUMNS,
    TRIAL_METADATA_COLUMNS,
    PRIMARY_UNCHOSEN_DEVIATION_MEASURE,
    resolve_measure_selection,
)

from erpa.core.angular_signals import (
    ANGULAR_ALGORITHM, ANGLE_FRAME_COLUMNS, EntryMeasureConfig,
    angular_measures_for_trial, full_time as _full_time,
)
from ..reversal_spec import ReversalConfig, REVERSAL_ALGORITHM, REVERSAL_MEASURES
from .reversals import reversal_traces

_EPS = np.finfo(float).eps


@dataclass(frozen=True)
class ContinuousMeasureConfig:
    """Settings for the frame-by-frame movement measures.

    By default each trial's output runs from 0.5 s before center entry to
    1 s after choice entry. That extra time is context for display. Head
    direction, centroid position, and velocity are always computed on the
    whole saved trial first, so the window only decides which rows are
    returned. Use ``inference`` for output limited to center entry through
    choice entry, and ``entry_config`` to match the trial-table settings.

    Parameters
    ----------
    start_event : str, optional
        Event that starts the window and sets time zero. Default is
        ``"center_entry"``.
    end_event : str, optional
        Event that ends the window. Default is ``"choice_entry"``.
    pre_s : float, optional
        Time kept before ``start_event``, in seconds. Default is 0.50.
    post_s : float, optional
        Time kept after ``end_event``, in seconds. Default is 1.0.
    smooth_sigma_s : float or None, optional
        Width of the Gaussian smoothing of position and head direction, in
        seconds. None turns it off. Default is 0.025.
    min_path_speed_px_s : float, optional
        Slowest centroid speed at which a movement direction is defined, in
        pixels per second. Default is 2.0.
    curvature_speed_floor_px_s : float, optional
        Slowest centroid speed at which path curvature is defined, in pixels
        per second. Default is 2.0.
    coordinate_unit : str, optional
        Unit of the saved positions. Default is ``"px"``.
    linear_unit : str or None, optional
        Unit of the saved speed, for example ``"cm"``. None uses
        ``coordinate_unit``.
    cross_track_sign_tolerance : float, optional
        Below this value of the port-layout check, the cross-axis sign is
        flagged as weakly defined. See ``diagnose_port_geometry``.
        Default is 0.05.
    choice_reversal_speed_floor_norm_s : float, optional
        Dead band for choice-axis reversals, in port spacings per second.
        Default is 0.05.
    heading_reversal_rate_floor_rad_s : float, optional
        Dead band for head-turning reversals, in radians per second.
        Default is 0.10.
    max_gap_frames : float, optional
        Largest gap between samples, as a multiple of the frame interval,
        that still counts as continuous tracking. Default is 1.5.

    Examples
    --------
    >>> from erpa_dynamics.continuous.measures import ContinuousMeasureConfig
    >>> config = ContinuousMeasureConfig(linear_unit="cm")
    >>> config.pre_s, config.post_s, config.smooth_sigma_s     # seconds
    (0.5, 1.0, 0.025)
    """

    start_event: str = "center_entry"
    end_event: str = "choice_entry"
    pre_s: float = 0.50
    post_s: float = 1.0
    smooth_sigma_s: float | None = 0.025
    min_path_speed_px_s: float = 2.0
    curvature_speed_floor_px_s: float = 2.0
    coordinate_unit: str = "px"
    linear_unit: str | None = None
    cross_track_sign_tolerance: float = 0.05
    choice_reversal_speed_floor_norm_s: float = 0.05
    heading_reversal_rate_floor_rad_s: float = 0.10
    max_gap_frames: float = 1.5

    def __post_init__(self):
        # Validate angular settings at configuration time through the shared
        # definition used by the scalar API.
        self.entry_config()

    def entry_config(self) -> EntryMeasureConfig:
        """Return the matching settings for the center-entry measures of the trial table.

        Use this so that the trial table and the frame-by-frame table compute
        head and movement direction the same way.

        Returns
        -------
        EntryMeasureConfig
            The shared speed threshold, gap rule, and smoothing.

        Examples
        --------
        >>> from erpa_dynamics.continuous.measures import ContinuousMeasureConfig
        >>> ContinuousMeasureConfig(smooth_sigma_s=0.04).entry_config()
        EntryMeasureConfig(min_path_speed_px_s=2.0, max_gap_frames=1.5, smooth_sigma_s=0.04)
        """
        return EntryMeasureConfig(
            min_path_speed_px_s=self.min_path_speed_px_s,
            max_gap_frames=self.max_gap_frames,
            smooth_sigma_s=self.smooth_sigma_s,
        )

    @classmethod
    def inference(cls, **overrides: Any) -> "ContinuousMeasureConfig":
        """Return settings that keep only center entry through choice entry.

        No time is kept before or after the decision window. Use this for
        analysis tables.

        Parameters
        ----------
        **overrides
            Other settings to change, by name.

        Returns
        -------
        ContinuousMeasureConfig
            Settings with ``pre_s`` and ``post_s`` set to 0 seconds.

        Examples
        --------
        >>> from erpa_dynamics.continuous.measures import ContinuousMeasureConfig
        >>> config = ContinuousMeasureConfig.inference(linear_unit="cm")
        >>> config.pre_s, config.post_s, config.linear_unit
        (0.0, 0.0, 'cm')
        """
        values: dict[str, Any] = {
            "start_event": "center_entry",
            "end_event": "choice_entry",
            "pre_s": 0.0,
            "post_s": 0.0,
        }
        values.update(overrides)
        return cls(**values)

    @classmethod
    def display(cls, **overrides: Any) -> "ContinuousMeasureConfig":
        """Return the default settings, with context before and after the window.

        Use this for plots and the Viewer.

        Parameters
        ----------
        **overrides
            Other settings to change, by name.

        Returns
        -------
        ContinuousMeasureConfig
            Settings that keep 0.5 s before center entry and 1 s after choice
            entry, unless overridden.

        Examples
        --------
        >>> from erpa_dynamics.continuous.measures import ContinuousMeasureConfig
        >>> config = ContinuousMeasureConfig.display(pre_s=0.1, post_s=0.1)
        >>> config.start_event, config.pre_s, config.post_s
        ('center_entry', 0.1, 0.1)
        """
        values: dict[str, Any] = {
            "start_event": "center_entry",
            "end_event": "choice_entry",
            "pre_s": 0.50,
            "post_s": 1.0,
        }
        values.update(overrides)
        return cls(**values)


def _relative_event_time(
    trial: Mapping[str, Any],
    t_full: np.ndarray,
    event: str,
    anchor_time: float,
) -> float:
    """Return an event time relative to the configured anchor, or NaN."""
    events = trial.get("events")
    if not isinstance(events, Mapping) or event not in events:
        return float("nan")
    try:
        index = int(events[event])
    except (TypeError, ValueError):
        return float("nan")
    if not 0 <= index < t_full.size:
        return float("nan")
    return float(t_full[index] - anchor_time)


def _select_output_columns(
    table: pd.DataFrame,
    *,
    measures: str | Sequence[str] | None,
) -> pd.DataFrame:
    """Apply a named profile after all numerical measures have been computed."""
    attrs = dict(table.attrs)
    selected = resolve_measure_selection(
        measures,
        available=table.columns,
        allow_missing=False,
    )
    metadata = [name for name in METADATA_COLUMNS if name in table.columns]
    out = table.loc[:, [*metadata, *selected]].copy()
    out.attrs.update(attrs)
    out.attrs["measure_selection"] = measures
    out.attrs["returned_measures"] = selected

    return out


def wrap_angle(angle: ArrayLike) -> np.ndarray:
    """Wrap angles into the range from -pi up to, but not including, pi.

    Parameters
    ----------
    angle : float or array_like
        Angles in radians.

    Returns
    -------
    numpy.ndarray
        The same angles in radians, wrapped to ``[-pi, pi)``.

    Examples
    --------
    >>> import numpy as np
    >>> from erpa_dynamics.continuous.measures import wrap_angle
    >>> np.rad2deg(wrap_angle(np.deg2rad([270.0, -200.0]))).round(1)
    array([-90., 160.])
    """
    return wrap(angle)


def _event_index(trial: Mapping[str, Any], event: str) -> int:
    events = trial.get("events")
    if not isinstance(events, Mapping) or event not in events:
        raise KeyError(f"trial['events'] is missing {event!r}.")
    value = int(events[event])
    return value


def _trial_length(trial: Mapping[str, Any]) -> int:
    for key in ("centroid", "lin_vel", "head_angle", "timestamps", "time"):
        if key in trial:
            arr = np.asarray(trial[key])
            if arr.ndim >= 1:
                return int(arr.shape[0])
    raise ValueError("Could not determine trial length from known signal keys.")


def _window_indices(
    trial: Mapping[str, Any],
    t_full: np.ndarray,
    config: ContinuousMeasureConfig,
) -> tuple[int, int, float]:
    start_event_idx = _event_index(trial, config.start_event)
    end_event_idx = _event_index(trial, config.end_event)
    n = t_full.size
    if not 0 <= start_event_idx < n or not 0 <= end_event_idx < n:
        raise ValueError("Event index lies outside the trial signal arrays.")
    if end_event_idx <= start_event_idx:
        raise ValueError("end_event must occur after start_event.")

    anchor_time = float(t_full[start_event_idx])
    left_time = anchor_time - max(float(config.pre_s), 0.0)
    right_time = float(t_full[end_event_idx]) + max(float(config.post_s), 0.0)
    start = int(np.searchsorted(t_full, left_time, side="left"))
    stop = int(np.searchsorted(t_full, right_time, side="right")) - 1
    start = max(0, min(start, n - 1))
    stop = max(start, min(stop, n - 1))
    return start, stop, anchor_time


def _sigma_frames(t: np.ndarray, sigma_s: float | None) -> float | None:
    if sigma_s is None or not np.isfinite(sigma_s) or sigma_s <= 0:
        return None
    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if dt.size == 0:
        return None
    return float(sigma_s / np.median(dt))


def _smooth_1d(x: ArrayLike, sigma_frames: float | None) -> np.ndarray:
    y = np.asarray(x, dtype=float).reshape(-1)
    if sigma_frames is None or sigma_frames <= 0 or y.size < 5:
        return y.copy()
    if np.all(np.isfinite(y)):
        return gaussian_filter1d(y, sigma=sigma_frames, mode="nearest")

    # Smooth numerator and finite-data weights separately so isolated missing
    # frames do not contaminate the entire trace.
    finite = np.isfinite(y)
    filled = np.where(finite, y, 0.0)
    num = gaussian_filter1d(filled, sigma=sigma_frames, mode="nearest")
    den = gaussian_filter1d(finite.astype(float), sigma=sigma_frames, mode="nearest")
    out = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 1e-8)
    out[~finite & (den < 0.25)] = np.nan
    return out


def _gradient_segments(y: ArrayLike, t: ArrayLike) -> np.ndarray:
    """Differentiate finite contiguous runs without bridging missing values."""
    y = np.asarray(y, dtype=float).reshape(-1)
    t = np.asarray(t, dtype=float).reshape(-1)
    if y.size != t.size:
        raise ValueError("y and t must have the same length.")
    out = np.full(y.size, np.nan)
    finite = np.isfinite(y) & np.isfinite(t)
    if not finite.any():
        return out

    idx = np.flatnonzero(finite)
    splits = np.flatnonzero(np.diff(idx) > 1) + 1
    for run in np.split(idx, splits):
        if run.size < 2:
            continue
        edge_order = 2 if run.size >= 3 else 1
        out[run] = np.gradient(y[run], t[run], edge_order=edge_order)
    return out


def _unit_vectors_to_port(xy: np.ndarray, port: np.ndarray) -> np.ndarray:
    delta = port[None, :] - xy
    norm = np.linalg.norm(delta, axis=1)
    return np.divide(
        delta,
        norm[:, None],
        out=np.full_like(delta, np.nan),
        where=norm[:, None] > _EPS,
    )


def _get_optional_signal(
    trial: Mapping[str, Any], key: str, start: int, stop: int
) -> np.ndarray | None:
    if key not in trial:
        return None
    arr = np.asarray(trial[key], dtype=float)
    if arr.ndim != 1 or arr.shape[0] < stop + 1:
        return None
    return arr[start : stop + 1]


def _windowed_cumulative_sum(
    increments: ArrayLike,
    time_s: ArrayLike,
    start_time_s: float,
    end_time_s: float,
) -> np.ndarray:
    """Cumulative sum strictly over ``[start_time_s, end_time_s]``.

    Returns ``0.0`` at and before ``start_time_s``, accumulates finite
    increments strictly after ``start_time_s`` through ``end_time_s``, and
    remains constant at the ``end_time_s`` total for later frames.
    """
    inc = np.asarray(increments, dtype=float).reshape(-1)
    t = np.asarray(time_s, dtype=float).reshape(-1)
    if inc.size != t.size:
        raise ValueError("increments and time_s must have the same length.")
    if not np.isfinite(start_time_s):
        return np.full(inc.size, np.nan)
    start_hits = np.flatnonzero(np.isfinite(t) & (t >= start_time_s - 1e-12))
    if start_hits.size == 0:
        return np.full(inc.size, np.nan)
    i0 = int(start_hits[0])
    if np.isfinite(end_time_s):
        end_hits = np.flatnonzero(np.isfinite(t) & (t <= end_time_s + 1e-12))
        i1 = int(end_hits[-1]) if end_hits.size else i0
    else:
        i1 = inc.size - 1
    out = np.zeros(inc.size, dtype=float)
    if i1 > i0:
        running = np.nancumsum(np.nan_to_num(inc[i0 + 1 : i1 + 1], nan=0.0))
        out[i0 + 1 : i1 + 1] = running
        if i1 + 1 < inc.size:
            out[i1 + 1 :] = running[-1]
    return out


def _decision_cumulative_sum(increments: ArrayLike, time_s: ArrayLike) -> np.ndarray:
    """Cumulative sum beginning at the configured decision anchor (time >= 0)."""
    inc = np.asarray(increments, dtype=float).reshape(-1)
    t = np.asarray(time_s, dtype=float).reshape(-1)
    if inc.size != t.size:
        raise ValueError("increments and time_s must have the same length.")
    out = np.zeros(inc.size, dtype=float)
    start = np.flatnonzero(np.isfinite(t) & (t >= -1e-12))
    if start.size == 0:
        return np.full(inc.size, np.nan)
    i0 = int(start[0])
    out[:i0] = 0.0
    out[i0:] = np.nancumsum(np.nan_to_num(inc[i0:], nan=0.0))
    return out


def _decision_cumulative_time(
    mask: ArrayLike, t_abs: ArrayLike, time_s: ArrayLike
) -> np.ndarray:
    """Accumulate elapsed decision time for frames satisfying ``mask``."""
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    ta = np.asarray(t_abs, dtype=float).reshape(-1)
    tr = np.asarray(time_s, dtype=float).reshape(-1)
    if not (mask.size == ta.size == tr.size):
        raise ValueError("mask, t_abs, and time_s must have equal length.")
    dt = np.zeros(mask.size, dtype=float)
    if mask.size > 1:
        delta = np.diff(ta)
        valid = np.isfinite(delta) & (delta > 0)
        dt[1:] = np.where(valid, delta, 0.0)
    return _decision_cumulative_sum(np.where(mask, dt, 0.0), tr)


def continuous_measures_for_trial(
    trial: Mapping[str, Any],
    ports: Mapping[str, ArrayLike],
    config: ContinuousMeasureConfig | None = None,
    *,
    measures: str | Sequence[str] | None = "standard",
    reversal_config: ReversalConfig | None = None,
) -> pd.DataFrame:
    """Compute the frame-by-frame movement measures of one trial.

    Signals that depend on the choice are signed the same way for left and
    right choices. Positive values point toward the chosen port. Positions
    along and across the choice axis are in port spacings, where 1 is the
    distance from the center port to the chosen port. The full set of
    measures and their units is listed by ``continuous_measure_catalog``.

    Parameters
    ----------
    trial : dict
        One trial from ``build_trials`` or ``load_session``. Needs
        ``centroid`` in pixels, ``events``, ``choice``, and frame times or
        ``framerate``. ``head_angle`` in radians and ``lin_vel`` in cm/s are
        used when present. Labels such as ``trial_type``, ``cue``,
        ``target``, ``error``, and ``session`` are copied to every row.
    ports : dict
        Positions of ``"center"``, ``"choice_L"``, and ``"choice_R"``, in
        pixels.
    config : ContinuousMeasureConfig or None, optional
        Window, smoothing, and speed settings. None uses the defaults.
    measures : str or sequence of str or None, optional
        A profile name such as ``"standard"`` or ``"all"``, or a list of
        measure names. Default is ``"standard"``.
    reversal_config : ReversalConfig or None, optional
        Settings for counting reversals. None builds them from ``config``.

    Returns
    -------
    pandas.DataFrame
        One row per video frame in the window. ``frame`` counts frames in
        the saved trial. ``time_s`` is time from ``start_event``, in seconds,
        negative before it. Event times are in seconds on the same clock.
        The settings used are stored in ``attrs``.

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
    >>> from erpa_dynamics.continuous.measures import continuous_measures_for_trial
    >>> frames = continuous_measures_for_trial(trials[0], ports)
    >>> frames[["frame", "time_s", "lin_speed", "choice_axis_progress_norm"]].iloc[[0, 10, 50]].round(2)
        frame  time_s  lin_speed  choice_axis_progress_norm
    0       0   -0.48       1.57                      -0.00
    10     10   -0.08       1.63                      -0.00
    50     50    1.52       2.57                       0.58
    """
    config = config or ContinuousMeasureConfig()
    n_full = _trial_length(trial)
    t_full = _full_time(trial, n_full)
    start, stop, anchor_time = _window_indices(trial, t_full, config)
    sl = slice(start, stop + 1)
    t_abs = t_full[sl]
    t = t_abs - anchor_time
    if t.size < 5:
        raise ValueError("Analysis window contains fewer than five frames.")

    centroid_full = np.asarray(trial["centroid"], dtype=float)
    if centroid_full.ndim != 2 or centroid_full.shape[1] != 2:
        raise ValueError("trial['centroid'] must have shape (n_frames, 2).")
    if centroid_full.shape[0] < stop + 1:
        raise ValueError("trial['centroid'] is shorter than the event window.")
    xy_raw = centroid_full[sl]

    center = _as_point(ports["center"], "ports['center']")
    left = _as_point(ports["choice_L"], "ports['choice_L']")
    right = _as_point(ports["choice_R"], "ports['choice_R']")
    choice = int(trial.get("choice", -1))
    if choice not in (0, 1):
        raise ValueError("trial['choice'] must be 0 (left) or 1 (right).")
    chosen = right if choice == 1 else left
    unchosen = left if choice == 1 else right
    side_sign = 1.0 if choice == 1 else -1.0

    geometry = diagnose_port_geometry(
        ports,
        cross_track_sign_tolerance=config.cross_track_sign_tolerance,
    )
    decision_axis, decision_span = _safe_unit(right - left)
    chosen_path_axis, chosen_distance = _safe_unit(chosen - center)
    if not np.isfinite(decision_span) or not np.isfinite(chosen_distance):
        raise ValueError("Port geometry is degenerate.")

    # Cross-track is perpendicular to the direct center-to-chosen path.  The
    # sign is oriented using the unchosen port only when that port has a
    # meaningful perpendicular component.  Near-collinear ports make this sign
    # effectively arbitrary, so surface a geometry diagnostic rather than
    # presenting the signal as unchosen-directed.
    cross_axis = np.array([-chosen_path_axis[1], chosen_path_axis[0]])
    unchosen_vector = unchosen - center
    cross_projection = float(np.dot(unchosen_vector, cross_axis))
    cross_projection_ratio = geometry.cross_track_projection_ratio
    if cross_projection < 0:
        cross_axis *= -1.0

    # One shared continuous definition supplies scalar and continuous angles.
    # Crop AFTER smoothing/differentiating the complete saved trial.
    angular_config = config.entry_config()
    angular_full = angular_measures_for_trial(trial, ports, angular_config)
    sigma_frames = _sigma_frames(t_abs, config.smooth_sigma_s)
    xy = angular_full["xy"][sl]
    rel = xy - center

    vx = angular_full["vx"][sl]
    vy = angular_full["vy"][sl]
    centroid_speed = np.hypot(vx, vy)

    # Canonical scalar linear speed uses the package-provided trace when
    # available, because it may already be converted to physical units.
    lin_vel_input = _get_optional_signal(trial, "lin_vel", start, stop)
    if lin_vel_input is None:
        lin_speed_raw = centroid_speed.copy()
        lin_speed_source = "derived_centroid_px_s"
    else:
        lin_speed_raw = lin_vel_input
        lin_speed_source = "trial_lin_vel"
    lin_speed = _smooth_1d(lin_speed_raw, sigma_frames)

    axis_position_norm = (rel @ decision_axis) / chosen_distance
    choice_axis_progress_norm = side_sign * axis_position_norm
    deviation_unchosen_axis_norm = -choice_axis_progress_norm

    # Reference the same geometric deviation coordinate to task landmarks.
    # The absolute signal can be non-zero at center entry because animals need
    # not enter the port perpendicular to the choice-port axis.  These
    # reference-corrected traces quantify subsequent change without replacing
    # the absolute geometric coordinate.
    def _value_at_relative_time(values: np.ndarray, event_time: float | None) -> float:
        if event_time is None or not np.isfinite(event_time):
            return np.nan
        valid = np.isfinite(t) & np.isfinite(values)
        if valid.sum() == 0:
            return np.nan
        tv = t[valid]
        yv = values[valid]
        order = np.argsort(tv, kind="stable")
        tv = tv[order]
        yv = yv[order]
        if event_time < tv[0] or event_time > tv[-1]:
            return np.nan
        if tv.size == 1:
            return float(yv[0]) if np.isclose(event_time, tv[0]) else np.nan
        return float(np.interp(float(event_time), tv, yv))

    deviation_center_entry_reference = _value_at_relative_time(
        deviation_unchosen_axis_norm, 0.0
    )
    center_exit_relative_time = _relative_event_time(
        trial, t_full, "center_exit", anchor_time
    )
    deviation_center_exit_reference = _value_at_relative_time(
        deviation_unchosen_axis_norm, center_exit_relative_time
    )
    deviation_from_center_entry_norm = (
        deviation_unchosen_axis_norm - deviation_center_entry_reference
    )
    deviation_from_center_exit_norm = (
        deviation_unchosen_axis_norm - deviation_center_exit_reference
    )
    along_chosen_norm = (rel @ chosen_path_axis) / chosen_distance
    cross_raw_norm = (rel @ cross_axis) / chosen_distance
    # Orient cross-track consistently: + toward port wall, - into arena
    # (rat body centroid sits on the arena side, so median cross-track < 0).
    finite_ct = cross_raw_norm[np.isfinite(cross_raw_norm)]
    wall_sign = 1.0 if (finite_ct.size == 0 or float(np.median(finite_ct)) < 0.0) else -1.0
    cross_track_offset_norm = wall_sign * cross_raw_norm

    choice_axis_velocity_norm_s = _gradient_segments(choice_axis_progress_norm, t_abs)
    unchosen_axis_velocity_norm_s = -choice_axis_velocity_norm_s
    along_chosen_velocity_norm_s = _gradient_segments(along_chosen_norm, t_abs)
    cross_track_velocity_norm_s = _gradient_segments(cross_track_offset_norm, t_abs)

    dist_chosen_norm = np.linalg.norm(chosen[None, :] - xy, axis=1) / chosen_distance
    dist_unchosen_norm = (
        np.linalg.norm(unchosen[None, :] - xy, axis=1) / chosen_distance
    )
    proximity_choice_contrast = dist_unchosen_norm - dist_chosen_norm
    radial_speed_chosen_norm_s = -_gradient_segments(dist_chosen_norm, t_abs)
    radial_speed_unchosen_norm_s = -_gradient_segments(dist_unchosen_norm, t_abs)

    path_angle = angular_full["path_angle"][sl]
    path_turn_angle = angular_full["path_turn_angle"][sl]
    path_turn_rate = angular_full["path_turn_rate"][sl]
    abs_path_turn_rate = np.abs(path_turn_rate)
    curvature = np.divide(
        path_turn_rate,
        centroid_speed,
        out=np.full_like(path_turn_rate, np.nan),
        where=centroid_speed >= float(config.curvature_speed_floor_px_s),
    )

    movement_unit = np.column_stack([np.cos(path_angle), np.sin(path_angle)])
    to_chosen = _unit_vectors_to_port(xy, chosen)
    to_unchosen = _unit_vectors_to_port(xy, unchosen)
    movement_to_chosen = np.einsum("ij,ij->i", movement_unit, to_chosen)
    movement_to_unchosen = np.einsum("ij,ij->i", movement_unit, to_unchosen)
    movement_choice_contrast = movement_to_chosen - movement_to_unchosen
    movement_choice_rate = _gradient_segments(movement_choice_contrast, t_abs)

    head_angle = angular_full["head_angle"][sl]

    head_turn_angle = angular_full["head_turn_angle"][sl]
    head_yaw_rate = angular_full["head_yaw_rate"][sl]
    head_vec = np.column_stack([np.cos(head_angle), np.sin(head_angle)])

    heading_to_chosen_axis = head_vec @ (side_sign * decision_axis)
    heading_to_chosen = np.einsum("ij,ij->i", head_vec, to_chosen)
    heading_to_unchosen = np.einsum("ij,ij->i", head_vec, to_unchosen)
    heading_choice_contrast = heading_to_chosen - heading_to_unchosen
    heading_choice_rate = _gradient_segments(heading_choice_contrast, t_abs)

    head_path_misalignment = angular_full["head_path_misalignment"][sl]
    head_path_alignment = angular_full["head_path_alignment"][sl]

    # Explicit task-relative angular errors. These preserve sign and are easier
    # to interpret than cosine alignment when visualizing reversals.
    unchosen_bearing = np.arctan2(to_unchosen[:, 1], to_unchosen[:, 0])
    chosen_axis_angle = float(
        np.arctan2((side_sign * decision_axis)[1], (side_sign * decision_axis)[0])
    )
    heading_error_chosen_rad = angular_full["heading_error_chosen_rad"][sl]
    heading_error_unchosen_rad = wrap_angle(head_angle - unchosen_bearing)
    head_choice_axis_angle_rad = wrap_angle(head_angle - chosen_axis_angle)
    path_choice_axis_angle_rad = wrap_angle(path_angle - chosen_axis_angle)
    abs_head_yaw_rate = np.abs(head_yaw_rate)
    abs_curvature = np.abs(curvature)

    distance_from_center_norm = np.linalg.norm(rel, axis=1) / chosen_distance
    distance_from_direct_choice_path_norm = np.abs(cross_track_offset_norm)
    proximity_choice_rate = _gradient_segments(proximity_choice_contrast, t_abs)

    # Cumulative turning and path length integrated strictly over
    # [center_entry, choice_entry]. Missing angular increments are treated as
    # zero increments but remain missing in the instantaneous trace.
    frame_step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    step_px = np.r_[0.0, frame_step]
    center_entry_rel = _relative_event_time(
        trial, t_full, "center_entry", anchor_time
    )
    choice_entry_rel = _relative_event_time(
        trial, t_full, "choice_entry", anchor_time
    )
    # Cumulative measures treat a missing frame as contributing zero. A trial
    # with a gap therefore reads as low-turning or short-path rather than as
    # incomplete, and nothing downstream can tell the two apart. That is
    # correct for a running sum and worth knowing before comparing totals
    # across trials. erpa.core.pose_qc reports which trials have gaps, and the
    # loader's max_gap option will make the gaps visible here as NaN.
    cumulative_path_px = _windowed_cumulative_sum(
        step_px, t, center_entry_rel, choice_entry_rel
    )
    cumulative_abs_head_turn = _windowed_cumulative_sum(
        np.abs(head_turn_angle), t, center_entry_rel, choice_entry_rel
    )
    cumulative_abs_path_turn = _windowed_cumulative_sum(
        np.abs(path_turn_angle), t, center_entry_rel, choice_entry_rel
    )

    # Decision-anchored integrated signals stay at zero in the pre-entry context.
    step_norm = step_px / chosen_distance
    choice_step = np.r_[0.0, np.abs(np.diff(choice_axis_progress_norm))]
    cross_step = np.r_[0.0, np.abs(np.diff(cross_track_offset_norm))]
    decision_cumulative_path_norm = _decision_cumulative_sum(step_norm, t)
    decision_cumulative_abs_choice_axis_motion_norm = _decision_cumulative_sum(
        choice_step, t
    )
    decision_cumulative_abs_xtrack_motion_norm = _decision_cumulative_sum(
        cross_step, t
    )
    decision_cumulative_abs_path_turn_rad = _decision_cumulative_sum(
        np.abs(path_turn_angle), t
    )
    decision_cumulative_abs_head_turn_rad = _decision_cumulative_sum(
        np.abs(head_turn_angle), t
    )

    moving_unchosen = unchosen_axis_velocity_norm_s > float(
        config.choice_reversal_speed_floor_norm_s
    )
    heading_unchosen = heading_choice_contrast < 0.0
    low_speed = centroid_speed < float(config.min_path_speed_px_s)
    decision_cumulative_unchosen_path_norm = _decision_cumulative_sum(
        np.where(moving_unchosen, step_norm, 0.0), t
    )
    decision_time_moving_unchosen_s = _decision_cumulative_time(
        moving_unchosen, t_abs, t
    )
    decision_time_heading_unchosen_s = _decision_cumulative_time(
        heading_unchosen, t_abs, t
    )
    decision_low_speed_time_s = _decision_cumulative_time(low_speed, t_abs, t)

    # Use the straight distance from the port center to the onset position
    # plus path traveled AFTER onset. decision_cumulative_path_norm includes
    # the step into onset when pre-entry context exists, so subtract its onset
    # value. This gives efficiency 1 and excess length 0 at onset.
    post = np.isfinite(t) & (t >= -1e-12)
    onset_idx = np.flatnonzero(post)
    path_efficiency = np.full(t.size, np.nan)
    excess_path_length_norm = np.full(t.size, np.nan)
    if onset_idx.size:
        i0 = int(onset_idx[0])
        onset_offset_norm = float(distance_from_center_norm[i0])
        path_after_onset_norm = (
            decision_cumulative_path_norm - decision_cumulative_path_norm[i0]
        )
        denom = onset_offset_norm + path_after_onset_norm

        # Check observed positions. Ignore the step INTO onset, including a
        # missing pre-frame.
        observed = np.isfinite(xy_raw).all(axis=1)
        missing_step = (~observed[:-1] | ~observed[1:]
                        | ~np.isfinite(frame_step))
        gap_since_onset = np.zeros(t.size, dtype=bool)
        gap_since_onset[i0] = not observed[i0]
        if i0 + 1 < t.size:
            gap_since_onset[i0 + 1:] = (
                np.cumsum(missing_step[i0:]) > 0
            ) | gap_since_onset[i0]
        reliable = post & ~gap_since_onset & np.isfinite(onset_offset_norm)

        valid_eff = reliable & (denom > _EPS)
        path_efficiency[valid_eff] = distance_from_center_norm[valid_eff] / denom[valid_eff]
        at_origin = reliable & (denom <= _EPS) & (distance_from_center_norm <= _EPS)
        path_efficiency[at_origin] = 1.0
        excess_path_length_norm[reliable] = np.maximum(
            denom[reliable] - distance_from_center_norm[reliable], 0.0
        )

        bad = np.isfinite(path_efficiency) & (path_efficiency > 1.0 + 1e-6)
        if bad.any():
            warnings.warn(
                f"path_efficiency exceeded 1.0 at {int(bad.sum())} frame(s) "
                f"(max {float(path_efficiency[bad].max()):.4f}) on trial "
                f"{trial.get('idx', trial.get('trial', '?'))}; "
                "check upstream position/gap handling.",
                RuntimeWarning,
            )

    # Retrospective descriptive recovery traces. They intentionally use the global
    # peak excursion and are therefore for visualization, not early prediction.
    post_indices = np.flatnonzero(post & np.isfinite(deviation_unchosen_axis_norm))
    post_peak_recovery_norm = np.full(t.size, np.nan)
    path_distance_after_peak_deviation_norm = np.full(t.size, np.nan)
    if post_indices.size:
        peak_idx = int(
            post_indices[np.nanargmax(deviation_unchosen_axis_norm[post_indices])]
        )
        peak_value = float(deviation_unchosen_axis_norm[peak_idx])
        after = np.arange(t.size) >= peak_idx
        post_peak_recovery_norm[after] = (
            peak_value - deviation_unchosen_axis_norm[after]
        )
        path_distance_after_peak_deviation_norm[after] = (
            decision_cumulative_path_norm[after]
            - decision_cumulative_path_norm[peak_idx]
        )

    frame_indices = np.arange(start, stop + 1, dtype=int)
    event_times_s = {
        event: _relative_event_time(trial, t_full, event, anchor_time)
        for event in ("center_entry", "center_exit", "choice_entry")
    }
    result = pd.DataFrame(
        {
            "idx": int(trial.get("idx", -1)),
            "trial": int(trial.get("trial", -1)),
            "choice": choice,
            **{name: trial[name] for name in TRIAL_METADATA_COLUMNS if name in trial},
            "frame": frame_indices,
            "time_abs_s": t_abs,
            "time_s": t,
            "center_entry_time_s": event_times_s["center_entry"],
            "center_exit_time_s": event_times_s["center_exit"],
            "choice_entry_time_s": event_times_s["choice_entry"],
            "x_raw": xy_raw[:, 0],
            "y_raw": xy_raw[:, 1],
            "x": xy[:, 0],
            "y": xy[:, 1],
            "centroid_vx_px_s": vx,
            "centroid_vy_px_s": vy,
            "centroid_speed_px_s": centroid_speed,
            "lin_speed_raw": lin_speed_raw,
            "lin_speed": lin_speed,
            "axis_position_norm": axis_position_norm,
            "choice_axis_progress_norm": choice_axis_progress_norm,
            "deviation_unchosen_axis_norm": deviation_unchosen_axis_norm,
            "deviation_from_center_entry_norm": deviation_from_center_entry_norm,
            "deviation_from_center_exit_norm": deviation_from_center_exit_norm,
            "along_chosen_norm": along_chosen_norm,
            "cross_track_offset_norm": cross_track_offset_norm,
            "choice_axis_velocity_norm_s": choice_axis_velocity_norm_s,
            "unchosen_axis_velocity_norm_s": unchosen_axis_velocity_norm_s,
            "along_chosen_velocity_norm_s": along_chosen_velocity_norm_s,
            "cross_track_velocity_norm_s": cross_track_velocity_norm_s,
            "distance_chosen_norm": dist_chosen_norm,
            "distance_unchosen_norm": dist_unchosen_norm,
            "proximity_choice_contrast": proximity_choice_contrast,
            "proximity_choice_rate": proximity_choice_rate,
            "distance_from_center_norm": distance_from_center_norm,
            "distance_from_direct_choice_path_norm": distance_from_direct_choice_path_norm,
            "radial_speed_chosen_norm_s": radial_speed_chosen_norm_s,
            "radial_speed_unchosen_norm_s": radial_speed_unchosen_norm_s,
            "path_angle": path_angle,
            "path_turn_angle": path_turn_angle,
            "path_turn_rate": path_turn_rate,
            "abs_path_turn_rate": abs_path_turn_rate,
            "curvature_rad_px": curvature,
            "abs_curvature_rad_px": abs_curvature,
            "path_choice_axis_angle_rad": path_choice_axis_angle_rad,
            "movement_to_chosen": movement_to_chosen,
            "movement_to_unchosen": movement_to_unchosen,
            "movement_choice_contrast": movement_choice_contrast,
            "movement_choice_rate": movement_choice_rate,
            "head_angle": head_angle,
            "head_turn_angle": head_turn_angle,
            "head_yaw_rate": head_yaw_rate,
            "abs_head_yaw_rate": abs_head_yaw_rate,
            "heading_to_chosen_axis": heading_to_chosen_axis,
            "heading_to_chosen": heading_to_chosen,
            "heading_to_unchosen": heading_to_unchosen,
            "heading_choice_contrast": heading_choice_contrast,
            "heading_choice_rate": heading_choice_rate,
            "heading_error_chosen_rad": heading_error_chosen_rad,
            "heading_error_unchosen_rad": heading_error_unchosen_rad,
            "head_choice_axis_angle_rad": head_choice_axis_angle_rad,
            "head_path_misalignment": head_path_misalignment,
            "head_path_alignment": head_path_alignment,
            "cumulative_path_px": cumulative_path_px,
            "cumulative_abs_head_turn_rad": cumulative_abs_head_turn,
            "cumulative_abs_path_turn_rad": cumulative_abs_path_turn,
            "decision_cumulative_path_norm": decision_cumulative_path_norm,
            "decision_cumulative_abs_choice_axis_motion_norm": decision_cumulative_abs_choice_axis_motion_norm,
            "decision_cumulative_abs_xtrack_motion_norm": decision_cumulative_abs_xtrack_motion_norm,
            "decision_cumulative_abs_path_turn_rad": decision_cumulative_abs_path_turn_rad,
            "decision_cumulative_abs_head_turn_rad": decision_cumulative_abs_head_turn_rad,
            "decision_cumulative_unchosen_path_norm": decision_cumulative_unchosen_path_norm,
            "decision_time_moving_unchosen_s": decision_time_moving_unchosen_s,
            "decision_time_heading_unchosen_s": decision_time_heading_unchosen_s,
            "decision_low_speed_time_s": decision_low_speed_time_s,
            "path_efficiency": path_efficiency,
            "excess_path_length_norm": excess_path_length_norm,
            "post_peak_recovery_norm": post_peak_recovery_norm,
            "path_distance_after_peak_deviation_norm": path_distance_after_peak_deviation_norm,
        }
    )

    extra_angles = {
        name: angular_full[name][sl]
        for name in (*ANGLE_FRAME_COLUMNS, "head_path_alignment_invariant", "path_error_chosen_rad")
    }
    head_chosen = np.asarray(extra_angles["head_angle_chosen_rad"], dtype=float)
    path_chosen = np.asarray(extra_angles["path_angle_chosen_rad"], dtype=float)
    extra_angles["head_to_chosen_cos"] = np.cos(head_chosen)
    extra_angles["head_to_chosen_sin"] = np.sin(head_chosen)
    extra_angles["path_to_chosen_cos"] = np.cos(path_chosen)
    extra_angles["path_to_chosen_sin"] = np.sin(path_chosen)
    result = pd.concat([result, pd.DataFrame(extra_angles, index=result.index)], axis=1)
    rcfg = reversal_config or ReversalConfig(
        choice_axis_floor_norm_s=config.choice_reversal_speed_floor_norm_s,
        head_yaw_floor_rad_s=config.heading_reversal_rate_floor_rad_s,
        min_path_speed_px_s=config.min_path_speed_px_s,
    )
    if np.isfinite([event_times_s["center_entry"], event_times_s["choice_entry"]]).all() and event_times_s["choice_entry"] > event_times_s["center_entry"]:
        count_frame, reversal_qc = reversal_traces(result, config=rcfg)
    else:
        # Missing entry/choice bounds leave reversal counts unavailable without
        # discarding other continuous values in the selected analysis window.
        count_frame = pd.DataFrame({c: np.full(len(result), np.nan) for m in REVERSAL_MEASURES for c in (m.count, m.event)})
        reversal_qc = {"reason": "missing or invalid center-entry/choice-entry bounds"}
    result = pd.concat([result, count_frame], axis=1)

    result.attrs.update(
        {
            "reversal_algorithm": REVERSAL_ALGORITHM,
            "reversal_config": asdict(rcfg),
            "reversal_qc": reversal_qc,
            "lin_speed_source": lin_speed_source,
            "start_event": config.start_event,
            "end_event": config.end_event,
            "pre_s": config.pre_s,
            "post_s": config.post_s,
            "smooth_sigma_s": config.smooth_sigma_s,
            "angular_algorithm": ANGULAR_ALGORITHM,
            "angular_config": asdict(angular_config),
            "angular_context": "full_saved_trial_before_output_crop",
            "chosen_port": "choice_R" if choice == 1 else "choice_L",
            "time_zero": config.start_event,
            "coordinate_unit": config.coordinate_unit,
            "linear_unit": config.linear_unit or config.coordinate_unit,
            "event_times_s": event_times_s,
            "cross_track_projection_ratio": cross_projection_ratio,
            "port_geometry": geometry.as_dict(),
            "primary_unchosen_position_measure": PRIMARY_UNCHOSEN_DEVIATION_MEASURE,
        }
    )
    return _select_output_columns(
        result,
        measures=measures,

    )


def build_continuous_measure_table(
    trials: Sequence[Mapping[str, Any]],
    ports: Mapping[str, ArrayLike],
    config: ContinuousMeasureConfig | None = None,
    *,
    measures: str | Sequence[str] | None = "standard",
    reversal_config: ReversalConfig | None = None,
    skip_invalid: bool = True,
) -> pd.DataFrame:
    """Compute the frame-by-frame movement measures for many trials.

    Each trial is measured with ``continuous_measures_for_trial``. The
    results are stacked into one table.

    Parameters
    ----------
    trials : sequence of dict
        Trials from ``build_trials`` or ``load_session``.
    ports : dict
        Positions of ``"center"``, ``"choice_L"``, and ``"choice_R"``, in
        pixels.
    config : ContinuousMeasureConfig or None, optional
        Window, smoothing, and speed settings. None uses the defaults.
    measures : str or sequence of str or None, optional
        A profile name or a list of measure names. Default is
        ``"standard"``.
    reversal_config : ReversalConfig or None, optional
        Settings for counting reversals.
    skip_invalid : bool, optional
        True skips trials that cannot be measured, with one warning. False
        raises the first error. Default is True.

    Returns
    -------
    pandas.DataFrame
        One row per frame of every measured trial. Empty when no trial can
        be measured.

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
    >>> from erpa_dynamics.continuous.measures import (ContinuousMeasureConfig,
    ...     build_continuous_measure_table)
    >>> config = ContinuousMeasureConfig.inference(linear_unit="cm")
    >>> table = build_continuous_measure_table(trials, ports, config)
    >>> table["trial"].nunique()
    12
    >>> table.attrs["linear_unit"]
    'cm'
    """
    config = config or ContinuousMeasureConfig()
    geometry = diagnose_port_geometry(
        ports,
        cross_track_sign_tolerance=config.cross_track_sign_tolerance,
    )
    trial_config = config

    frames: list[pd.DataFrame] = []
    skipped: list[tuple[int, str]] = []
    for position, trial in enumerate(trials):
        trial_for_analysis = dict(trial)
        trial_for_analysis.setdefault("idx", position)
        try:
            frames.append(
                continuous_measures_for_trial(
                    trial_for_analysis,
                    ports,
                    trial_config,
                    measures=measures,

                    reversal_config=reversal_config,
                )
            )
        except (KeyError, ValueError, IndexError) as exc:
            if not skip_invalid:
                raise
            skipped.append((int(trial_for_analysis.get("idx", position)), str(exc)))

    if skipped:
        preview = "; ".join(f"{idx}: {reason}" for idx, reason in skipped[:3])
        suffix = "" if len(skipped) <= 3 else f"; ... ({len(skipped)} total)"
        warnings.warn(
            f"Skipped invalid continuous-measure trials: {preview}{suffix}",
            UserWarning,
            stacklevel=2,
        )
    if not frames:
        return pd.DataFrame()
    table = pd.concat(frames, ignore_index=True)
    table.attrs.update(frames[0].attrs)
    speed_sources = {
        str(frame.attrs.get("lin_speed_source", "unknown")) for frame in frames
    }
    table.attrs["lin_speed_source"] = (
        next(iter(speed_sources)) if len(speed_sources) == 1 else "mixed"
    )
    # These attributes vary by trial and are represented explicitly by columns
    # in the concatenated table.
    table.attrs.pop("event_times_s", None)
    table.attrs.pop("reversal_qc", None)
    table.attrs["chosen_port"] = "per_trial"
    table.attrs["n_trials"] = len(frames)
    table.attrs["measure_selection"] = measures

    table.attrs["port_geometry"] = geometry.as_dict()
    return table

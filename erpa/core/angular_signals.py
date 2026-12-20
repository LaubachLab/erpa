"""Shared continuous head/centroid directions and their task-coordinate frames.

Both scalar entry measures and ERPA Dynamics call this module. Calculations use
the full saved trial before an output window is selected. Input heading remains
the raw session heading; it is not replaced in the trial dictionary.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from .angular_frames import angular_frames, wrap

ANGULAR_ALGORITHM = "continuous_head_centroid_v1"
ANGLE_FRAME_COLUMNS = tuple(
    f"{subject}_{frame}_rad"
    for frame in ("axis", "chosen", "target")
    for subject in ("head_angle", "path_angle", "head_path_misalignment")
)
ENTRY_ANGLE_COLUMNS = (
    "head_angle", "path_angle", "head_path_misalignment", "head_path_alignment",
    *ANGLE_FRAME_COLUMNS, "heading_error_chosen_rad", "path_error_chosen_rad",
)


@dataclass(frozen=True)
class EntryMeasureConfig:
    """Settings for head-direction and movement-direction signals.

    These settings control how centroid position and head direction are
    smoothed before directions and turning rates are computed. Both the
    entry scalar measures and the continuous measures use them. They do not
    affect the saved linear speed of a trial.

    Parameters
    ----------
    min_path_speed_px_s : float, optional
        Lowest centroid speed at which a movement direction is defined, in
        pixels per second. Slower frames get a missing movement direction.
        Default is 2.0.
    max_gap_frames : float, optional
        Largest gap between two samples, as a multiple of the typical
        frame interval, that still counts as continuous tracking. Longer
        gaps split the signal into separate runs. Smoothing and rates are
        never computed across a split. Must be larger than 1. Default is 1.5.
    smooth_sigma_s : float or None, optional
        Width of the Gaussian smoothing applied to position and head
        direction, in seconds. None or 0 turns smoothing off.
        Default is 0.025.

    Raises
    ------
    ValueError
        If a value is negative, not finite, or if ``max_gap_frames`` is not
        larger than 1.

    Examples
    --------
    >>> from erpa.core.angular_signals import EntryMeasureConfig
    >>> EntryMeasureConfig()
    EntryMeasureConfig(min_path_speed_px_s=2.0, max_gap_frames=1.5, smooth_sigma_s=0.025)

    Turn smoothing off and require faster movement before a direction is
    defined.

    >>> EntryMeasureConfig(min_path_speed_px_s=20.0, smooth_sigma_s=None)
    EntryMeasureConfig(min_path_speed_px_s=20.0, max_gap_frames=1.5, smooth_sigma_s=None)
    """

    min_path_speed_px_s: float = 2.0
    max_gap_frames: float = 1.5
    smooth_sigma_s: float | None = 0.025

    def __post_init__(self):
        if not np.isfinite(self.min_path_speed_px_s) or self.min_path_speed_px_s < 0:
            raise ValueError("min_path_speed_px_s must be finite and nonnegative.")
        if not np.isfinite(self.max_gap_frames) or self.max_gap_frames <= 1:
            raise ValueError("max_gap_frames must exceed one and be finite.")
        if self.smooth_sigma_s is not None and (
            not np.isfinite(self.smooth_sigma_s) or self.smooth_sigma_s < 0
        ):
            raise ValueError("smooth_sigma_s must be None or finite and nonnegative.")


def full_time(trial: Mapping, n: int) -> np.ndarray:
    """Return the time of each video frame in a trial, in seconds.

    Recorded frame times are used when the trial has them. The function
    looks for the keys ``"timestamps"``, ``"frame_times"``, ``"time"``, and
    ``"t"`` in that order. A set of times is accepted only when it has one
    value per frame, has no missing values, and always increases. Otherwise
    the times are built from the trial's frame rate, starting at zero.

    Parameters
    ----------
    trial : dict
        One trial. Must contain recorded times or a positive ``"framerate"``
        in frames per second (Hz).
    n : int
        Number of video frames in the trial.

    Returns
    -------
    numpy.ndarray, shape (n,)
        Time of each frame, in seconds.

    Raises
    ------
    ValueError
        If the trial has no usable times and no positive frame rate.

    Examples
    --------
    A trial with no recorded times, filmed at 25 frames per second.

    >>> from erpa.core.angular_signals import full_time
    >>> full_time({"framerate": 25.0}, 4)
    array([0.  , 0.04, 0.08, 0.12])

    A trial whose recorded times start before the event of interest.

    >>> full_time({"t": [-0.08, -0.04, 0.0, 0.04], "framerate": 25.0}, 4)
    array([-0.08, -0.04,  0.  ,  0.04])
    """
    for key in ("timestamps", "frame_times", "time", "t"):
        if key in trial:
            t = np.asarray(trial[key], dtype=float).reshape(-1)
            if len(t) == n and np.isfinite(t).all() and np.all(np.diff(t) > 0):
                return t
    fps = float(trial.get("framerate", np.nan))
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Trial has no valid timestamps and no positive 'framerate'.")
    return np.arange(n, dtype=float) / fps


def _runs(valid, time, max_gap_frames):
    idx = np.flatnonzero(valid)
    if not len(idx):
        return []
    cadence = np.median(np.diff(time)) if len(time) > 1 else np.nan
    split = np.diff(idx) != 1
    if np.isfinite(cadence):
        split |= np.diff(time[idx]) > max_gap_frames * cadence + 1e-12
    return np.split(idx, np.flatnonzero(split) + 1)


def _smooth_runs(values, time, cfg, *, angular=False):
    values = np.asarray(values, dtype=float)
    out = np.full_like(values, np.nan)
    valid = np.isfinite(values)
    if values.ndim == 2:
        valid = valid.all(axis=1)
    cadence = np.median(np.diff(time)) if len(time) > 1 else np.nan
    sigma = (cfg.smooth_sigma_s / cadence
             if cfg.smooth_sigma_s and np.isfinite(cadence) else 0.0)
    for run in _runs(valid, time, cfg.max_gap_frames):
        y = values[run]
        if angular:
            y = np.unwrap(y)
        # Signals shorter than five samples are not smoothed.
        if sigma > 0 and len(values) >= 5:
            y = gaussian_filter1d(y, sigma=sigma, axis=0, mode="nearest")
        out[run] = y
    return out


def _derivative_runs(values, time, cfg):
    out = np.full_like(values, np.nan)
    valid = np.isfinite(values)
    if values.ndim == 2:
        valid = valid.all(axis=1)
    for run in _runs(valid, time, cfg.max_gap_frames):
        if len(run) > 1:
            # Differentiation is translation invariant. Centering removes
            # cancellation error that otherwise invents tiny velocities for
            # an exactly stationary coordinate on an irregular time grid.
            centered = values[run] - values[run[0]]
            out[run] = np.gradient(centered, time[run], axis=0,
                                   edge_order=2 if len(run) >= 3 else 1)
    return out


def _angular_kinematics(unwrapped, time, cfg):
    """Turning within observed runs; never take an increment across a gap."""
    turns = np.full_like(unwrapped, np.nan)
    for run in _runs(np.isfinite(unwrapped), time, cfg.max_gap_frames):
        turns[run[1:]] = wrap(np.diff(unwrapped[run]))
    rate = _derivative_runs(unwrapped, time, cfg)
    return turns, rate


def angular_measures_for_trial(trial, ports, config=None):
    """Compute head direction, movement direction, and turning for one trial.

    The centroid track is smoothed first. Velocity, speed, and movement
    direction come from the smoothed track. Movement direction is defined
    only in frames where the centroid moves at least
    ``min_path_speed_px_s``. Head direction is smoothed in the same way.
    Turning rates are computed only within runs of continuous tracking.
    The calculation describes the movement. It does not predict the choice.

    Parameters
    ----------
    trial : dict
        One trial from ``build_trials`` or ``load_session``. Must contain
        ``"centroid"``, an array of shape (n_frames, 2) in pixels, and
        ``"choice"``, 0 for left or 1 for right. ``"head_angle"`` in
        radians and ``"target"`` are used when present. Frame times come
        from ``full_time``.
    ports : dict
        Port positions in pixels. Must contain ``"choice_L"`` and
        ``"choice_R"``.
    config : EntryMeasureConfig or None, optional
        Smoothing and speed settings. None uses the defaults.

    Returns
    -------
    dict of str to numpy.ndarray
        One value per video frame for each signal:

        * ``time``: frame time, in seconds.
        * ``xy``: smoothed centroid position, shape (n_frames, 2), in pixels.
        * ``vx``, ``vy``, ``centroid_speed``: centroid velocity and speed, in
          pixels per second.
        * ``head_angle``, ``path_angle``: head and movement direction, in
          radians, wrapped to ``[-pi, pi)``.
        * ``head_angle_unwrapped``, ``path_angle_unwrapped``: the same
          directions without wrapping, in radians.
        * ``head_turn_angle``, ``path_turn_angle``: change in direction
          since the previous frame, in radians.
        * ``head_yaw_rate``, ``path_turn_rate``: rate of turning, in radians
          per second.
        * ``head_path_misalignment``: head minus movement direction, in
          radians. ``head_path_alignment`` is its cosine, from -1 to 1.
        * Task-frame angles from ``angular_frames``, in radians.
        * ``heading_error_chosen_rad``, ``path_error_chosen_rad``: angle
          between the head or movement direction and the direct line to the
          chosen port, in radians.

    Raises
    ------
    ValueError
        If ``trial["centroid"]`` does not have shape (n_frames, 2).

    Examples
    --------
    An animal runs at constant speed toward the right port, facing the
    direction it moves.

    >>> import numpy as np
    >>> from erpa.core.angular_signals import angular_measures_for_trial
    >>> ports = {"choice_L": (900.0, 180.0), "choice_R": (900.0, 520.0)}
    >>> n_frames = 20                                   # 0.8 s at 25 Hz
    >>> x = np.linspace(840.0, 880.0, n_frames)         # pixels
    >>> y = np.linspace(350.0, 500.0, n_frames)
    >>> trial = {"centroid": np.c_[x, y], "framerate": 25.0, "choice": 1,
    ...          "head_angle": np.full(n_frames, np.arctan2(150.0, 40.0))}
    >>> out = angular_measures_for_trial(trial, ports)
    >>> round(float(np.median(out["centroid_speed"])), 1)      # pixels per second
    204.3
    >>> round(float(np.rad2deg(np.nanmedian(out["path_angle_axis_rad"]))), 1)
    75.1
    >>> round(float(np.nanmedian(out["head_path_alignment"])), 3)
    1.0
    """
    cfg = config or EntryMeasureConfig()
    xy_raw = np.asarray(trial.get("centroid", []), dtype=float)
    if xy_raw.ndim != 2 or xy_raw.shape[1] != 2 or not len(xy_raw):
        raise ValueError("trial['centroid'] must have shape (n_frames, 2).")
    n = len(xy_raw)
    time = full_time(trial, n)
    xy = _smooth_runs(xy_raw, time, cfg)
    velocity = _derivative_runs(xy, time, cfg)
    speed = np.hypot(velocity[:, 0], velocity[:, 1])
    path = np.arctan2(velocity[:, 1], velocity[:, 0])
    valid_path = np.isfinite(speed) & (speed > 0) & (speed >= cfg.min_path_speed_px_s)
    path = np.where(valid_path, wrap(path), np.nan)
    path_unwrapped = np.full(n, np.nan)
    for run in _runs(np.isfinite(path), time, cfg.max_gap_frames):
        path_unwrapped[run] = np.unwrap(path[run])

    h_raw = np.asarray(trial.get("head_angle", np.full(n, np.nan)), dtype=float)
    if h_raw.ndim != 1 or len(h_raw) != n:
        h_raw = np.full(n, np.nan)
    head_unwrapped = _smooth_runs(h_raw, time, cfg, angular=True)
    head = wrap(head_unwrapped)
    head_turn, head_rate = _angular_kinematics(head_unwrapped, time, cfg)
    path_turn, path_rate = _angular_kinematics(path_unwrapped, time, cfg)
    misalignment = wrap(head - path)
    target = trial.get("target")
    target = target if target is not None and not pd.isna(target) and target in (0, 1) else None
    frames = angular_frames(head, path, ports, trial["choice"], target)
    for name in ANGLE_FRAME_COLUMNS:
        frames.setdefault(name, np.full(n, np.nan))

    chosen = np.asarray(ports["choice_R" if trial["choice"] == 1 else "choice_L"], float)
    delta = chosen - xy
    bearing = np.arctan2(delta[:, 1], delta[:, 0])
    bearing = np.where(np.linalg.norm(delta, axis=1) > np.finfo(float).eps, bearing, np.nan)
    return {
        "time": time, "xy": xy, "vx": velocity[:, 0], "vy": velocity[:, 1],
        "centroid_speed": speed,
        "head_angle_unwrapped": head_unwrapped,
        "path_angle_unwrapped": path_unwrapped,
        "head_turn_angle": head_turn, "head_yaw_rate": head_rate,
        "path_turn_angle": path_turn, "path_turn_rate": path_rate,
        "head_angle": head, "path_angle": path,
        "head_path_misalignment": misalignment,
        "head_path_alignment": np.cos(misalignment),
        **frames,
        "heading_error_chosen_rad": wrap(head - bearing),
        "path_error_chosen_rad": wrap(path - bearing),
    }

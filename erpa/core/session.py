"""Session loading and trial construction.

This module loads SLEAP pose data and behavioral CSV files, computes per-frame
kinematic series, aligns data to task events, and builds trial dictionaries. It
also includes helpers for pose cleaning and figure-ready trial preparation.
"""

# The trial file follows one shared schema. See docs/input_formats.md.

import os
import warnings
import pathlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import h5py
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter

from erpa.core.angular_frames import wrap
from erpa.core.config import RIG_DEFAULTS, RigConfig

Trial = Dict[str, Any]
NodeData = Dict[str, np.ndarray]
SessionSeries = Dict[str, Any]
Ports = Dict[str, np.ndarray]
EpochWindows = Mapping[str, Tuple[int, int]]


class _UnsetType:
    """Sentinel type for arguments that defer to ``RigConfig`` values."""

    __slots__ = ()


# ==============================================================================
# CONFIGURATION
# ==============================================================================
#
# These module constants are the package defaults. They are sourced from
# erpa.core.config.RIG_DEFAULTS, the RigConfig field defaults.
# To change them for one session, pass a RigConfig to load_session rather
# than editing here.

# Video parameters
DEFAULT_FRAMERATE = RIG_DEFAULTS["framerate"]

# Velocity calculation parameters
DEFAULT_SMOOTHING_WINDOW = RIG_DEFAULTS["smoothing_window"]
DEFAULT_POLYNOMIAL_ORDER = RIG_DEFAULTS["poly_order"]
PIXEL_TO_CM_CONVERSION = 0.099930755788  # used when port scaling is unavailable

# Peak detection parameters
MIN_VELOCITY_THRESHOLD = RIG_DEFAULTS["min_velocity_threshold"]
MAX_VELOCITY_SEARCH_WINDOW = RIG_DEFAULTS["max_velocity_search_window"]
MIN_VELOCITY_SEARCH_WINDOW = RIG_DEFAULTS["min_velocity_search_window"]
MIN_REST_VELOCITY = RIG_DEFAULTS["min_rest_velocity"]
REST_VELOCITY_FRACTION = RIG_DEFAULTS["rest_velocity_fraction"]

# Outlier detection
POSE_OUTLIER_THRESHOLD = RIG_DEFAULTS["pose_outlier_threshold"]

_UNSET = _UnsetType()

# The shared trial file. Every row is one trial; the file has no index column.
# Times and durations are seconds on the behavior clock. target and choice code
# 0 for left and 1 for right. Other columns pass through as trial metadata.
BEHAVIOR_REQUIRED_COLUMNS = (
    "animal_id",
    "trial",
    "time",
    "sampling",
    "rt",
    "target",
    "choice",
    "error",
)
BEHAVIOR_OPTIONAL_COLUMNS = ("trial_type", "cue", "retrieval")
_TRIAL_ARRAY_FIELDS = {
    "idx",
    "centroid",
    "head_angle",
    "lin_vel",
    "ang_vel",
    "nodes",
    "t",
    "events",
    "event_times",
    "quant_error",
    "window",
    "framerate",
    "node_names",
    "timestamps",
    "frame_times",
    "_behavior_columns",
    "_behavior_metadata",
    "behavior_time_s",
    "decision_segment_valid",
}


# ==============================================================================
# FUNCTIONS
# ==============================================================================
def _clean_pose_outliers(
    positions: np.ndarray,
    threshold: float = 90,
    max_iterations: int = 20,
    require_return: bool = True,
    return_mask: bool = False,
):
    """Replace isolated pose jumps with interpolated values.

    A frame is flagged when the animal appears to jump more than ``threshold``
    pixels away and then return. The return is tested directly. Frame ``i`` is
    flagged only when the step into it and the step out of it both exceed the
    threshold, and the two neighbouring frames sit within the threshold of each
    other. That last condition is what separates a glitch from real movement.

    The neighbour-distance condition distinguishes an isolated out-and-back
    jump from sustained fast movement. The iteration limit bounds repeated
    flagging and interpolation. First and last frames are not flagged when
    ``require_return=True`` because they lack two neighbours. The optional
    mask identifies every replaced frame.

    Parameters
    ----------
    positions : numpy.ndarray
        Node positions with shape ``(n_frames, 2, 1)`` or ``(n_frames, 2)``.
    threshold : float, optional
        Maximum accepted frame-to-frame displacement in pixels. The same value
        bounds the distance between the two neighbours of a flagged frame.
    max_iterations : int, optional
        Cap on the flag-and-refill loop.
    require_return : bool, optional
        When ``True``, a frame is flagged only when the step into it and the
        step out of it both exceed the threshold and its two neighbours lie
        within the threshold of each other. With ``False``, both ends of every
        large step are flagged.
    return_mask : bool, optional
        When ``True``, also return a boolean array marking the frames that
        were replaced.

    Returns
    -------
    numpy.ndarray
        Cleaned positions, same shape as the input.
    numpy.ndarray
        Only when ``return_mask`` is ``True``. Boolean array of length
        ``n_frames`` marking replaced frames.

    Notes
    -----
    The criterion is deliberately conservative. When the animal moves fast
    enough that its two-frame displacement exceeds ``threshold``, no frame in
    that stretch can satisfy the return condition, so a genuine glitch landing
    inside a sprint can survive. Inspect trajectories for remaining finite
    jumps. The missingness screen in ``core.pose_qc`` does not automatically
    identify implausible coordinates when those coordinates are finite.
    """
    Y = np.array(positions, dtype=float, copy=True)
    shape = Y.shape
    if Y.ndim == 3:
        if shape[1] != 2 or shape[2] == 0:
            raise ValueError(
                f"positions must hold x and y on axis 1 and at least one track, got shape {shape}."
            )
        if shape[2] > 1:
            # compute_session_series and calculate_velocity both use track 0.
            # Cleaning only that track keeps the convention, but say so rather
            # than dropping the others without a word.
            warnings.warn(
                f"positions has {shape[2]} tracks; only the first is cleaned. "
                "The remaining tracks are returned unchanged.",
                stacklevel=2,
            )
        xy = Y[:, :, 0].copy()
    elif Y.ndim == 2 and shape[1] == 2:
        xy = Y.copy()
    else:
        raise ValueError(
            f"positions must have shape (n_frames, 2) or (n_frames, 2, n_tracks), got {shape}."
        )
    n = xy.shape[0]
    replaced = np.zeros(n, dtype=bool)
    converged = False

    for _ in range(max_iterations):
        step = np.linalg.norm(
            np.diff(xy, axis=0), axis=1
        )  # step[i] = |xy[i+1] - xy[i]|
        far = step > threshold
        if not far.any():
            converged = True
            break

        flagged = np.zeros(n, dtype=bool)
        if require_return:
            # Frame i is an outlier only when it sits far from both neighbours
            # and those neighbours sit close to each other. The second half is
            # the return test. Without it, sustained fast movement satisfies
            # the criterion on every interior frame, because consecutive steps
            # over the threshold are exactly what fast movement looks like.
            # A NaN bridge compares False, so an unresolved gap is never
            # flagged.
            bridge = np.linalg.norm(xy[2:] - xy[:-2], axis=1)  # |xy[i+1] - xy[i-1]|
            flagged[1:-1] = far[:-1] & far[1:] & (bridge <= threshold)
        else:
            flagged[1:] |= far
            flagged[:-1] |= far

        if not flagged.any():
            converged = True
            break

        xy[flagged] = np.nan
        replaced |= flagged
        xy = _fill_missing_values(xy)

    if max_iterations > 0 and not converged:
        # The budget can run out on data that is already clean, and the return
        # criterion deliberately leaves some large steps in place. Only report
        # frames that another pass would actually have rewritten.
        step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        far = step > threshold
        pending = np.zeros(n, dtype=bool)
        if far.any():
            if require_return:
                bridge = np.linalg.norm(xy[2:] - xy[:-2], axis=1)
                pending[1:-1] = far[:-1] & far[1:] & (bridge <= threshold)
            else:
                pending[1:] |= far
                pending[:-1] |= far
        if pending.any():
            warnings.warn(
                f"Pose cleaning stopped at max_iterations={max_iterations} with "
                f"{int(pending.sum())} frames still flagged. The trace is not "
                "fully cleaned; inspect it rather than assuming it is.",
                stacklevel=2,
            )

    if Y.ndim == 3:
        out = Y
        out[:, :, 0] = xy
    else:
        out = xy
    if return_mask:
        return out, replaced
    return out


def _compute_heading_from_pair(
    left: np.ndarray,
    right: np.ndarray,
    dist: float = 50,
    sign: int = 1,
    min_separation: float = 1.0,
) -> np.ndarray:
    """Compute a heading point from paired left and right nodes.

    The point is placed on the line perpendicular to the left-right axis at a
    fixed distance from the midpoint.

    The perpendicular is ``(dy, -dx)``. Call :func:`solve_heading_sign` on a
    session that has a nose node to confirm the sign convention for a given
    rig and model.

    Frames where the two nodes fall closer together than ``min_separation``
    return NaN because their heading is not defined reliably.

    Parameters
    ----------
    left : numpy.ndarray
        Left node positions with shape ``(n_frames, 2, 1)`` or ``(n_frames, 2)``.
    right : numpy.ndarray
        Right node positions with the same shape as ``left``.
    dist : float, optional
        Distance in pixels from the midpoint to the computed heading point.
        This does not affect the heading angle. It does affect the position of
        the returned point, so anything that measures distance from the
        heading point is sensitive to it.
    sign : int, optional
        Pass ``1`` or ``-1`` to flip the forward direction. Use
        :func:`solve_heading_sign` to determine it rather than guessing.
    min_separation : float, optional
        Minimum accepted left-right separation in pixels.

    Returns
    -------
    numpy.ndarray
        Heading-point coordinates with shape ``(n_frames, 2)``. Rows are NaN
        where the node pair was too close together to define a direction.
    """
    if sign not in (1, -1):
        raise ValueError("sign must be 1 or -1.")
    if not np.isfinite(min_separation) or min_separation <= 0:
        raise ValueError("min_separation must be finite and positive.")

    left = np.asarray(left, dtype=float).reshape(-1, 2)
    right = np.asarray(right, dtype=float).reshape(-1, 2)
    if left.shape != right.shape:
        raise ValueError("left and right must hold the same number of frames.")

    midpoint = (left + right) / 2.0
    direction = right - left

    # Rotate the left-right vector to point toward the front of the animal.
    normal = np.stack([direction[:, 1], -direction[:, 0]], axis=1) * sign

    magnitude = np.linalg.norm(normal, axis=1)
    usable = np.isfinite(magnitude) & (magnitude >= min_separation)

    heading_point = np.full_like(midpoint, np.nan)
    scaled = normal[usable] / magnitude[usable, None] * dist
    heading_point[usable] = midpoint[usable] + scaled
    return heading_point


def solve_heading_sign(
    left: np.ndarray,
    right: np.ndarray,
    reference: np.ndarray,
    max_reference_distance: Optional[float] = None,
) -> Tuple[int, float, int]:
    """Find which side of the ear line faces forward.

    An ear-only pose model has no point at the front of the head. Head
    direction is then taken perpendicular to the line from the left ear to
    the right ear. That perpendicular can point two ways. This function
    picks the way that agrees with a front point, usually the nose, in a
    session where the front point was tracked. Run it once per rig and pose
    model. Then pass the sign as ``heading_sign`` in ``RigConfig`` for
    sessions that track only the ears.

    Parameters
    ----------
    left, right : numpy.ndarray, shape (n_frames, 2) or (n_frames, 2, 1)
        Positions of the left and right ear in each video frame, in pixels.
    reference : numpy.ndarray, same shape as ``left``
        Position of a point in front of the ears, usually the nose, in
        pixels.
    max_reference_distance : float or None, optional
        Ignore frames where the front point lies more than this far from the
        midpoint between the ears, in pixels. This drops frames where the
        nose was tracked in the wrong place. About twice the typical
        ear-to-nose distance works well. None keeps every frame.
        Default is None.

    Returns
    -------
    sign : int
        1 or -1. Pass this value as ``heading_sign``.
    agreement : float
        Fraction of usable frames, from 0.5 to 1, in which the chosen sign
        points within 90 degrees of the front point.
    n_frames : int
        Number of video frames used.

    Raises
    ------
    ValueError
        If the three inputs have different numbers of frames, or if no frame
        has all three points tracked.

    Examples
    --------
    The animal faces right in the image. Image y increases downward, so the
    left ear sits above the right ear.

    >>> import numpy as np
    >>> from erpa import solve_heading_sign
    >>> n_frames = 100
    >>> left = np.tile([500.0, 292.0], (n_frames, 1))     # pixels
    >>> right = np.tile([500.0, 308.0], (n_frames, 1))
    >>> nose = np.tile([520.0, 300.0], (n_frames, 1))
    >>> solve_heading_sign(left, right, nose)
    (1, 1.0, 100)
    """
    left = np.asarray(left, dtype=float).reshape(-1, 2)
    right = np.asarray(right, dtype=float).reshape(-1, 2)
    reference = np.asarray(reference, dtype=float).reshape(-1, 2)
    if left.shape != right.shape or left.shape != reference.shape:
        raise ValueError(
            "left, right, and reference must hold the same number of frames."
        )

    midpoint = (left + right) / 2.0
    direction = right - left
    forward = reference - midpoint

    usable = np.isfinite(direction).all(axis=1) & np.isfinite(forward).all(axis=1)
    usable &= (np.linalg.norm(direction, axis=1) >= 1.0) & (
        np.linalg.norm(forward, axis=1) > 0
    )
    if max_reference_distance is not None:
        usable &= np.linalg.norm(forward, axis=1) <= max_reference_distance
    if not usable.any():
        raise ValueError(
            "No frames had all three nodes observed with usable, nondegenerate geometry."
        )

    normal = np.stack([direction[usable, 1], -direction[usable, 0]], axis=1)
    agree = (normal * forward[usable]).sum(axis=1) > 0
    fraction = float(agree.mean())
    sign = 1 if fraction >= 0.5 else -1
    return sign, max(fraction, 1.0 - fraction), int(usable.sum())


def _fill_missing_values(
    Y: np.ndarray,
    kind: str = "linear",
    max_gap: Optional[int] = None,
    fill_edges: bool = True,
    min_observations: int = 1,
    edge_warn_fraction: Optional[float] = 0.5,
) -> np.ndarray:
    """Fill missing values by interpolation.

    Values are interpolated independently along each flattened coordinate
    series.

    The input array is copied. ``max_gap`` limits the length of missing runs
    that can be interpolated; longer runs remain NaN.

    Parameters
    ----------
    Y : numpy.ndarray
        Array containing possible NaN values. The first axis is time.
    kind : str, optional
        Interpolation method passed to ``scipy.interpolate.interp1d``.
    max_gap : int or None, optional
        Longest run of consecutive missing frames that will be filled. Longer
        runs stay NaN. Pass ``None`` to fill every gap.
    fill_edges : bool, optional
        When ``True``, leading and trailing NaN are filled with the nearest
        valid value. Set to ``False`` to leave them missing. Edge fills are
        constant extrapolation, not measurement.
    min_observations : int, optional
        Minimum number of observed samples a column needs before anything is
        filled. A column with fewer stays entirely NaN. With the default of 1,
        a single observed frame can extend across the series as a constant,
        subject to ``max_gap`` and ``fill_edges``.
    edge_warn_fraction : float or None, optional
        Warn when constant edge extrapolation covers more than this fraction of
        a column. Pass ``None`` to disable the check. Interior interpolation is
        bounded by real observations on both sides; edge filling is not, so it
        is the part worth flagging.

    Returns
    -------
    numpy.ndarray
        New array with the same shape as ``Y``.

    Notes
    -----
    Filled values are indistinguishable from measured ones in the returned
    array. ``erpa.core.pose_qc`` reads the raw H5 and is the only place that
    can tell them apart, so run it before analysis.
    """
    if min_observations < 1:
        raise ValueError("min_observations must be at least 1.")
    Y = np.array(Y, dtype=float, copy=True)
    initial_shape = Y.shape
    flat = Y.reshape((initial_shape[0], -1))
    n = flat.shape[0]
    edge_filled_fractions = []

    for i in range(flat.shape[-1]):
        y = flat[:, i]
        valid_idx = np.flatnonzero(~np.isnan(y))
        if valid_idx.size < min_observations:
            # Too little to interpolate from. Leaving the column missing is
            # better than manufacturing a full-length trace from a few frames.
            y[:] = np.nan
            flat[:, i] = y
            continue

        interior = np.isnan(y).copy()
        if max_gap is not None and interior.any():
            # Blank out runs longer than max_gap so they are not filled.
            padded = np.concatenate(([False], interior, [False]))
            edges = np.diff(padded.astype(np.int8))
            starts = np.flatnonzero(edges == 1)
            stops = np.flatnonzero(edges == -1)
            for a, b in zip(starts, stops):
                if b - a > max_gap:
                    interior[a:b] = False

        if valid_idx.size >= 2:
            f = interp1d(
                valid_idx,
                y[valid_idx],
                kind=kind,
                fill_value=np.nan,
                bounds_error=False,
            )
            target = np.flatnonzero(interior)
            if target.size:
                y[target] = f(target)

        if fill_edges:
            mask = np.isnan(y)
            # Only the leading and trailing runs, never an interior gap that
            # max_gap deliberately left open.
            lead = 0
            while lead < n and mask[lead]:
                lead += 1
            tail = n - 1
            while tail >= 0 and mask[tail]:
                tail -= 1
            if lead < n:
                y[:lead] = y[lead]
                y[tail + 1 :] = y[tail]
                edge_filled_fractions.append((lead + (n - 1 - tail)) / n)

        flat[:, i] = y

    if edge_warn_fraction is not None and edge_filled_fractions:
        heavy = [f for f in edge_filled_fractions if f > edge_warn_fraction]
        if heavy:
            warnings.warn(
                f"{len(heavy)} of {flat.shape[-1]} coordinate series are more "
                f"than {edge_warn_fraction:.0%} constant edge extrapolation "
                f"(worst {max(heavy):.0%}). Those stretches are not "
                "measurements. Screen the raw file with erpa.core.pose_qc.",
                stacklevel=2,
            )

    return flat.reshape(initial_shape)


def _finite_time(value: Any, name: str) -> float:
    """Return ``value`` as a finite float or raise a ValueError naming it."""
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise ValueError(f"{name} must be a finite number of seconds.")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number of seconds.") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be a finite number of seconds.")
    return number


def build_trials(
    df: pd.DataFrame,
    series: SessionSeries,
    frame0_time: float,
    pre_s: float = 0.5,
    post_s: float = 1.0,
    anchor: str = "center_entry",
    *,
    sync_time_s: float,
    drift_ppm: float = 0.0,
) -> List[Trial]:
    """Cut a session into one trial window per behavioral trial.

    Each trial window starts ``pre_s`` seconds before center entry and ends
    ``post_s`` seconds after choice entry. Behavior times are converted to
    video frames with ``frame0_time`` and ``sync_time_s``. A behavior time
    ``T`` maps to video time
    ``(T - sync_time_s) * (1 + drift_ppm * 1e-6) + frame0_time``.

    Parameters
    ----------
    df : pandas.DataFrame
        Trial table, one row per trial, as returned by ``load_behavior_csv``.
        Uses the columns ``trial``, ``time``, ``sampling``, ``rt``,
        ``target``, ``choice``, and ``error``. Times are in seconds on the
        behavior clock. ``retrieval``, when present, adds a reward-entry
        event.
    series : dict
        Whole-session pose and movement signals from
        ``compute_session_series``.
    frame0_time : float
        Video time at the behavior time ``sync_time_s``, in seconds.
    pre_s : float, optional
        Time kept before center entry, in seconds. Default is 0.5.
    post_s : float, optional
        Time kept after choice entry, in seconds. Default is 1.0.
    anchor : str, optional
        Event placed at time zero on each trial's time axis. One of
        ``"center_entry"``, ``"center_exit"``, ``"choice_entry"``, or
        ``"reward_entry"``. The window bounds do not change.
        Default is ``"center_entry"``.
    sync_time_s : float
        Behavior-clock time, in seconds, that ``frame0_time`` refers to.
        This is usually the center entry of one trial checked against the
        video.
    drift_ppm : float, optional
        Rate difference between the behavior clock and the video clock, in
        parts per million. A positive value moves every event later in the
        video, more so late in the session. Estimate it with
        ``estimate_clock_drift``. Default is 0.0.

    Returns
    -------
    list of dict
        One entry per trial whose window fits in the video. Each trial contains:

        * ``centroid``: body position, shape (n_frames, 2), in pixels.
        * ``head_angle``: head direction, in radians.
        * ``lin_vel``: centroid speed, in cm/s.
        * ``ang_vel``: head turning rate, in radians per second.
        * ``t``: time of each frame relative to the anchor event, in seconds.
        * ``events``: frame number of each event within the window.
        * ``event_times``: time of each event relative to the anchor, in
          seconds, before rounding to a frame.
        * ``window``: first and one-past-last video frame of the window.
        * ``quant_error``: how far the anchor moved when rounded to a
          frame, in seconds.
        * The behavioral columns of ``df``, such as ``trial``, ``choice``,
          ``target``, ``error``, ``rt``, and ``sampling``.

    Raises
    ------
    KeyError
        If ``anchor`` is not a known event.
    ValueError
        If ``frame0_time`` or ``sync_time_s`` is not finite, or if
        ``drift_ppm`` is not finite or is -1,000,000 or less.

    Warns
    -----
    UserWarning
        If the size of ``drift_ppm`` exceeds 1000. Check the alignment
        against the video before using such a large correction.

    Notes
    -----
    Analyses of the movement from center exit to choice entry need windows
    that contain both events. Windows centered on a single event can cut
    off one end of the movement.

    The time axis uses the exact event time, not the rounded frame. The
    behavior clock resolves milliseconds and the video resolves one frame.
    Using the exact time removes up to one frame of jitter. With a drift
    correction, frame times and speeds still use the nominal frame rate.
    Only the behavior event times are moved.

    Examples
    --------
    Two trials. The animal holds at the center port, then runs to the side
    port. Video time 4 s matches behavior time 10 s.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa import build_trials, compute_session_series
    >>> frame = np.arange(25 * 20)                          # 20 s at 25 Hz
    >>> x = np.interp(frame, [0, 100, 108, 120, 250, 258, 270],
    ...               [800, 860, 860, 860, 860, 860, 860])  # pixels
    >>> y = np.interp(frame, [0, 108, 120, 250, 258, 270],
    ...               [350, 350, 180, 180, 350, 520])
    >>> pose = {"leftear": np.c_[x, y - 8][:, :, None],
    ...         "rightear": np.c_[x, y + 8][:, :, None]}
    >>> series = compute_session_series(pose, framerate=25.0,
    ...     posterior_nodes=("leftear", "rightear"), heading_node=None,
    ...     pixel_to_cm=4.0 / 170.0)
    >>> behavior = pd.DataFrame({"trial": [1, 2], "time": [10.0, 16.0],
    ...     "sampling": 0.3, "rt": 0.5, "target": [0, 1], "choice": [0, 1],
    ...     "error": [0, 0]})
    >>> trials = build_trials(behavior, series, frame0_time=4.0, sync_time_s=10.0)
    >>> len(trials)
    2
    >>> trials[0]["events"]
    {'center_entry': 12, 'center_exit': 19, 'choice_entry': 32}
    >>> trials[0]["centroid"].shape, trials[0]["t"][:3]
    ((57, 2), array([-0.48, -0.44, -0.4 ]))
    """
    valid_anchors = ("center_entry", "center_exit", "choice_entry", "reward_entry")
    if anchor not in valid_anchors:
        raise KeyError(f"anchor '{anchor}' invalid. Choose from {valid_anchors}.")

    try:
        frame0_time = float(frame0_time)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("frame0_time must be finite.") from exc
    if not np.isfinite(frame0_time):
        raise ValueError("frame0_time must be finite.")
    t0 = _finite_time(sync_time_s, "sync_time_s")
    try:
        drift_ppm = float(drift_ppm)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "drift_ppm must be finite and greater than -1,000,000."
        ) from exc
    if not np.isfinite(drift_ppm) or drift_ppm <= -1e6:
        raise ValueError("drift_ppm must be finite and greater than -1,000,000.")
    if abs(drift_ppm) > 1000.0:
        warnings.warn(
            f"drift_ppm={drift_ppm:.0f} requests a correction far larger than "
            "the 1000-ppm review threshold. Check the event alignment against "
            "the video. A constant rate correction does not model a changing "
            "frame rate within a session.",
            stacklevel=2,
        )
    rate_scale = 1.0 + drift_ppm * 1e-6

    fps = series["framerate"]
    centroid = series["centroid"]
    head_angle = series["head_angle"]
    lin_vel = series["lin_vel"]
    ang_vel = series["ang_vel"]
    nodes = series.get("nodes")
    n_frames = centroid.shape[0]

    def constant_rate_map(
        event_times: Mapping[str, float],
    ) -> Tuple[Dict[str, int], Dict[str, float]]:
        """Map behavior times to frames at a constant frame rate.

        A nonzero ``drift_ppm`` rescales the time elapsed since ``t0``, which
        models a video clock that runs slightly fast or slow against the
        behavior clock. ``frame0_time`` is the video time at ``t0``.
        With ``drift_ppm`` at zero, ``rate_scale`` is exactly 1.0 and the result
        is bit-for-bit what this mapping produced before the option existed.
        """
        exact = {
            name: (time - t0) * rate_scale + frame0_time
            for name, time in event_times.items()
        }
        frames = {name: int(np.floor(value * fps)) for name, value in exact.items()}
        return frames, exact

    map_frames = constant_rate_map

    pre_f = int(round(pre_s * fps))
    post_f = int(round(post_s * fps))

    trials = []
    for i in range(len(df)):
        row = df.iloc[i]
        t_center = row["time"]
        t_exit = t_center + row["sampling"]
        t_choice = t_exit + row["rt"]
        event_clock = {
            "center_entry": t_center,
            "center_exit": t_exit,
            "choice_entry": t_choice,
        }
        retrieval = row.get("retrieval", np.nan)
        if pd.notna(retrieval) and np.isfinite(retrieval) and retrieval >= 0:
            event_clock["reward_entry"] = t_choice + retrieval
        if anchor not in event_clock:
            raise ValueError(f"Trial {row['trial']} has no measured {anchor} time.")
        events, exact = map_frames(event_clock)
        events = {name: int(value) for name, value in events.items()}
        anchor_frame = events[anchor]
        # Continuous event times on the video clock, before frame snapping.
        exact_anchor = exact[anchor]
        start = events["center_entry"] - pre_f
        end = events["choice_entry"] + post_f
        start = max(0, start)
        end = min(n_frames, end)
        if end - start < 3:
            continue

        sl = slice(start, end)
        # Time axis anchored to the continuous anchor time, not the snapped frame.
        t_axis = (np.arange(start, end) / fps) - exact_anchor
        quant_error = float(exact_anchor - anchor_frame / fps)
        ev_idx = {k: (v - start) for k, v in events.items()}
        # True event times on the trial axis, sub-frame accurate.
        ev_t = {k: float(v - exact_anchor) for k, v in exact.items()}

        trials_td = {
            "idx": i,
            "trial": int(row["trial"]),
            "centroid": centroid[sl].copy(),
            "head_angle": head_angle[sl].copy(),
            "lin_vel": lin_vel[sl].copy(),
            "ang_vel": ang_vel[sl].copy(),
            "nodes": (nodes[sl].copy() if nodes is not None else None),
            "t": t_axis,
            "events": ev_idx,
            "event_times": ev_t,
            "quant_error": quant_error,
            "window": (start, end),
            "framerate": fps,
            # behavioral fields
            "target": int(row["target"]),
            "choice": int(row["choice"]),
            "error": int(row["error"]),
            "cue": row.get("cue", np.nan),
            "rt": float(row["rt"]),
            "sampling": float(row["sampling"]),
        }
        # Retain scalar metadata without allowing it to replace signal arrays.
        collisions = set(row.index) & _TRIAL_ARRAY_FIELDS
        if collisions:
            raise ValueError(
                f"Behavioral columns conflict with trial fields: {sorted(collisions)}."
            )
        trials_td.update(
            {
                name: value
                for name, value in row.items()
                if name not in trials_td and name != "time"
            }
        )
        trials_td["behavior_time_s"] = float(row["time"])
        trials_td["_behavior_columns"] = tuple(row.index)
        trials_td["_behavior_metadata"] = row.to_dict()
        trials.append(trials_td)
    return trials


def calculate_angular_measures(
    posterior_nodes: Sequence[np.ndarray],
    heading_node: Optional[np.ndarray] = None,
    fps: int = 25,
    heading_sign: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute head direction and head turning rate from tracked body points.

    Head direction points from the middle of the posterior points to the
    heading point. Without a heading point, it is perpendicular to the line
    from the left point to the right point. Turning rate is computed only
    within runs of tracked frames. It is never taken across a tracking gap.

    Parameters
    ----------
    posterior_nodes : sequence of numpy.ndarray
        Positions of the posterior body points, each of shape (n_frames, 2)
        or (n_frames, 2, 1), in pixels. With ``heading_node=None`` this must
        be the ordered pair ``[left point, right point]``.
    heading_node : numpy.ndarray or None, optional
        Position of the point at the front of the head, in pixels. None uses
        the perpendicular to the ear line. Default is None.
    fps : int, optional
        Video frame rate, in frames per second (Hz). Default is 25.
    heading_sign : int, optional
        Which side of the ear line counts as forward, 1 or -1. Ignored when
        ``heading_node`` is given. Default is 1.

    Returns
    -------
    head_angle_wrapped : numpy.ndarray, shape (n_frames,)
        Head direction in radians, wrapped to ``[-pi, pi]``.
    angular_velocity : numpy.ndarray
        Head turning rate in radians per second, usually of shape
        (n_frames, 1). Frames without tracking are NaN.

    Examples
    --------
    A head that turns at a steady 90 degrees per second, tracked by the ears
    and the nose.

    >>> import numpy as np
    >>> from erpa.core.session import calculate_angular_measures
    >>> fps = 25
    >>> angle = np.deg2rad(90.0) * np.arange(25) / fps          # radians
    >>> center = np.array([500.0, 300.0])                       # pixels
    >>> nose = center + 20 * np.c_[np.cos(angle), np.sin(angle)]
    >>> side = 8 * np.c_[-np.sin(angle), np.cos(angle)]
    >>> heading, rate = calculate_angular_measures(
    ...     [center - side, center + side], heading_node=nose, fps=fps)
    >>> round(float(np.rad2deg(heading[-1])), 1)
    86.4
    >>> round(float(np.rad2deg(np.median(rate))), 1)        # degrees per second
    90.0
    """
    dt = 1 / fps
    # Heading vector: posterior landmark to ear midpoint
    posterior_centroid = (sum(posterior_nodes) / len(posterior_nodes)).reshape(-1, 2)
    if heading_node is None:
        heading_node = _compute_heading_from_pair(
            posterior_nodes[0], posterior_nodes[1], sign=heading_sign
        )
    heading_node = np.asarray(heading_node, dtype=float).reshape(-1, 2)
    heading = heading_node - posterior_centroid  # shape (n_frames, 2)

    # Head angle in radians, relative to positive x-axis
    head_angle = np.arctan2(heading[:, 1], heading[:, 0])
    head_angle_wrapped = wrap(head_angle)
    # A missing heading must not invalidate the rest of the session. Unwrap
    # and differentiate each contiguous finite run independently. Run edges
    # use the existing one-sided gradient; isolated finite frames stay NaN.
    angular_velocity = np.full((len(head_angle), 1), np.nan)
    finite = np.isfinite(head_angle)
    edges = np.diff(np.r_[False, finite, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    for start, stop in zip(starts, stops):
        if stop - start < 2:
            continue
        # Differentiate the unwrapped run. A second wrap pass would be a no-op:
        # after np.unwrap every consecutive difference already lies within
        # plus or minus pi, so the correction term is zero everywhere.
        head_angle_unwrapped = np.unwrap(head_angle[start:stop]).reshape(-1, 1)
        angular_velocity[start:stop] = np.gradient(
            head_angle_unwrapped.T, dt, axis=-1
        ).T
    return head_angle_wrapped, angular_velocity


def calculate_velocity(
    positions: np.ndarray,
    window: int = DEFAULT_SMOOTHING_WINDOW,
    poly_order: int = DEFAULT_POLYNOMIAL_ORDER,
) -> np.ndarray:
    """Compute the speed of one body point, in pixels per frame.

    Each coordinate is smoothed and differentiated with a Savitzky-Golay
    filter. Speed is the length of the resulting velocity vector.

    Parameters
    ----------
    positions : numpy.ndarray, shape (n_frames, 2) or (n_frames, 2, n_tracks)
        Position of the point in each video frame, in pixels. With several
        tracks only the first is used.
    window : int, optional
        Length of the smoothing window, in video frames. An even value is
        increased by one. Default is 6.
    poly_order : int, optional
        Polynomial order of the smoothing filter. Default is 3.

    Returns
    -------
    numpy.ndarray, shape (n_frames,)
        Speed in pixels per frame. Multiply by the cm-per-pixel scale and by
        the frame rate to get cm/s.

    Examples
    --------
    A point that moves 4 pixels per frame. At 25 Hz and 0.0235 cm per pixel
    that is about 2.4 cm/s.

    >>> import numpy as np
    >>> from erpa.core.session import calculate_velocity
    >>> xy = np.c_[np.arange(30) * 4.0, np.full(30, 300.0)]      # pixels
    >>> speed = calculate_velocity(xy)                         # pixels per frame
    >>> round(float(np.median(speed)), 2)
    4.0
    >>> round(float(np.median(speed)) * 0.0235 * 25, 2)        # cm/s
    2.35
    """
    # Handle different input shapes
    if positions.ndim == 3:
        pos = positions[:, :, 0]  # Take first track
    else:
        pos = positions

    # Ensure window is odd
    if window % 2 == 0:
        window += 1

    # Compute smoothed derivatives for each dimension
    velocity_components = np.zeros_like(pos)
    for dim in range(pos.shape[-1]):
        try:
            velocity_components[:, dim] = savgol_filter(
                pos[:, dim], window, poly_order, deriv=1
            )
        except ValueError:
            # Fall back to lower polynomial order if window too small
            velocity_components[:, dim] = savgol_filter(
                pos[:, dim], window, min(poly_order, 2), deriv=1
            )

    # Return velocity magnitude
    return np.linalg.norm(velocity_components, axis=1)


def compute_session_series(
    node_data: NodeData,
    framerate: int = DEFAULT_FRAMERATE,
    smoothing_window: int = DEFAULT_SMOOTHING_WINDOW,
    poly_order: int = DEFAULT_POLYNOMIAL_ORDER,
    *,
    posterior_nodes: Sequence[str],
    heading_node: Optional[str],
    centroid_nodes: Optional[Sequence[str]] = None,
    pixel_to_cm: Optional[float] = None,
    heading_sign: int = 1,
) -> SessionSeries:
    """Compute whole-session position, head direction, and speed signals.

    The centroid is the average of the chosen body points. Speed comes from
    the smoothed centroid and is converted to cm/s. Head direction and its
    turning rate come from the posterior and heading points.

    Parameters
    ----------
    node_data : dict of str to numpy.ndarray
        Tracked body points from ``load_sleap_data``. Each array has shape
        (n_frames, 2, 1) and contains x and y in pixels.
    framerate : int, optional
        Video frame rate, in frames per second (Hz). Default is 25.
    smoothing_window : int, optional
        Length of the speed smoothing window, in video frames. Default is 6.
    poly_order : int, optional
        Polynomial order of the speed smoothing. Default is 3.
    posterior_nodes : sequence of str
        Names of the posterior body points. With ``heading_node=None`` this
        must be the ordered pair ``(left point, right point)``.
    heading_node : str or None
        Name of the point at the front of the head. None for ear-only data.
    centroid_nodes : sequence of str or None, optional
        Body points averaged to give the centroid. None averages every point.
        Default is None.
    pixel_to_cm : float or None, optional
        Scale, in cm per pixel. None uses the package fallback scale.
        Default is None.
    heading_sign : int, optional
        Which side of the ear line counts as forward, 1 or -1. Default is 1.

    Returns
    -------
    dict
        Whole-session signals, one value per video frame:

        * ``centroid``: body position, shape (n_frames, 2), in pixels.
        * ``head_angle``: head direction, in radians.
        * ``lin_vel``: centroid speed, in cm/s.
        * ``ang_vel``: head turning rate, in radians per second.
        * ``nodes``: every body point, shape (n_frames, n_points, 2), in
          pixels. ``node_names`` gives their order.
        * ``framerate`` in Hz and ``pixel_to_cm`` in cm per pixel.

    Raises
    ------
    KeyError
        If ``heading_node`` is not one of the tracked points.

    Examples
    --------
    Two ear points move right at 5 pixels per frame for 2 s.

    >>> import numpy as np
    >>> from erpa import compute_session_series
    >>> x = 700.0 + 5.0 * np.arange(50)                    # pixels
    >>> y = np.full(50, 350.0)
    >>> pose = {"leftear": np.c_[x, y - 8][:, :, None],
    ...         "rightear": np.c_[x, y + 8][:, :, None]}
    >>> series = compute_session_series(pose, framerate=25,
    ...     posterior_nodes=("leftear", "rightear"), heading_node=None,
    ...     pixel_to_cm=0.0235)
    >>> series["centroid"][0]
    array([700., 350.])
    >>> round(float(np.median(series["lin_vel"])), 2)      # cm/s
    2.94
    >>> series["node_names"]
    ['leftear', 'rightear']
    """
    names = list(node_data.keys())
    if heading_node is not None and heading_node not in names:
        raise KeyError(
            f"heading_node '{heading_node}' not in {names}. "
            f"For ear-only data pass heading_node=None."
        )
    stack = np.stack([node_data[n][:, :, 0] for n in names], axis=0)  # (nodes, n, 2)

    cen_names = list(centroid_nodes) if centroid_nodes is not None else names
    cen_stack = np.stack([node_data[n][:, :, 0] for n in cen_names], axis=0)
    centroid = cen_stack.mean(axis=0)  # (n, 2)

    # Linear velocity from the centroid, in cm/s.
    try:
        lin = calculate_velocity(centroid, smoothing_window, poly_order)
    except ValueError:
        lin = calculate_velocity(centroid, smoothing_window, 2)
    cm_per_px = PIXEL_TO_CM_CONVERSION if pixel_to_cm is None else pixel_to_cm
    lin_vel = lin * cm_per_px * framerate

    # Angular measures.
    post = [node_data[n][:, :, 0] for n in posterior_nodes]
    head = node_data[heading_node][:, :, 0] if heading_node is not None else None
    head_angle, ang_vel = calculate_angular_measures(
        post, head, fps=framerate, heading_sign=heading_sign
    )
    head_angle = np.asarray(head_angle).reshape(-1)
    ang_vel = np.asarray(ang_vel).reshape(-1)
    # Pad angular velocity to n_frames if the routine returns n-1 samples.
    if ang_vel.shape[0] == centroid.shape[0] - 1:
        ang_vel = np.concatenate([ang_vel, ang_vel[-1:]])

    return {
        "centroid": centroid,
        "head_angle": head_angle,
        "lin_vel": lin_vel,
        "ang_vel": ang_vel,
        "framerate": framerate,
        "pixel_to_cm": cm_per_px,
        "nodes": np.transpose(stack, (1, 0, 2)),  # (n, n_nodes, 2)
        "node_names": names,
    }


def estimate_frame0_time(
    df: pd.DataFrame,
    series: SessionSeries,
    search: Optional[Tuple[float, float, float]] = None,
    coarse_step: float = 0.5,
    fine_step: float = 0.02,
    move_window_s: float = 0.3,
    *,
    sync_time_s: float,
) -> float:
    """Estimate the video time that matches one behavior-clock time.

    Candidate offsets between the two clocks are scored by how well they
    separate stillness from movement. At the right offset the animal is
    slow while it holds at the center port and fast just after it leaves.
    Use the estimate to check an alignment. For final analyses, read
    ``frame0_time`` from the video whenever possible.

    Parameters
    ----------
    df : pandas.DataFrame
        Trial table with ``time``, ``sampling``, and ``rt`` columns, in
        seconds on the behavior clock.
    series : dict
        Whole-session signals from ``compute_session_series``.
    search : tuple of float or None, optional
        ``(start, stop, step)`` of the offsets to try, in seconds. None runs
        a coarse scan and then a fine scan. Default is None.
    coarse_step : float, optional
        Step of the coarse scan, in seconds. Default is 0.5.
    fine_step : float, optional
        Step of the fine scan, in seconds. Default is 0.02.
    move_window_s : float, optional
        Length of the period after center exit that should show movement,
        in seconds. Default is 0.3.
    sync_time_s : float
        Behavior-clock time whose video time is estimated, in seconds.

    Returns
    -------
    float
        Estimated video time at ``sync_time_s``, in seconds.

    Examples
    --------
    Six trials in which the animal is still at the center port and moves
    off after center exit. The true video time at behavior time 10 s is 4 s.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa import compute_session_series
    >>> from erpa.core.session import estimate_frame0_time
    >>> behavior = pd.DataFrame({"time": 10.0 + 6.0 * np.arange(6),
    ...                          "sampling": 0.4, "rt": 0.6})
    >>> keys, xpos = [0.0], [800.0]
    >>> for t in behavior["time"] - 6.0:                   # video seconds
    ...     keys += [25 * (t - 1.0), 25 * t, 25 * (t + 0.4), 25 * (t + 1.0)]
    ...     xpos += [800.0, 860.0, 860.0, 700.0]
    >>> x = np.interp(np.arange(25 * 45), keys, xpos)     # pixels
    >>> pose = {"leftear": np.c_[x, np.full_like(x, 342.0)][:, :, None],
    ...         "rightear": np.c_[x, np.full_like(x, 358.0)][:, :, None]}
    >>> series = compute_session_series(pose, framerate=25,
    ...     posterior_nodes=("leftear", "rightear"), heading_node=None,
    ...     pixel_to_cm=0.0235)
    >>> round(estimate_frame0_time(behavior, series, sync_time_s=10.0), 2)   # true value 4.0
    4.06
    """
    fps = series["framerate"]
    sv = np.asarray(series["lin_vel"], float)
    n = sv.shape[0]
    dur = n / fps
    csum = np.concatenate([[0.0], np.nancumsum(sv)])
    move_frames = max(1, int(round(move_window_s * fps)))

    t0 = _finite_time(sync_time_s, "sync_time_s")
    t_entry = (df["time"] - t0).to_numpy(float)
    t_exit = (df["time"] + df["sampling"] - t0).to_numpy(float)
    t_choice = (df["time"] + df["sampling"] + df["rt"] - t0).to_numpy(float)

    def window_mean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        # mean of sv over [a, b) per trial, O(1) via the cumulative sum
        good = b > a
        out = np.full(a.shape, np.nan)
        out[good] = (csum[b[good]] - csum[a[good]]) / (b[good] - a[good])
        return out

    def score(f0: float) -> float:
        fe = np.floor((t_entry + f0) * fps).astype(int)
        fx = np.floor((t_exit + f0) * fps).astype(int)
        fc = np.floor((t_choice + f0) * fps).astype(int)
        fm = np.minimum(fc, fx + move_frames)  # movement-onset window
        ok = (fe > 1) & (fc < n - 1) & (fx > fe) & (fm > fx)
        if ok.sum() < 5:
            return -np.inf
        hold = window_mean(fe[ok], fx[ok])
        move = window_mean(fx[ok], fm[ok])
        return np.nanmean(move) - np.nanmean(hold)

    def scan(grid: np.ndarray) -> float:
        best_f0, best = grid[0], -np.inf
        for f0 in grid:
            s = score(f0)
            if s > best:
                best, best_f0 = s, f0
        return best_f0

    if search is not None:
        return float(scan(np.arange(*search)))

    last = np.nanmax(t_choice)
    hi = max(coarse_step, dur - last - 1.0)
    coarse = scan(np.arange(0.0, hi, coarse_step))
    lo = max(0.0, coarse - coarse_step)
    fine = scan(np.arange(lo, coarse + coarse_step, fine_step))
    return float(fine)


def find_peak_velocity(
    velocity: np.ndarray,
    search_start: int = 0,
    min_velocity: float = MIN_VELOCITY_THRESHOLD,
    max_search_frames: int = MAX_VELOCITY_SEARCH_WINDOW,
) -> Tuple[Optional[float], Optional[int]]:
    """Find the first speed peak after a given frame.

    The search moves forward from ``search_start`` and stops at the first
    local maximum faster than ``min_velocity``.

    Parameters
    ----------
    velocity : numpy.ndarray
        Speed in each frame of one trial, usually in cm/s.
    search_start : int, optional
        Frame where the search begins. Use the center-exit frame to skip
        movement before the choice run. Default is 0.
    min_velocity : float, optional
        Slowest peak that counts, in the units of ``velocity``. Default is
        9.0, meant for cm/s.
    max_search_frames : int, optional
        Number of video frames searched after ``search_start``.
        Default is 30.

    Returns
    -------
    peak_velocity : float or None
        Speed at the peak, in the units of ``velocity``. None if no peak is
        found.
    peak_index : int or None
        Frame of the peak within the trial. None if no peak is found.

    Examples
    --------
    A speed profile in cm/s with a small bump before center exit and the
    choice run after it.

    >>> import numpy as np
    >>> from erpa.core.session import find_peak_velocity
    >>> speed = np.array([2, 12, 3, 1, 1, 5, 14, 30, 22, 8, 3], dtype=float)
    >>> find_peak_velocity(speed, search_start=4)
    (30.0, 7)
    >>> find_peak_velocity(speed, search_start=4, min_velocity=40.0)
    (None, None)
    """
    if velocity.size == 0:
        return None, None

    search_start = max(1, search_start)
    search_end = min(len(velocity) - 1, search_start + max_search_frames)

    for i in range(search_start, search_end):
        if (
            velocity[i - 1] < velocity[i] > velocity[i + 1]
            and velocity[i] > min_velocity
        ):
            return float(velocity[i]), i

    return None, None


def find_velocity_minimum(
    velocity: np.ndarray,
    peak_index: Optional[int] = None,
    min_velocity: float = MIN_REST_VELOCITY,
    max_search_frames: int = MIN_VELOCITY_SEARCH_WINDOW,
    rest_fraction: float = REST_VELOCITY_FRACTION,
) -> int:
    """Find the frame where the animal is most at rest before its main movement.

    Local speed minima near the start of the trial are candidates. A
    minimum counts only if it is slower than a rest threshold. With a known
    peak, the threshold is ``rest_fraction`` times the peak speed, and the
    last qualifying minimum before the peak is returned. Without a peak, the
    threshold is ``min_velocity`` and the first qualifying minimum is
    returned.

    Parameters
    ----------
    velocity : numpy.ndarray
        Speed in each frame of one trial, usually in cm/s.
    peak_index : int or None, optional
        Frame of the main speed peak. Default is None.
    min_velocity : float, optional
        Rest threshold used when no peak is given, in the units of
        ``velocity``. Default is 6.0, meant for cm/s.
    max_search_frames : int, optional
        Number of video frames searched from the start of the trial.
        Default is 15.
    rest_fraction : float, optional
        Rest threshold as a fraction of the peak speed, from 0 to 1.
        Default is 0.2.

    Returns
    -------
    int
        Frame of the selected minimum within the trial. 0 if no minimum
        qualifies.

    Examples
    --------
    >>> import numpy as np
    >>> from erpa.core.session import find_velocity_minimum
    >>> speed = np.array([4, 2, 5, 3, 1, 5, 14, 30, 22, 8], dtype=float)  # cm/s
    >>> find_velocity_minimum(speed, peak_index=7)
    4
    >>> find_velocity_minimum(speed)
    1
    """
    search_end = min(len(velocity) - 2, max_search_frames)

    # Rest floor relative to the trial's own peak when a peak is given, so the
    # test is scale-free across sessions and boxes rather than tied to the
    # absolute cm scale. The absolute min_velocity floor is the fallback when no
    # peak is supplied.
    if peak_index is not None and 0 <= peak_index < len(velocity):
        floor = rest_fraction * float(velocity[peak_index])
    else:
        floor = min_velocity

    # Find local minima below the floor
    minima = []
    for i in range(1, search_end):
        if velocity[i - 1] > velocity[i] < velocity[i + 1] and velocity[i] < floor:
            minima.append(i)

    if not minima:
        return 0

    # Return the minimum that precedes the peak
    if peak_index is not None:
        valid_minima = [m for m in minima if m < peak_index]
        if valid_minima:
            return max(valid_minima)

    return minima[0] if minima else 0


def _trial_list(trials: np.ndarray, mask: np.ndarray, limit: int = 5) -> str:
    """Name up to ``limit`` trials selected by ``mask`` for an error message."""
    picked = [int(t) for t in np.asarray(trials)[np.asarray(mask, bool)]]
    more = f" and {len(picked) - limit} more" if len(picked) > limit else ""
    return ", ".join(str(t) for t in picked[:limit]) + more


def load_behavior_csv(
    behavioral_csv: str,
    *,
    has_sampling: bool = True,
    animal_id: Optional[str] = None,
    drop_bad_trials: bool = False,
    renumber_trials: bool = False,
    write_trial_log: bool = True,
    log_csv: Optional[str] = None,
) -> pd.DataFrame:
    """Read and check one session's trial file.

    The file has one row per trial and no index column. The required
    columns are ``animal_id``, ``trial``, ``time``, ``sampling``, ``rt``,
    ``target``, ``choice``, and ``error``. The columns ``trial_type``,
    ``cue``, and ``retrieval`` are optional. Any other column is kept as
    trial information, for example a treatment label. docs/input_formats.md
    describes every column.

    By default, the function checks all rules, prints a summary of any
    problematic trials by condition, and stops if issues are found. Set
    ``drop_bad_trials=True`` to remove flagged trials and continue, and
    ``renumber_trials=True`` to overwrite ``trial`` with consecutive
    numbers (1..N). When trials are dropped or renumbered, a sidecar log
    file (``<stem>_trial_log.csv``) is written next to the input file
    unless ``write_trial_log=False``.

    Parameters
    ----------
    behavioral_csv : str or path
        Path to the trial file. Times are in seconds on the behavior clock.
        ``time`` is center entry. ``sampling`` runs from center entry to
        center exit. ``rt`` runs from center exit to choice entry.
        ``target`` and ``choice`` are 0 for left and 1 for right.
    has_sampling : bool, optional
        Set to False for a task with no sampling period. ``time`` then marks
        center exit, and ``sampling`` is set to zero. Default is True.
    animal_id : str or None, optional
        Expected animal. When given, the file's ``animal_id`` must match it.
        Default is None.
    drop_bad_trials : bool, optional
        If True, drop trials that fail row-level checks instead of stopping.
        Default is False.
    renumber_trials : bool, optional
        If True, overwrite the ``trial`` column with consecutive integers
        starting at 1. Default is False.
    write_trial_log : bool, optional
        If True, write a CSV mapping ``original_trial`` to ``revised_trial``
        and ``reason`` whenever trials are dropped or renumbered. Default is
        True.
    log_csv : str, path, or None, optional
        Custom path for the trial log CSV. When None, defaults to
        ``<behavioral_csv_stem>_trial_log.csv`` in the same folder.

    Returns
    -------
    pandas.DataFrame
        The checked table, one row per trial in file order. ``trial``,
        ``target``, ``choice``, and ``error`` are whole numbers. Times are in
        seconds. ``animal_id`` is text, so ``"001"`` stays distinct from
        ``"1"``.

    Raises
    ------
    ValueError
        If file-level structure is invalid, ``trial`` numbers are corrupt,
        or trial-level checks fail while ``drop_bad_trials=False``.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import pandas as pd
    >>> from erpa import load_behavior_csv
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "R01_trials.csv"
    >>> pd.DataFrame({"animal_id": "001", "trial": [1, 2, 3],
    ...     "time": [10.0, 16.0, 22.0], "sampling": [0.31, 0.28, 0.35],
    ...     "rt": [0.52, 0.47, 0.61], "target": [0, 1, 1],
    ...     "choice": [0, 1, 0], "error": [0, 0, 1]}).to_csv(path, index=False)
    >>> trials = load_behavior_csv(path, animal_id="001")
    >>> trials[["animal_id", "trial", "time", "choice", "error"]]
      animal_id  trial  time  choice  error
    0       001      1  10.0       0      0
    1       001      2  16.0       1      0
    2       001      3  22.0       0      1

    Drop a bad trial and renumber the remaining trials:

    >>> bad = pd.read_csv(path, dtype={"animal_id": str})
    >>> bad.loc[1, "rt"] = -0.2
    >>> bad.to_csv(path, index=False)
    >>> clean = load_behavior_csv(
    ...     path, drop_bad_trials=True, renumber_trials=True, write_trial_log=False
    ... )
    Found 1 problematic trial(s) in R01_trials.csv:
      - rt missing, not finite, or < 0: 2
    All problematic trials: [2]
    >>> clean["trial"].tolist()
    [1, 2]
    """
    if not isinstance(has_sampling, (bool, np.bool_)):
        raise ValueError("has_sampling must be True or False.")
    from erpa._identity import read_identity_csv

    csv_path = pathlib.Path(behavioral_csv)
    df = read_identity_csv(csv_path, index_col=None)

    # --- File-level checks (must stop immediately) ---
    unnamed = [str(c) for c in df.columns if str(c).startswith("Unnamed:")]
    if unnamed:
        raise ValueError(
            "The trial file has an unnamed column, usually a saved row index. "
            "Write it with index=False."
        )
    if df.columns.duplicated().any():
        repeated = sorted(set(df.columns[df.columns.duplicated()]))
        raise ValueError(f"The trial file repeats column names: {repeated}.")
    if df.empty:
        raise ValueError("The trial file has no rows.")
    if not has_sampling:
        if "sampling" in df:
            sample = pd.to_numeric(df["sampling"], errors="coerce")
            if not sample.eq(0).all():
                raise ValueError(
                    "has_sampling=False requires sampling to be absent or zero on every trial."
                )
        df["sampling"] = 0.0
    missing = [c for c in BEHAVIOR_REQUIRED_COLUMNS if c not in df]
    if missing:
        raise ValueError(
            f"The trial file is missing required columns: {missing}. See docs/input_formats.md."
        )
    collisions = set(df) & _TRIAL_ARRAY_FIELDS
    if collisions:
        raise ValueError(
            f"Trial-file columns conflict with computed trial fields: {sorted(collisions)}."
        )

    # --- Trial number integrity (must stop immediately if corrupt) ---
    rows = np.arange(1, len(df) + 1)
    trial_raw = pd.to_numeric(df["trial"], errors="coerce").to_numpy(float)
    bad_trial = ~np.isfinite(trial_raw) | (trial_raw != np.floor(trial_raw))
    if bad_trial.any():
        raise ValueError(
            f"trial must hold integers; data rows {_trial_list(rows, bad_trial)} do not."
        )
    values, counts = np.unique(trial_raw, return_counts=True)
    if (counts > 1).any():
        raise ValueError(
            f"trial numbers must be unique; repeated: {_trial_list(values, counts > 1)}."
        )
    trial = trial_raw.astype(np.int64)
    df["trial"] = trial

    # --- Pass 1: Single-row checks (collect all issues) ---
    n_rows = len(df)
    issues: dict[str, np.ndarray] = {}
    parsed: dict[str, np.ndarray] = {}

    def record(label: str, mask: np.ndarray) -> None:
        if mask.any():
            issues[label] = mask

    animals = df["animal_id"]
    blank_animal = animals.isna() | animals.astype(str).str.strip().eq("")
    record("animal_id missing", blank_animal.to_numpy(bool))

    animal_str = animals.astype(str)
    valid_animals = sorted(animal_str[~blank_animal].unique())
    if animal_id is not None:
        mismatch = (~blank_animal) & (animal_str != str(animal_id))
        if mismatch.all():
            raise ValueError(
                f"The trial file is for animal {valid_animals}, not {str(animal_id)!r}."
            )
        record(f"animal_id != {str(animal_id)!r}", mismatch.to_numpy(bool))
    elif len(valid_animals) > 1:
        raise ValueError(
            f"A trial file holds one animal; this one names {valid_animals}."
        )

    def parse_numeric(column: str) -> np.ndarray:
        vals = pd.to_numeric(df[column], errors="coerce")
        non_num = (vals.isna() & df[column].notna()).to_numpy(bool)
        record(f"{column} not numeric", non_num)
        return vals.to_numpy(float)

    time = parse_numeric("time")
    record("time missing or not finite", ~np.isfinite(time))
    parsed["time"] = time

    for column in ("sampling", "rt"):
        vals = parse_numeric(column)
        record(f"{column} missing, not finite, or < 0", ~np.isfinite(vals) | (vals < 0))
        parsed[column] = vals

    for column in ("target", "choice", "error"):
        vals = parse_numeric(column)
        record(f"{column} not 0 or 1", ~np.isin(vals, (0.0, 1.0)))
        parsed[column] = vals

    if "retrieval" in df:
        vals = parse_numeric("retrieval")
        record("retrieval infinite or < 0", np.isinf(vals) | (vals < 0))
        parsed["retrieval"] = vals

    # --- Pass 2: Cascading time monotonicity check on surviving rows ---
    pass1_bad = np.zeros(n_rows, dtype=bool)
    for mask in issues.values():
        pass1_bad |= mask

    surviving_idx = np.flatnonzero(~pass1_bad)
    if len(surviving_idx) > 1:
        non_increasing_rel = np.r_[False, np.diff(time[surviving_idx]) <= 0]
        if non_increasing_rel.any():
            time_order_bad = np.zeros(n_rows, dtype=bool)
            time_order_bad[surviving_idx[non_increasing_rel]] = True
            record("time not increasing", time_order_bad)

    # --- Combine and report all trial-level issues ---
    all_bad = np.zeros(n_rows, dtype=bool)
    for mask in issues.values():
        all_bad |= mask

    if all_bad.any():
        bad_trials = trial[all_bad].tolist()
        lines = [f"Found {len(bad_trials)} problematic trial(s) in {csv_path.name}:"]
        for label, mask in issues.items():
            lines.append(f"  - {label}: {_trial_list(trial, mask)}")
        lines.append(f"All problematic trials: {bad_trials}")
        report = "\n".join(lines)
        print(report)

        if not drop_bad_trials:
            raise ValueError(
                f"{len(bad_trials)} problematic trial(s) found. Review the report above, "
                "fix the file manually, or rerun with drop_bad_trials=True."
            )

    # --- Apply parsed values and optional drop / renumber ---
    keep = ~all_bad
    if not keep.any():
        raise ValueError("No valid trials remain after dropping problematic rows.")

    original_trials = trial.copy()
    df = df.loc[keep].copy()
    df["animal_id"] = animal_str.loc[keep].to_numpy()
    df["time"] = parsed["time"][keep]
    for column in ("sampling", "rt"):
        df[column] = parsed[column][keep]
    for column in ("target", "choice", "error"):
        df[column] = parsed[column][keep].astype(np.int64)
    if "retrieval" in df:
        df["retrieval"] = parsed["retrieval"][keep]

    df = df.reset_index(drop=True)

    was_dropped = bool(all_bad.any())
    was_renumbered = False
    if renumber_trials:
        new_trials = np.arange(1, len(df) + 1, dtype=np.int64)
        was_renumbered = not np.array_equal(df["trial"].to_numpy(), new_trials)
        df["trial"] = new_trials

    # --- Write sidecar log only when trials were dropped or renumbered ---
    if was_dropped or was_renumbered:
        revised_map = dict(zip(original_trials[keep], df["trial"].to_numpy()))
        log_rows = []
        for idx, orig_t in enumerate(original_trials):
            if keep[idx]:
                log_rows.append(
                    {
                        "original_trial": int(orig_t),
                        "revised_trial": int(revised_map[orig_t]),
                        "reason": "",
                    }
                )
            else:
                reasons = [label for label, mask in issues.items() if mask[idx]]
                log_rows.append(
                    {
                        "original_trial": int(orig_t),
                        "revised_trial": "",
                        "reason": "; ".join(reasons),
                    }
                )

        if write_trial_log:
            out_log = (
                pathlib.Path(log_csv)
                if log_csv is not None
                else csv_path.with_name(f"{csv_path.stem}_trial_log.csv")
            )
            pd.DataFrame(log_rows).to_csv(out_log, index=False)
            # Comment out the line below to silence the trial-log notification.
            print(
                f"load_behavior_csv: dropped {int(all_bad.sum())} trial(s), "
                f"renumbered={was_renumbered}; wrote trial log to {out_log}"
            )

    df.attrs["behavior_config"] = dict(
        has_sampling=bool(has_sampling),
        dropped_trials=original_trials[all_bad].tolist(),
        renumbered=was_renumbered,
    )
    return df


def load_session(
    sleap_file: str,
    behavioral_csv: str,
    frame0_time: Optional[float] = None,
    config: Optional[RigConfig] = None,
    pre_s: Union[float, _UnsetType] = _UNSET,
    post_s: Union[float, _UnsetType] = _UNSET,
    posterior_nodes: Union[Sequence[str], _UnsetType] = _UNSET,
    heading_node: Union[str, None, _UnsetType] = _UNSET,
    centroid_nodes: Union[Sequence[str], None, _UnsetType] = _UNSET,
    *,
    sync_time_s: float,
    ports_record: Optional[Mapping[str, Any]] = None,
    port_reference_h5: Optional[str] = None,
    port_nodes: Optional[Mapping[str, Sequence[str]]] = None,
    drift_ppm: float = 0.0,
    has_sampling: bool = True,
    animal_id: Optional[str] = None,
    drop_bad_trials: bool = False,
    renumber_trials: bool = False,
    write_trial_log: bool = True,
    log_csv: Optional[str] = None,
) -> Tuple[List[Trial], pd.DataFrame, SessionSeries, Ports, float]:
    """Load the pose and behavior of one session and cut it into trials.

    This is the main entry point for one recording. It reads the tracked
    body points, reads and checks the trial file, computes whole-session
    signals, and cuts one window per trial. Port positions come from a
    measured source when one is given. ``port_reference_h5`` reads tracked
    port landmarks. ``ports_record`` uses positions saved earlier. With
    neither, the ports are estimated from where the animal was at center
    entry and choice entry. Measured ports are preferred.

    The cm-per-pixel scale comes from the distance between the two choice
    ports and ``port_spacing_cm`` in the rig settings.

    Parameters
    ----------
    sleap_file : str or path
        Path to the SLEAP ``.analysis.h5`` file with the animal's tracked
        body points.
    behavioral_csv : str or path
        Path to the trial file. See ``load_behavior_csv``.
    frame0_time : float
        Video time at the behavior time ``sync_time_s``, in seconds.
        Required.
    config : RigConfig or None, optional
        Rig and pose-model settings. None requires ``posterior_nodes`` and
        ``heading_node``, and uses the default for every other setting.
    pre_s : float, optional
        Time kept before center entry, in seconds. Defaults to the
        ``config`` value.
    post_s : float, optional
        Time kept after choice entry, in seconds. Defaults to the ``config``
        value.
    posterior_nodes : sequence of str, optional
        Names of the posterior body points. Defaults to the ``config`` value.
    heading_node : str or None, optional
        Name of the point at the front of the head, or None for ear-only
        data. Defaults to the ``config`` value.
    centroid_nodes : sequence of str or None, optional
        Body points averaged to give the centroid. Defaults to the
        ``config`` value.
    sync_time_s : float
        Behavior-clock time that ``frame0_time`` refers to, in seconds.
        Usually the center entry of one trial checked against the video.
    ports_record : dict or None, optional
        Saved port positions for this session, from
        ``read_saved_port_geometry``. Default is None.
    port_reference_h5 : str or path or None, optional
        Path to a SLEAP file that tracks the fixed port landmarks. It must
        come from the same camera view as ``sleap_file``. Default is None.
    port_nodes : dict or None, optional
        Names of the landmarks for each port in ``port_reference_h5``. Keys
        are ``"center"``, ``"choice_L"``, and ``"choice_R"``. Required with
        ``port_reference_h5``.
    drift_ppm : float, optional
        Rate difference between the behavior and video clocks, in parts per
        million. Estimate it with ``estimate_clock_drift`` and check it
        against the video. Default is 0.0.
    has_sampling : bool, optional
        Set to False for a task with no sampling period. Default is True.
    animal_id : str or None, optional
        Expected animal. The trial file must match it. Default is None.
    drop_bad_trials : bool, optional
        If True, drop trials that fail behavioral checks instead of stopping.
        Default is False.
    renumber_trials : bool, optional
        If True, renumber surviving trials consecutively starting at 1.
        Default is False.
    write_trial_log : bool, optional
        If True, write ``<stem>_trial_log.csv`` whenever trials are dropped
        or renumbered. Default is True.
    log_csv : str or path or None, optional
        Custom path for the trial log CSV. Default is None.

    Returns
    -------
    trials : list of dict
        One window per trial. See ``build_trials``.
    df : pandas.DataFrame
        The checked trial table.
    series : dict
        Whole-session signals. See ``compute_session_series``. Also contains
        the port measurements and the settings used.
    ports : dict of str to numpy.ndarray
        Positions of ``"center"``, ``"choice_L"``, and ``"choice_R"``, in
        pixels.
    frame0_time : float
        Video time at ``sync_time_s``, in seconds.

    Raises
    ------
    ValueError
        If ``frame0_time`` or ``sync_time_s`` is missing or not finite, if
        ``drift_ppm`` is not valid, or if the trial file fails its checks.

    Examples
    --------
    Write a small synthetic session to a temporary folder. An ear-only pose
    file is filmed at 25 Hz, and a second file tracks the three ports. Video
    time 4 s matches behavior time 10 s.

    >>> import pathlib, tempfile
    >>> import h5py
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa import RigConfig, load_session
    >>> folder = pathlib.Path(tempfile.mkdtemp())
    >>> behavior = pd.DataFrame({"animal_id": "R01", "trial": np.arange(1, 9),
    ...     "time": 10.0 + 6.0 * np.arange(8), "sampling": 0.3, "rt": 0.5,
    ...     "target": [0, 1] * 4, "choice": [0, 1, 0, 1, 1, 1, 0, 0]})
    >>> behavior["error"] = (behavior.target != behavior.choice).astype(int)
    >>> behavior.to_csv(folder / "R01_trials.csv", index=False)
    >>> ports = {"center": (900, 350), "choice_L": (900, 180), "choice_R": (900, 520)}
    >>> keys, path = [0.0], [(800, 350)]
    >>> for row in behavior.itertuples():
    ...     exit_s = row.time - 6.0 + row.sampling          # video seconds
    ...     side = ports["choice_R" if row.choice else "choice_L"]
    ...     for t, p in ((exit_s - row.sampling, ports["center"]), (exit_s, ports["center"]),
    ...                  (exit_s + row.rt, side), (exit_s + 2.0, (800, 350))):
    ...         keys.append(t * 25.0)
    ...         path.append(p)
    >>> frame = np.arange(60 * 25)
    >>> x = np.interp(frame, keys, [p[0] for p in path]) - 40.0   # pixels
    >>> y = np.interp(frame, keys, [p[1] for p in path])
    >>> ears = np.stack([np.c_[x, y - 8], np.c_[x, y + 8]])       # (point, frame, xy)
    >>> with h5py.File(folder / "R01.analysis.h5", "w") as h5:
    ...     h5["tracks"] = ears.transpose(2, 0, 1)[None]
    ...     h5["node_names"] = [b"leftear", b"rightear"]
    >>> marks = np.array(list(ports.values()), dtype=float)
    >>> with h5py.File(folder / "ports.analysis.h5", "w") as h5:
    ...     h5["tracks"] = np.repeat(marks.T[None, :, :, None], 10, axis=-1)
    ...     h5["node_names"] = [b"center_port", b"left_port", b"right_port"]

    Load the session with the measured ports.

    >>> rig = RigConfig(posterior_nodes=("leftear", "rightear"), heading_node=None)
    >>> trials, df, series, ports_px, f0 = load_session(
    ...     folder / "R01.analysis.h5", folder / "R01_trials.csv",
    ...     frame0_time=4.0, sync_time_s=10.0, config=rig,
    ...     port_reference_h5=folder / "ports.analysis.h5",
    ...     port_nodes={"center": "center_port", "choice_L": "left_port",
    ...                 "choice_R": "right_port"})
    >>> len(trials)
    8
    >>> round(series["pixel_to_cm"], 4)          # 4 cm port spacing over 170 pixels
    0.0235
    >>> ports_px["choice_R"]
    array([900., 520.])
    """
    if config is None:
        if posterior_nodes is _UNSET or heading_node is _UNSET:
            raise ValueError(
                "Set the pose keypoints for this model: pass config=RigConfig(posterior_nodes=..., "
                "heading_node=...), or pass posterior_nodes and heading_node."
            )
        cfg = RigConfig(posterior_nodes=posterior_nodes, heading_node=heading_node)
    else:
        cfg = config
    pre_s = cfg.pre_s if pre_s is _UNSET else pre_s
    post_s = cfg.post_s if post_s is _UNSET else post_s
    posterior_nodes = (
        cfg.posterior_nodes if posterior_nodes is _UNSET else posterior_nodes
    )
    heading_node = cfg.heading_node if heading_node is _UNSET else heading_node
    centroid_nodes = cfg.centroid_nodes if centroid_nodes is _UNSET else centroid_nodes

    if frame0_time is None:
        raise ValueError(
            "frame0_time must be provided. Determine frame0_time from the video "
            "before loading the session. estimate_frame0_time is available as an "
            "experimental helper, but it is not used automatically."
        )
    try:
        frame0_time = float(frame0_time)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("frame0_time must be finite.") from exc
    if not np.isfinite(frame0_time):
        raise ValueError("frame0_time must be finite.")
    sync_time_s = _finite_time(sync_time_s, "sync_time_s")
    try:
        drift_ppm = float(drift_ppm)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "drift_ppm must be finite and greater than -1,000,000."
        ) from exc
    if not np.isfinite(drift_ppm) or drift_ppm <= -1e6:
        raise ValueError("drift_ppm must be finite and greater than -1,000,000.")

    from erpa import __version__
    from erpa.spatiotemporal.spatial import cm_per_pixel

    spacing = float(cfg.port_spacing_cm)
    measured_ports = ports_record is not None or port_reference_h5 is not None
    port_geometry: Dict[str, Any] = {}
    if measured_ports or port_nodes is not None:
        from erpa.core.ports import resolve_port_geometry

        ports, port_geometry = resolve_port_geometry(
            ports_record=ports_record,
            port_reference_h5=port_reference_h5,
            port_nodes=port_nodes,
        )
        if not np.isfinite(spacing) or spacing <= 0:
            raise ValueError("port_spacing_cm must be finite and positive.")
        # Port calibration is shared with trajectory-based port estimation.
        pixel_to_cm = cm_per_pixel(ports, port_spacing_cm=spacing)

    df = load_behavior_csv(
        behavioral_csv,
        has_sampling=has_sampling,
        animal_id=animal_id,
        drop_bad_trials=drop_bad_trials,
        renumber_trials=renumber_trials,
        write_trial_log=write_trial_log,
        log_csv=log_csv,
    )
    node_data = load_sleap_data(
        sleap_file, outlier_threshold=cfg.pose_outlier_threshold
    )

    series_kw = dict(
        framerate=cfg.framerate,
        smoothing_window=cfg.smoothing_window,
        poly_order=cfg.poly_order,
        posterior_nodes=posterior_nodes,
        heading_node=heading_node,
        heading_sign=cfg.heading_sign,
        centroid_nodes=centroid_nodes,
    )

    if measured_ports:
        series = compute_session_series(node_data, pixel_to_cm=pixel_to_cm, **series_kw)
        trials = build_trials(
            df,
            series,
            frame0_time,
            pre_s=pre_s,
            post_s=post_s,
            sync_time_s=sync_time_s,
            drift_ppm=drift_ppm,
        )
        series["port_geometry"] = {
            **port_geometry,
            "loaded_h5_path": os.path.abspath(sleap_file),
            "port_spacing_cm": spacing,
            "pixel_to_cm": float(pixel_to_cm),
        }
    else:
        # Build a provisional series to estimate port locations. Centroid positions
        # are in pixels, so the provisional velocity scale does not affect alignment.
        series = compute_session_series(node_data, **series_kw)
        trials = build_trials(
            df,
            series,
            frame0_time,
            pre_s=pre_s,
            post_s=post_s,
            sync_time_s=sync_time_s,
            drift_ppm=drift_ppm,
        )
        ports = locate_ports(trials)

        # When both choice ports are available, derive a session-specific spatial
        # scale and rebuild the velocity-dependent trial fields.
        if {"choice_L", "choice_R"} <= set(ports):
            pixel_to_cm = cm_per_pixel(ports, port_spacing_cm=spacing)
            series = compute_session_series(
                node_data, pixel_to_cm=pixel_to_cm, **series_kw
            )
            trials = build_trials(
                df,
                series,
                frame0_time,
                pre_s=pre_s,
                post_s=post_s,
                sync_time_s=sync_time_s,
                drift_ppm=drift_ppm,
            )
        else:
            pixel_to_cm = series["pixel_to_cm"]
            warnings.warn(
                "Both choice ports were not located, so velocity stays on "
                "the PIXEL_TO_CM_CONVERSION scale."
            )

    # Provenance is recorded for both port paths. pose_qc reads loaded_h5_path
    # to confirm it is screening the file the trials actually came from.
    series["extraction_config"] = {
        "erpa_version": __version__,
        "loader": "load_session",
        "frame_alignment": "linear_drift" if drift_ppm != 0.0 else "constant_rate",
        "drift_ppm": float(drift_ppm),
        "framerate": float(cfg.framerate),
        "effective_framerate": float(cfg.framerate) * (1.0 + drift_ppm * 1e-6),
        "timebase": "nominal_video_seconds",
        "timebase_description": (
            "Frame axes, padding, and derivatives use the nominal video framerate; "
            "effective_framerate is frames per behavior-clock second for event mapping."
        ),
        "loaded_h5_path": os.path.abspath(sleap_file),
        "port_source": "measured" if measured_ports else "locate_ports",
        "pixel_to_cm": float(pixel_to_cm),
        "posterior_nodes": list(posterior_nodes),
        "heading_node": heading_node,
        "heading_sign": cfg.heading_sign,
        "centroid_nodes": list(centroid_nodes) if centroid_nodes is not None else None,
        "animal_nodes": list(node_data),
        "pre_s": float(pre_s),
        "post_s": float(post_s),
        "smoothing_window": int(cfg.smoothing_window),
        "poly_order": int(cfg.poly_order),
        "pose_outlier_threshold": float(cfg.pose_outlier_threshold),
        "port_spacing_cm": spacing,
        "behavior": df.attrs["behavior_config"],
        "sync_time_s": sync_time_s,
        "frame0_time": frame0_time,
        "behavioral_csv": os.path.abspath(behavioral_csv),
    }
    return trials, df, series, ports, frame0_time


def load_sleap_data(
    sleap_file: str,
    outlier_threshold: float = POSE_OUTLIER_THRESHOLD,
) -> NodeData:
    """Read tracked body points from a SLEAP analysis file.

    Missing positions are filled by straight-line interpolation. Missing
    values at the start or end take the nearest tracked value. Single-frame
    jumps larger than ``outlier_threshold`` are treated as tracking errors
    and replaced.

    Parameters
    ----------
    sleap_file : str or path
        Path to a SLEAP ``.analysis.h5`` file with one tracked animal.
    outlier_threshold : float, optional
        Jump size, in pixels, above which a frame that jumps away and back
        is replaced. Default is 90.0.

    Returns
    -------
    dict of str to numpy.ndarray
        One entry per body point. Each array has shape (n_frames, 2, 1) and
        contains x and y in pixels.

    Notes
    -----
    After this step, filled frames look like real data. Use
    ``flag_pose_gaps`` on the original file to count frames that were
    missing.

    Examples
    --------
    A file with two ear points over 10 frames. One frame of the left ear
    is missing.

    >>> import pathlib, tempfile
    >>> import h5py
    >>> import numpy as np
    >>> from erpa.core.session import load_sleap_data
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "R01.analysis.h5"
    >>> x = 800.0 + 5.0 * np.arange(10)                       # pixels
    >>> ears = np.stack([np.c_[x, np.full(10, 342.0)], np.c_[x, np.full(10, 358.0)]])
    >>> ears[0, 4] = np.nan                                   # left ear lost in frame 4
    >>> with h5py.File(path, "w") as h5:
    ...     h5["tracks"] = ears.transpose(2, 0, 1)[None]      # (track, xy, point, frame)
    ...     h5["node_names"] = [b"leftear", b"rightear"]
    >>> pose = load_sleap_data(path)
    >>> sorted(pose), pose["leftear"].shape
    (['leftear', 'rightear'], (10, 2, 1))
    >>> pose["leftear"][3:6, 0, 0]
    array([815., 820., 825.])
    """
    with h5py.File(sleap_file, "r") as f:
        locations = f["tracks"][:].T  # Transpose to (frames, nodes, xy, tracks)
        node_names = [n.decode() for n in f["node_names"][:]]

    # Interpolate missing values
    locations = _fill_missing_values(locations)

    # Build dictionary of node positions
    node_data = {}
    for i, name in enumerate(node_names):
        node_data[name] = locations[:, i, :, :]

    # Clean outliers from each node's trajectory
    for node in node_data:
        node_data[node] = _clean_pose_outliers(
            node_data[node], threshold=outlier_threshold
        )

    return node_data


def locate_ports(trials: Sequence[Trial]) -> Ports:
    """Estimate port positions from where the animal was at port entries.

    Use this only for sessions with no port measurement. Measured ports from
    ``resolve_port_geometry`` are preferred, because estimated ports move
    with any error in the event timing. The center port is the median
    centroid position at center entry. Each choice port is the median
    centroid position at choice entry, split by the chosen side.

    Parameters
    ----------
    trials : list of dict
        Trials from ``build_trials`` or ``load_session``.

    Returns
    -------
    dict of str to numpy.ndarray
        Positions of ``"center"``, ``"choice_L"``, and ``"choice_R"``, in
        pixels. A port with no trials is left out.

    Examples
    --------
    Three trials with hand-set centroid positions at each event.

    >>> import numpy as np
    >>> from erpa import locate_ports
    >>> def trial(choice, choice_xy):
    ...     centroid = np.array([[860.0, 350.0], [860.0, 352.0], choice_xy])
    ...     return {"centroid": centroid, "choice": choice,
    ...             "events": {"center_entry": 0, "choice_entry": 2}}
    >>> ports = locate_ports([trial(0, [860.0, 182.0]), trial(1, [860.0, 518.0]),
    ...                       trial(1, [860.0, 522.0])])
    >>> {name: xy.tolist() for name, xy in ports.items()}
    {'center': [860.0, 350.0], 'choice_L': [860.0, 182.0], 'choice_R': [860.0, 520.0]}
    """
    bins = {"center": [], "choice_L": [], "choice_R": []}
    for t in trials:
        cen = t["centroid"]
        ce = t["events"]["center_entry"]
        ch = t["events"]["choice_entry"]
        if 0 <= ce < len(cen):
            bins["center"].append(cen[ce])
        if 0 <= ch < len(cen):
            key = "choice_R" if t["choice"] == 1 else "choice_L"
            bins[key].append(cen[ch])
    out = {}
    for k, vals in bins.items():
        if vals:
            out[k] = np.nanmedian(np.array(vals), axis=0)
    return out


def ports_array(ports: Mapping[str, np.ndarray]) -> np.ndarray:
    """Stack port positions into one array in a fixed order.

    Parameters
    ----------
    ports : dict of str to array_like
        Port positions in pixels, keyed by ``"center"``, ``"choice_L"``, and
        ``"choice_R"``.

    Returns
    -------
    numpy.ndarray, shape (n_ports, 2)
        Port positions in pixels, ordered center, left, right. Ports not in
        ``ports`` are skipped.

    Examples
    --------
    >>> from erpa import ports_array
    >>> ports_array({"choice_R": (900, 520), "center": (900, 350),
    ...              "choice_L": (900, 180)})
    array([[900, 350],
           [900, 180],
           [900, 520]])
    """
    order = [k for k in ("center", "choice_L", "choice_R") if k in ports]
    return np.array([ports[k] for k in order])


def prepare_figure_trials(
    trials: Sequence[Trial],
    velocity_key: str = "lin_vel",
) -> List[Trial]:
    """Add the fields that trajectory and speed plots use.

    For each trial, the speed peak after center exit and the rest minimum
    before it are found with ``find_peak_velocity`` and
    ``find_velocity_minimum``. The input trials are not changed.

    Parameters
    ----------
    trials : list of dict
        Trials from ``build_trials`` or ``load_session``.
    velocity_key : str, optional
        Name of the speed signal to use. Default is ``"lin_vel"``, the
        centroid speed in cm/s.

    Returns
    -------
    list of dict
        Copies of the trials with these fields added. ``trajectory`` is the
        centroid path in pixels. ``velocity`` is the chosen speed signal.
        ``localmax`` is the peak speed, and ``lmax_idx`` its frame.
        ``localmin`` is the frame of the rest minimum. ``error`` is 0 or 1.

    Examples
    --------
    >>> import numpy as np
    >>> from erpa import prepare_figure_trials
    >>> speed = np.array([4, 2, 5, 3, 1, 5, 14, 30, 22, 8, 3], dtype=float)  # cm/s
    >>> trial = {"centroid": np.zeros((11, 2)), "lin_vel": speed, "error": 0,
    ...          "events": {"center_entry": 2, "center_exit": 4, "choice_entry": 9}}
    >>> ready = prepare_figure_trials([trial])[0]
    >>> ready["localmax"], ready["lmax_idx"], ready["localmin"]
    (30.0, 7, 4)
    """
    out = []
    for t in trials:
        vel = np.asarray(t[velocity_key], float)
        center_exit = t["events"].get("center_exit", 0)
        peak_vel, peak_idx = find_peak_velocity(vel, search_start=center_exit)
        min_idx = find_velocity_minimum(vel, peak_idx) if peak_idx is not None else 0
        d = dict(t)
        d["trajectory"] = t["centroid"]
        d["velocity"] = vel
        d["error"] = int(t["error"])
        d["localmax"] = peak_vel
        d["lmax_idx"] = peak_idx
        d["localmin"] = min_idx
        out.append(d)
    return out

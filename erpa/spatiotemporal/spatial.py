"""Geometric and kinematic measures for ERPA trials.

This module computes scalar and curve-based measures from the decision movement,
defined as the segment from center exit to choice entry. The functions use a
one-dimensional decision axis for the collinear two-choice port layout.
The scalar deviation and path-length outputs use projected center-to-chosen
normalization. Stored velocities retain their saved units.
"""

import warnings
from dataclasses import asdict, dataclass
from typing import Any, Dict, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.ndimage import gaussian_filter1d

from erpa._identity import ANIMAL_COLUMNS, IDENTITY_COLUMNS, SESSION_COLUMNS
from erpa.util import as_meta_frame, scalar_trial_metadata
from erpa.spatiotemporal.entry import EntryMeasureConfig, entry_scalar_measures, _entry_index
from erpa.core.angular_signals import ANGULAR_ALGORITHM


Trial = Dict[str, Any]
ScalarMeasures = Dict[str, Any]
Ports = Mapping[str, ArrayLike]
DeviationDirection = Literal["chosen", "unchosen"]


def decision_axis(ports: Ports) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Describe the line through the two choice ports.

    The decision axis runs from the left choice port to the right choice
    port. Positions are measured along it from the center port. A choice of
    1, the right port, lies on the positive side. A choice of 0 lies on the
    negative side.

    Parameters
    ----------
    ports : dict
        Positions of ``"center"``, ``"choice_L"``, and ``"choice_R"``, each an
        ``(x, y)`` pair in pixels.

    Returns
    -------
    center : numpy.ndarray, shape (2,)
        Center-port position, in pixels.
    u : numpy.ndarray, shape (2,)
        Unit vector from the left port toward the right port.
    dR : float
        Distance from the center port to the right port along the axis, in
        pixels. Positive when the center lies between the choice ports.
    dL : float
        Distance from the center port to the left port along the axis, in
        pixels. Negative when the center lies between the choice ports.

    Examples
    --------
    >>> from erpa.spatiotemporal.spatial import decision_axis
    >>> ports = {"center": (900.0, 350.0), "choice_L": (900.0, 180.0),
    ...          "choice_R": (900.0, 520.0)}                     # pixels
    >>> center, u, d_right, d_left = decision_axis(ports)
    >>> u, d_right, d_left
    (array([0., 1.]), 170.0, -170.0)
    """
    center = np.asarray(ports["center"], float)
    cL = np.asarray(ports["choice_L"], float)
    cR = np.asarray(ports["choice_R"], float)
    axis = cR - cL
    u = axis / np.linalg.norm(axis)
    dR = float((cR - center) @ u)   # > 0
    dL = float((cL - center) @ u)   # < 0
    return center, u, dR, dL


def cm_per_pixel(ports: Ports, port_spacing_cm: float = 4.0) -> float:
    """Compute the image scale from the spacing of the choice ports.

    The left and right choice ports are taken to be two equal port gaps
    apart, with the center port between them. Each gap is
    ``port_spacing_cm`` long. The scale is that physical distance divided
    by the measured distance in pixels.

    Parameters
    ----------
    ports : dict
        Positions of ``"choice_L"`` and ``"choice_R"``, each an ``(x, y)``
        pair in pixels.
    port_spacing_cm : float, optional
        Distance between adjacent ports, in cm. Default is 4.0.

    Returns
    -------
    float
        Scale, in cm per pixel.

    Raises
    ------
    ValueError
        If the two choice ports have the same position.

    Examples
    --------
    Choice ports 340 pixels apart, two 4-cm gaps.

    >>> from erpa.spatiotemporal.spatial import cm_per_pixel
    >>> ports = {"choice_L": (900.0, 180.0), "choice_R": (900.0, 520.0)}
    >>> round(cm_per_pixel(ports, port_spacing_cm=4.0), 5)   # cm per pixel
    0.02353
    """
    cL = np.asarray(ports["choice_L"], float)
    cR = np.asarray(ports["choice_R"], float)
    pix_dist = float(np.linalg.norm(cR - cL))   # left to right, two gaps
    if pix_dist <= 0:
        raise ValueError("choice ports coincide; cannot derive a pixel scale.")
    return (2.0 * port_spacing_cm) / pix_dist


def _smooth_xy(xy: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """
    Smooth a two-dimensional trajectory with a Gaussian filter.

    Parameters
    ----------
    xy : np.ndarray
        Position array with shape ``(n_frames, 2)``.
    sigma : float, optional
        Standard deviation of the Gaussian kernel, in frames.

    Returns
    -------
    np.ndarray
        Smoothed trajectory with shape ``(n_frames, 2)``. Trajectories with
        fewer than three frames are returned unchanged.
    """
    if xy.shape[0] < 3:
        return xy
    return np.column_stack([gaussian_filter1d(xy[:, 0], sigma),
                            gaussian_filter1d(xy[:, 1], sigma)])


def _segment_xy(
    trial: Trial,
    ce: int,
    ch: int,
    node: str,
    node_names: Optional[Sequence[str]],
) -> Optional[np.ndarray]:
    """
    Extract node positions for the decision segment.

    Parameters
    ----------
    trial : dict
        ERPA trial dictionary.
    ce : int
        Center-exit frame index within the trial window.
    ch : int
        Choice-entry frame index within the trial window.
    node : str
        ``"centroid"`` or a pose-node name.
    node_names : sequence of str or None
        Pose-node names in the order used by ``trial["nodes"]``.

    Returns
    -------
    np.ndarray or None
        Position array with shape ``(n_frames, 2)`` for frames ``ce`` through
        ``ch`` inclusive, or ``None`` when the node is unavailable.
    """
    if node == "centroid":
        return trial["centroid"][ce:ch + 1].astype(float)
    if node_names is None or node not in list(node_names):
        return None
    j = list(node_names).index(node)
    return trial["nodes"][ce:ch + 1, j, :].astype(float)


def _arclen(xy: np.ndarray) -> np.ndarray:
    """Compute cumulative arc length for a two-dimensional trajectory.

    Parameters
    ----------
    xy : np.ndarray
        Position array with shape ``(n_frames, 2)``.

    Returns
    -------
    np.ndarray
        Cumulative path length in the same units as ``xy`` and with shape
        ``(n_frames,)``.
    """
    step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(step)])


def arclength_resample(xy: ArrayLike, n_points: int = 30) -> np.ndarray:
    """Resample a path at equal steps of distance traveled.

    Time-based samples bunch up where the animal is slow. Distance-based
    samples spread evenly along the path, so the result describes the shape
    of the path regardless of speed.

    Parameters
    ----------
    xy : array_like, shape (n_frames, 2)
        Positions along the path, in any unit, usually pixels.
    n_points : int, optional
        Number of points in the result. Default is 30.

    Returns
    -------
    numpy.ndarray, shape (n_points, 2)
        Positions at equal distances along the path, in the units of
        ``xy``. A path that never moves returns its first point repeated.

    Examples
    --------
    An L-shaped path. The animal moves 30 pixels in 3 frames, then 30 pixels
    in 1 frame. Five equally spaced points fall 15 pixels apart.

    >>> import numpy as np
    >>> from erpa.spatiotemporal.spatial import arclength_resample
    >>> xy = np.array([[0, 0], [10, 0], [20, 0], [30, 0], [30, 30]], dtype=float)
    >>> arclength_resample(xy, n_points=5)
    array([[ 0.,  0.],
           [15.,  0.],
           [30.,  0.],
           [30., 15.],
           [30., 30.]])
    """
    xy = np.asarray(xy, float)
    arc = _arclen(xy)
    if arc[-1] <= 0:
        return np.repeat(xy[:1], n_points, axis=0)
    grid = np.linspace(0, arc[-1], n_points)
    return np.column_stack([np.interp(grid, arc, xy[:, 0]),
                            np.interp(grid, arc, xy[:, 1])])


@dataclass
class TrialGeometry:
    """Landmarks and summary measures of one trial's movement to the chosen port.

    ``compute_trial_geometry`` returns this record. Use it to plot or check
    the landmarks behind each summary measure. The decision segment runs
    from center exit to choice entry. All frame indices count from the
    start of that segment unless stated.

    Attributes
    ----------
    idx : int
        Position of the trial in the session's trial list.
    choice : int
        Chosen side, 0 for left or 1 for right.
    error : int
        1 for an error trial, 0 for a correct trial.
    s : float
        +1 when the chosen port lies in the positive direction of the
        decision axis, -1 otherwise.
    fps : float
        Video frame rate, in Hz.
    pix : float
        Image scale, in cm per pixel.
    center : numpy.ndarray
        Center-port position, in pixels.
    u : numpy.ndarray
        Unit vector of the decision axis, from left port to right port.
    chosen_port, unchosen_port : numpy.ndarray
        Positions of the chosen and unchosen ports, in pixels.
    d_chosen : float
        Distance from the center port to the chosen port, in pixels.
    ce, ch : int
        Frames of center exit and choice entry within the trial window.
    xy, sm : numpy.ndarray
        Raw and smoothed positions over the segment, in pixels.
    arc : numpy.ndarray
        Distance traveled along the smoothed path, in pixels.
    total : float
        Total length of the smoothed path, in pixels.
    disp : float
        Straight-line distance from start to end of the segment, in pixels.
    p : numpy.ndarray
        Position along the decision axis toward the chosen port, in pixels.
    i_dev : int
        Frame of the largest movement toward the unchosen port.
    dev_pix : float
        Size of that movement, in pixels.
    dev_point : numpy.ndarray
        Position at ``i_dev``, in pixels.
    idx_commit : int
        First frame at which progress toward the chosen port reaches
        ``commit_frac`` of the center-to-chosen-port distance.
    commit_thr : float
        That progress threshold, in pixels.
    commit_frac : float
        Fraction of the center-to-chosen-port distance used for the
        threshold, from 0 to 1.
    commit_point : numpy.ndarray
        Position at ``idx_commit``, in pixels.
    i_land : int
        Frame at which the early heading is read.
    head_point : numpy.ndarray
        Position at ``i_land``, in pixels.
    head_vec : numpy.ndarray
        Unit vector of the movement direction at ``i_land``.
    head_to_chosen : float
        How much that direction points toward the chosen port, from -1,
        straight at the unchosen port, to 1, straight at the chosen port.
    landmark_frac : float
        Fraction of the path length at which the early heading is read.
    t : numpy.ndarray
        Trial time axis, in seconds.
    lin_vel : numpy.ndarray
        Centroid speed, in cm/s.
    ang_vel : numpy.ndarray
        Head turning rate, in radians per second.
    i_pkv : int
        Frame of peak speed in the segment.
    i_pka : int
        Frame of peak head turning rate near ``i_pkv``.
    win : tuple of int
        First and last frame searched for the turning-rate peak.
    half : int
        Half-width of that search, in frames.
    scalars : dict
        The trial's summary measures. See ``compute_trial_geometry``.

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
    >>> from erpa.spatiotemporal.spatial import compute_trial_geometry
    >>> measures, geometry = compute_trial_geometry(trials[0], ports)
    >>> type(geometry).__name__, geometry.choice
    ('TrialGeometry', 0)
    >>> round(geometry.d_chosen, 1), round(geometry.total, 1)      # pixels
    (170.0, 168.8)
    """
    idx: int
    choice: int
    error: int
    s: float
    fps: float
    pix: float
    center: np.ndarray
    u: np.ndarray
    chosen_port: np.ndarray
    unchosen_port: np.ndarray
    d_chosen: float
    ce: int
    ch: int
    xy: np.ndarray
    sm: np.ndarray
    arc: np.ndarray
    total: float
    disp: float
    p: np.ndarray
    i_dev: int
    dev_pix: float
    dev_point: np.ndarray
    idx_commit: int
    commit_thr: float
    commit_frac: float
    commit_point: np.ndarray
    i_land: int
    head_point: np.ndarray
    head_vec: np.ndarray
    head_to_chosen: float
    landmark_frac: float
    t: np.ndarray
    lin_vel: np.ndarray
    ang_vel: np.ndarray
    i_pkv: int
    i_pka: int
    win: Tuple[int, int]
    half: int
    scalars: ScalarMeasures


def compute_trial_geometry(
    trial: Trial,
    ports: Ports,
    node: str = "centroid",
    node_names: Optional[Sequence[str]] = None,
    pix: Optional[float] = None,
    port_spacing_cm: float = 4.0,
    landmark_frac: float = 0.2,
    commit_frac: float = 0.5,
    smooth_sigma: float = 1.5,
    *,
    entry_config: Optional[EntryMeasureConfig] = None,
) -> Optional[Tuple[ScalarMeasures, TrialGeometry]]:
    """Measure one trial's movement from center exit to choice entry.

    The decision segment runs from center exit through choice entry. The
    function returns the trial's summary measures and the landmarks behind
    them. It returns None when the segment is cut off by the trial window,
    has fewer than four frames, contains missing positions, or names a body
    point that was not tracked.

    Parameters
    ----------
    trial : dict
        One trial from ``build_trials`` or ``load_session``.
    ports : dict
        Positions of ``"center"``, ``"choice_L"``, and ``"choice_R"``, in
        pixels.
    node : str, optional
        Body point used for the path. ``"centroid"`` uses the body centroid.
        Any other name selects a tracked point. Default is ``"centroid"``.
    node_names : sequence of str or None, optional
        Names of the tracked points, in the order stored in
        ``trial["nodes"]``. Needed when ``node`` is not ``"centroid"``.
    pix : float or None, optional
        Image scale, in cm per pixel. None computes it from ``ports`` and
        ``port_spacing_cm``.
    port_spacing_cm : float, optional
        Distance between adjacent ports, in cm. Default is 4.0.
    landmark_frac : float, optional
        Fraction of the path length at which the early heading is read, from
        0 to 1. Default is 0.2.
    commit_frac : float, optional
        Fraction of the center-to-chosen-port distance that marks clear
        progress toward the chosen port, from 0 to 1. Default is 0.5.
    smooth_sigma : float, optional
        Width of the Gaussian smoothing applied to the path, in video frames.
        Default is 1.5.
    entry_config : EntryMeasureConfig or None, optional
        Settings for the center-entry direction measures. Use the same
        values as the continuous measures. None uses the defaults.

    Returns
    -------
    tuple of (dict, TrialGeometry) or None
        The summary measures and the landmarks, or None when the trial
        cannot be measured. Key measures:

        * ``vel_choice``: speed at choice entry, in cm/s.
        * ``peak_lin_vel``: peak speed in the segment, in cm/s.
        * ``t_peak_lin_vel``: time from center exit to peak speed, in seconds.
        * ``peak_ang_vel``: head turning rate near the speed peak, in
          radians per second.
        * ``ang_peak_lag``: time from the speed peak to the turning peak, in
          seconds.
        * ``t_choice``: time from center exit to choice entry, in seconds.
        * ``dev_unc_max``: furthest position along the decision axis toward
          the unchosen port, as a fraction of the center-to-chosen-port
          distance. Positive values lie toward the chosen port.
        * ``t_dev``: time from center exit to that point, in seconds.
        * ``head_to_chosen``: early head direction along the choice axis,
          from -1 to 1. Positive values point toward the chosen port.
        * Center-entry measures ending in ``_init``. See
          ``entry_scalar_measures``.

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
    >>> from erpa.spatiotemporal.spatial import compute_trial_geometry
    >>> measures, geometry = compute_trial_geometry(trials[0], ports)
    >>> {k: round(measures[k], 3) for k in ("t_choice", "peak_lin_vel", "dev_unc_max")}
    {'t_choice': 0.56, 'peak_lin_vel': 19.68, 'dev_unc_max': -0.051}
    """
    if pix is None:
        pix = cm_per_pixel(ports, port_spacing_cm)
    center, u, dR, dL = decision_axis(ports)
    t = trial
    ce = t["events"]["center_exit"]
    ch = t["events"]["choice_entry"]
    if ce < 1 or ch >= len(t["lin_vel"]) or ch <= ce:        # clipped segment
        return None

    xy = _segment_xy(t, ce, ch, node, node_names)
    if xy is None or xy.shape[0] < 4 or not np.all(np.isfinite(xy)):
        return None

    choice = int(t["choice"])
    s = 1.0 if choice == 1 else -1.0                          # chosen dir along u
    d_chosen = abs(dR if choice == 1 else dL)                 # center to chosen, px
    chosen_port = np.asarray(ports["choice_R"] if choice == 1
                             else ports["choice_L"], float)
    unchosen_port = np.asarray(ports["choice_L"] if choice == 1
                               else ports["choice_R"], float)

    p = (xy - center) @ u                                     # signed pos on axis
    toward_chosen = s * p                                     # + = toward chosen, - = toward unchosen
    i_dev = int(np.argmin(toward_chosen))
    dev_pix = float(toward_chosen[i_dev])

    sm = _smooth_xy(xy, smooth_sigma)
    step = np.linalg.norm(np.diff(sm, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(step)])
    total = arc[-1]
    disp = np.linalg.norm(sm[-1] - sm[0])

    head = t["head_angle"][ce:ch + 1]
    i_land = int(np.searchsorted(arc, landmark_frac * total))
    i_land = min(i_land, len(head) - 1)
    hv = np.array([np.cos(head[i_land]), np.sin(head[i_land])])
    head_to_chosen = float(s * (hv @ u))

    prog = s * p                                              # progress to chosen
    thr = commit_frac * d_chosen
    idx_commit = int(np.argmax(prog >= thr)) if np.any(prog >= thr) else len(prog) - 1

    fps = t["framerate"]
    lv = np.asarray(t["lin_vel"], float)
    av = np.asarray(t["ang_vel"], float)

    # Peak linear velocity during the decision movement, from center exit
    # through choice entry. ``lin_vel`` is already in cm/s when trials are built
    # from ``compute_session_series``.
    lv_seg = lv[ce:ch + 1]
    if lv_seg.size and np.any(np.isfinite(lv_seg)):
        i_pkv = ce + int(np.nanargmax(lv_seg))
        peak_lin_vel = float(lv[i_pkv])
    else:
        i_pkv = ch
        peak_lin_vel = np.nan

    # Time from center exit to peak linear velocity, in seconds. Time zero is
    # center exit, not cue onset, trial onset, or movement onset.
    t_peak_lin_vel = (
        float((i_pkv - ce) / fps)
        if np.isfinite(peak_lin_vel)
        else np.nan
    )

    half = int(round(0.12 * fps))
    a0 = max(0, i_pkv - half)
    a1 = min(len(av), i_pkv + half + 1)
    win = av[a0:a1]
    if len(win):
        i_pka = a0 + int(np.argmax(np.abs(win)))
        peak_ang_vel = float(av[i_pka])
        ang_peak_lag = float((i_pka - i_pkv) / fps)
    else:
        i_pka = i_pkv
        peak_ang_vel, ang_peak_lag = np.nan, np.nan

    scalars = dict(
        idx=t["idx"], trial=int(t.get("trial", -1)),
        target=t["target"], choice=choice,
        trial_type=t.get("trial_type", np.nan),
        error=int(t["error"]),
        cue=t.get("cue", np.nan), sampling=t["sampling"], rt=t["rt"],
        vel_choice=float(lv[ch]),
        peak_lin_vel=peak_lin_vel,
        t_peak_lin_vel=t_peak_lin_vel,
        peak_ang_vel=peak_ang_vel,
        ang_peak_lag=ang_peak_lag,
        t_choice=(ch - ce) / fps,
        dev_unc_max=dev_pix / d_chosen,
        t_dev=i_dev / fps,
        head_to_chosen=head_to_chosen,
    )

    scalars.update({key: t[key] for key in
                    ("trial_uid", *SESSION_COLUMNS, *ANIMAL_COLUMNS)
                    if key in t})

    # Entry samples are independent of the decision-segment
    # calculations above. The same saved frame supplies position and lin_vel.
    entry_idx = _entry_index(t, len(t["centroid"]))
    entry_position = np.full(2, np.nan)
    if entry_idx is not None:
        entry_segment = _segment_xy(t, entry_idx, entry_idx, node, node_names)
        if entry_segment is not None and entry_segment.shape == (1, 2):
            entry_position = entry_segment[0]
    scalars.update(entry_scalar_measures(
        t, ports, center=center, axis=u, side_sign=s,
        projected_chosen_distance=d_chosen, deviation_position=entry_position,
        config=entry_config,
    ))

    geom = TrialGeometry(
        idx=int(t["idx"]), choice=choice, error=int(t["error"]), s=s,
        fps=float(fps), pix=float(pix),
        center=center, u=u, chosen_port=chosen_port, unchosen_port=unchosen_port,
        d_chosen=float(d_chosen),
        ce=int(ce), ch=int(ch), xy=xy, sm=sm, arc=arc,
        total=float(total), disp=float(disp), p=p,
        i_dev=i_dev, dev_pix=dev_pix, dev_point=xy[i_dev],
        idx_commit=int(idx_commit), commit_thr=float(thr),
        commit_frac=float(commit_frac),
        commit_point=xy[min(idx_commit, len(xy) - 1)],
        i_land=i_land, head_point=xy[i_land], head_vec=hv,
        head_to_chosen=head_to_chosen, landmark_frac=float(landmark_frac),
        t=np.asarray(t["t"], float), lin_vel=np.asarray(lv, float),
        ang_vel=np.asarray(av, float),
        i_pkv=int(i_pkv), i_pka=int(i_pka), win=(int(a0), int(a1)), half=int(half),
        scalars=scalars,
    )
    return scalars, geom


def scalar_feature_matrix(
    trials: Sequence[Trial],
    ports: Ports,
    node: str = "centroid",
    node_names: Optional[Sequence[str]] = None,
    pix: Optional[float] = None,
    port_spacing_cm: float = 4.0,
    landmark_frac: float = 0.2,
    commit_frac: float = 0.5,
    smooth_sigma: float = 1.5,
    *,
    entry_config: Optional[EntryMeasureConfig] = None,
) -> pd.DataFrame:
    """Build a table of summary measures with one row per measurable trial.

    Each trial is measured with ``compute_trial_geometry``. Trials whose
    decision segment is cut off or incomplete are skipped.

    Parameters
    ----------
    trials : list of dict
        Trials from ``build_trials`` or ``load_session``.
    ports : dict
        Positions of ``"center"``, ``"choice_L"``, and ``"choice_R"``, in
        pixels.
    node : str, optional
        Body point used for the path. Default is ``"centroid"``.
    node_names : sequence of str or None, optional
        Names of the tracked points. Needed when ``node`` is not
        ``"centroid"``.
    pix : float or None, optional
        Image scale, in cm per pixel. None computes it from the ports.
    port_spacing_cm : float, optional
        Distance between adjacent ports, in cm. Default is 4.0.
    landmark_frac : float, optional
        Fraction of the path length at which the early heading is read.
        Default is 0.2.
    commit_frac : float, optional
        Fraction of the center-to-chosen-port distance that marks clear
        progress. Default is 0.5.
    smooth_sigma : float, optional
        Width of the Gaussian path smoothing, in video frames. Default is 1.5.
    entry_config : EntryMeasureConfig or None, optional
        Settings for the center-entry direction measures.

    Returns
    -------
    pandas.DataFrame
        One row per measured trial. Contains the behavioral columns, such as
        ``sampling`` and ``rt`` in seconds, and the measures listed in
        ``compute_trial_geometry``. Times are measured from center exit.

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
    >>> from erpa.spatiotemporal.spatial import scalar_feature_matrix
    >>> table = scalar_feature_matrix(trials, ports)
    >>> table[["trial", "choice", "rt", "peak_lin_vel", "dev_unc_max"]].round(3).head(4)
       trial  choice     rt  peak_lin_vel  dev_unc_max
    0      1       0  0.554        19.680       -0.051
    1      2       1  0.685        13.528       -0.047
    2      3       0  0.443        22.077       -0.021
    3      4       0  0.685        12.927       -0.031
    """
    if pix is None:
        pix = cm_per_pixel(ports, port_spacing_cm)
    rows, n_skip = [], 0

    for t in trials:
        res = compute_trial_geometry(
            t, ports, node=node, node_names=node_names, pix=pix,
            port_spacing_cm=port_spacing_cm, landmark_frac=landmark_frac,
            commit_frac=commit_frac, smooth_sigma=smooth_sigma, entry_config=entry_config)
        if res is None:
            n_skip += 1
            continue
        row = dict(res[0])
        # CSV labels travel with their trial; calculated measures cannot be replaced.
        standard = {"idx", "trial", "target", "choice", "trial_type", "error",
                    "cue", "sampling", "rt", *IDENTITY_COLUMNS, "trial_uid"}
        collisions = (set(t.get("_behavior_columns", ())) & set(row)) - standard
        if collisions:
            raise ValueError(f"Behavioral metadata conflicts with computed measures: {sorted(collisions)}.")
        row = {**t.get("_behavior_metadata", {}), **row}
        rows.append(row)

    if n_skip:
        warnings.warn(f"scalar_feature_matrix skipped {n_skip} trials with a "
                      f"clipped or invalid decision segment.")
    table = pd.DataFrame(rows)
    table.attrs["scalar_schema"] = "entry_and_normalized_v2"
    table.attrs["entry_velocity_source"] = "trial.lin_vel[events.center_entry]"
    table.attrs["entry_position_source"] = f"trial.{node}[events.center_entry]"
    table.attrs["entry_angle_source"] = "shared_continuous[events.center_entry]"
    table.attrs["angular_algorithm"] = ANGULAR_ALGORITHM
    table.attrs["angular_config"] = asdict(entry_config or EntryMeasureConfig())
    table.attrs["angular_context"] = "full_saved_trial_before_output_crop"
    table.attrs["decision_window"] = "center_exit through choice_entry (unchanged)"
    return table


def deviation_curves(
    trials: Sequence[Trial],
    ports: Ports,
    n_points: int = 30,
    node: str = "centroid",
    node_names: Optional[Sequence[str]] = None,
    normalize: bool = True,
    pix: Optional[float] = None,
    port_spacing_cm: float = 4.0,
    toward: DeviationDirection = "chosen",
    smooth_sigma: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Trace each trial's position along the decision axis against distance traveled.

    Each path from center exit to choice entry is projected onto the
    decision axis and resampled at equal steps of distance traveled. The
    horizontal axis of each curve is the fraction of the path completed,
    from 0 to 1. It is not time.

    Parameters
    ----------
    trials : list of dict
        Trials from ``build_trials`` or ``load_session``.
    ports : dict
        Positions of ``"center"``, ``"choice_L"``, and ``"choice_R"``, in
        pixels.
    n_points : int, optional
        Number of points per curve. Default is 30.
    node : str, optional
        Body point used for the path. Default is ``"centroid"``.
    node_names : sequence of str or None, optional
        Names of the tracked points. Needed when ``node`` is not
        ``"centroid"``.
    normalize : bool, optional
        True gives positions as a fraction of the center-to-chosen-port
        distance. False gives positions in cm. Default is True.
    pix : float or None, optional
        Image scale, in cm per pixel, used when ``normalize`` is False. None
        computes it from the ports.
    port_spacing_cm : float, optional
        Distance between adjacent ports, in cm. Default is 4.0.
    toward : {"chosen", "unchosen"}, optional
        Which direction counts as positive. ``"chosen"`` makes movement
        toward the chosen port positive. Default is ``"chosen"``.
    smooth_sigma : float, optional
        Width of the Gaussian path smoothing, in video frames. Default is 1.0.

    Returns
    -------
    grid : numpy.ndarray, shape (n_points,)
        Fraction of the path completed, from 0 to 1.
    Y : numpy.ndarray, shape (n_trials, n_points)
        Position along the decision axis for each kept trial. A value of 1
        is the chosen port when ``normalize`` is True.
    meta : pandas.DataFrame
        One row of trial information per curve.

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
    >>> from erpa.spatiotemporal.spatial import deviation_curves
    >>> grid, Y, meta = deviation_curves(trials, ports)
    >>> Y.shape
    (12, 30)
    >>> Y[0, [0, 15, 29]].round(3)          # start, middle and end of trial 1
    array([-0.004,  0.461,  0.944])
    """
    center, u, dR, dL = decision_axis(ports)
    if not normalize and pix is None:
        pix = cm_per_pixel(ports, port_spacing_cm)
    grid = np.linspace(0, 1, n_points)
    sgn = 1.0 if toward == "chosen" else -1.0
    rows, meta, n_skip = [], [], 0

    for t in trials:
        ce = t["events"]["center_exit"]
        ch = t["events"]["choice_entry"]
        if ce < 1 or ch >= len(t["lin_vel"]) or ch <= ce:
            n_skip += 1
            continue
        xy = _segment_xy(t, ce, ch, node, node_names)
        if xy is None or xy.shape[0] < 4 or not np.all(np.isfinite(xy)):
            n_skip += 1
            continue
        xy = _smooth_xy(xy, smooth_sigma)

        choice = int(t["choice"])
        s = 1.0 if choice == 1 else -1.0
        d_chosen = abs(dR if choice == 1 else dL)
        q = sgn * s * ((xy - center) @ u)     # pixels, toward chosen or unchosen
        if normalize:
            q = q / d_chosen                  # dimensionless fraction of the
        elif pix is not None:                 # center-to-port distance
            q = q * pix                       # centimeters

        arc = _arclen(xy)
        if arc[-1] <= 0:
            n_skip += 1
            continue
        rows.append(np.interp(grid * arc[-1], arc, q))
        meta.append(scalar_trial_metadata(t))

    if n_skip:
        warnings.warn(f"deviation_curves skipped {n_skip} trials with a clipped "
                      f"or invalid decision segment.")
    return grid, np.array(rows), as_meta_frame(meta)


def arclength_signal(
    trials: Sequence[Trial],
    key: str = "lin_vel",
    n_points: int = 30,
    node: str = "centroid",
    node_names: Optional[Sequence[str]] = None,
    smooth_sigma: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Resample a trial signal against distance traveled instead of time.

    Each signal is taken from center exit to choice entry and resampled at
    equal steps of distance along the path. This shows, for example, how
    fast the animal moved at each point of its route.

    Parameters
    ----------
    trials : list of dict
        Trials from ``build_trials`` or ``load_session``.
    key : str, optional
        Name of the trial signal. Default is ``"lin_vel"``, the centroid
        speed in cm/s.
    n_points : int, optional
        Number of points per curve. Default is 30.
    node : str, optional
        Body point used to measure distance. Default is ``"centroid"``.
    node_names : sequence of str or None, optional
        Names of the tracked points. Needed when ``node`` is not
        ``"centroid"``.
    smooth_sigma : float, optional
        Width of the Gaussian path smoothing, in video frames. Default is 1.0.

    Returns
    -------
    grid : numpy.ndarray, shape (n_points,)
        Fraction of the path completed, from 0 to 1.
    Y : numpy.ndarray, shape (n_trials, n_points)
        The signal at each point, in its own units.
    meta : pandas.DataFrame
        One row of trial information per curve.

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
    >>> from erpa.spatiotemporal.spatial import arclength_signal
    >>> grid, speed, meta = arclength_signal(trials, key="lin_vel")
    >>> speed.shape
    (12, 30)
    >>> speed[0, [0, 15, 29]].round(1)       # cm/s at start, middle and end
    array([ 0.5, 13.1,  4.1])
    """
    grid = np.linspace(0, 1, n_points)
    rows, meta, n_skip = [], [], 0
    for t in trials:
        ce = t["events"]["center_exit"]
        ch = t["events"]["choice_entry"]
        if ce < 1 or ch >= len(t[key]) or ch <= ce:
            n_skip += 1
            continue
        xy = _segment_xy(t, ce, ch, node, node_names)
        if xy is None or xy.shape[0] < 4 or not np.all(np.isfinite(xy)):
            n_skip += 1
            continue
        xy = _smooth_xy(xy, smooth_sigma)
        sig = np.asarray(t[key][ce:ch + 1], float)
        if sig.shape[0] != xy.shape[0] or not np.all(np.isfinite(sig)):
            n_skip += 1
            continue
        arc = _arclen(xy)
        if arc[-1] <= 0:
            n_skip += 1
            continue
        rows.append(np.interp(grid * arc[-1], arc, sig))
        meta.append(scalar_trial_metadata(t))
    if n_skip:
        warnings.warn(f"arclength_signal skipped {n_skip} trials.")
    return grid, np.array(rows), as_meta_frame(meta)

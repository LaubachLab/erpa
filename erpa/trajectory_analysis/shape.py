"""Arc-length preparation, wall-positive orientation, and elastic shape fPCA."""
from __future__ import annotations

import contextlib
from importlib.metadata import version
import io
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from erpa import _validate as check
from erpa._identity import IDENTITY_COLUMNS
from erpa.fda.registration import _dp_align_batch
from erpa.trajectory_analysis.metrics import _infer_wall_side

_trap = getattr(np, "trapezoid", None) or np.trapz


def _innerprod_q2(q1: np.ndarray, q2: np.ndarray) -> float:
    """L2 inner product of two (2, T) SRVFs on [0, 1]."""
    t = np.linspace(0.0, 1.0, q1.shape[1])
    return float(_trap(np.sum(q1 * q2, axis=0), t))


def _curve_to_q(beta: np.ndarray) -> np.ndarray:
    """Convert a (2, T) curve to its unit-norm SRVF on [0, 1]."""
    n_pts = beta.shape[1]
    dt = 1.0 / (n_pts - 1)
    vel = np.gradient(beta, dt, axis=1)
    speed = np.sqrt(np.sum(vel * vel, axis=0))
    q = np.zeros_like(vel)
    ok = speed > 1e-12
    q[:, ok] = vel[:, ok] / np.sqrt(speed[ok])
    q_norm = np.sqrt(_innerprod_q2(q, q))
    return q / q_norm if q_norm > 1e-12 else q


def _q_to_curve(q: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Integrate a (2, T) SRVF back into a (T, 2) 2D path starting at (0, 0)."""
    n_pts = q.shape[1]
    dt = 1.0 / (n_pts - 1)
    qnorm = np.sqrt(np.sum(q * q, axis=0))
    integrand = q * qnorm[None, :]
    beta = np.zeros_like(q)
    beta[:, 1:] = np.cumsum(0.5 * (integrand[:, :-1] + integrand[:, 1:]) * dt, axis=1)
    return (beta * scale).T


def _warp_q(q: np.ndarray, gam: np.ndarray) -> np.ndarray:
    """Apply diffeomorphism gam to a (2, T) SRVF."""
    n_pts = q.shape[1]
    t = np.linspace(0.0, 1.0, n_pts)
    dt = 1.0 / (n_pts - 1)
    gdot = np.maximum(np.gradient(gam, dt), 0.0)
    warped = np.vstack([np.interp(gam, t, q[0]), np.interp(gam, t, q[1])])
    return warped * np.sqrt(gdot)[None, :]


def _karcher_mean_numpy(
    Q: np.ndarray,
    max_iter: int = 15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute SRVF Karcher mean, tangent vectors, and geodesic distances (rotation=False)."""
    n_trials = Q.shape[0]
    mu = Q.mean(axis=0)
    mu_norm = np.sqrt(_innerprod_q2(mu, mu))
    mu = mu / mu_norm if mu_norm > 1e-12 else Q[0].copy()

    for _ in range(max_iter):
        gams = _dp_align_batch(mu, Q)
        v_sum = np.zeros_like(mu)
        for i in range(n_trials):
            qn = _warp_q(Q[i], gams[i])
            qn_norm = np.sqrt(_innerprod_q2(qn, qn))
            if qn_norm > 1e-12:
                qn = qn / qn_norm
            dot = float(np.clip(_innerprod_q2(mu, qn), -1.0, 1.0))
            angle = float(np.arccos(dot))
            v = qn - dot * mu
            vnorm = np.sqrt(max(0.0, _innerprod_q2(v, v)))
            if vnorm > 1e-10:
                v_sum += v * (angle / vnorm)
        v_bar = v_sum / n_trials
        step = np.sqrt(max(0.0, _innerprod_q2(v_bar, v_bar)))
        if step < 1e-4:
            break
        mu = np.cos(0.5 * step) * mu + np.sin(0.5 * step) * (v_bar / step)
        mu = mu / np.sqrt(_innerprod_q2(mu, mu))

    tangent, angles = _align_to_template_numpy(mu, Q)
    return mu, tangent, angles


def _align_to_template_numpy(mu: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Align SRVFs Q (N, 2, T) to unit template mu (2, T); return tangents and geodesic angles."""
    n_trials = Q.shape[0]
    gams = _dp_align_batch(mu, Q)
    tangent = np.zeros_like(Q)
    angles = np.zeros(n_trials, dtype=np.float64)
    for i in range(n_trials):
        qn = _warp_q(Q[i], gams[i])
        qn_norm = np.sqrt(_innerprod_q2(qn, qn))
        if qn_norm > 1e-12:
            qn = qn / qn_norm
        dot = float(np.clip(_innerprod_q2(mu, qn), -1.0, 1.0))
        angle = float(np.arccos(dot))
        angles[i] = angle
        v = qn - dot * mu
        vnorm = np.sqrt(max(0.0, _innerprod_q2(v, v)))
        tangent[i] = v * (angle / vnorm) if vnorm > 1e-10 else 0.0
    return tangent, angles


class _NumpyShapeModel:
    """Minimal container mirroring fdasrsf.fdacurve attributes for inspection."""

    def __init__(self, q, q_mean, v, U, s, scale_factor, var_ratio):
        self.q = q              # (2, T, N)
        self.q_mean = q_mean    # (2, T)
        self.v = v              # (2, T, N)
        self.U = U              # (2*T, n_comp)
        self.s = s              # (n_comp,) singular values of centered tangent rows
        self.scale_factor = scale_factor
        self.var_ratio = var_ratio


def orient_cross_track_wall_positive(
    paths: np.ndarray,
    coordinate_order: str = "choice_cross",
    groups: Optional[Sequence[Any]] = None,
) -> np.ndarray:
    """Point the cross-axis coordinate of every path toward the port wall.

    The animal's body stays on the open side of the port wall. So when the
    positive cross-axis direction points toward the wall, the typical
    cross-axis position is negative. This function flips paths whose median
    cross-axis position is positive. With ``groups``, such as animal or
    session names, the check is made separately for each group. Pooled data
    from different cameras are then never mirrored by mistake.

    Parameters
    ----------
    paths : numpy.ndarray, shape (n_trials, n_points, 2)
        Paths in port spacings.
    coordinate_order : {"choice_cross", "cross_choice"}, optional
        Column order of ``paths``. ``"choice_cross"`` means progress along
        the choice axis first. Default is ``"choice_cross"``.
    groups : sequence or None, optional
        One group label per trial. None treats all paths as one group.

    Returns
    -------
    numpy.ndarray
        A copy of ``paths``. Positive cross-axis values point toward the port
        wall. Negative values point into the arena.

    Examples
    --------
    A path recorded with the cross axis pointing into the arena.

    >>> import numpy as np
    >>> from erpa.trajectory_analysis import orient_cross_track_wall_positive
    >>> paths = np.array([[[0.0, 0.4], [0.5, 0.5], [1.0, 0.4]]])   # port spacings
    >>> orient_cross_track_wall_positive(paths)[0]
    array([[ 0. , -0.4],
           [ 0.5, -0.5],
           [ 1. , -0.4]])
    """
    out = np.asarray(paths, dtype=np.float64).copy()
    if out.size == 0:
        return out
    ct_col = 1 if coordinate_order == "choice_cross" else 0
    if groups is None:
        wall_side = _infer_wall_side(out[:, :, ct_col])
        out[:, :, ct_col] *= wall_side
        return out
    grp_arr = np.asarray(groups)
    for g in pd.unique(grp_arr):
        mask = grp_arr == g
        wall_side = _infer_wall_side(out[mask, :, ct_col])
        out[mask, :, ct_col] *= wall_side
    return out


def resample_paths(paths, n_points=30):
    """Resample paths at equal steps of distance traveled, for shape analysis.

    The x and y scales are kept equal, so the path's geometry is unchanged.
    A missing position or a path that never moves raises an error, because
    a gap must not become a straight line. Compute frame-based measures on
    the original paths instead.

    Parameters
    ----------
    paths : sequence of array_like
        Paths, each of shape (n_frames, 2) and in any unit.
    n_points : int, optional
        Number of points per resampled path. Default is 30.

    Returns
    -------
    numpy.ndarray, shape (n_paths, n_points, 2)
        The resampled paths, in the units of the input.

    Raises
    ------
    ValueError
        If a path has a missing position, fewer than two points, or no
        length.

    Examples
    --------
    Two paths of different lengths become two 5-point paths.

    >>> import numpy as np
    >>> from erpa.trajectory_analysis import resample_paths
    >>> slow = np.c_[np.linspace(0.0, 1.0, 40), np.full(40, 0.4)]   # port spacings
    >>> fast = np.c_[np.linspace(0.0, 1.0, 8), np.full(8, 0.3)]
    >>> out = resample_paths([slow, fast], n_points=5)
    >>> out.shape
    (2, 5, 2)
    >>> out[1, :, 0]
    array([0.  , 0.25, 0.5 , 0.75, 1.  ])
    """
    from erpa.spatiotemporal.spatial import arclength_resample
    n_points = check.integer(n_points, "n_points", 3, exact_type=True)
    result = []
    for i, path in enumerate(paths):
        path = np.asarray(path, float)
        if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2 or not np.isfinite(path).all():
            raise ValueError(f"Path {i}: shape analysis requires a complete finite (N >= 2, 2) path.")
        length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        if not np.isfinite(length) or length <= 0:
            raise ValueError(f"Path {i}: zero or invalid arc length.")
        result.append(arclength_resample(path, n_points))
    if not result:
        return np.empty((0, n_points, 2))
    return np.stack(result)


def continuous_paths(
    continuous: Union[str, Path, pd.DataFrame],
    *,
    window: Tuple[str, str] = ("center_entry", "choice_entry"),
    n_points: int = 30,
    drop_stationary_tol: float = 0.0,
    wall_positive: bool = True,
    coordinate_order: str = "choice_cross",
    trial_keys: Sequence[str] = ("animal", "session", "absolute_trial"),
    trials: Optional[pd.DataFrame] = None,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Read each trial's path from a frame-by-frame table, ready for shape analysis.

    The path is read from ``choice_axis_progress_norm`` and
    ``cross_track_offset_norm`` between two events. Both are in port
    spacings. Each path is resampled at equal steps of distance traveled.
    By default, the cross-axis coordinate is then oriented toward the port
    wall, separately for each animal and session.

    Parameters
    ----------
    continuous : str, path, or pandas.DataFrame
        Frame-by-frame table, or a path to a ``_Continuous.parquet`` file.
    window : tuple of (str, str), optional
        Start and end events, without the ``_time_s`` ending.
        Default is ``("center_entry", "choice_entry")``.
    n_points : int, optional
        Number of points per path. Default is 30.
    drop_stationary_tol : float, optional
        Smallest step, in port spacings, that keeps an inner frame. A small
        value such as 0.005 removes tracking jitter while the animal sits
        still. Default is 0.0, which keeps every frame.
    wall_positive : bool, optional
        Orient the cross-axis coordinate toward the port wall. Default is
        True.
    coordinate_order : {"choice_cross", "cross_choice"}, optional
        Column order of the result. Default is ``"choice_cross"``.
    trial_keys : sequence of str, optional
        Columns that name each trial uniquely.
        Default is ``("animal", "session", "absolute_trial")``.
    trials : pandas.DataFrame or None, optional
        Trial table that sets the row order. Default is None.

    Returns
    -------
    paths : numpy.ndarray, shape (n_trials, n_points, 2)
        The resampled paths, in port spacings.
    meta : pandas.DataFrame
        One row per path with the trial keys, ``n_frames``, and
        ``arc_length_norm``, the path length in port spacings.

    Examples
    --------
    One trial whose path arcs from the center port to the chosen port in
    0.16 s.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa.trajectory_analysis import continuous_paths
    >>> table = pd.DataFrame({"animal": "R01", "session": "s1",
    ...     "absolute_trial": 1, "frame": np.arange(5),
    ...     "time_s": np.linspace(0.0, 0.16, 5), "center_entry_time_s": 0.0,
    ...     "choice_entry_time_s": 0.16,
    ...     "choice_axis_progress_norm": [0.0, 0.25, 0.5, 0.75, 1.0],
    ...     "cross_track_offset_norm": [0.4, 0.45, 0.5, 0.45, 0.4]})
    >>> paths, meta = continuous_paths(table, n_points=6)
    >>> paths.shape
    (1, 6, 2)
    >>> round(float(meta["arc_length_norm"].iloc[0]), 3)    # port spacings
    1.02
    """
    from erpa.spatiotemporal.curves import _event_slice_indices, _load_continuous_frame
    from erpa.spatiotemporal.spatial import arclength_resample

    start_col = f"{window[0]}_time_s"
    end_col = f"{window[1]}_time_s"
    keys = list(trial_keys)
    needed = list(dict.fromkeys([
        *keys, "frame", "time_s", start_col, end_col,
        "choice_axis_progress_norm", "cross_track_offset_norm",
    ]))
    df = _load_continuous_frame(continuous, columns=needed)

    by_key: Dict[tuple, Tuple[np.ndarray, dict]] = {}
    for key_vals, grp in df.groupby(keys, sort=False, observed=True):
        if len(keys) == 1 and not isinstance(key_vals, tuple):
            key_vals = (key_vals,)
        order = np.argsort(grp["frame"].to_numpy(), kind="mergesort")
        time_s = grp["time_s"].to_numpy(dtype=np.float64)[order]
        u = grp["choice_axis_progress_norm"].to_numpy(dtype=np.float64)[order]
        v = grp["cross_track_offset_norm"].to_numpy(dtype=np.float64)[order]
        t_start_s = float(grp[start_col].iloc[0])
        t_end_s = float(grp[end_col].iloc[0])
        if not (np.isfinite(t_start_s) and np.isfinite(t_end_s) and t_end_s > t_start_s):
            continue
        lo, hi = _event_slice_indices(time_s, t_start_s, t_end_s, pad_frames=0)
        xy = np.column_stack([u[lo:hi], v[lo:hi]])
        if len(xy) < 2 or not np.isfinite(xy).all():
            continue
        if drop_stationary_tol > 0.0 and len(xy) > 2:
            kept = [xy[0]]
            for pt in xy[1:-1]:
                if float(np.hypot(pt[0] - kept[-1][0], pt[1] - kept[-1][1])) >= drop_stationary_tol:
                    kept.append(pt)
            kept.append(xy[-1])
            xy = np.asarray(kept, dtype=np.float64)
        arc_len = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
        if not np.isfinite(arc_len) or arc_len <= 0.0:
            continue
        resamp = arclength_resample(xy, n_points)
        if coordinate_order == "cross_choice":
            resamp = resamp[:, ::-1]
        meta_row = dict(zip(keys, key_vals))
        meta_row.update(n_frames=int(hi - lo), arc_length_norm=arc_len)
        by_key[key_vals] = (resamp, meta_row)

    ordered_keys = (
        list(trials[keys].itertuples(index=False, name=None))
        if trials is not None
        else list(by_key.keys())
    )
    rows, meta_rows = [], []
    for k in ordered_keys:
        if k in by_key:
            p, m = by_key[k]
            rows.append(p)
            meta_rows.append(m)

    paths = np.stack(rows) if rows else np.empty((0, n_points, 2), dtype=np.float64)
    meta = pd.DataFrame(meta_rows)
    if wall_positive and len(paths) > 0:
        animal_c = "animal" if "animal" in meta.columns else ("animal_id" if "animal_id" in meta.columns else None)
        sess_c = "session" if "session" in meta.columns else ("session_id" if "session_id" in meta.columns else None)
        if animal_c is not None and sess_c is not None:
            groups = (meta[animal_c].astype(str) + "::" + meta[sess_c].astype(str)).to_numpy()
        elif "session" in meta.columns:
            groups = meta["session"].to_numpy()
        else:
            groups = None
        paths = orient_cross_track_wall_positive(paths, coordinate_order=coordinate_order, groups=groups)
    return paths, meta


def load_animal_paths(joblib_path, scalars, *, trial_col="trial",
                      start_event="center_entry", end_event="choice_entry",
                      n_points=30, node="centroid", coordinate_order="choice_cross",
                      wall_positive=True):
    """Read one session's trial paths from its saved file, in table order.

    Each path runs between two events and is expressed in port spacings.
    The first coordinate is progress toward the chosen port. The second is
    the distance across the choice axis. With ``wall_positive=True`` the
    cross-axis coordinate points toward the port wall, so pooled shape fits
    from different cameras are never mirrored.

    Load only joblib files that you trust. Loading a joblib file can run
    code stored in it.

    Parameters
    ----------
    joblib_path : str or path
        A session's ``_ERPA.joblib`` file.
    scalars : pandas.DataFrame
        Trial table of that session. Paths are returned in its row order.
    trial_col : str, optional
        Column that names each trial. Default is ``"trial"``.
    start_event, end_event : str, optional
        Events that bound each path. Default is ``"center_entry"`` and
        ``"choice_entry"``.
    n_points : int, optional
        Number of points per path, at equal steps of distance. Default is 30.
    node : str, optional
        Body point used for the path. Default is ``"centroid"``.
    coordinate_order : {"choice_cross", "cross_choice"}, optional
        Column order of the result. Default is ``"choice_cross"``.
    wall_positive : bool, optional
        Orient the cross-axis coordinate toward the port wall. Default is
        True.

    Returns
    -------
    paths : numpy.ndarray, shape (n_trials, n_points, 2)
        The paths, in port spacings.
    meta : pandas.DataFrame
        A copy of ``scalars``, with the preparation settings stored in
        ``meta.attrs["shape_preparation"]``.

    Raises
    ------
    KeyError
        If a trial in ``scalars`` is not in the saved session.
    ValueError
        If trial names repeat, an event frame is invalid, or the saved and
        table choices disagree.

    Examples
    --------
    A saved session with two trials, one to each side.

    >>> import pathlib, tempfile
    >>> import joblib
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa.trajectory_analysis import load_animal_paths
    >>> s = np.linspace(0.0, 1.0, 21)
    >>> def trial(number, choice):
    ...     side = 1 if choice else -1
    ...     xy = np.c_[860.0 - 30.0 * np.sin(np.pi * s), 350.0 + side * 170.0 * s]
    ...     return {"trial": number, "choice": choice, "centroid": xy,
    ...             "t": np.arange(21) / 25.0,
    ...             "events": {"center_entry": 0, "choice_entry": 20}}
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "R01_s1_ERPA.joblib"
    >>> _ = joblib.dump({"ports": {"center": [900, 350], "choice_L": [900, 180],
    ...                            "choice_R": [900, 520]},
    ...                  "trials": [trial(1, 0), trial(2, 1)]}, path)
    >>> scalars = pd.DataFrame({"trial": [2, 1], "choice": [1, 0]})
    >>> paths, meta = load_animal_paths(path, scalars, n_points=5)
    >>> paths[0].round(3)                       # trial 2, port spacings
    array([[ 0.   , -0.235],
           [ 0.239, -0.356],
           [ 0.5  , -0.412],
           [ 0.761, -0.356],
           [ 1.   , -0.235]])
    """
    import joblib
    from erpa.spatiotemporal.spatial import decision_axis, _segment_xy

    if coordinate_order not in ("choice_cross", "cross_choice"):
        raise ValueError("coordinate_order must be 'choice_cross' or 'cross_choice'.")
    check.integer(n_points, "n_points", 3, exact_type=True)
    if trial_col not in scalars or scalars[trial_col].isna().any() or scalars[trial_col].duplicated().any():
        raise ValueError("A one-session scalar table must have complete, unique trial identifiers.")
    saved = joblib.load(joblib_path)
    center, axis, dR, dL = decision_axis(saved["ports"])
    if not np.isfinite(np.r_[center, axis, dR, dL]).all() or not dL < 0 < dR:
        raise ValueError("The center must project between distinct finite choice ports.")
    perpendicular = np.array([-axis[1], axis[0]])
    trials_by_id = {}
    for trial in saved["trials"]:
        identity = trial.get(trial_col)
        if identity is None or pd.isna(identity) or identity in trials_by_id:
            raise ValueError("Saved trials must have complete, unique identifiers.")
        trials_by_id[identity] = trial
    paths = []
    node_names = saved.get("node_names", saved.get("extraction_config", {}).get("animal_nodes"))
    for _, scalar in scalars.iterrows():
        identity = scalar[trial_col]
        if identity not in trials_by_id:
            raise KeyError(f"Scalar trial {identity!r} is absent from the saved session.")
        trial = trials_by_id[identity]
        n = len(trial["centroid"])
        bounds = []
        for event in (start_event, end_event):
            value = trial["events"][event]
            if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or int(value) != value or not 0 <= value < n:
                raise ValueError(f"Trial {identity}: invalid {event} frame {value!r}.")
            bounds.append(int(value))
        start, end = bounds
        if end <= start:
            raise ValueError(f"Trial {identity}: require start before end.")
        side = trial["choice"]
        if side not in (0, 1):
            raise ValueError(f"Trial {identity}: choice must be 0 or 1.")
        if "choice" in scalar and pd.notna(scalar["choice"]) and scalar["choice"] != side:
            raise ValueError(f"Trial {identity}: scalar and saved choices disagree.")
        for key in (*IDENTITY_COLUMNS, "trial_uid", "idx"):
            if key in scalar and key in trial and pd.notna(scalar[key]) and pd.notna(trial[key]) and scalar[key] != trial[key]:
                raise ValueError(f"Trial {identity}: {key} disagrees between scalar and joblib data.")
        xy = _segment_xy(trial, start, end, node, trial.get("node_names", node_names))
        if xy is None:
            raise ValueError(f"Trial {identity}: node {node!r} is unavailable.")
        clock_key = next((k for k in ("timestamps", "frame_times", "time", "t") if k in trial), None)
        if clock_key is not None:
            time = np.asarray(trial[clock_key], float)[start:end + 1]
            dt = np.diff(time)
            if len(time) != len(xy) or not np.isfinite(time).all() or (dt <= 0).any() or (dt > 1.5 * np.median(dt)).any():
                raise ValueError(f"Trial {identity}: invalid timestamps or internal frame gap.")
        relative = resample_paths([xy], n_points)[0] - center
        sign, distance = (1, dR) if side == 1 else (-1, -dL)
        path = np.column_stack([sign * (relative @ axis), relative @ perpendicular]) / distance
        paths.append(path if coordinate_order == "choice_cross" else path[:, ::-1])
    output = np.stack(paths) if paths else np.empty((0, n_points, 2))
    if wall_positive and len(output) > 0:
        output = orient_cross_track_wall_positive(output, coordinate_order=coordinate_order)
    metadata = scalars.copy()
    metadata.attrs["shape_preparation"] = dict(
        start_event=start_event, end_event=end_event, n_points=n_points, node=node,
        coordinate_order=coordinate_order, wall_positive=bool(wall_positive),
        sampling="equal arc length", units="projected center-to-chosen port spacing",
        source=str(joblib_path),
    )
    return output, metadata


def fit_shape_space(
    paths,
    *,
    n_components: int = 2,
    rotation: bool = False,
    reference_mask: Optional[np.ndarray] = None,
    return_model: bool = False,
    verbose: bool = False,
):
    """Find the main shape differences among paths with elastic shape analysis.

    Each path is treated as a curve. Its shape is compared with the others
    after alignment along arc length using square-root velocity functions.
    The function finds the Karcher mean shape and the principal ways trial
    shapes vary around it. Every trial receives a score on each component and
    an angular distance from the mean shape. Uses ``fdasrsf`` when installed
    and falls back to a built-in NumPy solver when ``rotation=False``.

    Parameters
    ----------
    paths : array_like, shape (n_trials, n_points, 2)
        Paths resampled at equal distance steps, for example from
        ``resample_paths`` or ``decision_frame_paths``.
    n_components : int, optional
        Number of shape components. Default is 2.
    rotation : bool, optional
        Allow paths to rotate during alignment. False keeps their direction
        relative to the ports. Default is False.
    reference_mask : array_like of bool or None, optional
        Marks a reference subset, such as direct trials. When given, the
        distance of every trial from the reference mean shape is added.
    return_model : bool, optional
        Also return the fitted model. Default is False.
    verbose : bool, optional
        Print iteration progress from ``fdasrsf`` during Karcher-mean
        fitting. Default is False.

    Returns
    -------
    result : pandas.DataFrame
        One row per trial. ``shape_pc1`` to ``shape_pcK`` are the component
        scores. ``shape_dist`` is the distance from the mean shape, in
        radians. ``shape_dist_ref`` is the distance from the reference mean
        shape, in radians, when ``reference_mask`` is given. The settings
        of the fit are stored in ``result.attrs["shape_analysis"]``.
    model : object
        Only with ``return_model=True``. The fitted shape model, exposing
        ``q_mean``, ``U``, ``s``, and ``var_ratio``.

    Examples
    --------
    Three paths that bow out by increasing amounts. The widest is furthest
    from the mean shape of the first two.

    >>> import numpy as np
    >>> from erpa.trajectory_analysis import fit_shape_space
    >>> x = np.linspace(0.0, 1.0, 10)
    >>> paths = np.stack([np.c_[x, -bow * np.sin(np.pi * x)]
    ...                   for bow in (0.1, 0.2, 0.5)])          # port spacings
    >>> scores = fit_shape_space(paths, n_components=2,
    ...                          reference_mask=[True, True, False])
    >>> scores.columns.tolist()
    ['shape_pc1', 'shape_pc2', 'shape_dist', 'shape_dist_ref']
    >>> dist = scores["shape_dist_ref"]                        # radians
    >>> bool(dist.iloc[2] > dist.iloc[0])
    True
    """
    n_components = check.integer(n_components, "n_components", exact_type=True)
    paths = np.asarray(paths, float)
    if paths.ndim != 3 or paths.shape[2] != 2 or paths.shape[1] < 3 or len(paths) < 2:
        raise ValueError("Need paths shaped (n_trials >= 2, n_points >= 3, 2).")
    if not np.isfinite(paths).all():
        raise ValueError("Shape paths must be complete and finite; gaps are not bridged.")
    if n_components > min(len(paths) - 1, 2 * paths.shape[1]):
        raise ValueError("n_components exceeds the available trial/coordinate dimension.")
    if not isinstance(rotation, (bool, np.bool_)):
        raise ValueError("rotation must be boolean.")
    if not isinstance(verbose, (bool, np.bool_)):
        raise ValueError("verbose must be boolean.")
    lengths = np.linalg.norm(np.diff(paths, axis=1), axis=2).sum(axis=1)
    if not np.isfinite(lengths).all() or (lengths <= 0).any():
        raise ValueError("Every shape path must have positive finite arc length.")

    ref_mask = None
    if reference_mask is not None:
        ref_mask = np.asarray(reference_mask, dtype=bool)
        if ref_mask.shape != (len(paths),) or int(ref_mask.sum()) < 2:
            raise ValueError("reference_mask must be a 1D boolean array with at least 2 True entries.")

    scale_factor = float(np.median(lengths))
    beta = np.ascontiguousarray((paths / scale_factor).transpose(2, 1, 0))

    try:
        from fdasrsf import fdacurve, curve_functions as cf
        use_fdasrsf = True
    except ImportError:
        use_fdasrsf = False

    def _stdout_guard():
        return contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())

    if use_fdasrsf:
        obj = fdacurve(beta, mode="O", N=paths.shape[1])
        with _stdout_guard():
            obj.karcher_mean(rotation=rotation, parallel=False, cores=1)
        mu = obj.q_mean / np.sqrt(cf.innerprod_q2(obj.q_mean, obj.q_mean))
        tangent = np.empty_like(obj.q)
        shape_dist = np.empty(len(paths), dtype=np.float64)
        for i in range(len(paths)):
            qn, _, _ = cf.find_rotation_and_seed_unique(mu, obj.q[:, :, i], closed=0, rotation=rotation)
            qn = qn / np.sqrt(cf.innerprod_q2(qn, qn))
            dot = float(np.clip(cf.innerprod_q2(mu, qn), -1, 1))
            angle = float(np.arccos(dot))
            shape_dist[i] = angle
            v = qn - dot * mu
            norm = np.sqrt(max(0.0, cf.innerprod_q2(v, v)))
            tangent[:, :, i] = v * (angle / norm) if norm > 1e-10 else 0.0
        if not np.isfinite(tangent).all():
            raise ValueError("fdasrsf produced nonfinite tangent vectors for these paths.")
        obj.v = tangent
        obj.karcher_cov()
        obj.shape_pca(no=n_components)
        rows = tangent.transpose(2, 0, 1).reshape(len(paths), -1)
        scores = (rows - obj.v.mean(axis=2).ravel()) @ obj.U
        total_var = float(np.trace(obj.C))
        var_ratio = (
            np.asarray(obj.s, dtype=np.float64)[: scores.shape[1]] / total_var
            if total_var > 0.0
            else np.zeros(scores.shape[1], dtype=np.float64)
        )
        obj.var_ratio = var_ratio

        shape_dist_ref = None
        if ref_mask is not None:
            ref_obj = fdacurve(beta[:, :, ref_mask], mode="O", N=paths.shape[1])
            with _stdout_guard():
                ref_obj.karcher_mean(rotation=rotation, parallel=False, cores=1)
            mu_ref = ref_obj.q_mean / np.sqrt(cf.innerprod_q2(ref_obj.q_mean, ref_obj.q_mean))
            shape_dist_ref = np.empty(len(paths), dtype=np.float64)
            for i in range(len(paths)):
                qn, _, _ = cf.find_rotation_and_seed_unique(mu_ref, obj.q[:, :, i], closed=0, rotation=rotation)
                qn = qn / np.sqrt(cf.innerprod_q2(qn, qn))
                dot = float(np.clip(cf.innerprod_q2(mu_ref, qn), -1, 1))
                shape_dist_ref[i] = float(np.arccos(dot))
        backend_version = version("fdasrsf")
    else:
        if rotation:
            raise ImportError("rotation=True requires fdasrsf (`pip install 'erpa[trajectory]'`).")
        Q = np.stack([_curve_to_q(beta[:, :, i]) for i in range(len(paths))], axis=0)
        mu, tangent_n, shape_dist = _karcher_mean_numpy(Q)
        rows = tangent_n.reshape(len(paths), -1)
        centered = rows - rows.mean(axis=0, keepdims=True)
        _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
        U = vt[:n_components].T
        scores = centered @ U
        variance = s_vals ** 2
        total_var = float(variance.sum())
        var_ratio = (
            variance[: scores.shape[1]] / total_var
            if total_var > 0.0
            else np.zeros(scores.shape[1], dtype=np.float64)
        )
        obj = _NumpyShapeModel(
            q=Q.transpose(1, 2, 0),
            q_mean=mu,
            v=tangent_n.transpose(1, 2, 0),
            U=U,
            s=s_vals[:n_components],
            scale_factor=scale_factor,
            var_ratio=var_ratio,
        )
        shape_dist_ref = None
        if ref_mask is not None:
            mu_ref, _, _ = _karcher_mean_numpy(Q[ref_mask])
            _, shape_dist_ref = _align_to_template_numpy(mu_ref, Q)
        backend_version = "numpy-dp-fallback"

    result = pd.DataFrame(scores, columns=[f"shape_pc{i + 1}" for i in range(scores.shape[1])])
    result["shape_dist"] = shape_dist
    if shape_dist_ref is not None:
        result["shape_dist_ref"] = shape_dist_ref
    result.attrs["shape_analysis"] = dict(
        method="elastic SRVF shape fPCA",
        rotation=bool(rotation),
        n_components=n_components,
        n_points=paths.shape[1],
        n_trials=len(paths),
        fdasrsf_version=backend_version,
        fit_cohort="all supplied trials",
        coordinate_order="same as input",
        var_ratio=var_ratio.tolist(),
    )
    return (result, obj) if return_model else result


def group_shape_prototypes(
    paths: np.ndarray,
    labels: Sequence[Any],
    *,
    n_components: int = 2,
    sd_scale: float = 1.5,
    rotation: bool = False,
) -> Dict[Any, Dict[str, Any]]:
    """Compute the typical path shape of each group, with its main variations.

    For each group, the elastic mean path and its main shape modes are
    rebuilt in task coordinates. Each mode is shown at plus and minus
    ``sd_scale`` standard deviations. The prototypes are scaled to the
    group's median path length and start at the group's mean start point.
    The simple point-by-point mean path is returned for comparison. Needs
    the optional ``fdasrsf`` package.

    Parameters
    ----------
    paths : array_like, shape (n_trials, n_points, 2)
        Paths resampled at equal distance steps, in port spacings.
    labels : sequence
        One group label per trial, for example a trial type.
    n_components : int, optional
        Number of shape modes per group. Default is 2.
    sd_scale : float, optional
        Size of the plus and minus modes, in standard deviations.
        Default is 1.5.
    rotation : bool, optional
        Allow paths to rotate during alignment. Default is False.

    Returns
    -------
    dict
        One entry per group. Each contains ``n_trials``, ``karcher_mean``, and
        ``pointwise_mean`` of shape (n_points, 2) in port spacings,
        ``modes``, a list with the ``plus`` and ``minus`` paths of each
        component, ``median_arc_length`` in port spacings, and
        ``mean_start``.

    Examples
    --------
    >>> import numpy as np
    >>> from erpa.trajectory_analysis import group_shape_prototypes
    >>> x = np.linspace(0.0, 1.0, 10)
    >>> paths = np.stack([np.c_[x, -bow * np.sin(np.pi * x)]
    ...                   for bow in (0.1, 0.2, 0.3, 0.5, 0.6, 0.7)])
    >>> groups = ["Direct"] * 3 + ["Arc"] * 3
    >>> prototypes = group_shape_prototypes(paths, groups, n_components=1)
    >>> [str(name) for name in sorted(prototypes)]
    ['Arc', 'Direct']
    >>> prototypes["Arc"]["n_trials"], prototypes["Arc"]["karcher_mean"].shape
    (3, (10, 2))
    """
    paths_arr = np.asarray(paths, dtype=np.float64)
    labels_arr = np.asarray(labels)
    out: Dict[Any, Dict[str, Any]] = {}

    for grp in pd.unique(labels_arr):
        if pd.isna(grp):
            continue
        mask = labels_arr == grp
        sub = paths_arr[mask]
        n_sub = len(sub)
        if n_sub < 2:
            continue
        k = min(n_components, n_sub - 1)
        scores_df, model = fit_shape_space(sub, n_components=k, rotation=rotation, return_model=True)
        lengths = np.linalg.norm(np.diff(sub, axis=1), axis=2).sum(axis=1)
        med_len = float(np.median(lengths))
        mean_start = sub[:, 0, :].mean(axis=0)

        mu = model.q_mean / np.sqrt(_innerprod_q2(model.q_mean, model.q_mean))
        karcher_curve = _q_to_curve(mu, scale=med_len) + mean_start[None, :]
        pointwise_curve = sub.mean(axis=0)

        modes = []
        n_pts = sub.shape[1]
        for pc_idx in range(k):
            pc_scores = scores_df[f"shape_pc{pc_idx + 1}"].to_numpy(dtype=np.float64)
            sd_val = float(np.std(pc_scores, ddof=1)) if n_sub > 1 else 0.0
            u_vec = model.U[:, pc_idx].reshape(2, n_pts)
            mode_curves = {}
            for sign_label, sgn in (("minus", -1.0), ("plus", 1.0)):
                v = sgn * sd_scale * sd_val * u_vec
                v_norm = np.sqrt(max(0.0, _innerprod_q2(v, v)))
                if v_norm > 1e-10:
                    q_pert = np.cos(v_norm) * mu + np.sin(v_norm) * (v / v_norm)
                else:
                    q_pert = mu.copy()
                q_pert = q_pert / np.sqrt(_innerprod_q2(q_pert, q_pert))
                mode_curves[sign_label] = _q_to_curve(q_pert, scale=med_len) + mean_start[None, :]
            modes.append(dict(pc=pc_idx + 1, sd=sd_val, **mode_curves))

        out[grp] = dict(
            n_trials=int(n_sub),
            karcher_mean=karcher_curve,
            pointwise_mean=pointwise_curve,
            modes=modes,
            median_arc_length=med_len,
            mean_start=mean_start,
        )
    return out


def group_summary(labels, **columns):
    """Count, average, and median values for each group label.

    Parameters
    ----------
    labels : array_like
        One group label per trial. Trials with a missing label are left out.
    **columns
        Named value arrays, each with one value per trial, in the order of
        ``labels``.

    Returns
    -------
    pandas.DataFrame
        One row per label. For each value column there are ``count``,
        ``mean``, and ``median`` columns.

    Raises
    ------
    ValueError
        If the arrays differ in length.

    Examples
    --------
    >>> from erpa.trajectory_analysis import group_summary
    >>> labels = ["Direct", "Direct", "Arc", "Arc", "Arc"]
    >>> summary = group_summary(labels, rt=[0.31, 0.35, 0.52, 0.48, 0.61])   # seconds
    >>> summary["rt"].round(2).reset_index()
        label  count  mean  median
    0     Arc      3  0.54    0.52
    1  Direct      2  0.33    0.33
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or any(np.asarray(x).shape != labels.shape for x in columns.values()):
        raise ValueError("Labels and every value column must be equal-length vectors.")
    table = pd.DataFrame({"label": labels, **columns}).dropna(subset=["label"])
    return table.groupby("label", observed=True).agg(["count", "mean", "median"])

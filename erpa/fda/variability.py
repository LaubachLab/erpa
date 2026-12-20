"""Curve and elastic-shape variability with user-selected categorical comparisons.

Categorical filters select the fit population. Grouping summarizes the selected
population after fitting. Scalar labels are joined by complete trial identity.
"""
from __future__ import annotations

from numbers import Integral
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
import warnings
import numpy as np
from numpy.typing import ArrayLike
import pandas as pd

from erpa import _validate as check
from erpa.util import scalar_trial_metadata
from erpa.spatiotemporal.spatial import decision_axis, arclength_resample, _segment_xy
from .grouping import align_scalar_metadata, column_names, score_summary, selection_mask


def fpca_summary(grid: ArrayLike, Y: ArrayLike, meta: pd.DataFrame,
                 n_components: int = 4, n_sd: float = 1.5,
                 ylabel: str = 'deviation', *, groupby=None, continuous=None,
                 scalars=None, on=None, where=None) -> Dict[str, Any]:
    """Find the main ways trial curves differ, and compare them between groups.

    This is a functional principal component analysis. Each component is a
    shape of variation around the mean curve. Each trial gets one score per
    component that says how strongly its curve shows that shape. Component
    signs are arbitrary.

    ``where`` chooses the trials that enter the analysis. ``groupby`` then
    compares the scores between categories, as in ``score_summary``.
    Without ``groupby``, only the variance of each component is reported.
    Category codes are never correlated with scores unless named in
    ``continuous``.

    Parameters
    ----------
    grid : array_like, shape (n_points,)
        Common time or distance base of the curves, for example 0 to 1.
    Y : array_like, shape (n_trials, n_points)
        One curve per trial on ``grid``, with no missing values.
    meta : pandas.DataFrame
        Trial information, one row per curve in the order of ``Y``.
    n_components : int, optional
        Number of components to keep. Default is 4.
    n_sd : float, optional
        Size of the mode curves, in standard deviations of each score.
        Default is 1.5.
    ylabel : str, optional
        Name of the curve values, used only for labels. Default is
        ``"deviation"``.
    groupby : str or list of str or None, optional
        Label columns to compare. Each is analyzed separately.
    continuous : str or list of str or None, optional
        Numeric columns to correlate with each component, for example
        ``["rt"]``.
    scalars : pandas.DataFrame or None, optional
        Trial table with extra labels, joined to ``meta`` by trial identity.
    on : str or list of str or None, optional
        Columns that identify each trial in ``meta`` and ``scalars``.
    where : dict or None, optional
        Label values that select the trials before fitting, for example
        ``{"trial_type": 1}``.

    Returns
    -------
    dict
        ``mean``: the mean curve. ``components``: one shape per component.
        ``scores``: one row per trial and one column per component.
        ``var_ratio``: fraction of variance of each component, from 0 to 1.
        ``modes``: the mean curve plus and minus ``n_sd`` standard
        deviations of each component. ``table``, ``group_summary``,
        ``correlations``, ``group_columns``, and ``meta``: the group
        comparisons from ``score_summary``.

    Examples
    --------
    Compare the decision-axis paths of correct and error trials.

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
    >>> from erpa.fda import fpca_summary
    >>> from erpa.spatiotemporal.spatial import deviation_curves
    >>> grid, Y, meta = deviation_curves(trials, ports)
    >>> result = fpca_summary(grid, Y, meta, n_components=2, groupby="error")
    >>> result["var_ratio"].round(3)                   # fraction of variance
    array([0.859, 0.135])
    >>> result["scores"].shape
    (12, 2)
    >>> result["group_summary"][["PC", "group", "n", "mean"]].round(3)
       PC  group   n   mean
    0   1      0  10  0.032
    1   1      1   2 -0.159
    2   2      0  10  0.001
    3   2      1   2 -0.004
    """
    n_components = check.integer(n_components, "n_components", exact_type=True, requirement="a positive integer")
    Y, grid = np.asarray(Y,float), np.asarray(grid,float)
    if Y.ndim!=2 or Y.shape[0]<2 or Y.shape[1]<2 or not np.isfinite(Y).all():
        raise ValueError('Y must be a complete finite matrix with >=2 trials and >=2 samples.')
    if grid.shape!=(Y.shape[1],) or not np.isfinite(grid).all() or (np.diff(grid)<=0).any():
        raise ValueError('grid must contain increasing finite samples matching Y columns.')
    if not np.isfinite(n_sd) or n_sd<0:
        raise ValueError('n_sd must be finite and nonnegative.')
    meta = align_scalar_metadata(meta,scalars,on=on)
    if len(meta)!=len(Y):
        raise ValueError('Metadata must have exactly one row for each curve, in the same order.')
    keep = selection_mask(meta, where)
    Y, meta = Y[keep], meta.iloc[np.flatnonzero(keep)].copy()
    if len(Y) < 2:
        raise ValueError("FDA selection requires at least two usable curves.")
    groups = column_names(groupby)
    mean = Y.mean(axis=0)
    centered = Y-mean
    _,singular,vt = np.linalg.svd(centered,full_matrices=False)
    k = min(n_components,vt.shape[0])
    components = vt[:k]
    scores = centered@components.T
    variance = singular**2
    ratios = (variance/variance.sum())[:k] if variance.sum()>0 else np.zeros(k)
    result = score_summary(scores,meta,groupby=groups,continuous=continuous,var_ratio=ratios)
    modes = [(mean+n_sd*scores[:,j].std()*components[j],
              mean-n_sd*scores[:,j].std()*components[j]) for j in range(k)]
    result.update(mean=mean,components=components,scores=scores,var_ratio=ratios,modes=modes)
    return result


def shape_summary(paths: ArrayLike, meta: pd.DataFrame,
                  n_components: int = 3, n_sd: float = 1.5,
                  *, rotation: bool = False, groupby=None, continuous=None,
                  scalars=None, on=None, where=None) -> Dict[str, Any]:
    """Find the main ways 2D path shapes differ, and compare them between groups.

    Each path is aligned along arc length with square-root velocity functions
    so travel speed does not affect shape comparisons. The function computes
    the Karcher mean path, principal 2D bending modes scaled to the cohort's
    median path length and mean start position, per-trial shape scores, and
    nonparametric group comparisons.

    ``where`` selects the trials that enter the elastic shape fit. ``groupby``
    then compares component scores across trial categories, matching
    ``fpca_summary`` and ``score_summary``.

    Parameters
    ----------
    paths : array_like, shape (n_trials, n_points, 2)
        Complete 2D paths resampled at equal distance steps, with choice-axis
        coordinates in column 0 and cross-track coordinates in column 1, for
        example from ``decision_frame_paths``.
    meta : pandas.DataFrame
        Trial information, one row per path in the order of ``paths``.
    n_components : int, optional
        Number of shape components to keep. Default is 3.
    n_sd : float, optional
        Size of the plus and minus mode paths, in sample standard deviations
        of each component's trial scores. Default is 1.5.
    rotation : bool, optional
        Allow paths to rotate during alignment. False keeps trajectories
        locked to the arena port axes. Default is False.
    groupby : str or list of str or None, optional
        Label columns to compare. Each column is tested separately.
    continuous : str or list of str or None, optional
        Numeric columns to correlate with each shape component, for example
        ``["rt"]``.
    scalars : pandas.DataFrame or None, optional
        Trial table with extra columns, joined to ``meta`` by trial identity.
    on : str or list of str or None, optional
        Columns that identify each trial in ``meta`` and ``scalars``.
    where : dict or None, optional
        Label values that select trials before fitting, for example
        ``{"trial_type": 1}``.

    Returns
    -------
    dict
        ``mean``: Karcher mean path of shape ``(n_points, 2)`` in the units
        of ``paths``. ``modes``: list of ``(plus_path, minus_path)`` pairs of
        shape ``(n_points, 2)`` at ``+n_sd`` and ``-n_sd`` score standard
        deviations. ``scores``: trial scores of shape ``(n_trials, k)``.
        ``shape_dist``: angular shape distance from the mean path, in radians.
        ``var_ratio``: fraction of total tangent shape variance explained by
        each kept component, from 0 to 1. ``median_arc_length``: median path
        length of the fitted cohort. ``table``, ``group_summary``,
        ``correlations``, ``group_columns``, and ``meta``: group and
        correlation summaries from ``score_summary``.

    Examples
    --------
    Fit two shape components to six bowed paths and compare scores across
    direct and curved groups.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa.fda import shape_summary
    >>> x = np.linspace(0.0, 1.0, 20)
    >>> bows = [0.05, 0.10, 0.15, 0.30, 0.35, 0.40]                # port spacings
    >>> paths = np.stack([np.c_[x, -b * np.sin(np.pi * x)] for b in bows])
    >>> meta = pd.DataFrame({"trial": np.arange(1, 7),
    ...                      "group": ["direct"] * 3 + ["curved"] * 3})
    >>> out = shape_summary(paths, meta, n_components=2, groupby="group")
    >>> out["mean"].shape, len(out["modes"]), out["scores"].shape
    ((20, 2), 2, (6, 2))
    >>> bool(out["var_ratio"][0] > 0.9)
    True
    """
    from erpa.trajectory_analysis.shape import _innerprod_q2, _q_to_curve, fit_shape_space

    n_components = check.integer(n_components, "n_components", exact_type=True, requirement="a positive integer")
    paths_arr = np.asarray(paths, float)
    if (paths_arr.ndim != 3 or paths_arr.shape[2] != 2
            or paths_arr.shape[1] < 3 or len(paths_arr) < 2
            or not np.isfinite(paths_arr).all()):
        raise ValueError("paths must be a complete finite array shaped (n_trials >= 2, n_points >= 3, 2).")
    if not np.isfinite(n_sd) or n_sd < 0:
        raise ValueError("n_sd must be finite and nonnegative.")
    if not isinstance(rotation, (bool, np.bool_)):
        raise ValueError("rotation must be boolean.")

    meta = align_scalar_metadata(meta, scalars, on=on)
    if len(meta) != len(paths_arr):
        raise ValueError("Metadata must have exactly one row for each path, in the same order.")
    keep = selection_mask(meta, where)
    paths_arr = paths_arr[keep]
    meta = meta.iloc[np.flatnonzero(keep)].copy()
    if len(paths_arr) < 2:
        raise ValueError("Shape FDA selection requires at least two usable paths.")

    groups = column_names(groupby)
    n_pts = paths_arr.shape[1]
    k = min(n_components, len(paths_arr) - 1, 2 * n_pts)

    scores_df, model = fit_shape_space(
        paths_arr,
        n_components=k,
        rotation=rotation,
        return_model=True,
    )
    pc_cols = [f"shape_pc{j + 1}" for j in range(k)]
    scores = scores_df[pc_cols].to_numpy(dtype=np.float64)
    shape_dist = scores_df["shape_dist"].to_numpy(dtype=np.float64)
    ratios = np.asarray(model.var_ratio, dtype=np.float64)[:k]

    lengths = np.linalg.norm(np.diff(paths_arr, axis=1), axis=2).sum(axis=1)
    med_len = float(np.median(lengths))
    mean_start = paths_arr[:, 0, :].mean(axis=0)
    mu = model.q_mean / np.sqrt(_innerprod_q2(model.q_mean, model.q_mean))
    mean_shape = _q_to_curve(mu, scale=med_len) + mean_start[None, :]

    modes = []
    for j in range(k):
        sd_val = float(np.std(scores[:, j], ddof=1)) if len(scores) > 1 else 0.0
        u_vec = model.U[:, j].reshape(2, n_pts)
        pair = []
        for sgn in (+1.0, -1.0):
            v = sgn * n_sd * sd_val * u_vec
            v_norm = np.sqrt(max(0.0, _innerprod_q2(v, v)))
            if v_norm > 1e-10:
                q_pert = np.cos(v_norm) * mu + np.sin(v_norm) * (v / v_norm)
            else:
                q_pert = mu.copy()
            q_pert = q_pert / np.sqrt(_innerprod_q2(q_pert, q_pert))
            pair.append(_q_to_curve(q_pert, scale=med_len) + mean_start[None, :])
        modes.append((pair[0], pair[1]))

    result = score_summary(scores, meta, groupby=groups, continuous=continuous, var_ratio=ratios)
    result.update(
        mean=mean_shape,
        modes=modes,
        scores=scores,
        shape_dist=shape_dist,
        var_ratio=ratios,
        median_arc_length=med_len,
    )
    return result


def decision_frame_paths(trials: Sequence[Dict[str, Any]], ports: Mapping[str,np.ndarray],
                         n_points: int = 30, node: str = 'centroid',
                         node_names: Optional[Sequence[str]] = None, pix: float = 1.0,
                         *, window: Tuple[str, str] = ('center_exit', 'choice_entry'),
                         scalars=None, on=None) -> Tuple[np.ndarray,pd.DataFrame]:
    """Return each trial's resampled 2D path in the port-based task frame.

    Each path is resampled at equal steps of distance traveled across the
    selected event ``window`` (``("center_exit", "choice_entry")`` by
    default, or ``("center_entry", "choice_entry")`` for the full decision
    window). The origin is the center port. Column 0 contains distance along
    the choice axis toward the chosen port, and column 1 contains
    cross-track distance perpendicular to the choice axis. Both coordinates
    are in pixels times ``pix``, which gives cm when ``pix`` is the session's
    cm-per-pixel scale.

    Paths that are cut off, too short, or incomplete are skipped, with a
    warning that counts them. Trial labels are kept.

    Parameters
    ----------
    trials : list of dict
        Trials from ``build_trials`` or ``load_session``.
    ports : dict
        Positions of ``"center"``, ``"choice_L"``, and ``"choice_R"``, in
        pixels.
    n_points : int, optional
        Number of points per path. Default is 30.
    node : str, optional
        Body point used for the path. Default is ``"centroid"``.
    node_names : sequence of str or None, optional
        Names of the tracked points. Needed when ``node`` is not
        ``"centroid"``.
    pix : float, optional
        Scale applied to pixel distances. Use the image scale in cm per pixel
        to get cm. Default is 1.0, which keeps pixels.
    window : tuple of (str, str), optional
        Start and end event names in ``trial["events"]``. Default is
        ``("center_exit", "choice_entry")``.
    scalars : pandas.DataFrame or None, optional
        Trial table with extra labels, joined by trial identity.
    on : str or list of str or None, optional
        Columns that identify each trial in both sources.

    Returns
    -------
    paths : numpy.ndarray, shape (n_trials, n_points, 2)
        One path per kept trial, ordered ``(choice_axis, cross_track)`` in
        pixels times ``pix``.
    meta : pandas.DataFrame
        One row of trial information per path.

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
    >>> from erpa.fda import decision_frame_paths
    >>> paths, meta = decision_frame_paths(trials, ports, pix=series["pixel_to_cm"])
    >>> paths.shape
    (12, 30, 2)
    >>> paths[0, [0, -1]].round(2)                   # cm, start and end of trial 1
    array([[-0.  ,  0.94],
           [ 3.9 ,  0.98]])
    """
    if isinstance(n_points,(bool,np.bool_)) or not isinstance(n_points,Integral) or n_points<3:
        raise ValueError('n_points must be an integer >=3.')
    if not np.isfinite(pix) or pix<=0:
        raise ValueError('pix must be positive and finite.')
    if (not isinstance(window, (tuple, list)) or len(window) != 2
            or not all(isinstance(ev, str) and ev for ev in window)):
        raise ValueError('window must be a pair of event names, e.g. ("center_exit", "choice_entry").')
    start_event, stop_event = window
    center,axis,_,_ = decision_axis(ports)
    perpendicular = np.array([-axis[1],axis[0]])
    paths,rows,n_skip = [],[],0
    for trial in trials:
        events = trial['events']
        if start_event not in events or stop_event not in events:
            raise KeyError(f'window events {window!r} not in {list(events)}.')
        start=events[start_event]; stop=events[stop_event]
        n=len(trial['centroid'])
        if (any(isinstance(v,(bool,np.bool_)) or not np.isscalar(v) or
                not np.isfinite(v) or int(v)!=v for v in (start,stop)) or
                start<1 or stop>=n or stop<=start):
            n_skip+=1; continue
        xy=_segment_xy(trial,int(start),int(stop),node,trial.get('node_names',node_names))
        if xy is None or len(xy)<4 or not np.isfinite(xy).all() or np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()<=0:
            n_skip+=1; continue
        if trial['choice'] not in (0,1):
            raise ValueError('choice must be 0=left or 1=right.')
        relative=arclength_resample(xy,n_points)-center
        sign=1. if trial['choice']==1 else -1.
        paths.append(np.column_stack([sign*(relative@axis),relative@perpendicular])*pix)
        rows.append(scalar_trial_metadata(trial))
    if n_skip:
        warnings.warn(f'decision_frame_paths skipped {n_skip} invalid trials.',stacklevel=2)
    meta=pd.DataFrame(rows)
    if not rows:
        # Preserve the schema needed for an empty identity join.
        meta=pd.DataFrame([scalar_trial_metadata(t) for t in trials]).iloc[:0].copy()
    meta=align_scalar_metadata(meta,scalars,on=on)
    return np.stack(paths) if paths else np.empty((0,n_points,2)),meta

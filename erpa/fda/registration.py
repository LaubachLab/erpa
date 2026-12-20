"""Elastic registration, multi-signal lag contrasts, and fPCA features for trial curves.

This module registers resampled trial curves with Fisher-Rao elastic
registration (SRVF) and computes warping lag, physical peak times in seconds,
amplitude scores, phase scores, and joint fPCA scores. Uses ``fdasrsf`` when
installed and falls back to a vectorized NumPy dynamic-programming SRVF solver.
"""

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
from numpy.typing import ArrayLike
import pandas as pd

try:
    import fdasrsf as fs
except ImportError:
    fs = None

_trap = getattr(np, "trapezoid", None) or np.trapz

_DP_STEPS = (
    (1, 1), (1, 2), (2, 1), (2, 3), (3, 2),
    (1, 3), (3, 1), (1, 4), (4, 1), (3, 4), (4, 3),
    (2, 5), (5, 2), (1, 5), (5, 1), (3, 5), (5, 3), (4, 5), (5, 4),
)


def _dp_align_batch(q_ref: np.ndarray, Q: np.ndarray, lam: float = 0.0) -> np.ndarray:
    """Align N SRVF curves Q of shape (N, d, T) to q_ref of shape (d, T) by DP."""
    n_trials, _, n_pts = Q.shape
    dt = 1.0 / (n_pts - 1)
    inf = 1e30
    energy = np.full((n_trials, n_pts, n_pts), inf, dtype=np.float64)
    prev_i = np.full((n_trials, n_pts, n_pts), -1, dtype=np.int16)
    prev_j = np.full((n_trials, n_pts, n_pts), -1, dtype=np.int16)
    energy[:, 0, 0] = 0.0

    q_ref_mid = 0.5 * (q_ref[:, :-1] + q_ref[:, 1:])

    for i in range(1, n_pts):
        for di, dj in _DP_STEPS:
            i0 = i - di
            if i0 < 0:
                continue
            j = np.arange(dj, n_pts)
            j0 = j - dj
            slope = dj / di
            sqrt_slope = np.sqrt(slope)
            seg_cost = np.zeros((n_trials, j.size), dtype=np.float64)
            for k in range(di):
                frac = (k + 0.5) / di
                q1_m = q_ref_mid[:, i0 + k]
                pos = j0 + frac * dj
                idx_lo = np.floor(pos).astype(np.int32)
                idx_hi = np.minimum(idx_lo + 1, n_pts - 1)
                w = pos - idx_lo
                q2_m = (1.0 - w)[None, None, :] * Q[:, :, idx_lo] + w[None, None, :] * Q[:, :, idx_hi]
                diff = q1_m[None, :, None] - q2_m * sqrt_slope
                seg_cost += np.sum(diff * diff, axis=1) * dt
            if lam > 0.0:
                seg_cost += lam * ((sqrt_slope - 1.0) ** 2) * di * dt
            cand = energy[:, i0, j0] + seg_cost
            better = cand < energy[:, i, j]
            if np.any(better):
                energy[:, i, j] = np.where(better, cand, energy[:, i, j])
                prev_i[:, i, j] = np.where(better, i0, prev_i[:, i, j])
                prev_j[:, i, j] = np.where(better, j0[None, :], prev_j[:, i, j])

    t = np.linspace(0.0, 1.0, n_pts)
    gams = np.empty((n_trials, n_pts), dtype=np.float64)
    for n in range(n_trials):
        pts_i = [n_pts - 1]
        pts_j = [n_pts - 1]
        ci, cj = n_pts - 1, n_pts - 1
        while ci > 0 or cj > 0:
            pi, pj = int(prev_i[n, ci, cj]), int(prev_j[n, ci, cj])
            pts_i.append(pi)
            pts_j.append(pj)
            ci, cj = pi, pj
        g = np.interp(
            t,
            np.asarray(pts_i[::-1], dtype=np.float64) / (n_pts - 1),
            np.asarray(pts_j[::-1], dtype=np.float64) / (n_pts - 1),
        )
        g[0] = 0.0
        g[-1] = 1.0
        gams[n] = g
    return gams


def _register_all_numpy(
    t: np.ndarray,
    Y: np.ndarray,
    n_comp: int,
    max_iter: int,
    phase_joint: bool,
) -> Dict[str, np.ndarray]:
    """Pure-NumPy Fisher-Rao SRVF registration fallback when fdasrsf is absent."""
    n_trials, n_pts = Y.shape
    dt = float(t[1] - t[0])
    dy = np.gradient(Y, dt, axis=1)
    Q = np.sign(dy) * np.sqrt(np.abs(dy))
    mq = Q.mean(axis=0)
    gam = np.zeros((n_trials, n_pts), dtype=np.float64)

    for _ in range(max_iter):
        gam = _dp_align_batch(mq[None, :], Q[:, None, :])
        q_aligned = np.empty_like(Q)
        for i in range(n_trials):
            gdot = np.maximum(np.gradient(gam[i], dt), 0.0)
            q_aligned[i] = np.interp(gam[i], t, Q[i]) * np.sqrt(gdot)
        gam_mean = gam.mean(axis=0)
        gam_mean = (gam_mean - gam_mean[0]) / max(gam_mean[-1] - gam_mean[0], 1e-12)
        gam_inv = np.interp(t, gam_mean, t)
        g_inv_dot = np.maximum(np.gradient(gam_inv, dt), 0.0)
        mq_new = np.interp(gam_inv, t, q_aligned.mean(axis=0)) * np.sqrt(g_inv_dot)
        if np.linalg.norm(mq_new - mq) / (np.linalg.norm(mq) + 1e-12) < 1e-3:
            mq = mq_new
            break
        mq = mq_new

    gam = _dp_align_batch(mq[None, :], Q[:, None, :])
    fn = np.empty_like(Y)
    qn = np.empty_like(Q)
    for i in range(n_trials):
        fn[i] = np.interp(gam[i], t, Y[i])
        gdot = np.maximum(np.gradient(gam[i], dt), 0.0)
        qn[i] = np.interp(gam[i], t, Q[i]) * np.sqrt(gdot)

    lag = _trap(gam - t[None, :], t, axis=1)
    template = fn.mean(axis=0)

    # Amplitude fPCA in aligned SRVF space (vertical fPCA)
    k = min(n_comp, n_trials - 1, n_pts)
    qn_centered = qn - qn.mean(axis=0, keepdims=True)
    _, s_amp, vt_amp = np.linalg.svd(qn_centered, full_matrices=False)
    amp = np.full((n_trials, n_comp), np.nan, dtype=np.float64)
    amp_latent = np.full(n_comp, np.nan, dtype=np.float64)
    if k > 0:
        amp[:, :k] = qn_centered @ vt_amp[:k].T
        amp_latent[:k] = (s_amp[:k] ** 2) / max(n_trials - 1, 1)

    phase = np.full((n_trials, n_comp), np.nan, dtype=np.float64)
    joint = np.full((n_trials, n_comp), np.nan, dtype=np.float64)
    if phase_joint and k > 0:
        psi = np.sqrt(np.maximum(np.gradient(gam, dt, axis=1), 0.0))
        psi_c = psi - psi.mean(axis=0, keepdims=True)
        _, _, vt_ph = np.linalg.svd(psi_c, full_matrices=False)
        phase[:, :k] = psi_c @ vt_ph[:k].T
        joint_mat = np.hstack([qn_centered, psi_c])
        _, _, vt_jt = np.linalg.svd(joint_mat, full_matrices=False)
        joint[:, :k] = joint_mat @ vt_jt[:k].T

    return dict(
        fn=fn,
        gam=gam,
        lag=lag,
        template=template,
        amp=amp,
        amp_latent=amp_latent,
        phase=phase,
        joint=joint,
    )


def register_all(
    grid: ArrayLike,
    Y: ArrayLike,
    n_comp: int = 3,
    max_iter: int = 10,
    phase_joint: bool = True,
) -> Dict[str, np.ndarray]:
    """Align trial curves in time and describe their timing and shape.

    Trials differ in when a feature, such as the speed peak, happens and in
    how large it is. Elastic registration separates the two. Each curve is
    warped in time to best match a common template. The warp describes
    timing. The aligned curve describes amplitude. The method uses the
    Fisher-Rao distance and the ``fdasrsf`` package when it is installed.
    Without it, a slower built-in solver is used.

    Parameters
    ----------
    grid : array_like, shape (n_points,)
        Common time base of the curves, from 0 to 1.
    Y : array_like, shape (n_trials, n_points)
        One curve per trial on ``grid``, for example speed in cm/s from
        ``movement_curves``.
    n_comp : int, optional
        Number of principal components kept for amplitude, phase, and joint
        scores. Default is 3.
    max_iter : int, optional
        Most rounds used to build the template. Default is 10.
    phase_joint : bool, optional
        Also compute phase and joint component scores. False fills those
        scores with NaN and runs faster. Default is True.

    Returns
    -------
    dict
        * ``fn``: aligned curves, shape (n_trials, n_points).
        * ``gam``: time warp of each trial, shape (n_trials, n_points), on
          the 0 to 1 time base.
        * ``lag``: area between each warp and the identity line. Positive
          values mean the trial runs late relative to the template. In units
          of the 0 to 1 time base.
        * ``template``: the mean aligned curve.
        * ``amp``: amplitude component scores. ``amp_latent``: their
          variances.
        * ``phase``, ``joint``: phase and joint component scores.

    Examples
    --------
    Three bell-shaped speed profiles that peak early, on time, and late.

    >>> import numpy as np
    >>> from erpa.fda import register_all
    >>> t = np.linspace(0.0, 1.0, 15)                       # fraction of the movement
    >>> speed = np.vstack([30 * np.exp(-((t - c) / 0.15) ** 2)
    ...                    for c in (0.35, 0.50, 0.65)])     # cm/s
    >>> out = register_all(t, speed, n_comp=2, max_iter=3, phase_joint=False)
    >>> out["fn"].shape
    (3, 15)
    >>> bool(out["lag"][0] < out["lag"][1] < out["lag"][2])   # early to late
    True
    """
    Y_arr = np.asarray(Y, dtype=np.float64)
    t = np.ascontiguousarray(np.asarray(grid, dtype=np.float64))
    if fs is None:
        return _register_all_numpy(t, Y_arr, n_comp=n_comp, max_iter=max_iter, phase_joint=phase_joint)

    f = np.ascontiguousarray(Y_arr.T)
    obj = fs.fdawarp(f, t)
    obj.srsf_align(parallel=False, MaxItr=max_iter, verbose=False)

    fn = obj.fn.T
    gam = obj.gam.T
    lag = _trap(gam - t[None, :], t, axis=1)
    n = gam.shape[0]

    def _nan_scores() -> np.ndarray:
        return np.full((n, n_comp), np.nan, dtype=np.float64)

    vp = fs.fdavpca(obj)
    vp.calc_fpca(no=n_comp)
    amp = np.asarray(vp.coef, dtype=np.float64)

    phase = _nan_scores()
    joint = _nan_scores()
    if phase_joint:
        try:
            hp = fs.fdahpca(obj)
            hp.calc_fpca(no=n_comp)
            phase = np.asarray(hp.coef, dtype=np.float64)
        except Exception as exc:
            warnings.warn(
                f"Phase FPCA (fdahpca) failed, so phase scores are NaN: "
                f"{type(exc).__name__}: {exc}",
                stacklevel=2,
            )
            phase = _nan_scores()
        try:
            jp = fs.fdajpca(obj)
            jp.calc_fpca(no=n_comp)
            joint = np.asarray(jp.coef, dtype=np.float64)
        except Exception as exc:
            warnings.warn(
                f"Joint FPCA (fdajpca) failed, so joint scores are NaN: "
                f"{type(exc).__name__}: {exc}",
                stacklevel=2,
            )
            joint = _nan_scores()

    template = getattr(obj, "fmean", None)
    if template is None:
        template = fn.mean(axis=0)
    amp_latent = np.asarray(getattr(vp, "latent", np.full(n_comp, np.nan)), dtype=np.float64)
    return dict(
        fn=fn,
        gam=gam,
        lag=lag,
        template=np.asarray(template, dtype=np.float64),
        amp=amp,
        amp_latent=amp_latent,
        phase=phase,
        joint=joint,
    )


def physical_peak_times_s(
    grid: ArrayLike,
    gam: ArrayLike,
    template: ArrayLike,
    duration_s: ArrayLike,
    start_time_s: ArrayLike = 0.0,
) -> Tuple[np.ndarray, float]:
    """Convert the template peak back to real time in each trial, in seconds.

    Warping lag is measured on the 0 to 1 time base, relative to each
    signal's own template. To compare real lead or lag between two signals,
    this function finds the template's peak, maps it back through each
    trial's time warp, and scales by the trial's duration.

    Parameters
    ----------
    grid : array_like, shape (n_points,)
        Common time base, from 0 to 1.
    gam : array_like, shape (n_trials, n_points)
        Time warp of each trial, from ``register_all``.
    template : array_like, shape (n_points,)
        Mean aligned curve, from ``register_all``.
    duration_s : array_like, shape (n_trials,)
        Duration of each trial's segment, in seconds.
    start_time_s : float or array_like, optional
        Real time at the start of each segment, in seconds. Default is 0.0.

    Returns
    -------
    peak_time_s : numpy.ndarray, shape (n_trials,)
        Time of the template peak in each trial, in seconds.
    template_peak_norm : float
        Time of the template peak on the 0 to 1 time base.

    Examples
    --------
    A template that peaks halfway. The second trial runs on a warped clock,
    so its peak falls a quarter of the way through its 0.5-s movement.

    >>> import numpy as np
    >>> from erpa.fda import physical_peak_times_s
    >>> grid = np.linspace(0.0, 1.0, 5)
    >>> template = np.array([0.0, 15.0, 30.0, 15.0, 0.0])      # cm/s
    >>> gam = np.vstack([grid, grid ** 2])
    >>> peak_s, peak_norm = physical_peak_times_s(grid, gam, template,
    ...                                           duration_s=[0.5, 0.5])
    >>> peak_norm, peak_s.round(3)
    (0.5, array([0.25 , 0.125]))
    """
    t = np.asarray(grid, dtype=np.float64)
    gam_arr = np.asarray(gam, dtype=np.float64)
    tmpl = np.asarray(template, dtype=np.float64)
    dur_s = np.asarray(duration_s, dtype=np.float64)
    t0_s = np.asarray(start_time_s, dtype=np.float64)

    t_peak_norm = float(t[int(np.argmax(tmpl))])
    # Since fn_i(t) = f_i(gam_i(t)), the template feature at t_peak_norm
    # occurs in the unwarped trial at normalized time gam_i(t_peak_norm).
    trial_peak_norm = np.array([np.interp(t_peak_norm, t, g) for g in gam_arr], dtype=np.float64)
    peak_time_s = t0_s + trial_peak_norm * dur_s
    return peak_time_s, t_peak_norm


def register_signals(
    continuous: Union[str, Path, pd.DataFrame],
    columns: Sequence[str],
    window: Tuple[str, str] = ("center_exit", "choice_entry"),
    n_points: int = 30,
    pad_frames: int = 0,
    n_comp: int = 3,
    max_iter: int = 10,
    phase_joint: bool = False,
    group_by: Optional[str] = "animal",
    trial_keys: Sequence[str] = ("animal", "session", "absolute_trial"),
    trials: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, np.ndarray]]]:
    """Align several frame-by-frame signals and collect timing and amplitude per trial.

    Each signal is cut between two events with ``continuous_curves`` and
    aligned with ``register_all``. The alignment can use one template for
    all trials, or a separate template for each animal. The results for
    every signal are merged into one table with one row per trial.

    Parameters
    ----------
    continuous : str, path, or pandas.DataFrame
        Frame-by-frame table, or a path to a ``_Continuous.parquet`` file.
    columns : sequence of str
        Signals to align, for example ``["lin_speed"]``.
    window : tuple of (str, str), optional
        Start and end events. Default is ``("center_exit", "choice_entry")``.
    n_points : int, optional
        Number of samples per curve. Default is 30.
    pad_frames : int, optional
        Extra video frames kept before the start and after the end.
        Default is 0.
    n_comp : int, optional
        Number of amplitude components. Default is 3.
    max_iter : int, optional
        Most rounds used to build each template. Default is 10.
    phase_joint : bool, optional
        Also compute phase and joint scores. Default is False.
    group_by : str or None, optional
        Column for separate templates, such as ``"animal"``. None uses one
        template for all trials. Default is ``"animal"``.
    trial_keys : sequence of str, optional
        Columns that name each trial uniquely.
        Default is ``("animal", "session", "absolute_trial")``.
    trials : pandas.DataFrame or None, optional
        Trial table that sets the row order. Default is None.

    Returns
    -------
    features : pandas.DataFrame
        One row per trial with the trial keys and ``duration_s`` in seconds.
        For each signal ``col`` it adds ``<col>_lag`` on the 0 to 1 time
        base, ``<col>_peak_s``, the time of the template peak in seconds,
        and ``<col>_amp1``, the first amplitude score.
    fits : dict
        The ``register_all`` result for each signal. With ``group_by``,
        one result per group.

    Examples
    --------
    Three trials whose speed peaks early, on time, and late within a 0.4-s
    movement.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa.fda import register_signals
    >>> rows = []
    >>> for trial, peak in [(1, 0.35), (2, 0.50), (3, 0.65)]:
    ...     t = np.linspace(0.0, 0.4, 9)                    # seconds
    ...     rows.append(pd.DataFrame({"animal": "R01", "session": "s1",
    ...         "absolute_trial": trial, "frame": np.arange(9), "time_s": t,
    ...         "center_exit_time_s": 0.0, "choice_entry_time_s": 0.4,
    ...         "lin_speed": 30 * np.exp(-((t / 0.4 - peak) / 0.15) ** 2)}))
    >>> table = pd.concat(rows, ignore_index=True)
    >>> features, fits = register_signals(table, ["lin_speed"], n_points=11, max_iter=3)
    >>> features[["absolute_trial", "duration_s"]]
       absolute_trial  duration_s
    0               1         0.4
    1               2         0.4
    2               3         0.4
    >>> lag = features["lin_speed_lag"]
    >>> bool(lag.iloc[0] < lag.iloc[2])                    # early trial leads
    True
    """
    from erpa.spatiotemporal.curves import continuous_curves

    keys = list(trial_keys)
    merged: Optional[pd.DataFrame] = None
    fits: Dict[str, Dict[str, np.ndarray]] = {}

    for col in columns:
        grid, Y, meta = continuous_curves(
            continuous,
            column=col,
            window=window,
            n_points=n_points,
            pad_frames=pad_frames,
            trial_keys=keys,
            trials=trials,
        )
        lag = np.full(len(meta), np.nan, dtype=np.float64)
        peak_s = np.full(len(meta), np.nan, dtype=np.float64)
        amp1 = np.full(len(meta), np.nan, dtype=np.float64)

        if group_by is None:
            fit = register_all(grid, Y, n_comp=n_comp, max_iter=max_iter, phase_joint=phase_joint)
            lag[:] = fit["lag"]
            peak_s[:], t_pk = physical_peak_times_s(
                grid, fit["gam"], fit["template"], meta["duration_s"].to_numpy(), meta["start_time_s"].to_numpy()
            )
            amp1[:] = fit["amp"][:, 0]
            fit["grid"] = grid
            fit["template_peak_norm"] = t_pk
            fit["meta"] = meta
            fits[col] = fit
        else:
            group_fits = {}
            for gval, idx in meta.groupby(group_by, sort=False, observed=True).groups.items():
                pos = np.asarray(idx, dtype=int)
                fit_g = register_all(grid, Y[pos], n_comp=n_comp, max_iter=max_iter, phase_joint=phase_joint)
                lag[pos] = fit_g["lag"]
                peak_s[pos], t_pk = physical_peak_times_s(
                    grid,
                    fit_g["gam"],
                    fit_g["template"],
                    meta["duration_s"].to_numpy()[pos],
                    meta["start_time_s"].to_numpy()[pos],
                )
                amp1[pos] = fit_g["amp"][:, 0]
                fit_g["grid"] = grid
                fit_g["template_peak_norm"] = t_pk
                group_fits[gval] = fit_g
            fits[col] = group_fits

        col_df = meta[[*keys, "duration_s"]].copy()
        col_df[f"{col}_lag"] = lag
        col_df[f"{col}_peak_s"] = peak_s
        col_df[f"{col}_amp1"] = amp1
        if merged is None:
            merged = col_df
        else:
            merged = merged.merge(
                col_df[[*keys, f"{col}_lag", f"{col}_peak_s", f"{col}_amp1"]],
                on=keys,
                how="outer",
            )

    return merged if merged is not None else pd.DataFrame(columns=keys), fits

"""Plotting functions for functional-data summaries.

This module contains plotting functions for functional principal component
analysis, elastic shape analysis, and event-locked registration summaries.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple, Union

from erpa.colors import OKABE_ITO, OKABE_CYCLE
from erpa.plotting._display import despine

import numpy as np
from numpy.typing import ArrayLike


try:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
except ImportError:  # Plotting remains optional; drawing imports matplotlib below.
    Axes = Any
    Figure = Any


def _okabe_colors(n: int) -> list[str]:
    """Return ``n`` colors from the Okabe-Ito categorical palette."""
    if n <= 0:
        return []
    return [OKABE_CYCLE[i % len(OKABE_CYCLE)] for i in range(n)]


def group_strip(
    ax: "Axes",
    values: ArrayLike,
    group: np.ndarray,
    groups: Sequence[Any],
    labels: Sequence[str],
    ylabel: str,
) -> None:
    """Draw values as jittered points for each group, with each group's mean.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Panel to draw on.
    values : array_like
        One value per trial.
    group : array_like
        One group label per trial.
    groups : sequence
        Groups to draw, in display order.
    labels : sequence of str
        Tick label for each group.
    ylabel : str
        Label of the vertical axis.

    Returns
    -------
    None
        The panel is changed in place.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> from erpa.plotting.curves import group_strip
    >>> rt = np.array([0.31, 0.35, 0.29, 0.52, 0.61, 0.48])      # seconds
    >>> outcome = np.array([0, 0, 0, 1, 1, 1])
    >>> fig, ax = plt.subplots()
    >>> group_strip(ax, rt, outcome, [0, 1], ["correct", "error"], "Response time (s)")
    >>> [tick.get_text() for tick in ax.get_xticklabels()]
    ['correct', 'error']
    >>> plt.close(fig)
    """
    values = np.asarray(values, dtype=float)
    from pandas import Series
    group = Series(group).reset_index(drop=True)
    if len(group) != len(values):
        raise ValueError("Group labels must match the values being plotted.")

    rng = np.random.default_rng(0)
    for i, g in enumerate(groups):
        v = values[group.eq(g).fillna(False).to_numpy(bool)]
        v = v[np.isfinite(v)]
        x = i + rng.uniform(-0.12, 0.12, size=v.size)
        ax.scatter(x, v, s=10, alpha=0.35, color=OKABE_ITO["silver"])
        if v.size:
            ax.hlines(
                np.mean(v),
                i - 0.25,
                i + 0.25,
                color=OKABE_ITO["blue"],
                lw=2.5,
            )
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.axhline(0, color=OKABE_ITO["silver"], ls=":", lw=0.8, alpha=0.55)
    despine(ax)


def _plot_group_inputs(scores, meta, groupby):
    """Resolve up to two named categorical panels, preserving scalar labels."""
    from erpa.fda.grouping import column_names
    if groupby is None:
        return []
    names = column_names(groupby)
    if meta is None or len(meta)!=len(scores) or not meta.columns.is_unique:
        raise ValueError('meta must contain one row per score, in the same order.')
    if not set(names).issubset(meta):
        raise KeyError('Selected grouping columns are absent from meta.')
    selected=[(name,meta[name].reset_index(drop=True)) for name in names]
    if len(selected)>2:
        raise ValueError('Select at most two grouping columns for this figure; summarize any number in FDA.')
    return selected


def _strip_category(ax, scores, item, pc_idx: int = 0, ylabel: Optional[str] = None):
    from erpa.fda.grouping import categorical_levels
    name, values = item
    levels = categorical_levels(values)
    label_y = f"PC{pc_idx + 1} score" if ylabel is None else ylabel
    group_strip(ax, scores[:, pc_idx], values, levels, [str(v) for v in levels], label_y)
    ax.set_title(f"PC{pc_idx + 1} by {name}")
    ax.set_xlabel(name)


def plot_fpca_modes(grid: ArrayLike, mean: ArrayLike,
                    modes: Sequence[Tuple[ArrayLike,ArrayLike]], scores: np.ndarray,
                    var_ratio: ArrayLike, ylabel='deviation',
                    *, meta=None, groupby=None) -> 'Figure':
    """Plot the components of a curve analysis and compare their scores by group.

    The top row shows the mean curve in solid blue and each component's plus
    and minus standard-deviation curves in dashed sky blue. With ``meta`` and
    ``groupby``, the bottom row shows scores by group. The first grouping
    column populates the strip plot of first-component scores. The second
    grouping column, or the first when only one is given, shows mean scores
    per group across the plotted components. Up to two grouping columns are
    used. Labels keep their values and order. Trials with a missing label are
    left out of that panel only.

    Parameters
    ----------
    grid : array_like, shape (n_points,)
        Common time or distance base of the curves.
    mean : array_like, shape (n_points,)
        Mean curve, from ``fpca_summary``.
    modes : sequence of (array_like, array_like)
        Plus and minus curves of each component, from ``fpca_summary``.
    scores : numpy.ndarray, shape (n_trials, n_components)
        Component scores.
    var_ratio : array_like
        Fraction of variance of each component, from 0 to 1.
    ylabel : str, optional
        Name of the curve values. Default is ``"deviation"``.
    meta : pandas.DataFrame or None, optional
        Trial information, one row per trial. Use ``result["meta"]`` from
        ``fpca_summary``.
    groupby : str or list of str or None, optional
        One or two label columns of ``meta``.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, not shown or saved.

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
    >>> import matplotlib.pyplot as plt
    >>> from erpa.fda import fpca_summary
    >>> from erpa.plotting import plot_fpca_modes
    >>> from erpa.spatiotemporal.spatial import deviation_curves
    >>> grid, Y, meta = deviation_curves(trials, ports)
    >>> result = fpca_summary(grid, Y, meta, n_components=2, groupby="error")
    >>> fig = plot_fpca_modes(grid, result["mean"], result["modes"], result["scores"],
    ...                       result["var_ratio"], ylabel="Position toward chosen port",
    ...                       meta=result["meta"], groupby="error")
    >>> type(fig).__name__
    'Figure'
    >>> plt.close(fig)
    """
    import matplotlib.pyplot as plt
    grid,mean,scores,var_ratio=map(np.asarray,(grid,mean,scores,var_ratio))
    if scores.ndim!=2 or not len(scores) or scores.shape[1]<1:
        raise ValueError('scores must have rows=trials, columns=components.')
    k=len(modes)
    if not 1<=k<=scores.shape[1] or len(var_ratio)<k:
        raise ValueError('modes, scores and var_ratio must describe matching components.')
    groups=_plot_group_inputs(scores,meta,groupby)
    n_top = min(3, k)
    fig,ax=plt.subplots(2,3,figsize=(13,8),dpi=100)
    for j in range(n_top):
        up,down=modes[j]
        ax[0,j].plot(grid,mean,color=OKABE_ITO['blue'],lw=2.2,ls='-',label='mean')
        ax[0,j].plot(grid,up,color=OKABE_ITO['sky_blue'],lw=1.8,ls='--',label='± SD')
        ax[0,j].plot(grid,down,color=OKABE_ITO['sky_blue'],lw=1.8,ls='--')
        ax[0,j].set(title=f'PC{j+1} mode ({var_ratio[j]*100:.0f}%)',
                    xlabel='normalized distance',ylabel=ylabel)
        despine(ax[0,j])
        if j==0: ax[0,j].legend(fontsize=8,frameon=False)
    for j in range(n_top,3): ax[0,j].set_visible(False)
    ax[1,0].bar(np.arange(1,k+1),var_ratio[:k],color=OKABE_ITO['blue'])
    ax[1,0].set(title='Variance by mode',xlabel='PC',ylabel='fraction')
    ax[1,0].set_xticks(np.arange(1,k+1))
    despine(ax[1,0])
    if groups:
        from erpa.fda.grouping import categorical_levels
        _strip_category(ax[1,1],scores,groups[0])
        name,values=groups[-1]
        levels=categorical_levels(values)
        n_mean_pcs = min(n_top, scores.shape[1])
        for j,color in zip(range(n_mean_pcs),_okabe_colors(n_mean_pcs)):
            means=[np.nanmean(scores[values.eq(v).fillna(False).to_numpy(bool),j]) for v in levels]
            ax[1,2].plot(np.arange(len(levels)),means,'o-',color=color,label=f'PC{j+1}')
        ax[1,2].set_xticks(np.arange(len(levels)),[str(v) for v in levels])
        ax[1,2].set(title=f'Mean scores by {name}',xlabel=name,ylabel='mean score')
        ax[1,2].legend(fontsize=8,frameon=False)
        despine(ax[1,2])
    else:
        ax[1,1].set_visible(False); ax[1,2].set_visible(False)
    fig.tight_layout()
    return fig


def _coerce_shape_mode_pairs(
    mean_shape: np.ndarray,
    modes: Union[Sequence[Tuple[ArrayLike, ArrayLike]], np.ndarray],
) -> list[Tuple[np.ndarray, np.ndarray]]:
    """Normalize ``modes`` to a list of ``(plus_curve, minus_curve)`` ``(n_points, 2)`` pairs."""
    n_pts = mean_shape.shape[0]
    if isinstance(modes, np.ndarray) and modes.ndim == 4:
        if modes.shape[0] != 2 or modes.shape[1] != n_pts or modes.shape[2] < 1 or modes.shape[3] < 2:
            raise ValueError("4D shape modes array must be shaped (2, n_points, n_components, n_steps >= 2).")
        return [
            (
                np.asarray(modes[:, :, j, -1], dtype=float).T,
                np.asarray(modes[:, :, j, 0], dtype=float).T,
            )
            for j in range(modes.shape[2])
        ]

    if isinstance(modes, (list, tuple)) and len(modes) >= 1:
        pairs: list[Tuple[np.ndarray, np.ndarray]] = []
        for pair in modes:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("Each entry in modes must be a (plus_path, minus_path) pair.")
            plus_c = np.asarray(pair[0], dtype=float)
            minus_c = np.asarray(pair[1], dtype=float)
            if plus_c.shape != (n_pts, 2) or minus_c.shape != (n_pts, 2):
                raise ValueError("Each mode path must match mean_shape with shape (n_points, 2).")
            pairs.append((plus_c, minus_c))
        return pairs

    arr = np.asarray(modes, dtype=float)
    if arr.ndim == 4:
        return _coerce_shape_mode_pairs(mean_shape, arr)
    raise ValueError("Provide modes as (plus_path, minus_path) pairs from shape_summary or a 4D mode array.")


def plot_shape_modes(
    mean_shape: ArrayLike,
    modes: Union[Sequence[Tuple[ArrayLike, ArrayLike]], np.ndarray],
    scores: ArrayLike,
    var_ratio: ArrayLike,
    unit: Optional[str] = None,
    *,
    meta=None,
    groupby=None,
    wall_at_top: bool = True,
) -> 'Figure':
    """Plot the Karcher mean path, principal shape modes, and column-aligned group scores.

    Each column corresponds to one shape principal component (up to three
    columns). The top row displays the Karcher mean trajectory in solid blue
    (marked with ``o`` at start and ``x`` at end) and the plus/minus mode
    trajectories in dashed sky blue, with ``Choice axis`` on the horizontal
    axis and ``Cross-track`` on the vertical axis. When ``meta`` and
    ``groupby`` are supplied, one row per grouping column (up to two rows)
    appears directly below, plotting trial scores and group means for each
    component underneath its corresponding trajectory mode.

    Parameters
    ----------
    mean_shape : array_like, shape (n_points, 2)
        Karcher mean path ordered ``(choice_axis, cross_track)``, for example
        ``result["mean"]`` from ``shape_summary``.
    modes : sequence of (array_like, array_like) or numpy.ndarray
        Either a sequence of ``(plus_path, minus_path)`` pairs of shape
        ``(n_points, 2)`` from ``shape_summary``, or a legacy 4D array of
        shape ``(2, n_points, n_components, n_steps)``.
    scores : array_like, shape (n_trials, n_components)
        Per-trial shape component scores.
    var_ratio : array_like
        Fraction of total shape variance explained by each component, from
        0 to 1.
    unit : str or None, optional
        Spatial unit shown in axis labels, such as ``"cm"`` or
        ``"port spacings"``. When ``None`` or empty, axis labels omit the
        parenthetical unit.
    meta : pandas.DataFrame or None, optional
        Trial information, one row per trial in the order of ``scores``.
    groupby : str or list of str or None, optional
        One or two categorical columns in ``meta`` to compare across every
        displayed shape component.
    wall_at_top : bool, optional
        Orient the vertical cross-track axis so the port wall (cross-track 0)
        sits toward the top of each panel and the open chamber sits below,
        matching ``plot_extremes``. Default is True.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, not shown or saved.

    Raises
    ------
    ValueError
        If ``mean_shape``, ``modes``, ``scores``, and ``var_ratio`` have
        incompatible dimensions.

    Examples
    --------
    Fit two shape components to six bowed paths and plot the column-aligned
    shape modes and group score comparisons.

    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa.fda import shape_summary
    >>> from erpa.plotting import plot_shape_modes
    >>> x = np.linspace(0.0, 1.0, 20)
    >>> bows = [0.05, 0.10, 0.15, 0.30, 0.35, 0.40]                # port spacings
    >>> paths = np.stack([np.c_[x, -b * np.sin(np.pi * x)] for b in bows])
    >>> meta = pd.DataFrame({"trial": np.arange(1, 7),
    ...                      "group": ["direct"] * 3 + ["curved"] * 3})
    >>> out = shape_summary(paths, meta, n_components=2, groupby="group")
    >>> fig = plot_shape_modes(out["mean"], out["modes"], out["scores"],
    ...                        out["var_ratio"], unit="port spacings",
    ...                        meta=out["meta"], groupby="group")
    >>> type(fig).__name__, len(fig.axes)
    ('Figure', 4)
    >>> plt.close(fig)
    """
    import matplotlib.pyplot as plt

    mean_arr = np.asarray(mean_shape, dtype=float)
    scores_arr = np.asarray(scores, dtype=float)
    ratios_arr = np.asarray(var_ratio, dtype=float)

    if mean_arr.ndim != 2 or mean_arr.shape[1] != 2 or len(mean_arr) < 3:
        raise ValueError("mean_shape must have shape (n_points >= 3, 2).")
    if scores_arr.ndim != 2 or not len(scores_arr) or scores_arr.shape[1] < 1:
        raise ValueError("scores must have rows=trials and columns=components.")

    mode_pairs = _coerce_shape_mode_pairs(mean_arr, modes)
    n_modes = len(mode_pairs)
    if n_modes > scores_arr.shape[1] or len(ratios_arr) < n_modes:
        raise ValueError("Provide compatible shape modes, trial scores, and variance ratios.")

    groups = _plot_group_inputs(scores_arr, meta, groupby)
    k = min(3, n_modes)

    all_pts = np.vstack([mean_arr, *[curve for pair in mode_pairs[:k] for curve in pair]])
    mins = np.nanmin(all_pts, axis=0)
    maxs = np.nanmax(all_pts, axis=0)
    span_x = max(float(maxs[0] - mins[0]), 1e-3)
    span_y = max(float(maxs[1] - mins[1]), 1e-3)
    pad_x = 0.07 * span_x
    pad_y = 0.20 * span_y

    x_low = float(mins[0] - pad_x)
    x_high = float(maxs[0] + pad_x)
    show_zero = (x_low - 0.15 * span_x) <= 0.0 <= (x_high + 0.15 * span_x)
    if show_zero:
        x_low = min(x_low, -0.04 * span_x)
        x_high = max(x_high, 0.04 * span_x)
    xlim = (x_low, x_high)

    y_low = float(mins[1] - pad_y)
    y_high = float(maxs[1] + pad_y)
    if wall_at_top and float(np.nanmedian(mean_arr[:, 1])) > 0.0:
        ylim = (y_high, y_low)
    else:
        ylim = (y_low, y_high)

    top_aspect = abs(ylim[1] - ylim[0]) / max(abs(xlim[1] - xlim[0]), 1e-3)
    top_ratio = float(np.clip(top_aspect * 1.65, 0.55, 1.0)) if groups else 1.0
    height_ratios = [top_ratio] + [1.0] * len(groups)

    fig_w = max(4.2 * k, 5.2)
    fig_h = (2.55 * sum(height_ratios) + 0.45) if groups else max(3.4 * top_aspect + 1.2, 3.0)
    fig, axes = plt.subplots(
        1 + len(groups),
        k,
        figsize=(fig_w, fig_h),
        dpi=100,
        gridspec_kw={"height_ratios": height_ratios},
        squeeze=False,
    )

    unit_str = f" ({unit})" if unit else ""
    xlabel_top = f"Choice axis{unit_str}"
    ylabel_top = f"Cross-track{unit_str}"

    legend_handles = None
    for j in range(k):
        ax_top = axes[0, j]
        plus_c, minus_c = mode_pairs[j]

        if show_zero:
            ax_top.axvline(0.0, color="0.78", lw=0.9, ls="--", zorder=1)
        (h_mean,) = ax_top.plot(
            mean_arr[:, 0], mean_arr[:, 1], color=OKABE_ITO["blue"], lw=2.3, ls="-", label="Karcher mean", zorder=4
        )
        (h_sd,) = ax_top.plot(
            plus_c[:, 0], plus_c[:, 1], color=OKABE_ITO["sky_blue"], lw=1.9, ls="--", label="± SD", zorder=3
        )
        ax_top.plot(
            minus_c[:, 0], minus_c[:, 1], color=OKABE_ITO["sky_blue"], lw=1.9, ls="--", zorder=3
        )
        h_start = ax_top.scatter(
            *mean_arr[0], s=28, marker="o", facecolor="white", edgecolor="0.25", lw=1.25, zorder=5, label="start"
        )
        h_end = ax_top.scatter(
            *mean_arr[-1], s=32, marker="x", color="0.25", lw=1.45, zorder=5, label="end"
        )
        if j == 0:
            legend_handles = [h_mean, h_sd, h_start, h_end]

        ax_top.set_xlim(xlim)
        ax_top.set_ylim(ylim)
        ax_top.set_aspect("equal", adjustable="box")
        ax_top.locator_params(axis="both", nbins=5)
        ax_top.set_title(f"Shape PC{j + 1} ({ratios_arr[j] * 100:.0f}%)")
        ax_top.set_xlabel(xlabel_top)
        if j == 0:
            ax_top.set_ylabel(ylabel_top)
        despine(ax_top)

    if groups:
        for j in range(k):
            col_vals = scores_arr[:, j][np.isfinite(scores_arr[:, j])]
            if col_vals.size:
                v_pad = 0.08 * max(float(col_vals.max() - col_vals.min()), 1e-3)
                col_ylim = (float(col_vals.min() - v_pad), float(col_vals.max() + v_pad))
            else:
                col_ylim = None
            for r, grp_item in enumerate(groups, start=1):
                ax_g = axes[r, j]
                _strip_category(ax_g, scores_arr, grp_item, pc_idx=j)
                if col_ylim is not None:
                    ax_g.set_ylim(col_ylim)

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96 if groups else 0.90))
    return fig

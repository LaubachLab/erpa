"""Top-down trajectory overlays and display orientations.

``plot_trajectories`` overlays many trials on one arena view. Single-trial
figures come from ``erpa.plotting.plot_erpa_trial``, which shares the Viewer's
renderer. Orientation transforms change displayed coordinates only; analytical
coordinates in trial dictionaries are not changed.
"""

from typing import Any, Dict, Optional, Sequence

import matplotlib.pyplot as plt
from erpa.colors import OKABE_ITO

import numpy as np

from erpa.plotting._display import (  # noqa: F401  ViewTransform, RAW_VIEW, PORTS_TOP stay importable here
    ORIENTATIONS, PORTS_TOP, RAW_VIEW, OrientationName, ViewTransform,
)


Trial = Dict[str, Any]


def _orientation_transform(
    orientation: OrientationName = "paper",
    transform: Optional[ViewTransform] = None,
) -> ViewTransform:
    """Resolve the display transform for trajectory plots.

    Parameters
    ----------
    orientation : {'raw', 'paper'}, optional
        Named display orientation. ``'raw'`` uses recorded arena coordinates.
        ``'paper'`` places the response ports across the top of the plot.
    transform : ViewTransform or None, optional
        Custom display transform. If not ``None``, this value is returned and
        ``orientation`` is ignored.

    Returns
    -------
    ViewTransform
        Display transform used for plotting.

    Raises
    ------
    ValueError
        If ``orientation`` is not a known orientation name.
    """
    if transform is not None:
        return transform
    try:
        return ORIENTATIONS[orientation]
    except KeyError:
        raise ValueError(
            f"orientation must be one of {sorted(ORIENTATIONS)}, got {orientation!r}.")


# ==============================================================================
# Figure-prepared trial views (centroid paths)
#
# These operate on trials passed through erpa.core.session.prepare_figure_trials,
# which adds the 'trajectory' and extrema fields they read.
# ==============================================================================


def _view_limits(
    ax: plt.Axes,
    vt: ViewTransform,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
) -> None:
    """Set axis limits after applying a display transform.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes whose limits are changed.
    vt : ViewTransform
        Display transform.
    x0, x1, y0, y1 : float
        Corners of the raw-coordinate limit box.
    """
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)
    d = vt.apply(corners)
    ax.set_xlim(d[:, 0].min(), d[:, 0].max())
    ax.set_ylim(d[:, 1].min(), d[:, 1].max())


def plot_trajectories(
    trials: Sequence[Trial],
    color_by: str = False,
    show_extrema: bool = False,
    show_full_arena: bool = True,
    max_trials_per_panel: int = 20,
    orientation: OrientationName = "paper",
    transform: Optional[ViewTransform] = None,
) -> plt.Figure:
    """Overlay many trials' paths on a top-down view of the arena.

    The trials need the fields added by ``prepare_figure_trials``. The
    display can follow the recorded image or the paper layout, with the
    response ports across the top. The orientation changes only the drawing.
    Trial coordinates are not changed.

    Parameters
    ----------
    trials : list of dict
        Trials prepared with ``prepare_figure_trials``.
    color_by : str or False, optional
        ``"error"`` colors correct and error trials differently. Any other
        value uses one neutral color. Default is False.
    show_extrema : bool, optional
        Mark where each trial reached peak speed. Default is False.
    show_full_arena : bool, optional
        Show the whole arena. False zooms to the response area.
        Default is True.
    max_trials_per_panel : int, optional
        Most trials drawn in each panel. Default is 20.
    orientation : {"raw", "paper"}, optional
        ``"raw"`` follows the recorded image. ``"paper"`` places the response
        ports across the top. Default is ``"paper"``.
    transform : ViewTransform or None, optional
        A custom display transform. It overrides ``orientation``.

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
    >>> from erpa import prepare_figure_trials
    >>> from erpa.plotting import plot_trajectories
    >>> ready = prepare_figure_trials(trials)
    >>> fig = plot_trajectories(ready, color_by="error", show_extrema=True)
    >>> type(fig).__name__
    'Figure'
    >>> plt.close(fig)
    """
    vt = _orientation_transform(orientation, transform=transform)

    colors = {
        'correct': OKABE_ITO['blue'],
        'error': OKABE_ITO['vermilion'],
        'neutral': OKABE_ITO['blue'],
    }

    n_panels = int(np.ceil(len(trials) / max_trials_per_panel))
    n_cols = min(n_panels, 5)
    n_rows = int(np.ceil(n_panels / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
    if n_panels == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for panel_idx in range(n_panels):
        ax = axes[panel_idx]
        start_idx = panel_idx * max_trials_per_panel
        end_idx = min(start_idx + max_trials_per_panel, len(trials))

        for trial in trials[start_idx:end_idx]:
            traj = trial['trajectory']
            if traj.ndim == 3:
                traj = traj[:, :, 0]
            traj = vt.apply(traj)

            # Determine color
            if color_by == 'error':
                color = colors['correct'] if trial['error'] == 0 else colors['error']
            else:
                color = colors['neutral']

            ax.plot(traj[:, 0], traj[:, 1], c=color, alpha=0.5, linewidth=0.8)

            if show_extrema:
                max_idx = trial['lmax_idx'] or 0
                if max_idx > 0:
                    ax.scatter(traj[max_idx, 0], traj[max_idx, 1],
                              c=OKABE_ITO['orange'], s=20, zorder=2)

        if show_full_arena:
            _view_limits(ax, vt, 0, 1006, 0, 758)
        else:
            _view_limits(ax, vt, 700, 1006, 150, 600)

    # Hide empty panels
    for ax in axes[n_panels:]:
        ax.set_visible(False)

    plt.tight_layout()
    return fig

"""Event-window trajectory plots using the approved Viewer geometry."""
from __future__ import annotations
from collections.abc import Sequence
import warnings
import numpy as np
import matplotlib.pyplot as plt
from ._trajectory_renderer import (
    draw_trajectory, transform_xy, _xy, _path_with_gaps,
    DEFAULT_PORT_DIAMETER_CM, POST_COLOR,
)


def _frame(value, n, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be an integer frame index.")
    if not np.isfinite(value) or value != int(value) or not 0 <= value < n:
        raise ValueError(f"{name} is outside the saved trajectory.")
    return int(value)


def _event_window(trial, start_event, end_event):
    n = len(_xy(trial["centroid"], "Saved centroid"))
    events = trial.get("events", {})
    if start_event not in events or end_event not in events:
        raise ValueError(f"Missing requested event {start_event!r} or {end_event!r}.")
    first, last = (_frame(events[k], n, k) for k in (start_event, end_event))
    if last < first:
        raise ValueError("The requested event window is reversed.")
    return first, last


def plot_trajectory_grid_windowed(
    trials: Sequence, ports, *, transform=None, orientation="paper", n_cols=6,
    trial_indices=None, start_event="center_entry", end_event="choice_entry",
    pixel_to_cm=None, port_diameter_cm=DEFAULT_PORT_DIAMETER_CM,
    show_heading=False, heading_every=5, node_names=None, invalid="raise", figsize=None,
):
    """Plot each trial's path between two events, one small panel per trial.

    All panels share the same axes and show the session's ports as circles.
    Paths are not aligned or shifted. ``trial_indices`` selects trials by
    their ``idx`` value, not by their place in the list. A trial whose
    events are missing or out of order raises an error by default. With
    ``invalid="skip"`` its panel is kept and marked invalid instead of
    showing the full path.

    Parameters
    ----------
    trials : list of dict
        Trials from ``build_trials`` or ``load_session``.
    ports : dict
        Positions of ``"center"``, ``"choice_L"``, and ``"choice_R"``, in
        pixels.
    transform : ViewTransform or None, optional
        A custom display transform. It overrides ``orientation``.
    orientation : {"raw", "paper"}, optional
        ``"paper"`` places the response ports across the top. Default is
        ``"paper"``.
    n_cols : int, optional
        Panels per row. Default is 6.
    trial_indices : sequence of int or None, optional
        ``idx`` values of the trials to draw. None draws all.
    start_event, end_event : str, optional
        Events that bound each path. Default is ``"center_entry"`` and
        ``"choice_entry"``.
    pixel_to_cm : float or None, optional
        Image scale, in cm per pixel. Needed to draw ports at their real
        size.
    port_diameter_cm : float, optional
        Port diameter, in cm.
    show_heading : bool, optional
        Draw head direction marks. Default is False.
    heading_every : int, optional
        Draw head direction every this many frames. Default is 5.
    node_names : sequence of str or None, optional
        Names of the tracked points, used for head direction.
    invalid : {"raise", "skip"}, optional
        What to do with a trial whose events are unusable. Default is
        ``"raise"``.
    figsize : tuple of float or None, optional
        Figure size, in inches. None sizes it to the grid.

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
    >>> from erpa.plotting.trajectory_window_plots import plot_trajectory_grid_windowed
    >>> fig = plot_trajectory_grid_windowed(trials, ports, n_cols=4,
    ...     pixel_to_cm=series["pixel_to_cm"], start_event="center_exit")
    >>> type(fig).__name__
    'Figure'
    >>> plt.close(fig)
    """
    trials = list(trials)
    if not trials:
        raise ValueError("Provide at least one trial.")
    if isinstance(n_cols, bool) or int(n_cols) != n_cols or n_cols < 1:
        raise ValueError("n_cols must be a positive integer.")
    if invalid not in ("raise", "skip"):
        raise ValueError("invalid must be 'raise' or 'skip'.")
    if trial_indices is not None:
        wanted = list(trial_indices)
        if not wanted or len(set(wanted)) != len(wanted):
            raise ValueError("Select nonempty unique trial idx values.")
        selected = []
        for value in wanted:
            matches = [tr for tr in trials if tr.get("idx") == value]
            if len(matches) != 1:
                raise ValueError(f"Expected one idx={value}, found {len(matches)}.")
            selected.append(matches[0])
        trials = selected
    windows, issues = [], []
    for trial in trials:
        try:
            windows.append(_event_window(trial, start_event, end_event))
            issues.append(None)
        except (KeyError, ValueError) as exc:
            if invalid == "raise":
                raise
            windows.append(None); issues.append(str(exc))
    cols = min(int(n_cols), len(trials)); rows = int(np.ceil(len(trials)/cols))
    fig, axes = plt.subplots(rows, cols, squeeze=False,
                             figsize=figsize or (2.6*cols, 2.6*rows), layout="constrained")
    fig.erpa_window_plots = []; fig.erpa_viewer_messages = []
    valid_axes = []
    for ax, trial, window, issue in zip(axes.flat, trials, windows, issues):
        ax.set_title(f"Trial {trial.get('idx', trial.get('trial', '?'))}", fontsize=8)
        if issue:
            ax.text(.5, .5, "Invalid event window\n" + issue, transform=ax.transAxes,
                    ha="center", va="center", fontsize=7, wrap=True)
            ax.set_axis_off(); fig.erpa_viewer_messages.append(issue)
            continue
        record = draw_trajectory(
            ax, trial, ports, node_names=node_names, window=window,
            show_entry_triangles=False, show_heading=show_heading,
            heading_every=heading_every, orientation=orientation, transform=transform,
            pixel_to_cm=pixel_to_cm, port_diameter_cm=port_diameter_cm,
            legend=False, compact_window=True,
        )
        fig.erpa_window_plots.append(record)
        fig.erpa_viewer_messages.extend(record["messages"])
        ax.set_xlabel(""); ax.set_ylabel(""); ax.set_xticks([]); ax.set_yticks([])
        valid_axes.append(ax)
    for ax in list(axes.flat)[len(trials):]:
        ax.set_visible(False)
    if valid_axes:
        xlim = (min(ax.get_xlim()[0] for ax in valid_axes), max(ax.get_xlim()[1] for ax in valid_axes))
        ylim = (min(ax.get_ylim()[0] for ax in valid_axes), max(ax.get_ylim()[1] for ax in valid_axes))
        for ax in valid_axes:
            ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal")
    fig.erpa_viewer_messages = list(dict.fromkeys(fig.erpa_viewer_messages))
    for message in fig.erpa_viewer_messages:
        warnings.warn(message, stacklevel=2)
    return fig


def plot_centroid_window(trial, start_frame, end_frame, transform=None, ax=None, *,
                         orientation="paper", ports=None, pixel_to_cm=None,
                         port_diameter_cm=DEFAULT_PORT_DIAMETER_CM):
    """Plot one trial's centroid path over a chosen range of frames.

    The range includes both end frames. With ``ports``, the session's ports
    are drawn as well.

    Parameters
    ----------
    trial : dict
        One trial from ``build_trials`` or ``load_session``.
    start_frame, end_frame : int
        First and last frame to draw, counted from the start of the trial
        window.
    transform : ViewTransform or None, optional
        A custom display transform. It overrides ``orientation``.
    ax : matplotlib.axes.Axes or None, optional
        Panel to draw on. None makes a new figure.
    orientation : {"raw", "paper"}, optional
        ``"paper"`` places the response ports across the top. Default is
        ``"paper"``.
    ports : dict or None, optional
        Port positions in pixels. None draws the path only.
    pixel_to_cm : float or None, optional
        Image scale, in cm per pixel, used to draw ports at their real size.
    port_diameter_cm : float, optional
        Port diameter, in cm.

    Returns
    -------
    matplotlib.axes.Axes
        The panel with the path.

    Raises
    ------
    ValueError
        If a frame lies outside the trial or the range is reversed.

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
    >>> from erpa.plotting.trajectory_window_plots import plot_centroid_window
    >>> trial = trials[0]
    >>> ax = plot_centroid_window(trial, trial["events"]["center_exit"],
    ...                           trial["events"]["choice_entry"], ports=ports,
    ...                           pixel_to_cm=series["pixel_to_cm"])
    >>> ax.get_title()
    'Trial 0: frames 19–33'
    >>> plt.close("all")
    """
    raw = _xy(trial["centroid"], "Saved centroid")
    first = _frame(start_frame, len(raw), "start_frame")
    last = _frame(end_frame, len(raw), "end_frame")
    if last < first:
        raise ValueError("The requested frame window is reversed.")
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5), layout="constrained")
    if ports is not None:
        result = draw_trajectory(ax, trial, ports, window=(first, last),
                    orientation=orientation, transform=transform, show_heading=False,
                    show_entry_triangles=False, legend=False, pixel_to_cm=pixel_to_cm,
                    port_diameter_cm=port_diameter_cm, compact_window=True)
        for message in result["messages"]:
            warnings.warn(message, stacklevel=2)
    else:
        xy = transform_xy(raw[first:last+1], orientation, transform)
        time = next((trial[k] for k in ("timestamps", "frame_times", "time", "t") if k in trial), None)
        time = np.asarray(time)[first:last+1] if time is not None else None
        broken = _path_with_gaps(xy, time)
        ax.plot(broken[:,0], broken[:,1], color=POST_COLOR, linewidth=1.8)
        ax.set_aspect("equal")
    ax.set_title(f"Trial {trial.get('idx', '?')}: frames {first}–{last}")
    return ax

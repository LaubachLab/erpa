"""Static trial figures using the current ERPA Viewer renderer and defaults.

Heading points/lines, full or center-entry-to-choice-entry trajectory, saved
signal panels, event markers, and trial metadata are drawn by viewer_core.
Time-axis limits affect only signal panels. No Qt or signal recalculation.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import warnings
import numpy as np

from erpa.extras.viewer.viewer_core import (
    id_text, resolve_session, load_viewer_session, available_measures,
    build_figure, default_measures, DEFAULT_HEADING_EVERY, DEFAULT_ALIGNMENT,
)


def figure_for_trial(data, trial, measures=None, *, trial_column="trial",
                     align=DEFAULT_ALIGNMENT, xlim=None, xtick_step=None,
                     heading_every=DEFAULT_HEADING_EVERY, figsize=None,
                     trajectory_range="full", compact_labels=True):
    """Draw one trial exactly as the ERPA Viewer shows it.

    The figure has the trial's path with head-direction marks and one
    panel per selected signal, with event markers. The defaults match a
    freshly opened Viewer. Time starts at the saved origin. Head direction
    is drawn in every frame. The whole saved path is shown, with short
    labels and the standard signals that are available.

    Parameters
    ----------
    data : SessionData
        A loaded session from ``load_viewer_session``.
    trial : int or str
        Trial to draw, matched against ``trial_column``.
    measures : str or list of str or None, optional
        Signals to plot, in order. Each must be available. None uses the
        Viewer's default signals.
    trial_column : str, optional
        Trial-table column that names the trial. Default is ``"trial"``.
    align : str, optional
        Event at time zero: ``"saved"``, ``"center_entry"``,
        ``"center_exit"``, or ``"choice_entry"``. Default is ``"saved"``.
    xlim : tuple of float or None, optional
        Time range of the signal panels, in seconds. None shows all.
    xtick_step : float or None, optional
        Spacing of time ticks, in seconds. None chooses it automatically.
    heading_every : int, optional
        Draw head direction every this many frames. Default is 1.
    figsize : tuple of float or None, optional
        Figure size, in inches. None uses the Viewer size.
    trajectory_range : {"full", "decision"}, optional
        ``"full"`` draws the whole saved path. ``"decision"`` draws center
        entry through choice entry only. Default is ``"full"``.
    compact_labels : bool, optional
        Use short signal labels. Default is True.

    Returns
    -------
    matplotlib.figure.Figure
        The figure. Display it with ``plt.show()``. Notes from the Viewer are
        in ``fig.erpa_viewer_messages``.

    Raises
    ------
    KeyError
        If a signal or the trial column is not available.
    ValueError
        If the trial does not appear exactly once or a setting is invalid.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import h5py
    >>> import numpy as np
    >>> import pandas as pd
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
    >>> from erpa import RigConfig
    >>> from erpa.preprocessing import process_session
    >>> rig = RigConfig(posterior_nodes=("leftear", "rightear"), heading_node=None)
    >>> port_nodes = {"center": "center_port", "choice_L": "left_port",
    ...               "choice_R": "right_port"}
    >>> result = process_session(folder / "R01.analysis.h5", folder / "R01_trials.csv",
    ...     animal_id="R01", session_id="s1", frame0_time=4.0, sync_time_s=10.0,
    ...     config=rig, port_reference_h5=folder / "ports.analysis.h5",
    ...     port_nodes=port_nodes)
    >>> import matplotlib.pyplot as plt
    >>> from erpa.extras.viewer.viewer_core import load_viewer_session, resolve_session
    >>> from erpa.plotting.plot_erpa_trial import figure_for_trial
    >>> written = result.save(folder / "processed")
    >>> data = load_viewer_session(resolve_session(written["R01_s1_ERPA.joblib"]))
    >>> fig = figure_for_trial(data, 3, ["lin_speed", "heading_choice_contrast"],
    ...                        align="center_exit", xlim=(-0.5, 1.0))
    >>> [ax.get_ylabel() for ax in fig.axes[2:]]     # one panel per signal
    ['cm/s', 'Δcos']
    >>> plt.close(fig)
    """
    available = available_measures(data)
    if measures is None:
        measures = default_measures(data)
    else:
        measures = [measures] if isinstance(measures, str) else list(measures)
    if not measures or len(set(measures)) != len(measures):
        raise ValueError("Choose at least one available measure without duplicates; use --list-measures.")
    if trial_column not in data.scalars:
        raise KeyError(f"{trial_column} is absent from scalar table.")
    selection = data.scalars.loc[data.scalars[trial_column].map(id_text).eq(id_text(trial))]
    if len(selection) != 1:
        raise ValueError(f"Expected exactly one {trial_column}={trial}.")
    key = id_text(selection.iloc[0][data.id_column])
    if key not in data.keys:
        raise ValueError("Requested trial is not shared by joblib, scalars and signals.")
    missing = set(measures) - set(available)
    if missing:
        raise KeyError(f"Unavailable {data.representation} measures: {sorted(missing)}. "
                       "Use --list-measures; no other signal is substituted.")
    if isinstance(heading_every, (bool, np.bool_)) or not np.isfinite(heading_every) or int(heading_every) != heading_every or heading_every < 1:
        raise ValueError("heading_every must be a positive integer.")
    if xlim is not None and (len(xlim) != 2 or not np.isfinite(xlim).all() or xlim[1] <= xlim[0]):
        raise ValueError("xlim must contain two increasing finite times.")
    if figsize is not None and (len(figsize) != 2 or not np.isfinite(figsize).all() or min(figsize) <= 0):
        raise ValueError("figsize must contain two positive finite sizes.")
    if xtick_step is not None and (not np.isfinite(xtick_step) or xtick_step <= 0):
        raise ValueError("xtick_step must be positive and finite.")
    import matplotlib.pyplot as plt
    fig = plt.figure()
    try:
        build_figure(data, key, measures, align=align, heading_every=int(heading_every),
                     trajectory_range=trajectory_range, compact_labels=compact_labels,
                     figure=fig)
        if figsize is not None:
            fig.set_size_inches(*figsize)
        axes = fig.erpa_viewer_signal_axes
        if xlim is not None:
            axes[0].set_xlim(*xlim)
        if xtick_step is not None:
            from matplotlib.ticker import MultipleLocator
            axes[0].xaxis.set_major_locator(MultipleLocator(xtick_step))
    except Exception:
        plt.close(fig)
        raise
    return fig


def plot_erpa_trial(session_file, trial, measures=None, *,
                    trial_column="trial", align=DEFAULT_ALIGNMENT, xlim=None,
                    xtick_step=None, heading_every=DEFAULT_HEADING_EVERY, figsize=None,
                    trajectory_range="full", compact_labels=True):
    """Draw one saved trial as the ERPA Viewer shows it, starting from a file.

    Give any file of a saved session. The other files of that session are
    found beside it. The trial must appear in the trial table, the
    joblib file, and the signal table.

    Parameters
    ----------
    session_file : str or path
        Any file of a saved session, such as ``R01_s1_ERPA.joblib``.
    trial : int or str
        Trial to draw.
    measures : str or list of str or None, optional
        Signals to plot, in order. None uses the Viewer's defaults.
    trial_column, align, xlim, xtick_step, heading_every, figsize, trajectory_range, compact_labels
        As in ``figure_for_trial``.

    Returns
    -------
    matplotlib.figure.Figure
        The figure. Display it with ``plt.show()``.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import h5py
    >>> import numpy as np
    >>> import pandas as pd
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
    >>> from erpa import RigConfig
    >>> from erpa.preprocessing import process_session
    >>> rig = RigConfig(posterior_nodes=("leftear", "rightear"), heading_node=None)
    >>> port_nodes = {"center": "center_port", "choice_L": "left_port",
    ...               "choice_R": "right_port"}
    >>> result = process_session(folder / "R01.analysis.h5", folder / "R01_trials.csv",
    ...     animal_id="R01", session_id="s1", frame0_time=4.0, sync_time_s=10.0,
    ...     config=rig, port_reference_h5=folder / "ports.analysis.h5",
    ...     port_nodes=port_nodes)
    >>> import matplotlib.pyplot as plt
    >>> from erpa.plotting.plot_erpa_trial import plot_erpa_trial
    >>> written = result.save(folder / "processed")
    >>> fig = plot_erpa_trial(written["R01_s1_ERPA.joblib"], trial=3)
    >>> len(fig.axes[2:])                  # one panel per default signal
    5
    >>> plt.close(fig)
    """
    data = load_viewer_session(resolve_session(session_file))
    fig = figure_for_trial(data, trial, measures, trial_column=trial_column,
                           align=align, xlim=xlim, xtick_step=xtick_step,
                           heading_every=heading_every, figsize=figsize,
                           trajectory_range=trajectory_range, compact_labels=compact_labels)
    fig.erpa_viewer_messages.extend(data.warnings)
    return fig


def main(argv=None):
    """Draw a saved trial from the command line.

    This runs the ``erpa-plot-trial`` command. Pass the arguments you would
    type after the command. ``--trial`` names the trial. ``--output`` saves
    the figure as SVG, PNG, or PDF. ``--no-show`` skips the window.
    ``--list-measures`` prints the available signals and stops. Run
    ``erpa-plot-trial --help`` for every option.

    Parameters
    ----------
    argv : list of str or None, optional
        Command-line arguments. None reads them from the command line.

    Returns
    -------
    int
        0 when the command succeeds.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import h5py
    >>> import numpy as np
    >>> import pandas as pd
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
    >>> from erpa import RigConfig
    >>> from erpa.preprocessing import process_session
    >>> rig = RigConfig(posterior_nodes=("leftear", "rightear"), heading_node=None)
    >>> port_nodes = {"center": "center_port", "choice_L": "left_port",
    ...               "choice_R": "right_port"}
    >>> result = process_session(folder / "R01.analysis.h5", folder / "R01_trials.csv",
    ...     animal_id="R01", session_id="s1", frame0_time=4.0, sync_time_s=10.0,
    ...     config=rig, port_reference_h5=folder / "ports.analysis.h5",
    ...     port_nodes=port_nodes)
    >>> from erpa.plotting.plot_erpa_trial import main
    >>> written = result.save(folder / "processed")
    >>> session = str(written["R01_s1_ERPA.joblib"])
    >>> main([session, "--trial", "3", "--output", str(folder / "trial3.png"),
    ...       "--no-show"])
    0
    >>> (folder / "trial3.png").exists()
    True
    """
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session_file", type=Path, help="Any saved ERPA session companion file")
    p.add_argument("--trial", help="Required when drawing a trial")
    p.add_argument("--trial-column", default="trial")
    p.add_argument("--measures", nargs="+", help="Available Viewer defaults when omitted")
    p.add_argument("--align", choices=("saved", "center_entry", "center_exit", "choice_entry"), default=DEFAULT_ALIGNMENT)
    p.add_argument("--trajectory-range", choices=("full", "decision"), default="full")
    p.add_argument("--full-labels", action="store_true", help="Show measure names alongside labels")
    p.add_argument("--xlim", nargs=2, type=float)
    p.add_argument("--xtick-step", type=float)
    p.add_argument("--heading-every", type=int, default=DEFAULT_HEADING_EVERY)
    p.add_argument("--figsize", nargs=2, type=float)
    p.add_argument("--output", type=Path)
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--list-measures", action="store_true")
    a = p.parse_args(argv)
    if not a.list_measures and a.trial is None:
        p.error("--trial is required unless --list-measures is used")
    data = load_viewer_session(resolve_session(a.session_file))
    if a.list_measures:
        print("\n".join(available_measures(data)))
        return 0
    fig = figure_for_trial(data, a.trial, a.measures, trial_column=a.trial_column,
                           align=a.align, xlim=a.xlim, xtick_step=a.xtick_step,
                           heading_every=a.heading_every, figsize=a.figsize,
                           trajectory_range=a.trajectory_range, compact_labels=not a.full_labels)
    import matplotlib.pyplot as plt
    try:
        for message in dict.fromkeys(data.warnings + fig.erpa_viewer_messages):
            warnings.warn(message, stacklevel=2)
        if a.output:
            import matplotlib as mpl
            path = a.output.expanduser()
            if path.suffix.lower() not in (".svg", ".png", ".pdf"):
                raise ValueError("Choose an SVG, PNG, or PDF output.")
            path.parent.mkdir(parents=True, exist_ok=True)
            with mpl.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
                fig.savefig(path, dpi=300, bbox_inches="tight")
        if not a.no_show:
            plt.show()
    finally:
        if a.no_show:
            plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-License-Identifier: GPL-3.0-only
# LAMA license and provenance: see _motif_licenses.
"""Eight saved ERPA movement signals and trial-aware LAMA/STUMPY analysis.

Preparation needs only NumPy/Pandas. Search backends load on demand. The default
angle reference uses chosen-axis angles; ``chosen_port`` uses instantaneous
port-bearing error signals.
"""

from dataclasses import dataclass, field
from importlib import import_module
from inspect import signature
from copy import deepcopy
from pathlib import Path
import re

import numpy as np
import pandas as pd

from erpa import _validate as check
from erpa import __version__ as ERPA_VERSION
from erpa._identity import ANIMAL_COLUMNS, IDENTITY_COLUMNS

MOVEMENT_SIGNALS = (
    "head_to_chosen_cos",
    "head_to_chosen_sin",
    "path_to_chosen_cos",
    "path_to_chosen_sin",
    "head_path_alignment",
    "abs_head_yaw_rate",
    "abs_path_turn_rate",
    "lin_speed",
)
MOVEMENT_UNITS = (
    "cosine",
    "sine",
    "cosine",
    "sine",
    "cosine",
    "rad/s",
    "rad/s",
    "cm/s",
)
# Unified 8-channel motif discovery panel shared by the Viewer and motif backends.
CLEAN_MOTIF_SIGNALS = MOVEMENT_SIGNALS
CLEAN_MOTIF_UNITS = MOVEMENT_UNITS
MOVEMENT_EXPORT_ATTR = "erpa_movement_export"
_ANGLE_COLUMNS = {
    "chosen_axis": ("head_angle_chosen_rad", "path_angle_chosen_rad"),
    "chosen_port": ("heading_error_chosen_rad", "path_error_chosen_rad"),
}
_METADATA = (
    *IDENTITY_COLUMNS,
    "trial",
    "idx",
    "trial_uid",
    "choice",
    "center_entry_time_s",
    "center_exit_time_s",
    "choice_entry_time_s",
    "error",
    "trial_type",
    "cue",
    "target",
    "sampling",
    "rt",
    "source_file",
)


_SAVED_DISPLAY = {
    "head_yaw_rate": ("Signed head yaw rate", "rad/s"),
    "path_turn_rate": ("Signed path turning rate", "rad/s"),
    "centroid_speed_px_s": ("Centroid speed", "px/s"),
    "heading_choice_contrast": ("Heading choice contrast", "cosine contrast"),
    "movement_choice_contrast": ("Movement choice contrast", "cosine contrast"),
    "choice_axis_progress_norm": ("Choice-axis position", "normalized position"),
    "choice_axis_velocity_norm_s": ("Choice-axis velocity", "normalized position/s"),
    "cross_track_offset_norm": ("Cross-track position", "normalized position"),
    "cross_track_velocity_norm_s": ("Cross-track velocity", "normalized position/s"),
    "head_path_alignment": ("Head–path alignment", "cosine"),
}


def _names(names, default=(), *, allowed=None, allow_empty=False):
    names = default if names is None else names
    names = (names,) if isinstance(names, str) else tuple(names)
    if (not names and not allow_empty) or len(set(names)) != len(names):
        raise ValueError(
            "Choose distinct signal names (and at least one search signal)."
        )
    if not all(isinstance(name, str) for name in names):
        raise ValueError("Signal names must be strings.")
    if allowed is not None and set(names) - set(allowed):
        raise ValueError(f"Unknown movement signals: {sorted(set(names)-set(allowed))}")
    return names


def _movement_sources(angle_reference):
    if angle_reference not in _ANGLE_COLUMNS:
        raise ValueError("angle_reference must be 'chosen_axis' or 'chosen_port'.")
    head, path = _ANGLE_COLUMNS[angle_reference]
    return {
        "head_to_chosen_cos": (head,),
        "head_to_chosen_sin": (head,),
        "path_to_chosen_cos": (path,),
        "path_to_chosen_sin": (path,),
        "head_path_alignment": (head, path),
        "abs_head_yaw_rate": ("abs_head_yaw_rate",),
        "abs_path_turn_rate": ("path_turn_rate",),
        "lin_speed": ("lin_speed",),
    }


def movement_metrics(t, *, angle_reference="chosen_axis", signals=None):
    """Get the movement signals of one trial from its frame-by-frame rows.

    By default the eight standard motif signals are returned. They are the
    cosine and sine of head direction and of movement direction relative to
    the chosen side, head-to-movement alignment, absolute head turning rate,
    absolute path turning rate, and speed. Saved values are used as they are.
    Nothing is filled, smoothed, differentiated, or flipped.
    ``abs_path_turn_rate`` is the absolute value of the saved path turning
    rate, so a turn counts the same in either direction. A subset needs only its
    own source columns. Tables exported by ``packed_to_viewer_frame`` are
    read in their recorded reference. Asking for the other reference raises
    an error.

    Parameters
    ----------
    t : pandas.DataFrame
        One trial's rows of a frame-by-frame table.
    angle_reference : {"chosen_axis", "chosen_port"}, optional
        ``"chosen_axis"`` measures directions from the choice-axis
        perpendicular, mirrored toward the chosen side. ``"chosen_port"``
        measures them from the direct line to the chosen port. Default is
        ``"chosen_axis"``.
    signals : sequence of str or None, optional
        Signals to return. None returns all eight.

    Returns
    -------
    dict of str to numpy.ndarray
        One array per signal, one value per frame. Cosines and sines run
        from -1 to 1. Turning rates are in radians per second. Speed is in
        the saved unit, usually cm/s.

    Raises
    ------
    ValueError
        If a source column is missing.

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
    >>> from erpa_dynamics.continuous.measures import build_continuous_measure_table
    >>> table = build_continuous_measure_table(trials, ports, measures="all")
    >>> table["animal_id"], table["session_id"] = "R01", "s1"
    >>> from erpa_dynamics.analysis import movement_metrics
    >>> signals = movement_metrics(table[table.trial == 1])
    >>> sorted(signals)
    ['abs_head_yaw_rate', 'abs_path_turn_rate', 'head_path_alignment', 'head_to_chosen_cos', 'head_to_chosen_sin', 'lin_speed', 'path_to_chosen_cos', 'path_to_chosen_sin']
    >>> len(signals["lin_speed"])                    # frames in the trial's window
    58
    """
    if not isinstance(t, pd.DataFrame) or not t.columns.is_unique:
        raise ValueError("Expected a DataFrame with unique columns.")
    names = _names(signals, MOVEMENT_SIGNALS, allowed=MOVEMENT_SIGNALS)
    sources = _movement_sources(angle_reference)
    exported = t.attrs.get(MOVEMENT_EXPORT_ATTR)
    if exported is not None:
        if not isinstance(exported, dict) or exported.get("angle_reference") != angle_reference:
            raise ValueError("Exported movement signals use a different angle_reference; select the saved reference explicitly.")
        missing = [name for name in names if name not in t]
        if missing:
            raise ValueError(f"Missing exported movement measures: {missing}")
        out = {name: t[name].to_numpy(dtype=float, copy=True, na_value=np.nan) for name in names}
        for values in out.values():
            values[~np.isfinite(values)] = np.nan
        return out
    needed = list(dict.fromkeys(c for name in names for c in sources[name]))
    missing = [c for c in needed if c not in t]
    if missing:
        raise ValueError(f"Missing saved ERPA measures: {missing}")
    arrays = {}
    for name in needed:
        values = t[name].to_numpy(dtype=float, copy=True, na_value=np.nan)
        values[~np.isfinite(values)] = np.nan
        arrays[name] = values
    out = {}
    for name in names:
        values = [arrays[c] for c in sources[name]]
        if name == "head_path_alignment":
            out[name] = np.cos(values[0] - values[1])
        elif name.endswith("_cos"):
            out[name] = np.cos(values[0])
        elif name.endswith("_sin"):
            out[name] = np.sin(values[0])
        elif name == "abs_path_turn_rate":
            out[name] = np.abs(values[0])
        else:
            out[name] = values[0].copy()
    return out


def movement_labels(angle_reference="chosen_axis"):
    """Return readable labels of the eight movement signals.

    The labels name the angle reference, so plots say which direction the
    angles are measured from.

    Parameters
    ----------
    angle_reference : {"chosen_axis", "chosen_port"}, optional
        The angle reference. Default is ``"chosen_axis"``.

    Returns
    -------
    list of str
        One label per signal, in the standard order.

    Raises
    ------
    ValueError
        If the reference is not recognized.

    Examples
    --------
    >>> from erpa_dynamics.analysis import movement_labels
    >>> movement_labels("chosen_port")[:2]
    ['Head / chosen-port bearing: cosine', 'Head / chosen-port bearing: sine']
    >>> movement_labels()[-1]
    'Linear speed'
    """
    if angle_reference not in _ANGLE_COLUMNS:
        raise ValueError("angle_reference must be 'chosen_axis' or 'chosen_port'.")
    ref = (
        "chosen-side axis"
        if angle_reference == "chosen_axis"
        else "chosen-port bearing"
    )
    return [
        f"Head / {ref}: cosine",
        f"Head / {ref}: sine",
        f"Path / {ref}: cosine",
        f"Path / {ref}: sine",
        "Head–path alignment",
        "Absolute head yaw rate",
        "Absolute path turning rate",
        "Linear speed",
    ]


@dataclass
class MovementTrials:
    """Trials laid end to end for motif search.

    ``raw`` contains one row per signal and one column per frame of every
    trial, in order. One missing column separates each trial from the next.
    ``owner`` gives the trial of each column, with -1 at the separators.

    Attributes
    ----------
    raw : numpy.ndarray, shape (n_signals, n_columns)
        The signals, in their own units.
    owner : numpy.ndarray of int
        Trial number of each column, counting from 0. -1 marks a separator.
    clock : numpy.ndarray
        Time of each column within its trial, in seconds. NaN at separators.
    meta : pandas.DataFrame
        One row per kept trial, with ``start`` and ``stop`` columns in
        ``raw``. Trials too short for a given motif length are still listed.
    measures : tuple of str
        Signal names, in row order.
    fs : float
        Frame rate, in Hz.
    rejected : pandas.DataFrame
        Trials left out because an event was invalid or the window was not
        fully covered.
    config : dict
        The angle reference and preparation settings.
    context : dict
        Extra display signals that are not searched.

    Examples
    --------
    Two trials of 3 and 2 frames, laid end to end.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import pack_trials
    >>> speed = [np.array([[10.0, 20.0, 15.0]]), np.array([[12.0, 18.0]])]   # cm/s
    >>> clocks = [np.arange(3) / 25.0, np.arange(2) / 25.0]                  # seconds
    >>> packed = pack_trials(speed, clocks, pd.DataFrame({"trial": [1, 2]}), ("lin_speed",))
    >>> packed.raw
    array([[10., 20., 15., nan, 12., 18., nan]])
    >>> packed.owner
    array([ 0,  0,  0, -1,  1,  1, -1], dtype=int32)
    """

    raw: np.ndarray
    owner: np.ndarray
    clock: np.ndarray
    meta: pd.DataFrame
    measures: tuple
    fs: float
    rejected: pd.DataFrame = field(default_factory=pd.DataFrame)
    config: dict = field(default_factory=dict)
    context: dict = field(default_factory=dict)


def pack_trials(trials, clocks, meta, measures=MOVEMENT_SIGNALS, fs=25.0):
    """Lay trials end to end, with one missing column between trials.

    Each trial's frames must sit on a regular frame grid. Restore any
    dropped frames as missing values before packing. For saved
    frame-by-frame tables, use ``prepare_movement_trials`` instead. This
    lower-level function accepts any signals and changes no angles.

    Parameters
    ----------
    trials : sequence of array_like
        One array per trial, of shape (n_signals, n_frames).
    clocks : sequence of array_like
        One array of frame times per trial, in seconds, spaced ``1 / fs``
        apart.
    meta : pandas.DataFrame
        One row of trial information per trial.
    measures : sequence of str, optional
        Signal names, one per row. Defaults to the eight movement signals.
    fs : float, optional
        Frame rate, in Hz. Default is 25.0.

    Returns
    -------
    MovementTrials
        The packed trials.

    Raises
    ------
    ValueError
        If shapes disagree or a clock is not on the regular frame grid.

    Examples
    --------
    Speed of two trials at 25 Hz.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import pack_trials
    >>> speed = [np.array([[10.0, 20.0, 15.0]]), np.array([[12.0, 18.0]])]   # cm/s
    >>> clocks = [np.arange(3) / 25.0, np.arange(2) / 25.0]                  # seconds
    >>> packed = pack_trials(speed, clocks, pd.DataFrame({"trial": [1, 2]}), ("lin_speed",))
    >>> packed.meta
       trial  start  stop
    0      1      0     3
    1      2      4     6
    """
    fs = check.positive(fs, "fs")
    measures = tuple(measures)
    if not measures or len(set(measures)) != len(measures):
        raise ValueError("Choose distinct measure names.")
    if not len(trials) or len(trials) != len(clocks) or len(trials) != len(meta):
        raise ValueError(
            "Trials, clocks and metadata must have matching nonzero lengths."
        )
    blocks, owners, times, starts, stops = [], [], [], [], []
    offset = 0
    for i, (values, clock) in enumerate(zip(trials, clocks)):
        values = np.array(values, dtype=float, copy=True)
        clock = np.asarray(clock, dtype=float)
        if (
            clock.ndim != 1
            or not len(clock)
            or values.shape != (len(measures), len(clock))
        ):
            raise ValueError(
                f"Trial {i}: expected channels x time and a matching clock."
            )
        if not np.isfinite(clock).all() or not np.allclose(
            np.diff(clock), 1 / fs, atol=0.03 / fs, rtol=0
        ):
            raise ValueError(
                f"Trial {i}: clock must retain uniform frame slots, including missing rows."
            )
        values[~np.isfinite(values)] = np.nan
        starts.append(offset)
        offset += len(clock)
        stops.append(offset)
        blocks.extend([values, np.full((len(measures), 1), np.nan)])
        owners.extend(
            [np.full(len(clock), i, dtype=np.int32), np.array([-1], np.int32)]
        )
        times.extend([clock, np.array([np.nan])])
        offset += 1
    meta = meta.reset_index(drop=True).copy(deep=True)
    meta["start"], meta["stop"] = starts, stops
    return MovementTrials(
        np.concatenate(blocks, axis=1),
        np.concatenate(owners),
        np.concatenate(times),
        meta,
        measures,
        fs,
    )


def _group_columns(table, group_cols):
    if group_cols is None:
        group_cols = [
            c
            for c in IDENTITY_COLUMNS
            if c in table
        ]
        trial = next(
            (c for c in ("trial", "trial_uid", "idx") if c in table), None
        )
        if trial is None:
            raise ValueError("No trial identifier; provide group_cols explicitly.")
        group_cols.append(trial)
    elif isinstance(group_cols, str):
        group_cols = [group_cols]
    else:
        group_cols = list(group_cols)
    if not group_cols or len(set(group_cols)) != len(group_cols):
        raise ValueError("group_cols must contain distinct trial identifier columns.")
    missing = [c for c in group_cols if c not in table]
    if missing:
        raise ValueError(f"Missing trial identifiers: {missing}")
    if table[group_cols].isna().any().any():
        raise ValueError("Missing animal/session/trial identifiers.")
    return group_cols


def prepare_movement_trials(
    continuous,
    *,
    fs=25.0,
    group_cols=None,
    angle_reference="chosen_axis",
    choice_side="all",
    extra_filters=None,
    search_signals=None,
    context_signals=(),
):
    """Prepare a frame-by-frame table for motif search.

    Each trial keeps its frames from center entry through choice entry, as
    recorded. Dropped frames become missing slots. Nothing is filled,
    resampled, warped in time, or flipped. ``search_signals`` sets which
    signals are searched. ``context_signals`` adds signals for display only.
    They never decide which windows can be searched. Event times and
    ``time_s`` must use the same clock.

    Filters apply before the search. Trials too short for a motif stay in
    ``meta``. Trials with invalid events or incomplete coverage go to
    ``rejected``. Repeated or irregular frame times and conflicting trial
    labels raise an error.

    Parameters
    ----------
    continuous : pandas.DataFrame
        Frame-by-frame table, from one or several sessions. Add animal and
        session columns before pooling sessions.
    fs : float, optional
        Frame rate, in Hz. It must match the saved frames. Default is 25.0.
    group_cols : sequence of str or None, optional
        Columns that together name each trial. None uses the animal,
        session, and trial columns that are present.
    angle_reference : {"chosen_axis", "chosen_port"}, optional
        Reference for the direction signals. Default is ``"chosen_axis"``.
    choice_side : {"all", "left", "right"}, optional
        Keep all trials, or only left or right choices. Default is
        ``"all"``.
    extra_filters : dict or None, optional
        Other trial columns mapped to the one value to keep, for example
        ``{"trial_type": 1}``. ERPA does not interpret task codes.
    search_signals : sequence of str or None, optional
        Signals to search. None uses all eight movement signals.
    context_signals : sequence of str, optional
        Saved signals kept for display only. Default is none.

    Returns
    -------
    MovementTrials
        The packed trials, ready for ``discover_lama`` or
        ``discover_stumpy``.

    Notes
    -----
    Split by chosen side, or by physical port layout, before searching.
    Pooled sides can produce motifs that only reflect where the ports are.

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
    >>> from erpa_dynamics.continuous.measures import build_continuous_measure_table
    >>> table = build_continuous_measure_table(trials, ports, measures="all")
    >>> table["animal_id"], table["session_id"] = "R01", "s1"
    >>> from erpa_dynamics.analysis import prepare_movement_trials
    >>> packed = prepare_movement_trials(table)
    >>> packed.raw.shape                       # 8 signals, frames of 12 trials
    (8, 275)
    >>> right = prepare_movement_trials(table, choice_side="right",
    ...                                 search_signals=["lin_speed", "abs_head_yaw_rate"])
    >>> len(right.meta), right.measures
    (6, ('lin_speed', 'abs_head_yaw_rate'))
    """
    fs = check.positive(fs, "fs")
    if not isinstance(continuous, pd.DataFrame) or continuous.empty:
        raise ValueError("continuous must be a nonempty DataFrame.")
    search_names = _names(search_signals, MOVEMENT_SIGNALS, allowed=MOVEMENT_SIGNALS)
    context_names = _names(context_signals, allow_empty=True)
    context_names = tuple(name for name in context_names if name not in search_names)
    signals = movement_metrics(
        continuous, angle_reference=angle_reference, signals=search_names
    )
    sources = _movement_sources(angle_reference)
    context_values, unavailable_context = {}, []
    for name in context_names:
        if name in sources:
            if ((MOVEMENT_EXPORT_ATTR in continuous.attrs and name in continuous)
                    or all(c in continuous for c in sources[name])):
                context_values[name] = movement_metrics(
                    continuous, angle_reference=angle_reference, signals=(name,)
                )[name]
            else:
                unavailable_context.append(name)
        elif name in continuous:
            values = continuous[name].to_numpy(dtype=float, copy=True, na_value=np.nan)
            values[~np.isfinite(values)] = np.nan
            context_values[name] = values
        else:
            unavailable_context.append(name)
    required = {"time_s", "center_entry_time_s", "choice_entry_time_s", "choice"}
    if required - set(continuous):
        raise ValueError(
            f"Missing required columns: {sorted(required-set(continuous))}"
        )
    keys = _group_columns(continuous, group_cols)
    if choice_side not in ("all", "left", "right"):
        raise ValueError("Use choice_side all/left/right.")
    filters = dict(extra_filters or {})
    if "choice" in filters:
        raise ValueError("Use choice_side to filter choice.")
    if choice_side != "all":
        filters["choice"] = {"left": 0, "right": 1}[choice_side]
    if set(filters) - set(continuous):
        raise ValueError(
            f"Missing filter columns: {sorted(set(filters)-set(continuous))}"
        )
    if "choice" in filters and not continuous["choice"].isin([0, 1]).all():
        raise ValueError("choice must be complete and coded 0/1 before filtering.")
    table = continuous.copy(deep=True)
    table.attrs = {}
    for name, values in {**signals, **context_values}.items():
        table[name] = values
    trials, clocks, records, rejected = [], [], [], []
    context_blocks = {name: [] for name in context_values}
    for key, trial in table.groupby(keys, sort=False, observed=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        context = dict(zip(keys, key))
        trial = trial.sort_values("time_s", kind="stable")
        meta_cols = list(
            dict.fromkeys([c for c in _METADATA if c in trial] + list(filters))
        )
        if (trial[meta_cols].nunique(dropna=False) != 1).any():
            raise ValueError(
                f"Inconsistent trial metadata: {context}. Check group_cols."
            )
        first = trial.iloc[0]
        if any(pd.isna(first[c]) or first[c] != value for c, value in filters.items()):
            continue
        context.update({c: first[c] for c in meta_cols})
        time = trial.time_s.to_numpy(dtype=float, na_value=np.nan)
        if not np.isfinite(time).all() or (np.diff(time) <= 0).any():
            raise ValueError(
                f"Invalid/duplicate timestamps: {key}; check duplicate input sessions."
            )
        entry, end = first.center_entry_time_s, first.choice_entry_time_s
        if pd.isna(entry) or pd.isna(end) or pd.isna(first.choice):
            rejected.append(dict(context, reason="Invalid events or choice"))
            continue
        entry, end = float(entry), float(end)
        if (
            not np.isfinite([entry, end]).all()
            or end <= entry
            or first.choice not in (0, 1)
        ):
            rejected.append(dict(context, reason="Invalid events or choice"))
            continue
        gaps = np.diff(time) * fs
        if (np.rint(gaps) < 1).any() or not np.allclose(
            gaps, np.rint(gaps), atol=0.03, rtol=0
        ):
            raise ValueError(
                f"Sampling differs from fs={fs}: {key}. Analyze rates separately."
            )
        window = trial.loc[trial.time_s.between(entry - 1e-9, end + 1e-9)]
        t = window.time_s.to_numpy(dtype=float)
        reason = None
        if len(t) < 2:
            reason = "Fewer than two decision samples"
        elif t[0] - entry > 1.05 / fs or end - t[-1] > 1.05 / fs:
            reason = "Incomplete decision coverage"
        if reason:
            rejected.append(dict(context, reason=reason))
            continue
        slots = np.rint((t - t[0]) * fs).astype(int)
        if (
            not np.allclose((t - t[0]) * fs, slots, atol=0.03, rtol=0)
            or (np.diff(slots) <= 0).any()
        ):
            raise ValueError(f"Invalid frame slots: {key}")
        values = np.full((len(search_names), slots[-1] + 1), np.nan)
        values[:, slots] = window[list(search_names)].to_numpy(float).T
        for name in context_values:
            context_trace = np.full(slots[-1] + 1, np.nan)
            context_trace[slots] = window[name].to_numpy(dtype=float)
            context_blocks[name].extend([context_trace, np.array([np.nan])])
        clock = t[0] - entry + np.arange(values.shape[1]) / fs
        clock[slots] = t - entry
        center_exit = first.get("center_exit_time_s", np.nan)
        row = dict(
            context,
            choice=int(first.choice),
            decision_duration_s=end - entry,
            center_exit_s=(
                np.nan if pd.isna(center_exit) else float(center_exit) - entry
            ),
            frame_slots=values.shape[1],
            observed_rows=len(t),
            finite_frames=int(np.isfinite(values).all(axis=0).sum()),
        )
        trials.append(values)
        clocks.append(clock)
        records.append(row)
    if not records:
        raise ValueError(
            f"No usable trials after filtering/event checks. Rejections: {rejected}"
        )
    packed = pack_trials(trials, clocks, pd.DataFrame(records), search_names, fs)
    packed.context = {
        name: np.concatenate(blocks) for name, blocks in context_blocks.items()
    }
    packed.rejected = pd.DataFrame(
        rejected,
        columns=list(
            dict.fromkeys(keys + [c for c in _METADATA if c in table] + ["reason"])
        ),
    )
    packed.config = dict(
        angle_reference=angle_reference,
        angle_columns=list(_ANGLE_COLUMNS[angle_reference]),
        signals=list(search_names),
        fs=fs,
        group_cols=keys,
        context_signals=list(packed.context),
        unavailable_context=unavailable_context,
        turn_rate_transform="absolute value of saved path_turn_rate",
        erpa_version=ERPA_VERSION,
        epoch="center_entry_to_choice_entry_inclusive",
        choice_side=choice_side,
        extra_filters=dict(extra_filters or {}),
        missing_data="NaN frame slots; complete within-trial windows only",
        source_angle_algorithm=continuous.attrs.get("angular_algorithm"),
        source_angular_config=deepcopy(continuous.attrs.get("angular_config")),
    )
    labels = dict(zip(MOVEMENT_SIGNALS, movement_labels(angle_reference)))
    units = dict(zip(MOVEMENT_SIGNALS, MOVEMENT_UNITS))
    for name, (label, unit) in _SAVED_DISPLAY.items():
        labels[name], units[name] = label, unit
    packed.config["signal_labels"] = {
        name: labels.get(name, name) for name in (*search_names, *packed.context)
    }
    packed.config["signal_units"] = {
        name: units.get(name, "saved units")
        for name in (*search_names, *packed.context)
    }
    return packed


def load_movement_trials(paths, **kwargs):
    """Read saved frame-by-frame files and prepare them for motif search.

    Each file is read and passed to ``prepare_movement_trials``. When a file
    has no session column, the session name is the file name without
    ``_Continuous.parquet``. When it has no animal column, the animal name
    is the part of the file name before the first underscore. Columns
    already in the file take precedence. Repeated copies of a trial raise
    an error. Nothing is written.

    Parameters
    ----------
    paths : str or path or sequence of them
        ``_Continuous.parquet`` files.
    **kwargs
        Settings passed to ``prepare_movement_trials``.

    Returns
    -------
    MovementTrials
        The packed trials of all files.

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
    >>> import pathlib, tempfile
    >>> from erpa_dynamics.analysis import load_movement_trials
    >>> from erpa_dynamics.continuous.measures import build_continuous_measure_table
    >>> folder = pathlib.Path(tempfile.mkdtemp())
    >>> build_continuous_measure_table(trials, ports, measures="all").to_parquet(
    ...     folder / "R01_s1_Continuous.parquet")
    >>> packed = load_movement_trials([folder / "R01_s1_Continuous.parquet"])
    >>> packed.meta[["animal_id", "session_id"]].drop_duplicates().values.tolist()
    [['R01', 'R01_s1']]
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    paths = [Path(p) for p in paths]
    if not paths:
        raise FileNotFoundError("No matching parquet files.")
    frames, sources = [], []
    for path in paths:
        frame = pd.read_parquet(path).copy()
        sources.append(
            dict(
                source_file=str(path.resolve()),
                angular_algorithm=frame.attrs.get("angular_algorithm"),
                angular_config=deepcopy(frame.attrs.get("angular_config")),
                movement_export=deepcopy(frame.attrs.get(MOVEMENT_EXPORT_ATTR)),
            )
        )
        if not any(c in frame for c in ("session", "session_id")):
            frame["session_id"] = re.sub(
                r"_Continuous(?:\(\d+\))?\.parquet$", "", path.name
            )
        if not any(c in frame for c in ANIMAL_COLUMNS):
            frame["animal_id"] = path.name.split("_")[0]
        frame["source_file"] = str(path.resolve())
        frames.append(frame)
    # Exported motif files already contain the unscaled movement channels.
    # Normalize mixed source/exported inputs before concatenation discards attrs.
    exported = any(MOVEMENT_EXPORT_ATTR in frame.attrs for frame in frames)
    if exported:
        reference = kwargs.get("angle_reference", "chosen_axis")
        search = _names(kwargs.get("search_signals"), MOVEMENT_SIGNALS, allowed=MOVEMENT_SIGNALS)
        context = _names(kwargs.get("context_signals", ()), allow_empty=True)
        for frame in frames:
            values = movement_metrics(frame, angle_reference=reference, signals=search)
            for name in context:
                if name not in MOVEMENT_SIGNALS or name in values:
                    continue
                if ((MOVEMENT_EXPORT_ATTR in frame.attrs and name in frame)
                        or all(c in frame for c in _movement_sources(reference)[name])):
                    values.update(movement_metrics(frame, angle_reference=reference, signals=(name,)))
            for name, array in values.items():
                frame[name] = array
    for frame in frames:
        frame.attrs = {}
    combined = pd.concat(frames, ignore_index=True)
    if exported:
        combined.attrs[MOVEMENT_EXPORT_ATTR] = {"version": 1, "angle_reference": reference}
    packed = prepare_movement_trials(combined, **kwargs)
    packed.config["sources"] = sources
    # Keep per-file provenance even if source extraction settings differ.
    for key, source_key in (
        ("source_angle_algorithm", "angular_algorithm"),
        ("source_angular_config", "angular_config"),
    ):
        if all(s[source_key] == sources[0][source_key] for s in sources):
            packed.config[key] = deepcopy(sources[0][source_key])
        else:
            packed.config[key] = "mixed; see sources"
    return packed


def _backend(module="_motif_lama"):
    try:
        return import_module(f".{module}", __package__)
    except ImportError as exc:
        raise ImportError(
            "Motif search requires the optional motif dependencies. Install them with "
            "pip install -e \".[motifs]\" in your ERPA environment and restart the kernel."
        ) from exc


def _discover(module, name, packed, m, n_dims, kwargs):
    backend = _backend(module)
    function = getattr(backend, name)
    call = signature(function).bind(packed, m=m, n_dims=n_dims, **kwargs)
    call.apply_defaults()
    result = function(*call.args, **call.kwargs)
    result.analysis_config = deepcopy(getattr(packed, "config", {}))
    settings = {key: value for key, value in call.arguments.items() if key != "packed"}
    result.analysis_config.update(
        method=result.method,
        distance_metric=result.distance_metric,
        search_settings=settings,
    )
    if name == "discover_lama":
        result.analysis_config["upstream_commit"] = backend.UPSTREAM_COMMIT
    else:
        result.analysis_config["stumpy_version"] = result.stumpy_version
    return result


def discover_lama(packed, m=5, n_dims=None, **kwargs):
    """Search for repeated movement patterns with the LAMA method.

    LAMA finds sets of windows, one per trial, that look alike in ``n_dims``
    of the signals. ``k`` in the result is the number of members in a set.
    It is not a count of distinct patterns. See the backend for the
    settings ``k_max``, ``normalize``, ``stride``, and the limits on run time.

    Parameters
    ----------
    packed : MovementTrials
        Prepared trials.
    m : int, optional
        Window length, in frames. Default is 5.
    n_dims : int or None, optional
        Number of signals in which windows must look alike. None uses all
        signals.
    **kwargs
        Search settings, for example ``k_max``, ``normalize``,
        ``min_window_sd``, ``one_per_trial``, ``n_jobs``, and ``progress``.

    Returns
    -------
    LAMAResult
        The search result. ``candidates`` maps each set size to the packed
        start columns of its members.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import pack_trials
    >>> rng = np.random.default_rng(0)
    >>> # Forty trials of three channels, 14 frames each at 25 Hz. Three trials
    >>> # of every animal share one 6-frame pattern; the rest is noise.
    >>> s = np.linspace(0.0, 1.0, 6)
    >>> pattern = 3 * np.vstack([np.sin(np.pi * s), np.cos(2 * np.pi * s), s ** 2])
    >>> signals = []
    >>> for i in range(40):
    ...     x = rng.normal(size=(3, 14))
    ...     if i % 10 < 3:
    ...         x[:, 4:10] = pattern + rng.normal(0.0, 0.05, (3, 6))
    ...     signals.append(x)
    >>> meta = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03", "R04"], 10),
    ...                      "trial": np.tile(np.arange(1, 11), 4),
    ...                      "error": (np.arange(40) % 4 == 0).astype(int)})
    >>> packed = pack_trials(signals, [np.arange(14) / 25.0] * 40, meta,
    ...                      ("speed", "yaw_rate", "progress"))
    >>> from erpa_dynamics.analysis import discover_lama
    >>> result = discover_lama(packed, m=6, n_dims=3, k_max=20, progress=False)
    >>> sorted(result.candidates)[:3], max(result.candidates)
    ([2, 3, 4], 20)
    """
    n_dims = len(packed.measures) if n_dims is None else n_dims
    return _discover("_motif_lama", "discover_lama", packed, m, n_dims, kwargs)


def discover_stumpy(packed, m=5, n_dims=None, **kwargs):
    """Search for repeated movement patterns with STUMPY distance profiles.

    The closest pair of windows from two different trials seeds a pattern
    family. Further windows join the family when they fall within
    ``max_distance`` in the same signals. Each trial adds at most one window
    to a family. Distances are the mean root-mean-square distance per
    signal.

    Parameters
    ----------
    packed : MovementTrials
        Prepared trials.
    m : int, optional
        Window length, in frames. Default is 5.
    n_dims : int or None, optional
        Number of signals in which windows must look alike. None uses all
        signals.
    **kwargs
        Search settings, for example ``max_motifs``, ``max_matches``,
        ``min_trials``, ``max_distance``, ``n_jobs``, and ``progress``.

    Returns
    -------
    LAMAResult
        The search result. ``candidates`` maps each family number, from 1,
        to the packed start columns of its members.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import pack_trials
    >>> rng = np.random.default_rng(0)
    >>> # Forty trials of three channels, 14 frames each at 25 Hz. Three trials
    >>> # of every animal share one 6-frame pattern; the rest is noise.
    >>> s = np.linspace(0.0, 1.0, 6)
    >>> pattern = 3 * np.vstack([np.sin(np.pi * s), np.cos(2 * np.pi * s), s ** 2])
    >>> signals = []
    >>> for i in range(40):
    ...     x = rng.normal(size=(3, 14))
    ...     if i % 10 < 3:
    ...         x[:, 4:10] = pattern + rng.normal(0.0, 0.05, (3, 6))
    ...     signals.append(x)
    >>> meta = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03", "R04"], 10),
    ...                      "trial": np.tile(np.arange(1, 11), 4),
    ...                      "error": (np.arange(40) % 4 == 0).astype(int)})
    >>> packed = pack_trials(signals, [np.arange(14) / 25.0] * 40, meta,
    ...                      ("speed", "yaw_rate", "progress"))
    >>> from erpa_dynamics.analysis import discover_stumpy, motif_members
    >>> result = discover_stumpy(packed, m=6, n_dims=3, progress=False)
    >>> sorted(result.candidates)
    [1]
    >>> len(motif_members(result, 1))           # one window from each of 12 trials
    12
    """
    n_dims = len(packed.measures) if n_dims is None else n_dims
    return _discover("_motif_stumpy", "discover_stumpy", packed, m, n_dims, kwargs)


def motif_members(result, k):
    """List the windows that belong to one motif.

    Parameters
    ----------
    result : LAMAResult
        Output of ``discover_lama`` or ``discover_stumpy``.
    k : int
        Set size, for LAMA, or family number, for STUMPY.

    Returns
    -------
    pandas.DataFrame
        One row per member, with its trial information, ``packed_start``,
        and ``start_s`` and ``end_s``, the window's time within its trial in
        seconds.

    Raises
    ------
    ValueError
        If ``k`` is not a candidate.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import pack_trials
    >>> rng = np.random.default_rng(0)
    >>> # Forty trials of three channels, 14 frames each at 25 Hz. Three trials
    >>> # of every animal share one 6-frame pattern; the rest is noise.
    >>> s = np.linspace(0.0, 1.0, 6)
    >>> pattern = 3 * np.vstack([np.sin(np.pi * s), np.cos(2 * np.pi * s), s ** 2])
    >>> signals = []
    >>> for i in range(40):
    ...     x = rng.normal(size=(3, 14))
    ...     if i % 10 < 3:
    ...         x[:, 4:10] = pattern + rng.normal(0.0, 0.05, (3, 6))
    ...     signals.append(x)
    >>> meta = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03", "R04"], 10),
    ...                      "trial": np.tile(np.arange(1, 11), 4),
    ...                      "error": (np.arange(40) % 4 == 0).astype(int)})
    >>> packed = pack_trials(signals, [np.arange(14) / 25.0] * 40, meta,
    ...                      ("speed", "yaw_rate", "progress"))
    >>> from erpa_dynamics.analysis import discover_lama, motif_members
    >>> result = discover_lama(packed, m=6, n_dims=3, k_max=20, progress=False)
    >>> members = motif_members(result, 12)
    >>> sorted(members["animal_id"].unique()), bool((members["trial"] <= 3).all())
    (['R01', 'R02', 'R03', 'R04'], True)
    >>> members[["start_s", "end_s"]].drop_duplicates().values.tolist()   # seconds
    [[0.16, 0.36]]
    """
    out = _backend().motif_members(result, k)
    out.attrs["motif_analysis"] = dict(getattr(result, "analysis_config", {}))
    return out


def best_trial_matches(result, k, max_distance=0.60, *, null_quantile=0.05):
    """Find each trial's window closest to a motif, and mark close ones as matches.

    Every kept trial is listed. A trial with no usable window has a missing
    distance and is not a match. Distance scales differ between LAMA and
    STUMPY, so set cutoffs for each separately. ``surrogate_trial_cutoff``
    gives a calibrated cutoff.

    Parameters
    ----------
    result : LAMAResult
        Output of ``discover_lama`` or ``discover_stumpy``.
    k : int
        Set size, for LAMA, or family number, for STUMPY.
    max_distance : float, optional
        Largest distance from the motif's medoid that counts as a match, in
        normalized units. Default is 0.60.
    null_quantile : float, optional
        Quantile used when the cutoff is set automatically, from 0 to 1.
        Default is 0.05.

    Returns
    -------
    best : pandas.DataFrame
        One row per trial with ``distance``, ``match``, ``best_start``, the
        window's times ``start_s`` and ``end_s`` in seconds, and whether the
        trial helped form the motif.
    medoid_start : int
        Packed start column of the medoid window.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import pack_trials
    >>> rng = np.random.default_rng(0)
    >>> # Forty trials of three channels, 14 frames each at 25 Hz. Three trials
    >>> # of every animal share one 6-frame pattern; the rest is noise.
    >>> s = np.linspace(0.0, 1.0, 6)
    >>> pattern = 3 * np.vstack([np.sin(np.pi * s), np.cos(2 * np.pi * s), s ** 2])
    >>> signals = []
    >>> for i in range(40):
    ...     x = rng.normal(size=(3, 14))
    ...     if i % 10 < 3:
    ...         x[:, 4:10] = pattern + rng.normal(0.0, 0.05, (3, 6))
    ...     signals.append(x)
    >>> meta = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03", "R04"], 10),
    ...                      "trial": np.tile(np.arange(1, 11), 4),
    ...                      "error": (np.arange(40) % 4 == 0).astype(int)})
    >>> packed = pack_trials(signals, [np.arange(14) / 25.0] * 40, meta,
    ...                      ("speed", "yaw_rate", "progress"))
    >>> from erpa_dynamics.analysis import best_trial_matches, discover_lama
    >>> result = discover_lama(packed, m=6, n_dims=3, k_max=20, progress=False)
    >>> best, medoid_start = best_trial_matches(result, 12)
    >>> len(best), int(best["match"].sum())
    (40, 12)
    """
    out, medoid = _backend().best_trial_matches(result, k, max_distance=max_distance, null_quantile=null_quantile)
    out.attrs["motif_analysis"] = dict(getattr(result, "analysis_config", {}))
    return out, medoid


def summarize_matches(best, group_by=None, exclude_discovery=True):
    """Count matched trials in each group.

    This is a description only. It runs no test.

    Parameters
    ----------
    best : pandas.DataFrame
        Output of ``best_trial_matches``.
    group_by : str or sequence of str or None, optional
        Columns to group by. None uses the animal column.
    exclude_discovery : bool, optional
        Leave out the trials that formed the motif. Default is True.

    Returns
    -------
    pandas.DataFrame
        One row per group with ``trials``, ``eligible_trials``,
        ``eligible_windows``, ``matched_trials``, and ``matched_fraction``
        from 0 to 1.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import pack_trials
    >>> rng = np.random.default_rng(0)
    >>> # Forty trials of three channels, 14 frames each at 25 Hz. Three trials
    >>> # of every animal share one 6-frame pattern; the rest is noise.
    >>> s = np.linspace(0.0, 1.0, 6)
    >>> pattern = 3 * np.vstack([np.sin(np.pi * s), np.cos(2 * np.pi * s), s ** 2])
    >>> signals = []
    >>> for i in range(40):
    ...     x = rng.normal(size=(3, 14))
    ...     if i % 10 < 3:
    ...         x[:, 4:10] = pattern + rng.normal(0.0, 0.05, (3, 6))
    ...     signals.append(x)
    >>> meta = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03", "R04"], 10),
    ...                      "trial": np.tile(np.arange(1, 11), 4),
    ...                      "error": (np.arange(40) % 4 == 0).astype(int)})
    >>> packed = pack_trials(signals, [np.arange(14) / 25.0] * 40, meta,
    ...                      ("speed", "yaw_rate", "progress"))
    >>> from erpa_dynamics.analysis import best_trial_matches, discover_lama, summarize_matches
    >>> result = discover_lama(packed, m=6, n_dims=3, k_max=20, progress=False)
    >>> best, medoid_start = best_trial_matches(result, 12)
    >>> summary = summarize_matches(best, exclude_discovery=False)
    >>> summary["matched_trials"].tolist()          # 3 of 10 trials per animal
    [3, 3, 3, 3]
    """
    if group_by is None:
        group_by = next(
            ([c] for c in ANIMAL_COLUMNS[::-1] if c in best),
            None,
        )
        if group_by is None:
            raise ValueError("No animal identifier; provide group_by explicitly.")
    if isinstance(group_by, str):
        group_by = [group_by]
    return _backend().summarize_matches(
        best, group_by=group_by, exclude_discovery=exclude_discovery
    )


def _plot_metadata(result, labels, units):
    config = getattr(result, "analysis_config", {}) or getattr(
        result.packed, "config", {}
    )
    reference = config.get("angle_reference", "chosen_axis")
    label_map = dict(zip(MOVEMENT_SIGNALS, movement_labels(reference)))
    unit_map = dict(zip(MOVEMENT_SIGNALS, MOVEMENT_UNITS))
    for name, (label, unit) in _SAVED_DISPLAY.items():
        label_map[name], unit_map[name] = label, unit
    label_map.update(config.get("signal_labels", {}))
    unit_map.update(config.get("signal_units", {}))
    # Explicit lists use the full-panel positional order.
    return label_map if labels is None else labels, unit_map if units is None else units


def plot_motif(
    result, k, labels=None, units=None, max_members=12, *, signals=None, figsize=None
):
    """Plot the member windows of one motif, one panel per signal.

    The top row shows the recorded signals. The bottom row shows them as
    used in the search. The medoid is always drawn.

    Parameters
    ----------
    result : LAMAResult
        Output of ``discover_lama`` or ``discover_stumpy``.
    k : int
        Set size, for LAMA, or family number, for STUMPY.
    labels : sequence of str or None, optional
        Panel titles, one per signal. None uses the standard labels.
    units : sequence of str or None, optional
        Units, one per signal. None uses the standard units.
    max_members : int, optional
        Most members drawn. Default is 12.
    signals : sequence of str or None, optional
        Signals to show, searched or display-only. None shows the searched
        signals.
    figsize : tuple of float or None, optional
        Figure size, in inches.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, not shown or saved.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import pack_trials
    >>> rng = np.random.default_rng(0)
    >>> # Forty trials of three channels, 14 frames each at 25 Hz. Three trials
    >>> # of every animal share one 6-frame pattern; the rest is noise.
    >>> s = np.linspace(0.0, 1.0, 6)
    >>> pattern = 3 * np.vstack([np.sin(np.pi * s), np.cos(2 * np.pi * s), s ** 2])
    >>> signals = []
    >>> for i in range(40):
    ...     x = rng.normal(size=(3, 14))
    ...     if i % 10 < 3:
    ...         x[:, 4:10] = pattern + rng.normal(0.0, 0.05, (3, 6))
    ...     signals.append(x)
    >>> meta = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03", "R04"], 10),
    ...                      "trial": np.tile(np.arange(1, 11), 4),
    ...                      "error": (np.arange(40) % 4 == 0).astype(int)})
    >>> packed = pack_trials(signals, [np.arange(14) / 25.0] * 40, meta,
    ...                      ("speed", "yaw_rate", "progress"))
    >>> import matplotlib.pyplot as plt
    >>> from erpa_dynamics.analysis import discover_lama, plot_motif
    >>> result = discover_lama(packed, m=6, n_dims=3, k_max=20, progress=False)
    >>> fig = plot_motif(result, 12, labels=["Speed", "Yaw rate", "Progress"],
    ...                  units=["cm/s", "rad/s", "port spacings"])
    >>> len(fig.axes)                         # two rows of three signals
    6
    >>> plt.close(fig)
    """
    labels, units = _plot_metadata(result, labels, units)
    return _backend().plot_motif(
        result,
        k,
        labels=labels,
        units=units,
        max_members=max_members,
        signals=signals,
        figsize=figsize,
    )


def plot_trial_match(
    result, best, trial_row=0, labels=None, units=None, *, signals=None, figsize=None
):
    """Plot one trial's full window with its best match to a motif.

    Parameters
    ----------
    result : LAMAResult
        Output of ``discover_lama`` or ``discover_stumpy``.
    best : pandas.DataFrame
        Output of ``best_trial_matches``.
    trial_row : int, optional
        Position of the row in ``best`` to draw, not a trial number.
        Default is 0.
    labels, units, signals, figsize : optional
        As in ``plot_motif``.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, not shown or saved.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import pack_trials
    >>> rng = np.random.default_rng(0)
    >>> # Forty trials of three channels, 14 frames each at 25 Hz. Three trials
    >>> # of every animal share one 6-frame pattern; the rest is noise.
    >>> s = np.linspace(0.0, 1.0, 6)
    >>> pattern = 3 * np.vstack([np.sin(np.pi * s), np.cos(2 * np.pi * s), s ** 2])
    >>> signals = []
    >>> for i in range(40):
    ...     x = rng.normal(size=(3, 14))
    ...     if i % 10 < 3:
    ...         x[:, 4:10] = pattern + rng.normal(0.0, 0.05, (3, 6))
    ...     signals.append(x)
    >>> meta = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03", "R04"], 10),
    ...                      "trial": np.tile(np.arange(1, 11), 4),
    ...                      "error": (np.arange(40) % 4 == 0).astype(int)})
    >>> packed = pack_trials(signals, [np.arange(14) / 25.0] * 40, meta,
    ...                      ("speed", "yaw_rate", "progress"))
    >>> import matplotlib.pyplot as plt
    >>> from erpa_dynamics.analysis import best_trial_matches, discover_lama, plot_trial_match
    >>> result = discover_lama(packed, m=6, n_dims=3, k_max=20, progress=False)
    >>> best, medoid_start = best_trial_matches(result, 12)
    >>> fig = plot_trial_match(result, best, trial_row=0)
    >>> len(fig.axes)                         # one panel per signal
    3
    >>> plt.close(fig)
    """
    labels, units = _plot_metadata(result, labels, units)
    return _backend().plot_trial_match(
        result,
        best,
        trial_row=trial_row,
        labels=labels,
        units=units,
        signals=signals,
        figsize=figsize,
    )


__all__ = [
    "MOVEMENT_SIGNALS",
    "MOVEMENT_UNITS",
    "MovementTrials",
    "movement_metrics",
    "movement_labels",
    "prepare_movement_trials",
    "load_movement_trials",
    "pack_trials",
    "discover_lama",
    "discover_stumpy",
    "motif_members",
    "best_trial_matches",
    "summarize_matches",
    "plot_motif",
    "plot_trial_match",
]


def _resolve_trial_keys(columns, trial_keys):
    """Resolve trial grouping keys with automatic fallback across standard/legacy names."""
    cols = set(columns)
    if trial_keys is not None:
        present = [k for k in trial_keys if k in cols]
        if present:
            return present
    resolved = []
    for candidates in (
        ("animal_id", "animal", *ANIMAL_COLUMNS),
        ("session_id", "session"),
        ("trial", "absolute_trial", "idx"),
    ):
        for name in candidates:
            if name in cols and name not in resolved:
                resolved.append(name)
                break
    if not resolved:
        raise ValueError(f"Could not resolve trial grouping keys from columns: {sorted(cols)}.")
    return resolved


def _extract_motif_channel(grp: pd.DataFrame, name: str, order: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Extract a stored or derived trig/alignment channel for one trial slice."""
    if name in grp.columns:
        return grp[name].to_numpy(dtype=float)[order][lo:hi]
    if name == "head_to_chosen_cos" and "head_angle_chosen_rad" in grp.columns:
        return np.cos(grp["head_angle_chosen_rad"].to_numpy(dtype=float)[order][lo:hi])
    if name == "head_to_chosen_sin" and "head_angle_chosen_rad" in grp.columns:
        return np.sin(grp["head_angle_chosen_rad"].to_numpy(dtype=float)[order][lo:hi])
    if name == "path_to_chosen_cos" and "path_angle_chosen_rad" in grp.columns:
        return np.cos(grp["path_angle_chosen_rad"].to_numpy(dtype=float)[order][lo:hi])
    if name == "path_to_chosen_sin" and "path_angle_chosen_rad" in grp.columns:
        return np.sin(grp["path_angle_chosen_rad"].to_numpy(dtype=float)[order][lo:hi])
    if name == "head_path_alignment_cos" and "head_path_alignment" in grp.columns:
        return grp["head_path_alignment"].to_numpy(dtype=float)[order][lo:hi]
    if name == "head_path_alignment" and "head_path_alignment_cos" in grp.columns:
        return grp["head_path_alignment_cos"].to_numpy(dtype=float)[order][lo:hi]
    if name == "abs_head_yaw_rate" and "head_yaw_rate" in grp.columns:
        return np.abs(grp["head_yaw_rate"].to_numpy(dtype=float)[order][lo:hi])
    if name == "abs_path_turn_rate" and "path_turn_rate" in grp.columns:
        return np.abs(grp["path_turn_rate"].to_numpy(dtype=float)[order][lo:hi])
    raise KeyError(
        f"Signal {name!r} is missing from continuous table and cannot be derived "
        "from head_angle_chosen_rad / path_angle_chosen_rad / head_path_alignment."
    )


def _apply_pause_nan_policy(arr: np.ndarray, policy: str, max_gap: int) -> np.ndarray:
    """Optionally bridge short speed-gated NaN gaps within a single trial slice."""
    if policy == "leave":
        return arr
    if policy not in ("ffill", "interpolate"):
        raise ValueError(f"pause_nan_policy must be 'leave', 'ffill', or 'interpolate'; got {policy!r}.")
    out = arr.copy()
    limit = int(max_gap) if max_gap is not None else None
    for ch in range(out.shape[0]):
        ser = pd.Series(out[ch])
        if not ser.isna().any():
            continue
        if policy == "ffill":
            ser = ser.ffill(limit=limit).bfill(limit=limit)
        else:
            ser = ser.interpolate(method="linear", limit=limit, limit_area="inside")
        out[ch] = ser.to_numpy(dtype=float)
    return out


def pack_continuous_trials(
    continuous,
    *,
    signals=CLEAN_MOTIF_SIGNALS,
    window=("center_exit", "choice_entry"),
    pad_frames=2,
    min_frames=5,
    trial_keys=None,
    scalars=None,
    fs=None,
    pause_nan_policy="leave",
    max_pause_gap=5,
):
    """Pack signals from a frame-by-frame table for motif search, cut between two events.

    The eight movement signals are read from a ``_Continuous.parquet`` file
    or a table. Sine and cosine signals are computed from the saved angles
    when needed. Each trial is cut between the two events, with
    ``pad_frames`` extra frames, and the trials are laid end to end.

    Parameters
    ----------
    continuous : str, path, or pandas.DataFrame
        Frame-by-frame table, or a path to one.
    signals : sequence of str, optional
        Signals to pack. Defaults to the eight movement signals.
    window : tuple of (str, str) or None, optional
        Start and end events, without ``_time_s``. None keeps every saved
        frame. Default is ``("center_exit", "choice_entry")``.
    pad_frames : int, optional
        Extra frames around the window, as in ``continuous_curves``.
        Default is 2.
    min_frames : int, optional
        Fewest frames a trial needs. Default is 5.
    trial_keys : sequence of str or None, optional
        Columns that name each trial. None finds animal, session, and trial
        columns.
    scalars : pandas.DataFrame or None, optional
        Trial table, for example with trial types, joined to the trial
        information.
    fs : float or None, optional
        Frame rate, in Hz. None infers it from the frame times.
    pause_nan_policy : {"leave", "ffill", "interpolate"}, optional
        How to treat short missing stretches while the animal pauses, when
        some signals are undefined. ``"leave"`` keeps them missing, and
        windows that contain them are skipped. Default is ``"leave"``.
    max_pause_gap : int, optional
        Longest missing stretch filled by ``"ffill"`` or ``"interpolate"``,
        in frames. Default is 5.

    Returns
    -------
    MovementTrials
        The packed trials, ready for ``discover_lama`` or
        ``discover_stumpy``.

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
    >>> from erpa_dynamics.continuous.measures import build_continuous_measure_table
    >>> table = build_continuous_measure_table(trials, ports, measures="all")
    >>> table["animal_id"], table["session_id"] = "R01", "s1"
    >>> from erpa_dynamics.analysis import pack_continuous_trials
    >>> packed = pack_continuous_trials(table)        # center exit to choice entry
    >>> packed.raw.shape, len(packed.meta)
    ((8, 227), 12)
    """
    from erpa.spatiotemporal.curves import _event_slice_indices, _load_continuous_frame

    sigs = tuple(signals)
    df = _load_continuous_frame(continuous)
    keys = _resolve_trial_keys(df.columns, trial_keys)

    meta_carry = [
        c for c in (
            "idx", "trial", "absolute_trial", "animal_id", "animal", *ANIMAL_COLUMNS,
            "session_id", "session", "choice", "trial_type", "cue", "target", "error",
            "center_entry_time_s", "center_exit_time_s", "choice_entry_time_s",
        )
        if c in df.columns
    ]
    meta_carry = list(dict.fromkeys(meta_carry))

    trial_arrays, clocks, meta_rows, dts = [], [], [], []
    start_col = f"{window[0]}_time_s" if window is not None else None
    end_col = f"{window[1]}_time_s" if window is not None else None

    for _, grp in df.groupby(keys, sort=False, observed=True):
        order = np.argsort(grp["frame"].to_numpy(), kind="mergesort")
        time_s = grp["time_s"].to_numpy(dtype=float)[order]
        if window is not None and start_col in grp.columns and end_col in grp.columns:
            t_start = float(grp[start_col].iloc[0])
            t_end = float(grp[end_col].iloc[0])
            if not (np.isfinite(t_start) and np.isfinite(t_end) and t_end > t_start):
                continue
            lo, hi = _event_slice_indices(time_s, t_start, t_end, pad_frames)
        else:
            lo, hi = 0, len(time_s)
        seg_t = time_s[lo:hi]
        if seg_t.size < min_frames:
            continue
        arr = np.vstack([_extract_motif_channel(grp, name, order, lo, hi) for name in sigs])
        arr = _apply_pause_nan_policy(arr, pause_nan_policy, max_pause_gap)
        trial_arrays.append(arr)
        clocks.append(seg_t)
        if seg_t.size >= 2:
            dt = np.diff(seg_t)
            dt = dt[np.isfinite(dt) & (dt > 0)]
            if dt.size:
                dts.append(float(np.median(dt)))
        row = {c: grp[c].iloc[0] for c in meta_carry}
        if "animal_id" not in row:
            for alt in ("animal", *ANIMAL_COLUMNS):
                if alt in row:
                    row["animal_id"] = row[alt]
                    break
        if "session_id" not in row and "session" in row:
            row["session_id"] = row["session"]
        if "trial" not in row and "absolute_trial" in row:
            row["trial"] = row["absolute_trial"]
        meta_rows.append(row)

    meta_df = pd.DataFrame(meta_rows)
    if scalars is not None and not meta_df.empty:
        join_keys = [k for k in keys if k in scalars.columns and k in meta_df.columns]
        if join_keys:
            extra = [c for c in scalars.columns if c not in meta_df.columns]
            if extra:
                meta_df = meta_df.merge(
                    scalars[[*join_keys, *extra]].drop_duplicates(subset=join_keys),
                    on=join_keys,
                    how="left",
                    sort=False,
                )
    inferred_fs = float(fs) if fs is not None else (1.0 / float(np.median(dts)) if dts else 25.0)
    return pack_trials(trial_arrays, clocks, meta_df, sigs, fs=inferred_fs)


from .motif_metrics import (  # noqa: E402
    animal_generality,
    behavioral_specificity,
    compare_motif_backends,
    evaluate_motif,
    evaluate_motif_curve,
    loo_generalization,
    motif_separation,
    null_distance_cutoff,
    null_tightness,
)

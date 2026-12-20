"""Trajectory analysis: scalar extremes, tertiles, native features, and FDA shape plots.

Coordinates are translated to the center port, rotated to the choice axis,
reflected toward the chosen side, and uniformly scaled by the projected
center-to-chosen spacing. Extraction adds no smoothing or resampling. Feature
calculation and FDA shape preparation are explicit, separate API calls.
Select n trials per animal per tail (default 5); weight animals equally in the
mean port reference without changing individual trajectory transforms.
Use session_cols=["animal"] when each animal shares one geometry across sessions;
keep animal, session, and trial together in the trial identity keys.
Configure port spacing and diameter to match the recording setup.
"""

from __future__ import annotations

import warnings
from numbers import Integral
from collections.abc import Sequence
from erpa.colors import OKABE_ITO, OKABE_ITO_COLORS
from erpa.plotting._display import despine

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

__all__ = [
    "OKABE_ITO_COLORS",
    "select_extremes",
    "make_port_frames",
    "task_frame_xy",
    "take_continuous_paths",
    "plot_extremes",
]


def _check_table(table, columns, name, unique=False):
    missing = set(columns) - set(table.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {sorted(missing)}")
    if table[list(columns)].isna().any().any():
        raise ValueError(f"{name} has missing values in {list(columns)}.")
    if unique and table.duplicated(list(columns)).any():
        duplicates = table.loc[
            table.duplicated(list(columns), keep=False), list(columns)
        ]
        raise ValueError(
            f"{name}: nonunique identifiers {list(columns)}. "
            f"Include animal AND session when needed. Examples:\n{duplicates.head()}"
        )


def _key(row, columns):
    return tuple(row[c] for c in columns)


def _path_ok(path, key):
    if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2:
        raise ValueError(f"{key}: a trajectory must have shape (n_points >= 2, 2).")
    good = np.isfinite(path).all(axis=1)
    if not np.any(good[:-1] & good[1:]):
        raise ValueError(f"{key}: no two consecutive valid trajectory points.")


def select_extremes(
    scalars: pd.DataFrame,
    measure: str,
    n: int = 5,
    keys: Sequence[str] = ("animal", "session", "trial"),
    *,
    animal_col: str = "animal",
    expected_animals: Sequence | None = None,
) -> pd.DataFrame:
    """Pick the trials with the lowest and highest values of a measure, per animal.

    ``n`` applies to each animal and each tail. With eight animals and
    ``n=5``, 80 trials are returned, 40 Smallest and 40 Largest. Each animal
    needs at least ``2 * n`` usable values so that its two tails do not
    overlap. Missing values are left out, with a warning. Values are not
    recomputed or rescaled.

    Ties are broken by the trial keys, in ascending order for the low tail
    and descending order for the high tail. A tie at a tail boundary gives a
    warning that names the animal.

    Parameters
    ----------
    scalars : pandas.DataFrame
        Trial table, one row per trial.
    measure : str
        Column to rank, for example ``"rt"`` in seconds.
    n : int, optional
        Trials per animal in each tail. Default is 5.
    keys : sequence of str, optional
        Columns that name each trial. Default is
        ``("animal", "session", "trial")``.
    animal_col : str, optional
        Column that names the animal. Default is ``"animal"``.
    expected_animals : sequence or None, optional
        The animals that must be present, no more and no fewer. None skips
        the check.

    Returns
    -------
    pandas.DataFrame
        The selected rows, with ``extreme_group``, either ``"Smallest"`` or
        ``"Largest"``, and ``extreme_rank``, 1 for the most extreme trial of
        each animal and tail.

    Raises
    ------
    ValueError
        If an animal has too few usable values, or the animals differ from
        ``expected_animals``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> # Three animals, ten trials each. Each trial runs from the center port
    >>> # (0, 15) to the chosen port (-40, 0) or (40, 0) in 30 frames at 25 Hz,
    >>> # bowing away from the port wall by a different amount. Units are pixels.
    >>> t = np.arange(31) / 25.0
    >>> phase = t / t[-1]
    >>> scalar_rows, frame_rows, port_rows = [], [], []
    >>> for a, animal in enumerate(("R01", "R02", "R03")):
    ...     for port, (px, py) in (("center", (0, 15)), ("choice_L", (-40, 0)),
    ...                            ("choice_R", (40, 0))):
    ...         port_rows.append({"animal": animal, "session": "s1", "port": port,
    ...                           "x_px": px, "y_px": py})
    ...     for trial in range(1, 11):
    ...         choice = trial % 2
    ...         bow = 4.0 * trial + 2.0 * a
    ...         x = (1 if choice else -1) * 40.0 * phase
    ...         y = 15.0 * (1 - phase) + bow * np.sin(np.pi * phase)
    ...         scalar_rows.append({"animal": animal, "session": "s1", "trial": trial,
    ...                             "choice": choice, "rt": 0.25 + 0.03 * trial + 0.01 * a})
    ...         frame_rows += [{"animal": animal, "session": "s1", "trial": trial,
    ...                         "choice": choice, "frame": f, "time_s": t[f],
    ...                         "x": x[f], "y": y[f], "center_entry_time_s": 0.0,
    ...                         "choice_entry_time_s": t[-1]} for f in range(31)]
    >>> scalars = pd.DataFrame(scalar_rows)
    >>> continuous = pd.DataFrame(frame_rows)
    >>> ports = pd.DataFrame(port_rows)
    >>> from erpa.plotting.trajectory_analysis import select_extremes
    >>> chosen = select_extremes(scalars, "rt", n=2)
    >>> chosen.groupby("extreme_group").size().to_dict()
    {'Largest': 6, 'Smallest': 6}
    >>> chosen.loc[chosen.animal == "R01", ["trial", "rt", "extreme_group", "extreme_rank"]]
       trial    rt extreme_group  extreme_rank
    0      1  0.28      Smallest             1
    1      2  0.31      Smallest             2
    6     10  0.55       Largest             1
    7      9  0.52       Largest             2
    """
    keys = list(keys)
    if not keys or measure in keys or measure == animal_col:
        raise ValueError(
            "Provide nonempty trial keys and a scalar that is not a key or animal label."
        )
    _check_table(scalars, keys, "scalars", unique=True)
    _check_table(scalars, [animal_col], "scalars")
    if measure not in scalars:
        raise ValueError(f"Unknown scalar {measure!r}.")
    if not isinstance(n, Integral) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be a positive integer (per animal, per tail).")
    if {"extreme_group", "extreme_rank"} & set(scalars):
        raise ValueError(
            "Remove previous extreme_group/extreme_rank columns before selecting again."
        )

    animals = sorted(scalars[animal_col].unique(), key=str)
    if expected_animals is not None:
        if isinstance(expected_animals, (str, bytes)):
            raise ValueError(
                "expected_animals must be a sequence of animal identifiers, not a string."
            )
        expected_animals = list(expected_animals)
        if not expected_animals or len(set(expected_animals)) != len(expected_animals):
            raise ValueError(
                "expected_animals must be nonempty and contain no duplicates."
            )
        missing = sorted(set(expected_animals) - set(animals), key=str)
        unexpected = sorted(set(animals) - set(expected_animals), key=str)
        if missing or unexpected:
            raise ValueError(
                f"Animal coverage does not match expected_animals. "
                f"Missing: {missing}; unexpected: {unexpected}."
            )
    if not animals:
        raise ValueError("No animals found in scalars.")

    data = scalars.copy()
    data[measure] = pd.to_numeric(data[measure], errors="raise")
    values = data[measure].to_numpy(dtype=float, na_value=np.nan)
    finite = np.isfinite(values)
    if (~finite).any():
        warnings.warn(
            f"Excluded {(~finite).sum()} nonfinite {measure} values.", stacklevel=2
        )
    data = data.loc[finite]
    counts = (
        data.groupby(animal_col, observed=True).size().reindex(animals, fill_value=0)
    )
    insufficient = counts.loc[counts < 2 * n]
    if len(insufficient):
        detail = ", ".join(
            f"{animal}: {int(count)}" for animal, count in insufficient.items()
        )
        raise ValueError(
            f"Need at least {2*n} finite {measure} values PER ANIMAL for disjoint tails. "
            f"Insufficient animals (finite counts): {detail}. "
            "No animal was omitted and no trials were selected."
        )

    low_tables, high_tables = [], []
    for animal in animals:
        ordered = (
            data.loc[data[animal_col].eq(animal)]
            .sort_values([measure] + keys, kind="mergesort")
            .reset_index(drop=True)
        )
        if (
            ordered.loc[n - 1, measure] == ordered.loc[n, measure]
            or ordered.loc[len(ordered) - n - 1, measure]
            == ordered.loc[len(ordered) - n, measure]
        ):
            warnings.warn(
                f"{animal}: ties in {measure} cross a selection boundary; trial keys "
                f"break ties. Exactly {n} trials per tail are retained, not all tied trials.",
                stacklevel=2,
            )
        low = ordered.iloc[:n].copy()
        high = ordered.iloc[-n:][::-1].copy()
        low["extreme_group"], high["extreme_group"] = "Smallest", "Largest"
        low["extreme_rank"] = np.arange(1, n + 1)
        high["extreme_rank"] = np.arange(1, n + 1)
        low_tables.append(low)
        high_tables.append(high)
    return pd.concat(low_tables + high_tables, ignore_index=True)


def make_port_frames(
    ports: pd.DataFrame,
    session_cols: Sequence[str] = ("animal", "session"),
    port_spacing_cm: float | None = 4.0,
    port_diameter_cm: float = 2.54,
) -> dict:
    """Build the port-based coordinate frame of each session and chosen side.

    In the frame, the center port sits at the origin. The first axis points
    toward the chosen port. The second axis is perpendicular to it. One
    scale applies to both axes, so 1 unit is the projected distance from the
    center port to the chosen port. The frame also contains the port outlines
    for plots.

    Parameters
    ----------
    ports : pandas.DataFrame
        Long table of port positions with the ``session_cols`` columns,
        ``port``, and ``x_px`` and ``y_px`` in pixels. ``port`` is
        ``"center"``, ``"choice_L"``, or ``"choice_R"``. An optional
        ``pixel_to_cm`` column, in cm per pixel, overrides the port spacing.
    session_cols : sequence of str, optional
        Columns that name one port layout. Use ``["animal"]`` when each
        animal kept one layout across sessions. Default is
        ``("animal", "session")``.
    port_spacing_cm : float or None, optional
        Distance between adjacent ports, in cm, used to set the cm scale.
        None turns the cm scale off. Default is 4.0.
    port_diameter_cm : float, optional
        Port diameter for the outlines, in cm. Default is 2.54.

    Returns
    -------
    dict
        One frame per ``(*session values, choice)`` key, with choice 0 or 1.
        Each frame contains ``center`` in pixels, unit vectors ``axis`` and
        ``perpendicular``, ``sign``, ``scale_px``, the center-to-chosen
        distance in pixels, ``ports_xy``, the port positions in frame units,
        and ``radius``, the port radius in frame units.

    Examples
    --------
    >>> import pandas as pd
    >>> from erpa.plotting.trajectory_analysis import make_port_frames
    >>> ports = pd.DataFrame({"animal": "R01", "session": "s1",
    ...     "port": ["center", "choice_L", "choice_R"],
    ...     "x_px": [0.0, -40.0, 40.0], "y_px": [15.0, 0.0, 0.0]})
    >>> frames = make_port_frames(ports)
    >>> sorted(frames)
    [('R01', 's1', 0), ('R01', 's1', 1)]
    >>> frames[("R01", "s1", 1)]["scale_px"]               # pixels per unit
    40.0
    """
    session_cols = list(session_cols)
    if not session_cols:
        raise ValueError(
            "Specify session keys (animal alone only with one session per animal)."
        )
    _check_table(ports, session_cols + ["port", "x_px", "y_px"], "ports")
    if ports.duplicated(session_cols + ["port"]).any():
        raise ValueError(
            "Duplicate session/port rows. Retain the session key; do not pool port coordinates."
        )
    if not np.isfinite(port_diameter_cm) or port_diameter_cm <= 0:
        raise ValueError("port_diameter_cm must be positive.")
    if port_spacing_cm is not None and (
        not np.isfinite(port_spacing_cm) or port_spacing_cm <= 0
    ):
        raise ValueError("port_spacing_cm must be positive or None.")
    frames = {}
    uncalibrated = 0
    for _, table in ports.groupby(session_cols, sort=False, observed=True):
        session = _key(table.iloc[0], session_cols)
        if set(table["port"]) != {"center", "choice_L", "choice_R"}:
            raise ValueError(f"{session}: need exactly center, choice_L, choice_R.")
        p = table.set_index("port")[["x_px", "y_px"]].astype(float)
        center, left, right = [
            p.loc[label].to_numpy() for label in ("center", "choice_L", "choice_R")
        ]
        if not np.isfinite(np.vstack([center, left, right])).all():
            raise ValueError(f"{session}: nonfinite port coordinates.")
        span = np.linalg.norm(right - left)
        if span <= 0:
            raise ValueError(f"{session}: choice ports coincide.")
        axis = (right - left) / span
        perpendicular = np.array([-axis[1], axis[0]])
        d_left, d_right = (left - center) @ axis, (right - center) @ axis
        if not d_left < 0 < d_right:
            raise ValueError(
                f"{session}: center port must project between choice ports."
            )
        cm_per_px = None
        if "pixel_to_cm" in table:
            v = pd.to_numeric(table["pixel_to_cm"], errors="raise").to_numpy(
                dtype=float
            )
            if not np.isnan(v).all():
                if not (
                    np.isfinite(v).all() and (v > 0).all() and np.allclose(v, v[0])
                ):
                    raise ValueError(
                        f"{session}: pixel_to_cm must be finite, positive and constant on all 3 rows."
                    )
                cm_per_px = float(v[0])
        if cm_per_px is None and port_spacing_cm is not None:
            cm_per_px = 2 * port_spacing_cm / span
        if cm_per_px is None:
            uncalibrated += 1
        for choice, distance in ((0, -d_left), (1, d_right)):
            frame = dict(
                center=center,
                axis=axis,
                perpendicular=perpendicular,
                sign=1 if choice == 1 else -1,
                scale_px=float(distance),
            )
            chosen, unchosen = (right, left) if choice == 1 else (left, right)
            frame["ports_xy"] = task_frame_xy(
                np.vstack([center, chosen, unchosen]), frame
            )
            frame["radius"] = (
                port_diameter_cm / (2 * cm_per_px * distance)
                if cm_per_px is not None
                else np.nan
            )
            frames[session + (choice,)] = frame
    if not frames:
        raise ValueError("No port sessions found.")
    if uncalibrated:
        warnings.warn(
            f"{uncalibrated} sessions lack physical calibration: show port centers, not sized circles.",
            stacklevel=2,
        )
    return frames


def task_frame_xy(xy: np.ndarray, frame: dict) -> np.ndarray:
    """Convert raw video positions into port-frame coordinates.

    The center port moves to the origin, the chosen port lies at 1 on the
    first axis, and one scale is applied to both axes. Missing positions
    stay missing. The start of the path is not moved to the origin, and no
    smoothing or alignment is done.

    Parameters
    ----------
    xy : numpy.ndarray, shape (n_frames, 2)
        Positions in video pixels.
    frame : dict
        One frame from ``make_port_frames``.

    Returns
    -------
    numpy.ndarray, shape (n_frames, 2)
        Positions along the chosen axis and across it, in units of the
        center-to-chosen-port distance.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa.plotting.trajectory_analysis import make_port_frames, task_frame_xy
    >>> ports = pd.DataFrame({"animal": "R01", "session": "s1",
    ...     "port": ["center", "choice_L", "choice_R"],
    ...     "x_px": [0.0, -40.0, 40.0], "y_px": [15.0, 0.0, 0.0]})
    >>> frame = make_port_frames(ports)[("R01", "s1", 1)]       # right choice
    >>> task_frame_xy(np.array([[0.0, 15.0], [20.0, 10.0], [40.0, 0.0]]), frame)
    array([[ 0.   ,  0.   ],
           [ 0.5  , -0.125],
           [ 1.   , -0.375]])
    """
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("xy must have shape (n_points, 2).")
    relative = xy - frame["center"]
    return (
        np.column_stack(
            [
                frame["sign"] * (relative @ frame["axis"]),
                relative @ frame["perpendicular"],
            ]
        )
        / frame["scale_px"]
    )


def _bound(spec, row, table, time_col):
    if isinstance(spec, str):
        if spec in table:
            values = (
                pd.to_numeric(table[spec], errors="raise")
                .dropna()
                .to_numpy(dtype=float)
            )
            if (
                not len(values)
                or not np.isfinite(values).all()
                or not np.allclose(values, values[0], atol=1e-9, rtol=0)
            ):
                raise ValueError(f"{spec} must be finite and constant within a trial.")
            value = float(values[0])
            if (
                spec in row
                and pd.notna(row[spec])
                and not np.isclose(float(row[spec]), value, atol=1e-9, rtol=0)
            ):
                raise ValueError(
                    f"Scalar and continuous {spec} disagree; check time references."
                )
        elif spec in row and pd.notna(row[spec]):
            value = float(row[spec])
        else:
            raise ValueError(
                f"Missing window column {spec!r}. Set start/end explicitly in the SAME time "
                f"reference as {time_col!r}. No duration or event time is guessed."
            )
    else:
        value = float(spec)
    if not np.isfinite(value):
        raise ValueError("Window bounds must be finite.")
    return value


def take_continuous_paths(
    selected: pd.DataFrame,
    continuous: pd.DataFrame,
    port_frames: dict,
    keys: Sequence[str] = ("animal", "session", "trial"),
    session_cols: Sequence[str] = ("animal", "session"),
    xy_cols: Sequence[str] = ("x", "y"),
    time_col: str = "time_s",
    choice_col: str = "choice",
    start="center_entry_time_s",
    end="choice_entry_time_s",
    frame_col: str | None = "frame",
    max_gap_s: float | None = None,
) -> dict:
    """Cut the selected trials' paths from a frame-by-frame table, in port-frame units.

    Each trial's positions between ``start`` and ``end`` are converted with
    ``task_frame_xy``. Missing positions stay as breaks in the path. Missing
    frame numbers and long gaps in time also become breaks. Nothing is
    smoothed, filled, aligned, or resampled.

    Parameters
    ----------
    selected : pandas.DataFrame
        Trials to cut, one row per trial, named by ``keys``.
    continuous : pandas.DataFrame
        Frame-by-frame table with ``keys``, positions, times, and the chosen
        side.
    port_frames : dict
        Frames from ``make_port_frames``.
    keys : sequence of str, optional
        Columns that name each trial. Default is
        ``("animal", "session", "trial")``.
    session_cols : sequence of str, optional
        Columns that name a port layout. Default is
        ``("animal", "session")``.
    xy_cols : sequence of str, optional
        Position columns, in pixels, in the same image as the ports.
        Default is ``("x", "y")``.
    time_col : str, optional
        Time column, in seconds. Default is ``"time_s"``.
    choice_col : str, optional
        Chosen-side column, 0 or 1. Default is ``"choice"``.
    start, end : str, float, or None, optional
        Start and end of each path. A name refers to a time column. A number
        is a time in seconds. None for both keeps the whole saved window.
        Defaults are ``"center_entry_time_s"`` and ``"choice_entry_time_s"``.
    frame_col : str or None, optional
        Frame-number column, used to find dropped frames. None when the
        table has none. Default is ``"frame"``.
    max_gap_s : float or None, optional
        Longest time step that is not a break, in seconds. None uses 1.5
        times the typical frame interval of each trial.

    Returns
    -------
    dict
        One path per trial, keyed by the tuple of ``keys`` values. Each path
        has shape (n_frames, 2) in units of the center-to-chosen-port
        distance.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> # Three animals, ten trials each. Each trial runs from the center port
    >>> # (0, 15) to the chosen port (-40, 0) or (40, 0) in 30 frames at 25 Hz,
    >>> # bowing away from the port wall by a different amount. Units are pixels.
    >>> t = np.arange(31) / 25.0
    >>> phase = t / t[-1]
    >>> scalar_rows, frame_rows, port_rows = [], [], []
    >>> for a, animal in enumerate(("R01", "R02", "R03")):
    ...     for port, (px, py) in (("center", (0, 15)), ("choice_L", (-40, 0)),
    ...                            ("choice_R", (40, 0))):
    ...         port_rows.append({"animal": animal, "session": "s1", "port": port,
    ...                           "x_px": px, "y_px": py})
    ...     for trial in range(1, 11):
    ...         choice = trial % 2
    ...         bow = 4.0 * trial + 2.0 * a
    ...         x = (1 if choice else -1) * 40.0 * phase
    ...         y = 15.0 * (1 - phase) + bow * np.sin(np.pi * phase)
    ...         scalar_rows.append({"animal": animal, "session": "s1", "trial": trial,
    ...                             "choice": choice, "rt": 0.25 + 0.03 * trial + 0.01 * a})
    ...         frame_rows += [{"animal": animal, "session": "s1", "trial": trial,
    ...                         "choice": choice, "frame": f, "time_s": t[f],
    ...                         "x": x[f], "y": y[f], "center_entry_time_s": 0.0,
    ...                         "choice_entry_time_s": t[-1]} for f in range(31)]
    >>> scalars = pd.DataFrame(scalar_rows)
    >>> continuous = pd.DataFrame(frame_rows)
    >>> ports = pd.DataFrame(port_rows)
    >>> from erpa.plotting.trajectory_analysis import make_port_frames, take_continuous_paths
    >>> frames = make_port_frames(ports)
    >>> paths = take_continuous_paths(scalars, continuous, frames)
    >>> len(paths)
    30
    >>> paths[("R01", "s1", 1)][[0, -1]]            # center port, then chosen port
    array([[ 0.   ,  0.   ],
           [ 1.   , -0.375]])
    """
    keys, session_cols, xy_cols = list(keys), list(session_cols), list(xy_cols)
    if len(xy_cols) != 2 or not set(session_cols).issubset(keys):
        raise ValueError(
            "Need two position columns and session_cols must be included in keys."
        )
    _check_table(selected, keys, "selected", unique=True)
    _check_table(selected, session_cols + [choice_col], "selected")
    _check_table(continuous, keys + [time_col], "continuous")
    if not set(xy_cols).issubset(continuous):
        raise ValueError(f"Continuous data need saved position columns {xy_cols}.")
    if frame_col is not None and frame_col not in continuous:
        raise ValueError(
            f"Missing {frame_col!r}. Set frame_col=None to use timestamps for gap detection."
        )
    if (start is None) != (end is None):
        raise ValueError("Set BOTH start/end to None for the full saved window.")
    if max_gap_s is not None and (not np.isfinite(max_gap_s) or max_gap_s <= 0):
        raise ValueError("max_gap_s must be positive or None.")
    if "__selected_row" in continuous or "__selected_row" in selected:
        raise ValueError("Reserved column __selected_row already exists.")
    selector = selected[keys].copy()
    selector["__selected_row"] = np.arange(len(selector))
    chosen_rows = continuous.merge(
        selector, on=keys, how="inner", validate="many_to_one"
    )
    groups = dict(tuple(chosen_rows.groupby("__selected_row", sort=False)))
    output = {}
    for i, (_, row) in enumerate(selected.iterrows()):
        key = _key(row, keys)
        if i not in groups:
            raise ValueError(
                f"Selected trial {key} has no continuous rows. No replacement was made."
            )
        table = groups[i].copy()
        table[time_col] = pd.to_numeric(table[time_col], errors="raise")
        table = table.sort_values(time_col, kind="mergesort")
        t = table[time_col].to_numpy(dtype=float)
        if len(t) < 2 or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
            raise ValueError(
                f"{key}: need >=2 strictly increasing finite times; check duplicate merged frames."
            )
        choice = row[choice_col]
        if choice not in (0, 1):
            raise ValueError(f"{key}: choice must be 0=left or 1=right.")
        if choice_col in table and not table[choice_col].eq(choice).all():
            raise ValueError(f"{key}: scalar and continuous choices disagree.")
        frame_key = _key(row, session_cols) + (int(choice),)
        if frame_key not in port_frames:
            raise ValueError(
                f"No port geometry for {frame_key}. Check exact session identifiers."
            )
        dt = np.median(np.diff(t))
        lo, hi = (
            (t[0], t[-1])
            if start is None
            else (
                _bound(start, row, table, time_col),
                _bound(end, row, table, time_col),
            )
        )
        # Allow an event to fall between adjacent video samples, not a clipped window.
        if hi <= lo or lo < t[0] - dt - 1e-9 or hi > t[-1] + dt + 1e-9:
            raise ValueError(
                f"{key}: requested window [{lo}, {hi}] is invalid/outside saved times "
                f"[{t[0]}, {t[-1]}]. Check relative versus absolute times."
            )
        keep = (t >= lo - 1e-9) & (t <= hi + 1e-9)
        table, t = table.loc[keep], t[keep]
        xy = table[xy_cols].to_numpy(dtype=float)
        path = task_frame_xy(xy, port_frames[frame_key])
        path[~np.isfinite(path).all(axis=1)] = np.nan
        threshold = 1.5 * dt if max_gap_s is None else max_gap_s
        gaps = np.diff(t) > threshold
        if frame_col is not None:
            f = pd.to_numeric(table[frame_col], errors="raise").to_numpy(dtype=float)
            if (
                not np.isfinite(f).all()
                or not np.allclose(f, np.round(f))
                or (np.diff(f) <= 0).any()
            ):
                raise ValueError(
                    f"{key}: frame numbers must be finite, increasing integers."
                )
            gaps |= np.diff(f) > 1
        if gaps.any():
            path = np.insert(path, np.flatnonzero(gaps) + 1, np.nan, axis=0)
        _path_ok(path, key)
        output[key] = path
    return output


def _mean_port_geometry(selected, port_frames, animal_col, session_cols, choice_col):
    """Average transformed ports, with equal weight for animals rather than trials.

    Average both choice reflections within each selected geometry, then average
    geometries within an animal, then average animals. Use the union of the two tails.
    Do not average raw camera coordinates or use this reference to move paths.
    """
    _check_table(selected, session_cols + [choice_col], "selected")
    if not selected[choice_col].isin([0, 1]).all():
        raise ValueError("choice must be 0=left or 1=right.")

    animal_positions, animal_radii = [], []
    for animal in sorted(selected[animal_col].unique(), key=str):
        rows = selected.loc[selected[animal_col].eq(animal)]
        positions, radii = [], []
        for _, session_row in rows[session_cols].drop_duplicates().iterrows():
            session = _key(session_row, session_cols)
            side_positions, side_radii = [], []
            for choice in (0, 1):
                key = session + (choice,)
                if key not in port_frames:
                    raise ValueError(
                        f"Missing port geometry {key}. The average port reference "
                        "uses both choice reflections from make_port_frames."
                    )
                geometry = port_frames[key]
                xy = np.asarray(geometry["ports_xy"], dtype=float)
                radius = float(geometry["radius"])
                if xy.shape != (3, 2) or not np.isfinite(xy).all():
                    raise ValueError(
                        f"{key}: ports_xy must contain three finite 2-D centers."
                    )
                if not np.isnan(radius) and (not np.isfinite(radius) or radius <= 0):
                    raise ValueError(f"{key}: radius must be positive or NaN.")
                side_positions.append(xy)
                side_radii.append(radius)
            positions.append(np.mean(side_positions, axis=0))
            radii.append(np.mean(side_radii))
        animal_positions.append(np.mean(positions, axis=0))
        animal_radii.append(np.mean(radii))

    # A missing calibration propagates: never let only calibrated animals determine
    # the radius of a reference whose centers represent all animals.
    radius = float(np.mean(animal_radii))
    if not np.isfinite(radius):
        warnings.warn(
            "At least one contributing port geometry lacks calibration; "
            "showing mean port centers without sized circles.",
            stacklevel=2,
        )
    return {"ports_xy": np.mean(animal_positions, axis=0), "radius": radius}


def _plot_selected_groups(
    selected: pd.DataFrame,
    trajectories: dict,
    measure: str,
    keys: Sequence[str] = ("animal", "session", "trial"),
    animal_col: str = "animal",
    port_frames: dict | None = None,
    session_cols: Sequence[str] = ("animal", "session"),
    choice_col: str = "choice",
    mark_ends: bool = False,
    figsize=(7.2, 4.0),
    *,
    measure_label: str | None = None,
    show_range: bool = False,
    group_col="extreme_group",
    groups=("Smallest", "Largest"),
    title_pattern="{group} values: {measure}",
) -> dict:
    """Separate group figures centered on the trajectory data with shared limits and aspect.

    Axis limits are centered on the plotted trajectories with equal padding across
    groups, and ports are not drawn or used to set the frame. ``port_frames`` is
    accepted for backward compatibility and ignored.

    Animal colors use the revised Okabe-Ito palette in sorted animal
    order, shared across panels. Coordinates remain in projected
    center-to-chosen port-spacing units, with the chosen side on the positive
    choice axis. Shortened axis labels do not change these coordinates or units.

    mark_ends=False omits endpoint markers to reduce clutter. measure_label
    supplies a display name without renaming a data column. show_range=True
    adds the pooled range across the selected trials; it is not a common
    within-animal threshold. Returns a mapping from group labels to figures.
    """
    keys, session_cols = list(keys), list(session_cols)
    _check_table(selected, keys, "selected", unique=True)
    _check_table(selected, [animal_col, measure, group_col], "selected")
    if not len(selected) or set(selected[group_col]) != set(groups):
        raise ValueError(
            "Selected rows must contain exactly the requested nonempty groups."
        )

    all_points = []
    for _, row in selected.iterrows():
        key = _key(row, keys)
        if key not in trajectories:
            raise ValueError(f"Missing trajectory {key}; no trial is silently skipped.")
        _path_ok(trajectories[key], key)
        all_points.append(trajectories[key])

    points = np.concatenate(all_points)
    points = points[np.isfinite(points).all(axis=1)]
    lower, upper = points.min(axis=0), points.max(axis=0)
    mid = 0.5 * (lower + upper)
    half = 0.5 * (upper - lower)
    pad = 0.10 * max(float(np.max(upper - lower)), 0.25)
    lower, upper = mid - half - pad, mid + half + pad
    animals = sorted(selected[animal_col].unique(), key=str)
    display_name = measure if measure_label is None else measure_label
    figures = {}

    for group in groups:
        subset = selected.loc[selected[group_col].eq(group)]
        counts = (
            subset.groupby(animal_col, observed=True)
            .size()
            .reindex(animals, fill_value=0)
        )
        balanced = counts.nunique() == 1 and counts.iloc[0] > 0
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111)
        # The shared cycle starts with the first sorted animal.
        ax.set_prop_cycle(color=OKABE_ITO_COLORS)
        for animal in animals:
            rows = subset.loc[subset[animal_col].eq(animal)]
            paths = [trajectories[_key(row, keys)] for _, row in rows.iterrows()]
            combined = (
                np.concatenate([np.vstack([p, [np.nan, np.nan]]) for p in paths])
                if paths
                else np.empty((0, 2))
            )
            label = str(animal) if balanced else f"{animal} (n={len(paths)})"
            # Empty lines retain cycle positions even with a manually supplied,
            # unbalanced selection. All eight animals are present with n=5 selection.
            (line,) = ax.plot(
                combined[:, 0],
                combined[:, 1],
                linewidth=1.0,
                alpha=0.70,
                label=label if paths else "_nolegend_",
            )
            if mark_ends and paths:
                for which, marker in ((0, "o"), (-1, "x")):
                    endpoints = np.array([p[which] for p in paths])
                    endpoints = endpoints[np.isfinite(endpoints).all(axis=1)]
                    # Reuse the cycle-assigned animal color rather than a custom palette.
                    ax.scatter(
                        endpoints[:, 0],
                        endpoints[:, 1],
                        s=11,
                        marker=marker,
                        color=line.get_color(),
                        alpha=0.75,
                        linewidths=0.7,
                        zorder=3,
                    )

        # Reference line at the center port, where choice-axis position is 0.
        ax.axvline(0.0, color="0.5", linewidth=0.8, linestyle="--", zorder=0)
        ax.set_xlim(lower[0], upper[0])
        ax.set_ylim(upper[1], lower[1])  # Keep inverted cross-track orientation.
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Choice-axis position")
        ax.set_ylabel("Cross-track position")
        despine(ax)
        ax.tick_params(labelsize=10)
        title = title_pattern.format(group=group, measure=display_name)
        if show_range:
            vals = subset[measure]
            title += f"\nPooled range: {vals.min():.4g} to {vals.max():.4g}"
        ax.set_title(title, fontsize=12, pad=12)
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0,
            fontsize=9,
            frameon=False,
        )
        if mark_ends:
            fig.text(
                0.5,
                0.015,
                "o = displayed segment start; x = displayed segment end",
                ha="center",
                fontsize=8,
            )
        fig.tight_layout(rect=(0, 0.05 if mark_ends else 0, 1, 1))
        figures[group] = fig
    return figures


# A single notebook import exposes the analysis APIs; implementations are in
# erpa.trajectory_analysis and do not import Matplotlib or optional FDA.
from erpa.trajectory_analysis import (
    SCALAR_METRICS,
    AVAILABLE_METRICS,
    METRIC_LABELS,
    metric_catalog,
    split_segments,
    path_directions,
    segment_metrics,
    trial_metrics,
    compute_metric_table,
    append_trajectory_scalars,
    order_path_scalars,
    cliffs_delta,
    compare_groups,
    load_animal_paths,
    resample_paths,
    fit_shape_space,
    group_summary,
)


def plot_extremes(
    selected,
    trajectories,
    measure,
    keys=("animal", "session", "trial"),
    animal_col="animal",
    port_frames=None,
    session_cols=("animal", "session"),
    choice_col="choice",
    mark_ends=False,
    figsize=(7.2, 4.0),
    *,
    measure_label=None,
    show_range=False,
):
    """Plot the paths of the Smallest and Largest trials of a measure.

    Each tail gets its own figure. Both figures share axis limits, centered
    on the data, and each animal has its own color.

    Parameters
    ----------
    selected : pandas.DataFrame
        Output of ``select_extremes``.
    trajectories : dict
        Paths from ``take_continuous_paths``, keyed by trial.
    measure : str
        Name of the measure, used in the titles.
    keys : sequence of str, optional
        Columns that name each trial. Default is
        ``("animal", "session", "trial")``.
    animal_col : str, optional
        Column that names the animal. Default is ``"animal"``.
    port_frames : dict or None, optional
        Not used. Kept so older scripts still run.
    session_cols : sequence of str, optional
        Columns that name a port layout.
    choice_col : str, optional
        Chosen-side column. Default is ``"choice"``.
    mark_ends : bool, optional
        Mark the start and end of each path. Default is False.
    figsize : tuple of float, optional
        Figure size, in inches. Default is ``(7.2, 4.0)``.
    measure_label : str or None, optional
        Label of the measure in titles. None uses ``measure``.
    show_range : bool, optional
        Show the range of the measure in each title. Default is False.

    Returns
    -------
    dict of str to matplotlib.figure.Figure
        ``{"Smallest": figure, "Largest": figure}``. The figures are not
        shown or saved.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> # Three animals, ten trials each. Each trial runs from the center port
    >>> # (0, 15) to the chosen port (-40, 0) or (40, 0) in 30 frames at 25 Hz,
    >>> # bowing away from the port wall by a different amount. Units are pixels.
    >>> t = np.arange(31) / 25.0
    >>> phase = t / t[-1]
    >>> scalar_rows, frame_rows, port_rows = [], [], []
    >>> for a, animal in enumerate(("R01", "R02", "R03")):
    ...     for port, (px, py) in (("center", (0, 15)), ("choice_L", (-40, 0)),
    ...                            ("choice_R", (40, 0))):
    ...         port_rows.append({"animal": animal, "session": "s1", "port": port,
    ...                           "x_px": px, "y_px": py})
    ...     for trial in range(1, 11):
    ...         choice = trial % 2
    ...         bow = 4.0 * trial + 2.0 * a
    ...         x = (1 if choice else -1) * 40.0 * phase
    ...         y = 15.0 * (1 - phase) + bow * np.sin(np.pi * phase)
    ...         scalar_rows.append({"animal": animal, "session": "s1", "trial": trial,
    ...                             "choice": choice, "rt": 0.25 + 0.03 * trial + 0.01 * a})
    ...         frame_rows += [{"animal": animal, "session": "s1", "trial": trial,
    ...                         "choice": choice, "frame": f, "time_s": t[f],
    ...                         "x": x[f], "y": y[f], "center_entry_time_s": 0.0,
    ...                         "choice_entry_time_s": t[-1]} for f in range(31)]
    >>> scalars = pd.DataFrame(scalar_rows)
    >>> continuous = pd.DataFrame(frame_rows)
    >>> ports = pd.DataFrame(port_rows)
    >>> import matplotlib.pyplot as plt
    >>> from erpa.plotting.trajectory_analysis import (make_port_frames,
    ...     plot_extremes, select_extremes, take_continuous_paths)
    >>> paths = take_continuous_paths(scalars, continuous, make_port_frames(ports))
    >>> chosen = select_extremes(scalars, "rt", n=2)
    >>> figures = plot_extremes(chosen, paths, "rt", measure_label="Response time (s)")
    >>> sorted(figures)
    ['Largest', 'Smallest']
    >>> plt.close("all")
    """
    return _plot_selected_groups(
        selected,
        trajectories,
        measure,
        keys,
        animal_col,
        port_frames,
        session_cols,
        choice_col,
        mark_ends,
        figsize,
        measure_label=measure_label or METRIC_LABELS.get(measure),
        show_range=show_range,
    )


def assign_tertiles(
    scalars,
    measure,
    *,
    by=("animal",),
    column="tertile",
    keys=("animal", "session", "trial"),
    labels=("Lower", "Middle", "Upper"),
    ties="keep",
):
    """Label each trial as Lower, Middle, or Upper third of a measure.

    The thirds are found within each animal by default. Values and row order
    do not change. With ``ties="keep"``, the cut points are the 1/3 and 2/3
    quantiles. Equal values stay together, so group sizes can differ. With
    ``ties="rank"``, groups are nearly equal in size and ties are broken by
    the trial keys, with a warning when a tie is split. Missing values get a
    missing label.

    Parameters
    ----------
    scalars : pandas.DataFrame
        Trial table, one row per trial.
    measure : str
        Column to split, for example ``"rt"`` in seconds.
    by : sequence of str, optional
        Columns within which thirds are found. ``()`` pools all trials.
        Default is ``("animal",)``.
    column : str, optional
        Name of the new label column. Default is ``"tertile"``.
    keys : sequence of str, optional
        Columns that name each trial, used to break ties.
    labels : sequence of str, optional
        Names of the three groups. Default is
        ``("Lower", "Middle", "Upper")``.
    ties : {"keep", "rank"}, optional
        How to treat equal values. Default is ``"keep"``.

    Returns
    -------
    pandas.DataFrame
        A copy of ``scalars`` with the label column added.

    Raises
    ------
    ValueError
        If cut points coincide or a group would be empty.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> # Three animals, ten trials each. Each trial runs from the center port
    >>> # (0, 15) to the chosen port (-40, 0) or (40, 0) in 30 frames at 25 Hz,
    >>> # bowing away from the port wall by a different amount. Units are pixels.
    >>> t = np.arange(31) / 25.0
    >>> phase = t / t[-1]
    >>> scalar_rows, frame_rows, port_rows = [], [], []
    >>> for a, animal in enumerate(("R01", "R02", "R03")):
    ...     for port, (px, py) in (("center", (0, 15)), ("choice_L", (-40, 0)),
    ...                            ("choice_R", (40, 0))):
    ...         port_rows.append({"animal": animal, "session": "s1", "port": port,
    ...                           "x_px": px, "y_px": py})
    ...     for trial in range(1, 11):
    ...         choice = trial % 2
    ...         bow = 4.0 * trial + 2.0 * a
    ...         x = (1 if choice else -1) * 40.0 * phase
    ...         y = 15.0 * (1 - phase) + bow * np.sin(np.pi * phase)
    ...         scalar_rows.append({"animal": animal, "session": "s1", "trial": trial,
    ...                             "choice": choice, "rt": 0.25 + 0.03 * trial + 0.01 * a})
    ...         frame_rows += [{"animal": animal, "session": "s1", "trial": trial,
    ...                         "choice": choice, "frame": f, "time_s": t[f],
    ...                         "x": x[f], "y": y[f], "center_entry_time_s": 0.0,
    ...                         "choice_entry_time_s": t[-1]} for f in range(31)]
    >>> scalars = pd.DataFrame(scalar_rows)
    >>> continuous = pd.DataFrame(frame_rows)
    >>> ports = pd.DataFrame(port_rows)
    >>> from erpa.plotting.trajectory_analysis import assign_tertiles
    >>> labeled = assign_tertiles(scalars, "rt")
    >>> labeled.loc[labeled.animal == "R01", "tertile"].tolist()
    ['Lower', 'Lower', 'Lower', 'Lower', 'Middle', 'Middle', 'Middle', 'Upper', 'Upper', 'Upper']
    """
    by = [by] if isinstance(by, str) else list(by)
    keys, labels = list(keys), tuple(labels)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Provide distinct trial keys.")
    _check_table(scalars, keys, "scalars", unique=True)
    _check_table(scalars, by, "scalars")
    if measure not in scalars or column in scalars:
        raise ValueError("Select an existing measure and a new tertile column name.")
    if len(set(labels)) != 3 or any(pd.isna(v) for v in labels):
        raise ValueError("Provide three distinct nonmissing labels.")
    if ties not in ("keep", "rank"):
        raise ValueError("ties must be 'keep' or 'rank'.")
    values = pd.to_numeric(scalars[measure], errors="raise").to_numpy(
        float, na_value=np.nan
    )
    codes = np.full(len(scalars), -1, dtype=int)
    position_table = scalars.reset_index(drop=True)
    groups = (
        position_table.groupby(by, sort=False, observed=True, dropna=False).indices
        if by
        else {(): np.arange(len(scalars))}
    )
    cutpoints = []
    for identity, positions in groups.items():
        positions = np.asarray(positions)
        good = positions[np.isfinite(values[positions])]
        if len(good) < 3:
            raise ValueError(
                f"Group {identity!r}: fewer than three finite values for tertiles."
            )
        cuts = np.quantile(values[good], [1 / 3, 2 / 3])
        if ties == "keep":
            group_codes = np.searchsorted(cuts, values[good], side="left")
            if cuts[0] == cuts[1] or len(np.unique(group_codes)) != 3:
                raise ValueError(
                    f"Group {identity!r}: tied values prevent three nonempty tertiles; use ties='rank' explicitly if appropriate."
                )
            codes[good] = group_codes
        else:
            work = position_table.iloc[good][keys].copy()
            work["__tertile_value"] = values[good]
            ordered = work.sort_values(
                ["__tertile_value", *keys], kind="stable"
            ).index.to_numpy()
            bins = np.array_split(ordered, 3)
            for k, rows in enumerate(bins):
                codes[rows] = k
            if any(values[bins[k][-1]] == values[bins[k + 1][0]] for k in (0, 1)):
                warnings.warn(
                    f"Group {identity!r}: equal scalar values split across rank tertiles using trial keys.",
                    stacklevel=2,
                )
        cutpoints.append(
            dict(
                group=identity, q1=float(cuts[0]), q2=float(cuts[1]), n_finite=len(good)
            )
        )
    out = scalars.copy()
    out[column] = pd.Categorical.from_codes(
        codes, categories=list(labels), ordered=True
    )
    out.attrs["tertile_selection"] = dict(
        measure=measure,
        by=by,
        column=column,
        labels=list(labels),
        ties=ties,
        cutpoints=cutpoints,
    )
    return out


def select_tertiles(
    scalars,
    measure,
    *,
    tertiles=None,
    n_per_animal=None,
    animal_col="animal",
    random_state=0,
    **kwargs,
):
    """Label thirds on all trials, then keep some of them for plotting.

    The cut points always use every trial. ``tertiles`` and
    ``n_per_animal`` only choose which trials to show. Groups smaller than
    ``n_per_animal`` keep all their trials.

    Parameters
    ----------
    scalars : pandas.DataFrame
        Trial table, one row per trial.
    measure : str
        Column to split.
    tertiles : sequence of str or None, optional
        Thirds to keep, for example ``["Lower", "Upper"]``. None keeps all.
    n_per_animal : int or None, optional
        Trials to keep per animal in each third, drawn at random. None keeps
        all.
    animal_col : str, optional
        Column that names the animal. Default is ``"animal"``.
    random_state : int, optional
        Seed for the random draw. Default is 0.
    **kwargs
        Settings passed to ``assign_tertiles``.

    Returns
    -------
    pandas.DataFrame
        The kept rows, with the third in ``tertile``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> # Three animals, ten trials each. Each trial runs from the center port
    >>> # (0, 15) to the chosen port (-40, 0) or (40, 0) in 30 frames at 25 Hz,
    >>> # bowing away from the port wall by a different amount. Units are pixels.
    >>> t = np.arange(31) / 25.0
    >>> phase = t / t[-1]
    >>> scalar_rows, frame_rows, port_rows = [], [], []
    >>> for a, animal in enumerate(("R01", "R02", "R03")):
    ...     for port, (px, py) in (("center", (0, 15)), ("choice_L", (-40, 0)),
    ...                            ("choice_R", (40, 0))):
    ...         port_rows.append({"animal": animal, "session": "s1", "port": port,
    ...                           "x_px": px, "y_px": py})
    ...     for trial in range(1, 11):
    ...         choice = trial % 2
    ...         bow = 4.0 * trial + 2.0 * a
    ...         x = (1 if choice else -1) * 40.0 * phase
    ...         y = 15.0 * (1 - phase) + bow * np.sin(np.pi * phase)
    ...         scalar_rows.append({"animal": animal, "session": "s1", "trial": trial,
    ...                             "choice": choice, "rt": 0.25 + 0.03 * trial + 0.01 * a})
    ...         frame_rows += [{"animal": animal, "session": "s1", "trial": trial,
    ...                         "choice": choice, "frame": f, "time_s": t[f],
    ...                         "x": x[f], "y": y[f], "center_entry_time_s": 0.0,
    ...                         "choice_entry_time_s": t[-1]} for f in range(31)]
    >>> scalars = pd.DataFrame(scalar_rows)
    >>> continuous = pd.DataFrame(frame_rows)
    >>> ports = pd.DataFrame(port_rows)
    >>> from erpa.plotting.trajectory_analysis import select_tertiles
    >>> shown = select_tertiles(scalars, "rt", n_per_animal=2)
    >>> shown.groupby(["animal", "tertile"], observed=True).size().unique().tolist()  # 2 each
    [2]
    >>> len(shown)
    18
    """
    kwargs.setdefault("by", (animal_col,))
    table = assign_tertiles(scalars, measure, **kwargs)
    column = kwargs.get("column", "tertile")
    labels = table.attrs["tertile_selection"]["labels"]
    use = (
        labels
        if tertiles is None
        else ([tertiles] if isinstance(tertiles, str) else list(tertiles))
    )
    if not use or len(set(use)) != len(use) or set(use) - set(labels):
        raise ValueError(f"Choose distinct tertiles from {labels}.")
    out = table.loc[table[column].isin(use)].copy()
    if n_per_animal is not None:
        if (
            isinstance(n_per_animal, bool)
            or not isinstance(n_per_animal, Integral)
            or n_per_animal < 1
        ):
            raise ValueError("n_per_animal must be a positive integer or None.")
        _check_table(out, [animal_col], "scalars")
        rng = np.random.default_rng(random_state)
        pieces = []
        for _, group in out.groupby([animal_col, column], observed=True, sort=True):
            keys = list(kwargs.get("keys", ("animal", "session", "trial")))
            group = group.sort_values(keys, kind="stable")
            pick = np.sort(
                rng.choice(len(group), min(n_per_animal, len(group)), replace=False)
            )
            pieces.append(group.iloc[pick])
        out = pd.concat(pieces) if pieces else out.iloc[:0]
    out.attrs.update(table.attrs)
    return out


def plot_tertiles(
    selected,
    trajectories,
    measure,
    *,
    column="tertile",
    keys=("animal", "session", "trial"),
    animal_col="animal",
    port_frames=None,
    session_cols=("animal", "session"),
    choice_col="choice",
    mark_ends=False,
    figsize=(7.2, 4.0),
    measure_label=None,
    show_range=False,
):
    """Plot the paths of each third of a measure, one figure per third.

    All figures share axis limits, centered on the data, and each animal has
    its own color.

    Parameters
    ----------
    selected : pandas.DataFrame
        Output of ``select_tertiles``.
    trajectories : dict
        Paths from ``take_continuous_paths``, keyed by trial.
    measure : str
        Name of the measure, used in the titles.
    column : str, optional
        Column containing the third. Default is ``"tertile"``.
    keys, animal_col, port_frames, session_cols, choice_col, mark_ends, figsize, measure_label, show_range
        As in ``plot_extremes``.

    Returns
    -------
    dict of str to matplotlib.figure.Figure
        One figure per third, keyed by its label. The figures are not shown
        or saved.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> # Three animals, ten trials each. Each trial runs from the center port
    >>> # (0, 15) to the chosen port (-40, 0) or (40, 0) in 30 frames at 25 Hz,
    >>> # bowing away from the port wall by a different amount. Units are pixels.
    >>> t = np.arange(31) / 25.0
    >>> phase = t / t[-1]
    >>> scalar_rows, frame_rows, port_rows = [], [], []
    >>> for a, animal in enumerate(("R01", "R02", "R03")):
    ...     for port, (px, py) in (("center", (0, 15)), ("choice_L", (-40, 0)),
    ...                            ("choice_R", (40, 0))):
    ...         port_rows.append({"animal": animal, "session": "s1", "port": port,
    ...                           "x_px": px, "y_px": py})
    ...     for trial in range(1, 11):
    ...         choice = trial % 2
    ...         bow = 4.0 * trial + 2.0 * a
    ...         x = (1 if choice else -1) * 40.0 * phase
    ...         y = 15.0 * (1 - phase) + bow * np.sin(np.pi * phase)
    ...         scalar_rows.append({"animal": animal, "session": "s1", "trial": trial,
    ...                             "choice": choice, "rt": 0.25 + 0.03 * trial + 0.01 * a})
    ...         frame_rows += [{"animal": animal, "session": "s1", "trial": trial,
    ...                         "choice": choice, "frame": f, "time_s": t[f],
    ...                         "x": x[f], "y": y[f], "center_entry_time_s": 0.0,
    ...                         "choice_entry_time_s": t[-1]} for f in range(31)]
    >>> scalars = pd.DataFrame(scalar_rows)
    >>> continuous = pd.DataFrame(frame_rows)
    >>> ports = pd.DataFrame(port_rows)
    >>> import matplotlib.pyplot as plt
    >>> from erpa.plotting.trajectory_analysis import (make_port_frames,
    ...     plot_tertiles, select_tertiles, take_continuous_paths)
    >>> paths = take_continuous_paths(scalars, continuous, make_port_frames(ports))
    >>> shown = select_tertiles(scalars, "rt", n_per_animal=2)
    >>> figures = plot_tertiles(shown, paths, "rt")
    >>> list(figures)
    ['Lower', 'Middle', 'Upper']
    >>> plt.close("all")
    """
    if column not in selected:
        raise ValueError(
            f"Missing {column!r}; call assign_tertiles/select_tertiles first."
        )
    values = selected[column]
    if isinstance(values.dtype, pd.CategoricalDtype):
        groups = [x for x in values.cat.categories if values.eq(x).any()]
    else:
        groups = list(pd.unique(values.dropna()))
    return _plot_selected_groups(
        selected,
        trajectories,
        measure,
        keys,
        animal_col,
        port_frames,
        session_cols,
        choice_col,
        mark_ends,
        figsize,
        measure_label=measure_label or METRIC_LABELS.get(measure),
        show_range=show_range,
        group_col=column,
        groups=groups,
        title_pattern="{group} tertile: {measure}",
    )


def _shape_plot_inputs(paths, labels, max_per_group):
    paths = np.asarray(paths, float)
    labels = pd.Series(np.asarray(labels))
    if (
        paths.ndim != 3
        or paths.shape[2] != 2
        or paths.shape[1] < 2
        or len(paths) != len(labels)
        or not np.isfinite(paths).all()
    ):
        raise ValueError(
            "Provide finite (trials, points, 2) paths and one positional label per trial."
        )
    if (
        not isinstance(max_per_group, Integral)
        or isinstance(max_per_group, bool)
        or max_per_group < 1
    ):
        raise ValueError("max_per_group must be a positive integer.")
    groups = sorted(labels.dropna().unique(), key=str)
    if not groups:
        raise ValueError("No labeled paths to plot.")
    return paths, labels, groups


def plot_paths_by_group(
    paths,
    labels,
    *,
    max_per_group=20,
    random_state=0,
    title="",
    start_relative=False,
    axis_labels=("Choice-axis position", "Cross-track position"),
):
    """Plot individual paths and the mean path of each group, one panel per group.

    Paths should be resampled at equal distance steps, for example with
    ``resample_paths``. ``max_per_group`` limits only the paths drawn. The
    mean uses every path in the group.

    Parameters
    ----------
    paths : array_like, shape (n_trials, n_points, 2)
        Paths, with progress along the choice axis first.
    labels : sequence
        One group label per path.
    max_per_group : int, optional
        Most individual paths drawn per group. Default is 20.
    random_state : int, optional
        Seed for choosing which paths to draw. Default is 0.
    title : str, optional
        Figure title. Default is no title.
    start_relative : bool, optional
        Move every path to start at the origin. Default is False.
    axis_labels : tuple of str, optional
        Axis labels. Default is
        ``("Choice-axis position", "Cross-track position")``.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, not shown or saved.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> # Three animals, ten trials each. Each trial runs from the center port
    >>> # (0, 15) to the chosen port (-40, 0) or (40, 0) in 30 frames at 25 Hz,
    >>> # bowing away from the port wall by a different amount. Units are pixels.
    >>> t = np.arange(31) / 25.0
    >>> phase = t / t[-1]
    >>> scalar_rows, frame_rows, port_rows = [], [], []
    >>> for a, animal in enumerate(("R01", "R02", "R03")):
    ...     for port, (px, py) in (("center", (0, 15)), ("choice_L", (-40, 0)),
    ...                            ("choice_R", (40, 0))):
    ...         port_rows.append({"animal": animal, "session": "s1", "port": port,
    ...                           "x_px": px, "y_px": py})
    ...     for trial in range(1, 11):
    ...         choice = trial % 2
    ...         bow = 4.0 * trial + 2.0 * a
    ...         x = (1 if choice else -1) * 40.0 * phase
    ...         y = 15.0 * (1 - phase) + bow * np.sin(np.pi * phase)
    ...         scalar_rows.append({"animal": animal, "session": "s1", "trial": trial,
    ...                             "choice": choice, "rt": 0.25 + 0.03 * trial + 0.01 * a})
    ...         frame_rows += [{"animal": animal, "session": "s1", "trial": trial,
    ...                         "choice": choice, "frame": f, "time_s": t[f],
    ...                         "x": x[f], "y": y[f], "center_entry_time_s": 0.0,
    ...                         "choice_entry_time_s": t[-1]} for f in range(31)]
    >>> scalars = pd.DataFrame(scalar_rows)
    >>> continuous = pd.DataFrame(frame_rows)
    >>> ports = pd.DataFrame(port_rows)
    >>> import matplotlib.pyplot as plt
    >>> from erpa.plotting.trajectory_analysis import (assign_tertiles,
    ...     make_port_frames, plot_paths_by_group, take_continuous_paths)
    >>> from erpa.trajectory_analysis import resample_paths
    >>> paths = take_continuous_paths(scalars, continuous, make_port_frames(ports))
    >>> even = resample_paths(list(paths.values()), n_points=30)
    >>> groups = assign_tertiles(scalars, "rt")["tertile"]
    >>> fig = plot_paths_by_group(even, groups, title="Paths by response-time third")
    >>> len(fig.axes)
    3
    >>> plt.close(fig)
    """
    paths, labels, groups = _shape_plot_inputs(paths, labels, max_per_group)
    if start_relative:
        paths = paths - paths[:, [0], :]
    rng = np.random.default_rng(random_state)
    low, high = paths.reshape(-1, 2).min(axis=0), paths.reshape(-1, 2).max(axis=0)
    span = max(float((high - low).max()), 0.1)
    mid = (high + low) / 2
    fig, axes = plt.subplots(
        1, len(groups), figsize=(5 * len(groups), 5), squeeze=False
    )
    for ax, group in zip(axes[0], groups):
        ax.set_prop_cycle(color=OKABE_ITO_COLORS)
        indices = np.flatnonzero(labels.eq(group).to_numpy())
        for i in rng.choice(indices, min(max_per_group, len(indices)), replace=False):
            ax.plot(paths[i, :, 0], paths[i, :, 1], alpha=0.25, linewidth=0.8)
        mean_path = paths[indices].mean(axis=0)
        ax.plot(
            mean_path[:, 0], mean_path[:, 1], linewidth=2.5, color=OKABE_ITO["silver"]
        )
        if start_relative:
            ax.plot(0, 0, "+", markersize=10, color=OKABE_ITO["silver"])
            ax.plot(*mean_path[-1], "o", markersize=5, color=OKABE_ITO["silver"])
        ax.set(
            title=f"{group} (n={len(indices)})",
            xlabel=axis_labels[0],
            ylabel=axis_labels[1],
            xlim=(mid[0] - 0.55 * span, mid[0] + 0.55 * span),
            ylim=(mid[1] - 0.55 * span, mid[1] + 0.55 * span),
        )
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_geometric_paths_by_group(paths, labels, **kwargs):
    """Plot each group's paths moved to a common start, keeping their true shape.

    This is ``plot_paths_by_group`` with ``start_relative=True``. Every path
    starts at the origin, and the x and y scales stay equal.

    Parameters
    ----------
    paths : array_like, shape (n_trials, n_points, 2)
        Paths, with progress along the choice axis first.
    labels : sequence
        One group label per path.
    **kwargs
        Other settings of ``plot_paths_by_group``.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, not shown or saved.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> from erpa.plotting.trajectory_analysis import plot_geometric_paths_by_group
    >>> x = np.linspace(0.0, 1.0, 30)
    >>> paths = np.stack([np.c_[x, 0.4 - bow * np.sin(np.pi * x)]
    ...                   for bow in (0.05, 0.10, 0.30, 0.35)])   # port spacings
    >>> fig = plot_geometric_paths_by_group(paths, ["Direct", "Direct", "Arc", "Arc"])
    >>> len(fig.axes)
    2
    >>> plt.close(fig)
    """
    kwargs.setdefault(
        "axis_labels", ("Choice-axis displacement", "Cross-track displacement")
    )
    return plot_paths_by_group(paths, labels, start_relative=True, **kwargs)

__all__ += [
    "SCALAR_METRICS",
    "AVAILABLE_METRICS",
    "METRIC_LABELS",
    "metric_catalog",
    "split_segments",
    "path_directions",
    "segment_metrics",
    "trial_metrics",
    "compute_metric_table",
    "append_trajectory_scalars",
    "order_path_scalars",
    "cliffs_delta",
    "compare_groups",
    "load_animal_paths",
    "resample_paths",
    "fit_shape_space",
    "group_summary",
    "assign_tertiles",
    "select_tertiles",
    "plot_tertiles",
    "plot_paths_by_group",
    "plot_geometric_paths_by_group",
    "demo",
]


# ---------------------------------------------------------------------------


# Demonstration: run demo() in a notebook; no input files or output writes.
# For real data, substitute your merged scalar/continuous tables and port table.
# ---------------------------------------------------------------------------
def demo(*, run_optional=False):
    """Run the trajectory-analysis workflow on built-in synthetic paths.

    Three synthetic animals with nine trials each are processed end to end.
    Path-shape measures are computed and added to the trial table. Extreme
    trials and thirds of response time are then selected and plotted. With
    ``run_optional=True``, elastic shape analysis is also run, which needs
    the optional ``fdasrsf`` package. Figures are returned, never shown or
    saved.

    Parameters
    ----------
    run_optional : bool, optional
        Also run the shape analysis. Default is False.

    Returns
    -------
    dict
        ``scalars``: the trial table with path measures added. ``metrics``:
        the path measures. ``qc``: their quality table. ``paths``: the paths
        in port-frame units. ``extremes`` and ``tertiles``: the figures.
        With ``run_optional``, also ``shape_scores`` and ``shape_figure``.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from erpa.plotting.trajectory_analysis import demo
    >>> example = demo()
    >>> sorted(example)
    ['extremes', 'metrics', 'paths', 'qc', 'scalars', 'tertiles']
    >>> example["metrics"].shape[0]                    # one row per trial
    27
    >>> plt.close("all")
    """
    scalar_rows, continuous_rows, port_rows = [], [], []
    t = np.arange(31) / 25.0
    phase = t / t[-1]
    for r, animal in enumerate(("Example01", "Example02", "Example03")):
        for port, xy in (
            ("center", (0, 15)),
            ("choice_L", (-40, 0)),
            ("choice_R", (40, 0)),
        ):
            port_rows.append(
                dict(animal=animal, session="demo", port=port, x_px=xy[0], y_px=xy[1])
            )
        for trial in range(1, 10):
            choice = trial % 2
            bend = (trial + 0.3 * r) / 18
            x = (1 if choice else -1) * 40 * phase
            y = 15 * (1 - phase) + 40 * bend * np.sin(np.pi * phase) * (
                1 + 0.2 * np.sin(4 * np.pi * phase)
            )
            scalar_rows.append(
                dict(
                    animal=animal,
                    session="demo",
                    trial=trial,
                    choice=choice,
                    rt=0.25 + 0.03 * trial + 0.01 * r,
                    path_len=float(
                        np.linalg.norm(np.diff(np.c_[x, y], axis=0), axis=1).sum() / 40
                    ),
                    tortuosity=float(
                        np.linalg.norm(np.diff(np.c_[x, y], axis=0), axis=1).sum()
                        / np.hypot(40, 15)
                    ),
                )
            )
            for frame in range(len(t)):
                continuous_rows.append(
                    dict(
                        animal=animal,
                        session="demo",
                        trial=trial,
                        choice=choice,
                        frame=frame,
                        time_s=t[frame],
                        x=x[frame],
                        y=y[frame],
                        center_entry_time_s=0.0,
                        choice_entry_time_s=t[-1],
                    )
                )
    scalars, continuous, ports = map(
        pd.DataFrame, (scalar_rows, continuous_rows, port_rows)
    )
    frames = make_port_frames(ports)
    paths = take_continuous_paths(scalars, continuous, frames)
    features, qc = compute_metric_table(scalars, paths, fps=25.0, return_qc=True)
    augmented = append_trajectory_scalars(scalars, features)
    selected = select_extremes(augmented, "rt", n=2)
    extremes = plot_extremes(selected, paths, "rt")
    tertile_rows = select_tertiles(augmented, "rt")
    tertiles = plot_tertiles(tertile_rows, paths, "rt")
    result = dict(
        scalars=augmented,
        metrics=features,
        qc=qc,
        paths=paths,
        extremes=extremes,
        tertiles=tertiles,
    )
    if run_optional:
        shape_paths = resample_paths(list(paths.values()), n_points=30)
        result["shape_scores"] = fit_shape_space(shape_paths, n_components=2)
        result["shape_figure"] = plot_paths_by_group(
            shape_paths,
            tertile_rows.sort_index()["tertile"],
            title="Synthetic shape groups",
        )
    return result


if __name__ == "__main__":
    demo()
    plt.show()

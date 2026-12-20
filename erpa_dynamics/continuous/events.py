"""Sampling continuous ERPA Dynamics measures at task or derived event times."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from erpa.core.angular_frames import wrap

from ..schema import wrapped_angle_measures


DEFAULT_EVENT_COLUMNS: dict[str, str] = {
    "center_entry": "center_entry_time_s",
    "center_exit": "center_exit_time_s",
    "choice_entry": "choice_entry_time_s",
    "dev": "t_dev",
    "peak_lin_vel": "t_peak_lin_vel",
    "commit": "t_commit",
}


def _trial_groups(table: pd.DataFrame, group_cols: list[str]):
    grouper = group_cols[0] if len(group_cols) == 1 else group_cols
    for key, frame in table.groupby(grouper, sort=False):
        yield (key,) if len(group_cols) == 1 else tuple(key), frame


def _trial_level_event_table(
    continuous: pd.DataFrame,
    events: Mapping[str, str],
    group_cols: list[str],
) -> pd.DataFrame:
    columns = list(dict.fromkeys(events.values()))
    missing = [column for column in columns if column not in continuous.columns]
    if missing:
        raise KeyError(
            "Event columns are not present in continuous and no event_table was "
            f"supplied: {missing}"
        )
    rows = []
    for trial_key, frame in _trial_groups(continuous, group_cols):
        row: dict[str, object] = dict(zip(group_cols, trial_key))
        for column in columns:
            values = pd.to_numeric(frame[column], errors="coerce").dropna().unique()
            if len(values) > 1:
                raise ValueError(
                    f"Event column {column!r} has multiple values within trial {trial_key!r}."
                )
            row[column] = float(values[0]) if len(values) else np.nan
        rows.append(row)
    return pd.DataFrame(rows, columns=group_cols + columns)


def sample_continuous_at_events(
    continuous: pd.DataFrame,
    measures: Sequence[str],
    *,
    trial_col: str = "idx",
    group_cols: Sequence[str] | None = None,
    time_col: str = "time_s",
    events: Mapping[str, str] | None = None,
    event_table: pd.DataFrame | None = None,
    invalid_event_values: Mapping[str, Sequence[float]] | None = None,
    method: str = "linear",
    max_gap_s: float | None = None,
    wide: bool = True,
) -> pd.DataFrame:
    """Read frame-by-frame measures at the time of each trial event.

    For each trial and event, the value of each measure is read at the
    event time. Event times must be on the same clock as ``time_col``. A
    frame that falls exactly on the event is always used, even when its
    value is missing. Times match within 1e-10 seconds. An event can be
    marked absent with a placeholder value. By default ``t_dev == 0``
    means no deviation was found.

    Parameters
    ----------
    continuous : pandas.DataFrame
        Frame-by-frame table, one row per frame.
    measures : sequence of str
        Columns to read.
    trial_col : str, optional
        Column that names each trial, used when ``group_cols`` is not given.
        Default is ``"idx"``.
    group_cols : sequence of str or None, optional
        Columns that together name each trial, such as
        ``["animal_id", "session_id", "trial"]``. Use several columns when
        trial numbers repeat across animals or sessions.
    time_col : str, optional
        Time column, in seconds. Default is ``"time_s"``.
    events : dict of str to str or None, optional
        Output event names mapped to event-time columns. None uses center
        entry, center exit, choice entry, ``t_dev``, ``t_peak_lin_vel``, and
        ``t_commit``.
    event_table : pandas.DataFrame or None, optional
        Table with one row per trial that contains the event times. None reads
        them from ``continuous``.
    invalid_event_values : dict or None, optional
        Event names mapped to placeholder values that mean the event did not
        happen. Default is ``{"dev": (0.0,)}``.
    method : {"linear", "nearest", "exact"}, optional
        ``"exact"`` uses only a frame at the event. ``"nearest"`` uses the
        closest frame, the earlier one in a tie, even if its value is
        missing. ``"linear"`` interpolates between the two frames around the
        event when both values exist. It never fills across a missing value
        and never extends past the data. Angles take the shorter way around
        the circle. Default is ``"linear"``.
    max_gap_s : float or None, optional
        Farthest allowed distance from the event to the frame used, in
        seconds. For ``"linear"`` it applies to both frames. None sets no
        limit.
    wide : bool, optional
        True returns one row per trial. False returns one row per trial,
        event, and measure. Default is True.

    Returns
    -------
    pandas.DataFrame
        In wide form, columns are named ``<measure>__<event>``. The long
        form also reports whether each event time is valid, the time of the
        nearest frame, and its distance from the event.

    Raises
    ------
    ValueError
        If a setting is invalid, a trial key is missing or repeated, or two
        frames of one trial share a time.
    KeyError
        If a needed column is missing.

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
    >>> from erpa_dynamics.continuous.events import sample_continuous_at_events
    >>> from erpa_dynamics.continuous.measures import build_continuous_measure_table
    >>> table = build_continuous_measure_table(trials, ports)
    >>> at_events = sample_continuous_at_events(table, ["lin_speed"],
    ...     events={"exit": "center_exit_time_s", "choice": "choice_entry_time_s"})
    >>> at_events.head(3).round(2)                          # cm/s
       idx  lin_speed__exit  lin_speed__choice
    0    0             0.52               4.03
    1    1             0.49               3.73
    2    2             0.30               5.90
    """
    measures = list(dict.fromkeys(str(m) for m in measures))
    if not measures:
        raise ValueError("At least one measure must be requested.")
    if method not in {"linear", "nearest", "exact"}:
        raise ValueError("method must be 'linear', 'nearest', or 'exact'.")
    if max_gap_s is not None:
        max_gap_s = float(max_gap_s)
        if not np.isfinite(max_gap_s) or max_gap_s < 0:
            raise ValueError("max_gap_s must be finite and non-negative.")
    if isinstance(group_cols, str):
        raise ValueError("group_cols must be a sequence of column names, not a string.")
    keys = [trial_col] if group_cols is None else list(group_cols)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("group_cols must contain distinct trial-key columns.")

    events = dict(DEFAULT_EVENT_COLUMNS if events is None else events)
    if not events:
        raise ValueError("At least one event must be requested.")
    invalid = {"dev": (0.0,)}
    if invalid_event_values is not None:
        invalid.update({str(k): tuple(v) for k, v in invalid_event_values.items()})

    required = {*keys, time_col, *measures}
    missing = sorted(required.difference(continuous.columns))
    if missing:
        raise KeyError(f"continuous is missing required columns: {missing}")
    if continuous[keys].isna().any().any():
        raise ValueError("continuous trial-key columns must not contain missing values.")

    if event_table is None:
        event_table = _trial_level_event_table(continuous, events, keys)
    else:
        event_table = event_table.copy()
        missing = sorted({*keys, *events.values()}.difference(event_table.columns))
        if missing:
            raise KeyError(f"event_table is missing required columns: {missing}")
    if event_table[keys].isna().any().any():
        raise ValueError("event_table trial-key columns must not contain missing values.")
    if event_table.duplicated(keys).any():
        raise ValueError("event_table must contain one row per trial key.")

    event_lookup = {
        tuple(row[key] for key in keys): row
        for row in event_table.to_dict("records")
    }
    angular_measures = set(wrapped_angle_measures())
    rows: list[dict[str, object]] = []

    for trial_key, frame in _trial_groups(continuous, keys):
        if trial_key not in event_lookup:
            continue
        t_all = pd.to_numeric(frame[time_col], errors="coerce").to_numpy(float)
        retained = np.flatnonzero(np.isfinite(t_all))
        retained = retained[np.argsort(t_all[retained], kind="stable")]
        t = t_all[retained]
        if t.size > 1 and np.any(np.diff(t) == 0):
            raise ValueError(
                f"Duplicate sample times within trial {trial_key!r}; "
                "check group_cols and the input rows."
            )
        signals = {
            measure: pd.to_numeric(frame[measure], errors="coerce").to_numpy(float)[retained]
            for measure in measures
        }
        trial_events = event_lookup[trial_key]
        identifiers = dict(zip(keys, trial_key))

        for event_name, event_col in events.items():
            raw_time = pd.to_numeric(pd.Series([trial_events[event_col]]), errors="coerce").iloc[0]
            event_time = float(raw_time) if np.isfinite(raw_time) else np.nan
            sentinels = tuple(float(v) for v in invalid.get(event_name, ()))
            event_valid = np.isfinite(event_time) and not any(
                np.isclose(event_time, sentinel, rtol=0, atol=1e-10)
                for sentinel in sentinels
            )
            nearest_time = nearest_offset = np.nan
            nearest_idx = None
            exact = False
            within_gap = False
            left = right = None
            if event_valid and t.size:
                nearest_idx = int(np.argmin(np.abs(t - event_time)))
                nearest_time = float(t[nearest_idx])
                nearest_offset = nearest_time - event_time
                exact = bool(np.isclose(nearest_offset, 0, rtol=0, atol=1e-10))
                within_gap = max_gap_s is None or abs(nearest_offset) <= max_gap_s
                if not exact and method == "linear":
                    right = int(np.searchsorted(t, event_time))
                    left = right - 1
                    if left < 0 or right >= t.size:
                        left = right = None
                    elif max_gap_s is not None:
                        within_gap = (
                            event_time - t[left] <= max_gap_s
                            and t[right] - event_time <= max_gap_s
                        )

            for measure, y in signals.items():
                value = np.nan
                if nearest_idx is not None and (exact or within_gap):
                    if exact or method == "nearest":
                        # Never replace an undefined direction with another frame.
                        value = float(y[nearest_idx]) if np.isfinite(y[nearest_idx]) else np.nan
                    elif method == "linear" and left is not None:
                        if np.isfinite(y[left]) and np.isfinite(y[right]):
                            fraction = (event_time - t[left]) / (t[right] - t[left])
                            if measure in angular_measures:
                                delta = float(wrap(y[right] - y[left]))
                                if not np.isclose(abs(delta), np.pi, rtol=0, atol=1e-12):
                                    value = float(wrap(y[left] + fraction * delta))
                            else:
                                value = float(y[left] + fraction * (y[right] - y[left]))
                rows.append(
                    {
                        **identifiers,
                        "event": event_name,
                        "event_time_s": event_time,
                        "event_valid": bool(event_valid),
                        "measure": measure,
                        "value": value,
                        "nearest_sample_time_s": nearest_time,
                        "nearest_sample_offset_s": nearest_offset,
                    }
                )

    columns = keys + [
        "event", "event_time_s", "event_valid", "measure", "value",
        "nearest_sample_time_s", "nearest_sample_offset_s",
    ]
    result = pd.DataFrame(rows, columns=columns)
    if not wide:
        return result
    if result.empty:
        return pd.DataFrame(columns=keys)
    values = result.pivot(index=keys, columns=["measure", "event"], values="value")
    values.columns = [f"{measure}__{event}" for measure, event in values.columns]
    return values.reset_index()

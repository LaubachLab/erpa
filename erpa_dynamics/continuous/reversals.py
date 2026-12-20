"""Gap-aware reversal traces and per-trial summaries."""

from __future__ import annotations

from dataclasses import asdict
import numpy as np
import pandas as pd

from erpa._identity import IDENTITY_COLUMNS
from ..reversal_spec import (
    DEFAULT_SCALAR_REVERSAL_FAMILIES,
    ReversalConfig,
    REVERSAL_ALGORITHM,
    REVERSAL_MEASURES as REVERSAL_MEASURES,
    select_reversal_measures,
)


def signed_reversals(
    time, values, floor, *, start, end, speed=None, config=None, label
):
    """Count the sign reversals of one signal within the decision window.

    One method serves every kind of reversal. A sample inside the dead band,
    where the size of the value is at most ``floor``, cannot set or confirm
    a direction. The first sign outside the band sets the direction and is
    not a reversal. A later sign change outside the band is a reversal once
    confirmed by ``config.min_run_samples`` samples. It is placed at the
    confirming sample, never earlier. Missing values, slow samples when
    ``speed`` is given, and time gaps reset the direction. They never create
    a reversal.

    Counting starts at the first usable sample at or after ``start`` and
    includes ``end``. After ``end`` the count is held. When the window is
    not fully covered, the validated count is missing. The observed count is
    kept separately as a lower bound.

    Parameters
    ----------
    time : array_like
        Frame times, in seconds, strictly increasing.
    values : array_like
        The signed signal, one value per frame.
    floor : float
        Half-width of the dead band, in the units of ``values``.
    start, end : float
        Start and end of the decision window, in seconds. Usually center
        entry and choice entry.
    speed : array_like or None, optional
        Centroid speed in pixels per second. Samples slower than
        ``config.min_path_speed_px_s`` count as missing. Default is None.
    config : ReversalConfig or None, optional
        Timing and coverage settings. None uses the defaults.
    label : str
        Start of every key in the returned summary, for example
        ``"decision_head_yaw"``.

    Returns
    -------
    out : numpy.ndarray
        Running count of reversals at each frame. NaN where the signal is
        unusable.
    events : numpy.ndarray
        1.0 at a confirmed reversal, 0.0 elsewhere, NaN where ``out`` is NaN.
    qc : dict
        ``<label>_reversal_count``, the validated count, missing when the
        checks fail. ``<label>_reversals_observed``, a lower bound that
        ignores the checks. ``<label>_counts_valid``,
        ``<label>_valid_fraction``, ``<label>_count_qc_reason``,
        ``<label>_decision_duration_s`` in seconds, and
        ``<label>_n_decision_frames``.

    Examples
    --------
    A head-turning rate that swings left, right, and left again over 0.8 s.

    >>> import numpy as np
    >>> from erpa_dynamics.continuous.reversals import signed_reversals
    >>> time = np.arange(21) / 25.0                          # seconds
    >>> yaw_rate = 2.0 * np.sin(2 * np.pi * 1.6 * time)      # radians per second
    >>> count, events, qc = signed_reversals(time, yaw_rate, 0.1, start=0.0,
    ...                                      end=0.8, label="decision_head_yaw")
    >>> qc["decision_head_yaw_reversal_count"]
    2
    >>> np.flatnonzero(events == 1).tolist()                 # frames of reversals
    [8, 16]
    """
    cfg = config or ReversalConfig()
    t, v = np.asarray(time, float), np.asarray(values, float)
    if t.ndim != 1 or v.shape != t.shape or not len(t):
        raise ValueError("time and values must be nonempty equal-length 1D arrays.")
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Timestamps must be finite and strictly increasing.")
    if not np.isfinite([start, end]).all() or end <= start:
        raise ValueError("Require finite center entry < choice entry.")
    if not np.isfinite(floor) or floor < 0:
        raise ValueError("floor must be finite and nonnegative.")
    dt = float(np.median(np.diff(t))) if len(t) > 1 else np.nan
    finite_value = np.isfinite(v)
    good = finite_value.copy()
    speed_excluded = np.zeros(len(t), dtype=bool)
    if speed is not None:
        speed = np.asarray(speed, float)
        if speed.shape != t.shape:
            raise ValueError("speed shape differs from time.")
        speed_good = np.isfinite(speed) & (speed >= cfg.min_path_speed_px_s)
        speed_excluded = finite_value & ~speed_good
        good &= speed_good
    window = (t >= start - 1e-12) & (t <= end + 1e-12)
    indices = np.flatnonzero(window)
    out = np.zeros(len(t), float)
    events = np.zeros(len(t), float)
    count = previous = candidate = run = 0
    for j in indices:
        if (
            j > 0
            and window[j - 1]
            and t[j] - t[j - 1] > cfg.max_gap_frames * dt + 1e-12
        ):
            previous = candidate = run = 0
        if not good[j]:
            previous = candidate = run = 0
            out[j] = events[j] = np.nan
            continue
        value = v[j]
        if value == 0 or abs(value) <= floor:
            candidate = run = 0
        else:
            direction = 1 if value > 0 else -1
            if direction == previous:
                candidate = run = 0
            else:
                run = run + 1 if candidate == direction else 1
                candidate = direction
                if run >= cfg.min_run_samples:
                    if previous:
                        count += 1
                        events[j] = 1
                    previous = direction
                    candidate = run = 0
        out[j] = count
    out[t > end + 1e-12] = count
    fraction = float(good[indices].mean()) if len(indices) else 0.0
    reasons = []
    if len(indices) < 2:
        reasons.append("fewer than two decision samples")
    if len(indices) and np.isfinite(dt):
        tw = t[indices]
        if tw[0] - start > cfg.endpoint_tolerance_frames * dt + 1e-12:
            reasons.append("missing decision start")
        if end - tw[-1] > cfg.endpoint_tolerance_frames * dt + 1e-12:
            reasons.append("missing decision end")
        if np.any(np.diff(tw) > cfg.max_gap_frames * dt + 1e-12):
            reasons.append("internal frame gap")
    if fraction < cfg.min_valid_fraction or not good[indices].any():
        reasons.append("insufficient valid coverage")
    if len(indices) and (not good[indices[0]] or not good[indices[-1]]):
        reasons.append("invalid value at window endpoint")
    valid = not reasons
    observed = count if len(indices) and good[indices].any() else np.nan
    return (
        out,
        events,
        {
            f"{label}_reversal_count": count if valid else np.nan,
            f"{label}_reversals_observed": observed,
            f"{label}_counts_valid": bool(valid),
            f"{label}_valid_fraction": fraction,
            f"{label}_missing_fraction": (
                float((~finite_value[indices]).mean()) if len(indices) else np.nan
            ),
            f"{label}_speed_excluded_fraction": (
                float(speed_excluded[indices].mean()) if len(indices) else np.nan
            ),
            f"{label}_count_qc_reason": "; ".join(reasons),
            f"{label}_decision_duration_s": float(end - start),
            f"{label}_n_decision_frames": len(indices),
        },
    )


def curvature_reversals(time, curvature, *, start, end, speed=None, config=None):
    """Count sign reversals of path curvature within the decision window.

    A shortcut for ``signed_reversals`` with the curvature dead band from
    ``config`` and the label ``"decision_path_curvature"``.

    Parameters
    ----------
    time : array_like
        Frame times, in seconds.
    curvature : array_like
        Signed path curvature, in radians per pixel.
    start, end : float
        Start and end of the decision window, in seconds.
    speed : array_like or None, optional
        Centroid speed in pixels per second. Slow samples count as missing.
    config : ReversalConfig or None, optional
        Settings. None uses the defaults, with a dead band of 0.001 radians
        per pixel.

    Returns
    -------
    out, events, qc
        As in ``signed_reversals``.

    Examples
    --------
    A path that bends one way and then the other.

    >>> import numpy as np
    >>> from erpa_dynamics.continuous.reversals import curvature_reversals
    >>> time = np.arange(21) / 25.0                          # seconds
    >>> curvature = np.where(time < 0.4, 0.01, -0.01)        # radians per pixel
    >>> count, events, qc = curvature_reversals(time, curvature, start=0.0, end=0.8)
    >>> qc["decision_path_curvature_reversal_count"]
    1
    """
    cfg = config or ReversalConfig()
    return signed_reversals(
        time,
        curvature,
        cfg.curvature_floor_rad_px,
        start=start,
        end=end,
        speed=speed,
        config=cfg,
        label="decision_path_curvature",
    )


def _constant(frame, column):
    if column not in frame:
        raise KeyError(
            f"Missing {column}; event times are never inferred from padding."
        )
    x = pd.to_numeric(frame[column], errors="raise").to_numpy(float)
    if (
        not len(x)
        or not np.isfinite(x).all()
        or not np.allclose(x, x[0], atol=1e-8, rtol=0)
    ):
        raise ValueError(f"{column} must be finite and constant within each trial.")
    return float(x[0])


def reversal_traces(frame, *, config=None, families=None):
    """Count every kind of reversal in one trial's frame-by-frame table.

    Frame times must be unique and increasing. The decision window always
    runs from ``center_entry_time_s`` to ``choice_entry_time_s``, wherever
    time zero lies. Kinds that need a speed threshold use the centroid speed
    in pixels per second.

    Parameters
    ----------
    frame : pandas.DataFrame
        One trial's rows of a frame-by-frame table.
    config : ReversalConfig or None, optional
        Reversal settings. None uses the defaults.
    families : sequence of str or None, optional
        Kinds of reversal to count, by short name. None counts all eight.

    Returns
    -------
    columns : pandas.DataFrame
        New columns, one running count and one event marker per kind, with
        the same index as ``frame``.
    summary : dict
        Validated counts and checks for each kind, as in
        ``signed_reversals``.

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
    >>> from erpa_dynamics.continuous.reversals import reversal_traces
    >>> table = build_continuous_measure_table(trials, ports, measures="all")
    >>> columns, summary = reversal_traces(table[table.trial == 1],
    ...                                    families=["choice_axis", "head_yaw"])
    >>> columns.columns.tolist()
    ['decision_choice_axis_reversal_count', 'decision_choice_axis_reversal_event', 'decision_head_yaw_reversal_count', 'decision_head_yaw_reversal_event']
    >>> summary["decision_head_yaw_reversal_count"]
    2
    """
    cfg = config or ReversalConfig()
    specs = select_reversal_measures(families)
    t = pd.to_numeric(frame["time_s"], errors="raise").to_numpy(float)
    start = _constant(frame, "center_entry_time_s")
    end = _constant(frame, "choice_entry_time_s")
    speed = None
    if any(m.speed_gate for m in specs):
        if {"centroid_vx_px_s", "centroid_vy_px_s"} <= set(frame):
            speed = np.hypot(
                frame["centroid_vx_px_s"].to_numpy(float),
                frame["centroid_vy_px_s"].to_numpy(float),
            )
        elif "centroid_speed_px_s" in frame:
            speed = frame["centroid_speed_px_s"].to_numpy(float)
        else:
            raise KeyError(
                "Speed-gated reversals require centroid_speed_px_s or pixel vx/vy; export measures='all'."
            )
    traces, row = {}, {"reversal_algorithm": REVERSAL_ALGORITHM}
    for m in specs:
        if m.source not in frame:
            raise KeyError(
                f"{m.source} is required for {m.name}; export measures='all' or 'reversals'."
            )
        count, events, qc = signed_reversals(
            t,
            frame[m.source].to_numpy(float),
            getattr(cfg, m.floor_attribute),
            start=start,
            end=end,
            speed=speed if m.speed_gate else None,
            config=cfg,
            label=m.prefix,
        )
        traces[m.count], traces[m.event] = count, events
        row.update(qc)
        total = qc[m.count]
        row[m.count + "_per_s"] = (
            float(total / (end - start)) if np.isfinite(total) else np.nan
        )
    return pd.DataFrame(traces, index=frame.index), row


def _group_columns(frame, group_cols):
    if group_cols is not None:
        cols = list(group_cols)
    else:
        cols = [
            c
            for c in IDENTITY_COLUMNS
            if c in frame
        ]
        id_col = next(
            (c for c in ("trial_uid", "trial", "idx") if c in frame), None
        )
        if id_col is None:
            raise KeyError("Supply explicit trial identity columns.")
        cols.append(id_col)
    if not cols or len(set(cols)) != len(cols):
        raise ValueError("group_cols must be nonempty and unique.")
    if any(c not in frame for c in cols):
        raise KeyError(f"Missing identity columns: {set(cols)-set(frame)}")
    if frame[cols].isna().any().any():
        raise ValueError("Trial identity columns must not contain missing values.")
    return cols


# Exact registered names only: unknown scalar columns are never removed.
_REVERSAL_DIAGNOSTIC_SUFFIXES = (
    "_reversals_observed",
    "_counts_valid",
    "_valid_fraction",
    "_missing_fraction",
    "_speed_excluded_fraction",
    "_count_qc_reason",
    "_decision_duration_s",
    "_n_decision_frames",
    "_reversal_count_per_s",
)


def compact_reversal_summary(summary):
    """Keep the validated reversal counts and drop their diagnostic columns.

    This only selects columns. Nothing is recomputed. It works on a full
    reversal summary or on a trial table that already contains one. Only the
    known diagnostic and rate columns of the eight reversal kinds are
    removed. Identity columns, task labels, and every other column are kept
    in their order. Missing validated counts stay missing. Observed lower
    bounds never replace them. Keep the full summary if you need the
    per-trial checks.

    Parameters
    ----------
    summary : pandas.DataFrame
        Output of ``summarize_reversals(..., output="full")``, or a trial
        table merged with it.

    Returns
    -------
    pandas.DataFrame
        The table without diagnostic columns. Counts are whole numbers that
        may be missing. Which columns were removed is recorded in ``attrs``.

    Raises
    ------
    ValueError
        If a count is negative, fractional, or not finite.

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
    >>> from erpa_dynamics.continuous.reversals import compact_reversal_summary, summarize_reversals
    >>> table = build_continuous_measure_table(trials, ports, measures="all")
    >>> full = summarize_reversals(table, group_cols=["trial"], output="full")
    >>> compact = compact_reversal_summary(full)
    >>> full.shape[1], compact.shape[1]
    (59, 11)
    """
    if not isinstance(summary, pd.DataFrame):
        raise TypeError("summary must be a pandas DataFrame.")
    diagnostics = {
        m.prefix + suffix
        for m in REVERSAL_MEASURES
        for suffix in _REVERSAL_DIAGNOSTIC_SUFFIXES
    }
    diagnostics.update({
        "reversal_algorithm",
        "decision_median_abs_curvature_rad_px",
        "decision_path_turn_per_distance_rad",
    })
    diagnostics.update("reversal_config_" + field for field in ReversalConfig.__dataclass_fields__)
    removed = [column for column in summary.columns if column in diagnostics]
    out = summary.drop(columns=removed).copy()
    rename_counts = {}
    for m in REVERSAL_MEASURES:
        if m.count in out and m.short_count not in out:
            rename_counts[m.count] = m.short_count
    if rename_counts:
        out = out.rename(columns=rename_counts)
    for m in REVERSAL_MEASURES:
        for col in (m.short_count, m.count):
            if col in out:
                try:
                    numeric = pd.to_numeric(out[col], errors="raise")
                    present = numeric.dropna()
                    if (
                        not np.isfinite(present).all()
                        or (present < 0).any()
                        or (present % 1 != 0).any()
                    ):
                        raise ValueError(
                            "Counts must be finite nonnegative integers or missing."
                        )
                    out[col] = pd.array(numeric, dtype="Int64")
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(
                        f"{col!r} must contain nonnegative integers representable "
                        "as nullable Int64, or missing values."
                    ) from exc
    out.attrs.update(summary.attrs)
    out.attrs["output_selection"] = "analysis"
    previous = list(summary.attrs.get("reversal_diagnostic_columns_removed", []))
    out.attrs["reversal_diagnostic_columns_removed"] = list(
        dict.fromkeys(previous + removed)
    )
    return out


def summarize_reversals(
    continuous, *, group_cols=None, families=None, config=None, output="analysis"
):
    """Count reversals in each trial, with the same method as the frame-by-frame traces.

    Counts are recomputed from the saved signals. They are never taken as
    the largest running count in a padded window. The table may contain one
    session or several. With several, pass ``group_cols`` that include
    animal and session, because trial numbers may repeat. Missing head data
    does not affect counts that do not use it. A count is missing unless the
    whole decision window was usable. Settings are read from the table's
    ``attrs`` when present. An explicit ``config`` recomputes from the saved
    signals with new settings.

    Parameters
    ----------
    continuous : pandas.DataFrame
        Frame-by-frame table from ``build_continuous_measure_table``.
    group_cols : sequence of str or None, optional
        Columns that together name each trial.
    families : sequence of str or None, optional
        Kinds of reversal to summarize. None uses the default five kinds.
    config : ReversalConfig or None, optional
        Reversal settings. None reads them from the table or uses defaults.
    output : {"analysis", "full"}, optional
        ``"analysis"`` keeps identity columns, task labels, the validated
        counts, and two path measures, the median absolute curvature in
        radians per pixel and the turning per distance in radians.
        ``"full"`` also keeps rates and checks. Default is ``"analysis"``.

    Returns
    -------
    pandas.DataFrame
        One row per trial. Count columns use the short names, such as
        ``head_yaw_rev_count``.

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
    >>> from erpa_dynamics.continuous.reversals import summarize_reversals
    >>> table = build_continuous_measure_table(trials, ports, measures="all")
    >>> counts = summarize_reversals(table, group_cols=["trial"])
    >>> counts[["trial", "choice", "choice_ax_rev_count", "head_yaw_rev_count"]].head(3)
       trial  choice  choice_ax_rev_count  head_yaw_rev_count
    0      1       0                    1                   2
    1      2       1                    1                   2
    2      3       0                    1                   2
    """
    if output not in {"full", "analysis"}:
        raise ValueError("output must be 'full' or 'analysis'.")
    if not isinstance(continuous, pd.DataFrame):
        raise TypeError("continuous must be a pandas DataFrame.")
    cols = _group_columns(continuous, group_cols)
    if config is None and continuous.attrs.get("reversal_config_mismatch", False):
        raise ValueError(
            "Sessions have different saved reversal settings; supply an explicit ReversalConfig or summarize separately."
        )
    cfg = config or ReversalConfig(**continuous.attrs.get("reversal_config", {}))
    specs = select_reversal_measures(
        DEFAULT_SCALAR_REVERSAL_FAMILIES if families is None else families
    )
    rows = []
    for key, g in continuous.groupby(cols, sort=False, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        g = g.sort_values("time_s", kind="stable")
        if g.time_s.duplicated().any():
            raise ValueError(
                f"Duplicate times in trial {key}; include animal/session in group_cols."
            )
        _, row = reversal_traces(g, config=cfg, families=[m.name for m in specs])
        row = {**dict(zip(cols, key)), **row}
        for c in (
            "idx",
            "trial",
            "trial_uid",
            "choice",
            "target",
            "trial_type",
            "error",
            "cue",
        ):
            if c not in g or c in row:
                continue
            values = g[c].dropna().unique()
            if len(values) > 1:
                raise ValueError(
                    f"{c} changes within trial {key}; check identity columns."
                )
            row[c] = values[0] if len(values) else np.nan
        start, end = _constant(g, "center_entry_time_s"), _constant(
            g, "choice_entry_time_s"
        )
        in_window = g.time_s.between(start - 1e-12, end + 1e-12).to_numpy()
        if "curvature_rad_px" in g:
            k = g.curvature_rad_px.to_numpy(float)
            good = in_window & np.isfinite(k)
            row["decision_median_abs_curvature_rad_px"] = (
                float(np.median(np.abs(k[good]))) if good.any() else np.nan
            )
        pair = (
            "decision_cumulative_abs_path_turn_rad",
            "decision_cumulative_path_norm",
        )
        if all(c in g for c in pair):
            totals = []
            for c in pair:
                a = g[c].to_numpy(float)
                good = in_window & np.isfinite(a)
                totals.append(float(a[good][-1]) if good.any() else np.nan)
            numerator, denominator = totals
            row["decision_path_turn_per_distance_rad"] = (
                numerator / denominator
                if np.isfinite(totals).all() and denominator > 0
                else np.nan
            )
        rows.append(row)
    out = pd.DataFrame(rows) if rows else pd.DataFrame(columns=[*cols, *(m.count for m in specs)])
    for m in specs:
        if m.count in out:
            out[m.count] = pd.array(out[m.count], dtype="Int64")
    out.attrs["reversal_algorithm"] = REVERSAL_ALGORITHM
    out.attrs["reversal_config"] = asdict(cfg)
    out.attrs["group_cols"] = cols
    out.attrs["count_columns"] = [
        m.short_count if output == "analysis" else m.count for m in specs
    ]
    return compact_reversal_summary(out) if output == "analysis" else out


def append_reversal_summary(scalars, summary, *, on=None):
    """Add reversal counts to a trial table, matching trials by identity.

    Only trials already in ``scalars`` are kept. Trials left out of the
    table are never brought back. Labels present in both tables must agree.
    Both tables need unique trial keys. An existing count column raises an
    error instead of being overwritten.

    Parameters
    ----------
    scalars : pandas.DataFrame
        Trial table.
    summary : pandas.DataFrame
        Output of ``summarize_reversals``.
    on : list of str or None, optional
        Columns that name each trial, as a list even for one column. None
        uses the ``group_cols`` saved by ``summarize_reversals``.

    Returns
    -------
    pandas.DataFrame
        ``scalars`` with the reversal columns added.

    Raises
    ------
    ValueError
        If keys repeat, labels disagree, or a column would be overwritten.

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
    >>> from erpa.spatiotemporal.measures import build_measure_table
    >>> from erpa_dynamics.continuous.measures import build_continuous_measure_table
    >>> from erpa_dynamics.continuous.reversals import append_reversal_summary, summarize_reversals
    >>> scalars = build_measure_table(trials, ports, pix=series["pixel_to_cm"])
    >>> table = build_continuous_measure_table(trials, ports, measures="all")
    >>> counts = summarize_reversals(table, group_cols=["trial"])
    >>> combined = append_reversal_summary(scalars, counts, on=["trial"])
    >>> combined[["trial", "rt", "choice_ax_rev_count"]].head(2)
       trial     rt  choice_ax_rev_count
    0      1  0.554                    1
    1      2  0.685                    1
    """
    keys = list(on or summary.attrs.get("group_cols", []))
    if not keys:
        raise ValueError(
            "Specify on=[animal, session, trial] or use summarize_reversals output."
        )
    for table in (scalars, summary):
        if any(c not in table for c in keys) or table[keys].isna().any().any():
            raise ValueError("Missing join identity columns or values.")
        if table.duplicated(keys).any():
            raise ValueError(
                "Join identities must be unique in each trial-level table."
            )
    meta = {
        "idx",
        "trial",
        "trial_uid",
        "choice",
        "target",
        "trial_type",
        "error",
        "cue",
    }
    overlap = (set(summary) & set(scalars)) - set(keys)
    for c in overlap:
        if c not in meta:
            raise ValueError(
                f"Summary column {c!r} already exists; explicitly remove it before recomputation."
            )
        compare = scalars[keys + [c]].merge(
            summary[keys + [c]],
            on=keys,
            how="inner",
            suffixes=("_left", "_right"),
            validate="one_to_one",
        )
        a, b = compare[c + "_left"], compare[c + "_right"]
        if ((a.notna() & b.notna()) & ~a.eq(b)).any():
            raise ValueError(f"Conflicting {c} across scalar and continuous sources.")
    attrs = dict(scalars.attrs)
    out = scalars.merge(
        summary.drop(columns=list(overlap)),
        on=keys,
        how="left",
        sort=False,
        validate="one_to_one",
    )
    out.index = scalars.index.copy()
    out.attrs.update(attrs)
    out.attrs["reversal_config"] = summary.attrs.get("reversal_config", {})
    out.attrs["reversal_algorithm"] = REVERSAL_ALGORITHM
    return out

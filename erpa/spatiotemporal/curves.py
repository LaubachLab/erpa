"""
Curve extraction from ERPA trial dictionaries and continuous parquet tables.

This module extracts movement-segment curves, event-locked curves, and
continuous-table curves. The functions resample selected per-trial signals to
common grids for scalar summaries and functional data analyses.
"""

from pathlib import Path
import warnings
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from erpa.util import as_meta_frame, scalar_trial_metadata


Trial = Dict[str, Any]


def movement_curves(
    trials: Sequence[Trial],
    key: str = "lin_vel",
    n_points: int = 30,
    pad: int = 2,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Extract each trial's signal from center exit to choice entry on a common time base.

    Movements take different times. Each segment is stretched or squeezed
    to ``n_points`` samples on a time base from 0, center exit, to 1,
    choice entry. This allows curves from fast and slow trials to be
    averaged or compared point by point.

    Parameters
    ----------
    trials : list of dict
        Trials from ``build_trials`` or ``load_session``. Each needs
        ``events`` and the signal named by ``key``.
    key : str, optional
        Name of the trial signal. Default is ``"lin_vel"``, the centroid
        speed in cm/s.
    n_points : int, optional
        Number of samples per curve. Default is 30.
    pad : int, optional
        Extra video frames kept around the segment. The frames taken run
        from ``center_exit - pad`` up to, but not including,
        ``choice_entry + pad``. The default of 2 adds two frames before exit
        and one frame after choice entry.

    Returns
    -------
    grid : numpy.ndarray, shape (n_points,)
        Time base from 0 to 1, as a fraction of the movement duration.
    Y : numpy.ndarray, shape (n_trials, n_points)
        The resampled signal of each kept trial, in its own units.
    meta : pandas.DataFrame
        One row of trial information per curve.

    Notes
    -----
    A trial is skipped when its window cuts off center exit or choice
    entry. If trials are skipped, rebuild them with a longer window.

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
    >>> from erpa.spatiotemporal.curves import movement_curves
    >>> grid, speed, meta = movement_curves(trials, key="lin_vel", n_points=30)
    >>> speed.shape                                  # trials by time points
    (12, 30)
    >>> float(grid[0]), float(grid[-1])
    (0.0, 1.0)
    >>> int(speed.mean(axis=0).argmax())             # sample of peak mean speed
    14
    """
    grid = np.linspace(0, 1, n_points)
    rows, meta = [], []
    n_clipped = 0
    for t in trials:
        ce = t["events"]["center_exit"]
        ch = t["events"]["choice_entry"]
        if ce < pad or ch >= len(t[key]):
            n_clipped += 1
            continue
        a = max(0, ce - pad)
        b = min(len(t[key]), ch + pad)
        seg = t[key][a:b]
        if seg.size < 5 or not np.all(np.isfinite(seg)):
            continue
        x = np.linspace(0, 1, seg.size)
        rows.append(np.interp(grid, x, seg))
        meta_row = scalar_trial_metadata(t)
        if "trial_type" in t:
            meta_row["trial_type"] = t["trial_type"]
        meta.append(meta_row)
    if n_clipped:
        warnings.warn(
            f"movement_curves skipped {n_clipped} trials with a clipped segment. "
            f"The movement window must span center entry to choice entry. "
            f"Rebuild trials on the full span, not a window centered on one event."
        )
    return grid, np.array(rows), as_meta_frame(meta)


def event_locked_curves(
    trials: Sequence[Trial],
    event: str = "choice_entry",
    key: str = "lin_vel",
    pre_s: float = 0.4,
    post_s: float = 0.4,
    fps: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Extract each trial's signal in a fixed time window around one event.

    Each curve keeps real time in seconds, with zero at the event. Durations
    are not stretched.

    Parameters
    ----------
    trials : list of dict
        Trials from ``build_trials`` or ``load_session``.
    event : str, optional
        Event at time zero, for example ``"center_exit"`` or
        ``"choice_entry"``. Default is ``"choice_entry"``.
    key : str, optional
        Name of the trial signal. Default is ``"lin_vel"``, in cm/s.
    pre_s : float, optional
        Time kept before the event, in seconds. Default is 0.4.
    post_s : float, optional
        Time kept after the event, in seconds. The window stops one frame
        short of this time. Default is 0.4.
    fps : float or None, optional
        Video frame rate, in Hz. None uses the frame rate of the first trial.

    Returns
    -------
    t_axis : numpy.ndarray
        Time of each sample relative to the event, in seconds.
    Y : numpy.ndarray, shape (n_trials, n_samples)
        The signal of each kept trial, in its own units.
    meta : pandas.DataFrame
        One row of trial information per curve.

    Raises
    ------
    KeyError
        If a trial has no such event.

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
    >>> from erpa.spatiotemporal.curves import event_locked_curves
    >>> t, speed, meta = event_locked_curves(trials, event="choice_entry",
    ...                                      pre_s=0.4, post_s=0.4)
    >>> t.round(2)[[0, 10, 19]]                      # seconds from choice entry
    array([-0.4 ,  0.  ,  0.36])
    >>> speed.shape                                  # 12 trials, 20 frames at 25 Hz
    (12, 20)
    """
    fps = fps or trials[0]["framerate"]
    pre_f = int(round(pre_s * fps))
    post_f = int(round(post_s * fps))
    t_axis = np.arange(-pre_f, post_f) / fps
    rows, meta, n_skip = [], [], 0
    for t in trials:
        if event not in t["events"]:
            raise KeyError(f"event '{event}' not in {list(t['events'])}.")
        e = t["events"][event]
        a, b = e - pre_f, e + post_f
        if a < 0 or b > len(t[key]):
            n_skip += 1
            continue
        seg = t[key][a:b]
        if not np.all(np.isfinite(seg)):
            n_skip += 1
            continue
        rows.append(seg)
        meta_row = scalar_trial_metadata(t)
        if "trial_type" in t:
            meta_row["trial_type"] = t["trial_type"]
        meta.append(meta_row)
    if n_skip:
        warnings.warn(
            f"event_locked_curves skipped {n_skip} trials whose {event} window "
            f"ran past the trial bounds. Rebuild span trials with larger pre_s "
            f"or post_s in load_session to make room."
        )
    return t_axis, np.array(rows), as_meta_frame(meta)


def _load_continuous_frame(
    continuous: Union[str, Path, pd.DataFrame],
    columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Load a continuous parquet table or pass through an existing DataFrame."""
    if isinstance(continuous, (str, Path)):
        return pd.read_parquet(continuous, columns=list(columns) if columns else None)
    return continuous


def _event_slice_indices(
    time_s: np.ndarray,
    start_time_s: float,
    end_time_s: float,
    pad_frames: int,
) -> Tuple[int, int]:
    """Locate half-open frame bounds matching ``movement_curves`` padding.

    When ``pad_frames > 0``, returns ``[i_start - pad_frames : i_end + pad_frames]``
    (matching ``movement_curves``'s ``[ce - pad : ch + pad]``). When
    ``pad_frames == 0``, returns the inclusive window ``[i_start : i_end + 1]``.
    """
    i_start = int(np.argmin(np.abs(time_s - start_time_s)))
    i_end = int(np.argmin(np.abs(time_s - end_time_s)))
    lo = max(0, i_start - pad_frames)
    hi = min(time_s.size, i_end + pad_frames) if pad_frames > 0 else min(time_s.size, i_end + 1)
    return lo, hi


def continuous_curves(
    continuous: Union[str, Path, pd.DataFrame],
    column: str,
    window: Tuple[str, str] = ("center_exit", "choice_entry"),
    n_points: int = 30,
    pad_frames: int = 0,
    min_frames: int = 5,
    trial_keys: Sequence[str] = ("animal", "session", "absolute_trial"),
    trials: Optional[pd.DataFrame] = None,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Extract each trial's signal from a frame-by-frame table on a common time base.

    The function reads any column of a ``_Continuous.parquet`` file, or of
    the same table already loaded. It cuts each trial between two events
    and stretches the segment onto a time base from 0 to 1.

    Parameters
    ----------
    continuous : str, path, or pandas.DataFrame
        Frame-by-frame table, or a path to one. Needs ``time_s``, ``frame``,
        one ``<event>_time_s`` column per event, the signal ``column``, and
        the ``trial_keys`` columns.
    column : str
        Name of the signal, for example ``"lin_speed"``.
    window : tuple of (str, str), optional
        Start and end events, without the ``_time_s`` ending.
        Default is ``("center_exit", "choice_entry")``.
    n_points : int, optional
        Number of samples per curve. Default is 30.
    pad_frames : int, optional
        Extra video frames kept around the segment. With a value above 0,
        frames run from ``start - pad_frames`` up to, but not including,
        ``end + pad_frames``. With 0, frames run from start through end.
        Default is 0.
    min_frames : int, optional
        Fewest tracked frames a trial needs to be kept. Default is 5.
    trial_keys : sequence of str, optional
        Columns that name each trial uniquely. Older names such as
        ``animal`` and ``absolute_trial`` are accepted.
        Default is ``("animal", "session", "absolute_trial")``.
    trials : pandas.DataFrame or None, optional
        Trial table. When given, the curves follow its row order and only
        trials in both tables are kept. Default is None.

    Returns
    -------
    grid : numpy.ndarray, shape (n_points,)
        Time base from 0 to 1, as a fraction of the segment duration.
    Y : numpy.ndarray, shape (n_trials, n_points)
        The resampled signal of each kept trial, in its own units.
    meta : pandas.DataFrame
        One row per curve with the trial keys, ``start_time_s``,
        ``end_time_s``, and ``duration_s`` in seconds, and ``n_frames``.

    Examples
    --------
    One trial whose speed rises and falls over 0.2 s.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa.spatiotemporal.curves import continuous_curves
    >>> table = pd.DataFrame({"animal": "R01", "session": "s1",
    ...     "absolute_trial": 1, "frame": np.arange(6),
    ...     "time_s": np.linspace(0.0, 0.2, 6), "center_exit_time_s": 0.0,
    ...     "choice_entry_time_s": 0.2,
    ...     "lin_speed": [0.0, 12.0, 24.0, 24.0, 12.0, 0.0]})     # cm/s
    >>> grid, speed, meta = continuous_curves(table, "lin_speed", n_points=5)
    >>> speed
    array([[ 0., 15., 24., 15.,  0.]])
    >>> meta[["start_time_s", "end_time_s", "duration_s", "n_frames"]]
       start_time_s  end_time_s  duration_s  n_frames
    0           0.0         0.2         0.2         6
    """
    start_col = f"{window[0]}_time_s"
    end_col = f"{window[1]}_time_s"
    keys = [k for k in trial_keys]
    needed = list(dict.fromkeys([*keys, "frame", "time_s", start_col, end_col, column]))
    df = _load_continuous_frame(continuous, columns=needed)

    grid = np.linspace(0.0, 1.0, n_points)
    by_key: Dict[tuple, Tuple[np.ndarray, dict]] = {}

    for key_vals, grp in df.groupby(keys, sort=False, observed=True):
        if len(keys) == 1 and not isinstance(key_vals, tuple):
            key_vals = (key_vals,)
        order = np.argsort(grp["frame"].to_numpy(), kind="mergesort")
        time_s = grp["time_s"].to_numpy(dtype=np.float64)[order]
        vals = grp[column].to_numpy(dtype=np.float64)[order]
        t_start_s = float(grp[start_col].iloc[0])
        t_end_s = float(grp[end_col].iloc[0])
        if not (np.isfinite(t_start_s) and np.isfinite(t_end_s) and t_end_s > t_start_s):
            continue
        lo, hi = _event_slice_indices(time_s, t_start_s, t_end_s, pad_frames)
        seg_vals = vals[lo:hi]
        seg_time_s = time_s[lo:hi]
        if seg_vals.size < min_frames or not np.all(np.isfinite(seg_vals)):
            continue
        dur_s = float(seg_time_s[-1] - seg_time_s[0])
        if dur_s <= 0.0:
            continue
        norm_t = (seg_time_s - seg_time_s[0]) / dur_s
        curve = np.interp(grid, norm_t, seg_vals)
        meta_row = dict(zip(keys, key_vals))
        meta_row.update(
            start_time_s=float(seg_time_s[0]),
            end_time_s=float(seg_time_s[-1]),
            duration_s=dur_s,
            n_frames=int(seg_vals.size),
        )
        by_key[key_vals] = (curve, meta_row)

    ordered_keys = (
        list(trials[keys].itertuples(index=False, name=None))
        if trials is not None
        else list(by_key.keys())
    )
    rows, meta_rows = [], []
    for k in ordered_keys:
        if k in by_key:
            curve, meta_row = by_key[k]
            rows.append(curve)
            meta_rows.append(meta_row)

    Y = np.asarray(rows, dtype=np.float64) if rows else np.empty((0, n_points), dtype=np.float64)
    meta = pd.DataFrame(meta_rows)
    return grid, Y, meta

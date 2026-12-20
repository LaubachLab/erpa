"""Export unscaled movement channels and optional saved continuous measures.

The exported table can be reopened for motif discovery or saved with its
source Viewer companions.
Only packed center-entry through choice-entry samples are exported. Separators
are omitted; within-trial missing values and frame slots are retained. Extra
signals are aligned by trial identity and entry-relative time, never row order.
"""
from __future__ import annotations

from erpa._identity import IDENTITY_COLUMNS, checked_id_text, read_identity_csv
from erpa._output import install_files

from collections.abc import Mapping
from copy import deepcopy
from datetime import date, datetime
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .movement_motifs import (
    MOVEMENT_SIGNALS, MOVEMENT_EXPORT_ATTR, _movement_sources, movement_metrics,
)

SIGNALS = MOVEMENT_SIGNALS  # Alias for the eight movement-channel names.
IDS = ("trial_uid", "trial", "idx")
SESSION_IDS = IDENTITY_COLUMNS
SUFFIXES = ("_Continuous.parquet", "_ERPA.joblib", "_Scalars.csv")
COMPARISON_MEASURES = (
    "deviation_from_center_entry_norm", "heading_choice_contrast", "movement_choice_contrast",
)
_PACKING_FIELDS = {
    "start", "stop", "decision_duration_s", "center_exit_s", "frame_slots",
    "observed_rows", "finite_frames", "center_entry_time_s", "center_exit_time_s",
    "choice_entry_time_s",
}
_NON_SIGNALS = {
    *IDS, *SESSION_IDS, *_PACKING_FIELDS, "time_s", "time_abs_s", "frame",
    "source_file", "choice", "error", "target", "trial_type", "cue", "sampling",
    "rt", "framerate", "motif_trial_row",
    "time_from_center_entry", "time_from_center_exit",
}


def _json_metadata(value):
    """Make NumPy-valued settings portable in pandas/Parquet attributes."""
    def convert(item):
        if item is pd.NA or item is pd.NaT:
            return None
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, (date, datetime)):
            return item.isoformat()
        raise TypeError(f"Unsupported export metadata value: {type(item).__name__}.")
    return json.loads(json.dumps(value, default=convert))


def _unique_ids(values):
    try:
        ids = [checked_id_text(value) for value in values]
    except (ValueError, TypeError):
        return None
    return ids if len(ids) == len(set(ids)) else None


def _session_stem(path):
    path = Path(path).expanduser().resolve()
    copied = re.fullmatch(r"(.+)_Continuous\(\d+\)\.parquet", path.name)
    if copied:
        return path.parent, copied.group(1)
    for suffix in SUFFIXES:
        if path.name.endswith(suffix) and len(path.name) > len(suffix):
            return path.parent, path.name[:-len(suffix)]
    raise ValueError("source_session must be a named ERPA companion file.")


def _selected_meta(packed, session_filter):
    meta = packed.meta
    if not isinstance(meta, pd.DataFrame) or meta.empty or not meta.columns.is_unique:
        raise ValueError("packed.meta must be nonempty with unique column names.")
    meta = meta.reset_index(drop=True).copy()
    if session_filter is not None:
        if not isinstance(session_filter, Mapping) or not session_filter:
            raise ValueError("session_filter must map metadata columns to single values.")
        for name, value in session_filter.items():
            if name not in meta or not pd.api.types.is_scalar(value) or pd.isna(value):
                raise ValueError(f"Invalid session_filter field/value: {name!r}.")
            meta = meta.loc[meta[name].eq(value).fillna(False)]
    if meta.empty:
        raise ValueError("No packed trials match session_filter.")
    return meta


def _parts(packed, angle_reference):
    raw = np.asarray(packed.raw, dtype=float)
    clock = np.asarray(packed.clock, dtype=float)
    owner = np.asarray(packed.owner)
    names = tuple(packed.measures)
    fs = float(packed.fs)
    if (not names or any(not isinstance(n, str) for n in names) or len(set(names)) != len(names)
            or raw.ndim != 2 or raw.shape[0] != len(names)
            or clock.shape != (raw.shape[1],) or owner.shape != clock.shape
            or not np.isfinite(fs) or fs <= 0):
        raise ValueError("Inconsistent packed measures, raw, clock, owner, or sampling rate.")
    config = getattr(packed, "config", {})
    saved_reference = config.get("angle_reference")
    reference = angle_reference or saved_reference
    _movement_sources(reference)  # reject an unknown or missing reference
    if saved_reference is not None and reference != saved_reference:
        raise ValueError("angle_reference cannot reinterpret an existing packed object.")
    context = getattr(packed, "context", {})
    arrays = dict(zip(names, raw))
    for name, values in context.items():
        values = np.asarray(values, dtype=float)
        if name in arrays or values.shape != clock.shape:
            raise ValueError(f"Invalid or duplicate packed context signal: {name!r}.")
        arrays[name] = values
    meta = _selected_meta(packed, None)
    if {"start", "stop", "decision_duration_s"} - set(meta):
        raise ValueError("packed.meta requires start, stop, and decision_duration_s.")
    covered = np.zeros(len(clock), dtype=bool)
    previous_stop = -1
    for i, row in meta.iterrows():
        bounds = [row.start, row.stop]
        if any(isinstance(v, (bool, np.bool_)) or not np.isfinite(v) or int(v) != v for v in bounds):
            raise ValueError(f"Trial {i}: start/stop must be integer frame offsets.")
        start, stop = map(int, bounds)
        if start <= previous_stop or start < 0 or stop <= start or stop > len(clock):
            raise ValueError(f"Trial {i}: invalid packed slice.")
        if not np.all(owner[start:stop] == i):
            raise ValueError(f"Trial {i}: owner indices disagree with packed.meta.")
        time = clock[start:stop]
        end = float(row.decision_duration_s)
        exit_time = float(row.get("center_exit_s", np.nan))
        if (not np.isfinite(time).all() or not np.isfinite(end) or end <= 0
                or time[0] < -1e-8 or time[-1] > end + 1e-8
                or not np.allclose(np.diff(time), 1/fs, atol=.03/fs, rtol=0)):
            raise ValueError(f"Trial {i}: invalid clock or decision duration.")
        if np.isfinite(exit_time) and not -1e-8 <= exit_time <= end + 1e-8:
            raise ValueError(f"Trial {i}: center exit is outside the decision epoch.")
        covered[start:stop] = True
        previous_stop = stop
    if (not np.all(owner[~covered] == -1) or not np.isnan(clock[~covered]).all()
            or any(not np.isnan(a[~covered]).all() for a in arrays.values())):
        raise ValueError("Unowned packed slots must be NaN trial separators.")
    if any(np.isinf(a).any() for a in arrays.values()):
        raise ValueError("Packed signals must contain finite values or NaN, not infinity.")
    return clock, arrays, reference


def _keys(meta, id_column, group_cols=None, source=None):
    if id_column not in IDS or id_column not in meta:
        raise ValueError(f"id_column must be present in metadata and one of {IDS}.")
    if group_cols is not None:
        keys = [group_cols] if isinstance(group_cols, str) else list(group_cols)
    else:
        keys = [c for c in SESSION_IDS if c in meta and (source is None or c in source)]
        keys.append(id_column)
        if "source_file" in meta and source is None and meta.duplicated(keys).any():
            keys.insert(0, "source_file")
    if not keys or len(set(keys)) != len(keys) or id_column not in keys:
        raise ValueError("group_cols must be distinct and include id_column.")
    if set(keys) - set(meta) or (source is not None and set(keys) - set(source)):
        raise ValueError("Missing shared group_cols for the packed and continuous tables.")
    normalized = meta[keys].apply(lambda col: col.map(checked_id_text))
    if normalized.duplicated().any():
        raise ValueError("Trial keys are not unique; include animal/session in group_cols.")
    return keys


def _continuous_table(value):
    if value is None:
        return None
    frame = (value.copy(deep=False) if isinstance(value, pd.DataFrame)
             else pd.read_parquet(value))
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique or frame.empty:
        raise ValueError("continuous must be a nonempty DataFrame with unique columns.")
    return frame


def _align_source(meta, source, keys, clock):
    """Map exact saved sample times to packed slots; no nearest-frame filling."""
    required = {*keys, "time_s", "center_entry_time_s", "choice_entry_time_s"}
    if required - set(source):
        raise ValueError(f"Missing continuous alignment fields: {sorted(required-set(source))}.")
    identity = source[keys].apply(lambda col: col.map(checked_id_text))
    groups = {key if isinstance(key, tuple) else (key,): np.asarray(ix)
              for key, ix in identity.groupby(keys, sort=False, observed=True).indices.items()}
    maps = {}
    for i, row in meta.iterrows():
        key = tuple(checked_id_text(row[k]) for k in keys)
        if key not in groups:
            raise ValueError(f"No continuous data for packed trial {key}.")
        positions = groups[key]
        g = source.iloc[positions]
        for name in ("center_entry_time_s", "choice_entry_time_s", "center_exit_time_s",
                     *IDS, "choice", "error", "target", "trial_type"):
            if name not in g:
                continue
            if g[name].nunique(dropna=False) != 1:
                raise ValueError(f"{name} changes within trial {key}; check trial identity.")
            if name in row and name not in _PACKING_FIELDS and pd.notna(row[name]) and pd.notna(g[name].iloc[0]):
                if checked_id_text(row[name]) != checked_id_text(g[name].iloc[0]):
                    raise ValueError(f"{name} disagrees for packed trial {key}.")
        entry, end = (float(g[name].iloc[0]) for name in ("center_entry_time_s", "choice_entry_time_s"))
        if not np.isfinite([entry, end]).all() or not np.isclose(end-entry, row.decision_duration_s, atol=1e-8, rtol=0):
            raise ValueError(f"Decision events disagree for packed trial {key}.")
        if "center_exit_time_s" in g and pd.notna(row.get("center_exit_s")):
            if not np.isclose(float(g.center_exit_time_s.iloc[0])-entry, row.center_exit_s, atol=1e-8, rtol=0):
                raise ValueError(f"Center-exit event disagrees for packed trial {key}.")
        time = g.time_s.to_numpy(dtype=float, na_value=np.nan) - entry
        if not np.isfinite(time).all() or len(np.unique(time)) != len(time):
            raise ValueError(f"Invalid/duplicate continuous times for trial {key}.")
        order = np.argsort(time, kind="stable")
        time, positions = time[order], positions[order]
        target = clock[int(row.start):int(row.stop)]
        right = np.searchsorted(time, target).clip(0, len(time)-1)
        left = np.maximum(right-1, 0)
        closest = np.where(np.abs(time[left]-target) < np.abs(time[right]-target), left, right)
        present = np.abs(time[closest]-target) <= 1e-8
        maps[i] = np.where(present, positions[closest], -1)
    return maps


def packed_to_viewer_frame(packed, *, id_column="trial", continuous=None,
                           include_measures=(), group_cols=None, session_filter=None,
                           angle_reference=None):
    """Turn packed motif trials back into a frame-by-frame table.

    The table contains the eight movement signals at their recorded scale,
    plus any extra measures you select. Only frames from center entry
    through choice entry are exported. The separators are dropped. Missing
    frames inside a trial are kept. Extra measures are matched by trial
    identity and by time from center entry, never by row order. They never
    enter or change the motif search.

    All eight movement signals are exported even after a search on fewer.
    Missing ones must be in ``packed.context`` or come from ``continuous``.
    Signals already packed are checked against the source. A disagreement
    raises an error instead of a silent replacement.

    Parameters
    ----------
    packed : MovementTrials
        Prepared trials, as used in the motif search.
    id_column : str, optional
        Column that names each trial. Default is ``"trial"``.
    continuous : pandas.DataFrame or str or path or None, optional
        The source frame-by-frame table, or its file. Needed for extra
        measures and for movement signals not in ``packed``.
    include_measures : str or sequence of str, optional
        Extra measures to export, or ``"all"`` for every saved numeric
        measure. ``COMPARISON_MEASURES`` selects position from center entry
        and the two choice contrasts. Default is none.
    group_cols : sequence of str or None, optional
        Columns that together name each trial. None uses the shared animal,
        session, and trial columns.
    session_filter : dict or None, optional
        Column values that select one session from a pooled set, for
        example ``{"animal_id": "R01", "session_id": "s1"}``.
    angle_reference : {"chosen_axis", "chosen_port"} or None, optional
        Needed only for packed trials that do not record their reference.

    Returns
    -------
    pandas.DataFrame
        One row per exported frame. ``time_s`` is time from center entry,
        in seconds. ``motif_trial_row`` links each row to its packed trial.
        The reference, the searched signals, and the source settings are
        stored in ``attrs``.

    Raises
    ------
    ValueError
        If a measure is unavailable or a source value disagrees.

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
    >>> from erpa_dynamics.analysis import load_movement_trials
    >>> from erpa_dynamics.analysis.erpa_packed_to_viewer import packed_to_viewer_frame
    >>> source = result.save(folder / "processed")["R01_s1_Continuous.parquet"]
    >>> packed = load_movement_trials([source])
    >>> frame = packed_to_viewer_frame(packed, continuous=source,
    ...                                include_measures=["heading_choice_contrast"])
    >>> frame.columns[4:14].tolist()
    ['time_s', 'head_to_chosen_cos', 'head_to_chosen_sin', 'path_to_chosen_cos', 'path_to_chosen_sin', 'head_path_alignment', 'abs_head_yaw_rate', 'abs_path_turn_rate', 'lin_speed', 'heading_choice_contrast']
    """
    clock, arrays, reference = _parts(packed, angle_reference)
    meta = _selected_meta(packed, session_filter)
    keys = _keys(meta, id_column, group_cols)
    source = _continuous_table(continuous)
    maps, derived = {}, {}
    if source is not None:
        keys = _keys(meta, id_column, group_cols, source)
        maps = _align_source(meta, source, keys, clock)
        for name, columns in _movement_sources(reference).items():
            if ((MOVEMENT_EXPORT_ATTR in source.attrs and name in source)
                    or all(c in source for c in columns)):
                derived[name] = movement_metrics(source, angle_reference=reference, signals=(name,))[name]
    missing = set(SIGNALS) - set(arrays) - set(derived)
    if missing:
        raise ValueError(f"Missing movement channels {sorted(missing)}; include them as context_signals during preparation or provide continuous.")
    excluded = _NON_SIGNALS | set(meta) | set(source.attrs.get("viewer_metadata_columns", []) if source is not None else [])
    if isinstance(include_measures, str) and include_measures == "all":
        extra = [name for name in arrays if name not in SIGNALS and name not in excluded]
        if source is not None:
            extra += [name for name in source if name not in excluded and name not in SIGNALS
                      and pd.api.types.is_numeric_dtype(source[name])]
        extra = list(dict.fromkeys(extra))
    else:
        extra = [include_measures] if isinstance(include_measures, str) else list(include_measures)
        if any(not isinstance(name, str) for name in extra) or len(extra) != len(set(extra)):
            raise ValueError("include_measures must contain distinct measure names.")
        extra = [name for name in extra if name not in SIGNALS]
    for name in extra:
        if name in excluded:
            raise ValueError(f"{name!r} is metadata, not an additional continuous measure.")
        if name not in arrays and (source is None or name not in source):
            raise ValueError(f"Additional measure {name!r} is unavailable; pack it as context or provide continuous.")
        if source is not None and name in source and not pd.api.types.is_numeric_dtype(source[name]):
            raise ValueError(f"Additional measure {name!r} must be numeric.")
    metadata = [c for c in meta if c not in _PACKING_FIELDS and c not in arrays and c != "time_s"]
    pieces = []
    for i, row in meta.iterrows():
        start, stop = int(row.start), int(row.stop)
        mapping = maps.get(i)
        def aligned(values):
            out = np.full(stop-start, np.nan)
            present = mapping >= 0
            out[present] = values[mapping[present]]
            return out
        columns = {}
        for name in (*SIGNALS, *extra):
            from_source = derived.get(name) if name in SIGNALS else (
                source[name].to_numpy(dtype=float, na_value=np.nan) if source is not None and name in source else None)
            values = arrays[name][start:stop].copy() if name in arrays else aligned(from_source)
            if name in arrays and from_source is not None:
                if not np.allclose(values, aligned(from_source), rtol=1e-10, atol=1e-12, equal_nan=True):
                    raise ValueError(f"Source values for {name!r} disagree with packed trial {i}; use the original preparation data.")
            columns[name] = values
        g = pd.DataFrame(columns)
        for name in metadata:
            g[name] = meta.at[i, name]
        g["motif_trial_row"] = i
        g["time_s"] = clock[start:stop]
        g["center_entry_time_s"] = 0.0
        g["center_exit_time_s"] = row.get("center_exit_s", np.nan)
        g["choice_entry_time_s"] = row.decision_duration_s
        pieces.append(g)
    out = pd.concat(pieces, ignore_index=True)
    front = list(dict.fromkeys([*keys, id_column, "motif_trial_row", "time_s"]))
    out = out.loc[:, front + [c for c in out if c not in front]]
    out.attrs = deepcopy(source.attrs) if source is not None else {}
    out.attrs.update(time_zero="center_entry", start_event="center_entry",
                     viewer_default_measures=list(SIGNALS),
                     viewer_metadata_columns=[*metadata, "motif_trial_row"])
    out.attrs[MOVEMENT_EXPORT_ATTR] = {
        "version": 1, "angle_reference": reference, "movement_signals": list(SIGNALS),
        "additional_measures": extra, "search_signals": list(packed.measures),
        "group_cols": keys, "fs": float(packed.fs),
        "time_zero": "center_entry", "epoch": "center_entry_to_choice_entry_inclusive",
        "preparation": deepcopy(getattr(packed, "config", {})),
    }
    out.attrs = _json_metadata(out.attrs)
    return out


def _shared_id(meta, scalars, saved, continuous=None):
    trials = list(saved.get("trials", [])) if isinstance(saved, Mapping) else []
    if not trials:
        raise ValueError("The source joblib has no ERPA trials.")
    for name in IDS:
        if continuous is not None and name not in continuous:
            continue
        if name not in meta or name not in scalars or any(name not in t for t in trials):
            continue
        pids, sids, tids = (_unique_ids(values) for values in (meta[name], scalars[name], [t[name] for t in trials]))
        if pids is not None and sids is not None and tids is not None and set(pids).issubset(set(sids) & set(tids)):
            for table in (scalars, pd.DataFrame([{k: t.get(k) for k in (*SESSION_IDS, name)} for t in trials])):
                lookup = table.set_index(table[name].map(checked_id_text))
                for _, row in meta.iterrows():
                    other = lookup.loc[checked_id_text(row[name])]
                    for key in SESSION_IDS:
                        if key in row and key in other and pd.notna(row[key]) and pd.notna(other[key]) and checked_id_text(row[key]) != checked_id_text(other[key]):
                            raise ValueError(f"{key} disagrees with the source session.")
            return name
    raise ValueError("No unique trial_uid, trial, or idx shared by packed, joblib and scalars.")


def save_packed_for_viewer(packed, source_session, *, output_dir=None, suffix="_Motifs",
                           overwrite=False, include_measures=(), continuous=None,
                           session_filter=None, angle_reference=None):
    """Save packed motif trials as a separate session that the Viewer can open.

    Three files are written beside the source session. The new
    ``_Continuous.parquet`` contains the table from
    ``packed_to_viewer_frame``. The ``_ERPA.joblib`` and ``_Scalars.csv``
    files are copied unchanged, so full paths stay available. The Viewer
    shows the trials present in all three. The source files are never
    overwritten.

    For pooled packed trials, the session is chosen by its source file when
    that matches ``source_session``. Otherwise pass ``session_filter``.
    Export one session per call. Files are checked with the Viewer's loader
    before they are put in place. A failed replacement restores the old
    export.

    Parameters
    ----------
    packed : MovementTrials
        Prepared trials, as used in the motif search.
    source_session : str or path
        The source session's ``_Continuous.parquet`` file.
    output_dir : str or path or None, optional
        Folder for the new files. None uses the source folder.
    suffix : str, optional
        Text added to the session name. Default is ``"_Motifs"``.
    overwrite : bool, optional
        Replace an earlier export. Default is False.
    include_measures : str or sequence of str, optional
        Extra measures to export, as in ``packed_to_viewer_frame``.
    continuous : pandas.DataFrame or str or path or None, optional
        Source of extra measures. None uses ``source_session``.
    session_filter : dict or None, optional
        Column values that select one session from a pooled set.
    angle_reference : {"chosen_axis", "chosen_port"} or None, optional
        Needed only for packed trials that do not record their reference.

    Returns
    -------
    pathlib.Path
        The new ``_Continuous.parquet`` file. Open it in the Viewer.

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
    >>> from erpa_dynamics.analysis import load_movement_trials
    >>> from erpa_dynamics.analysis.erpa_packed_to_viewer import save_packed_for_viewer
    >>> source = result.save(folder / "processed")["R01_s1_Continuous.parquet"]
    >>> packed = load_movement_trials([source])
    >>> viewer_file = save_packed_for_viewer(packed, source)
    >>> viewer_file.name
    'R01_s1_Motifs_Continuous.parquet'
    >>> sorted(p.name for p in viewer_file.parent.glob("*_Motifs_*"))
    ['R01_s1_Motifs_Continuous.parquet', 'R01_s1_Motifs_ERPA.joblib', 'R01_s1_Motifs_Scalars.csv']
    """
    import joblib
    from erpa.extras.viewer.viewer_core import SessionFiles, validate_session

    source_path = Path(source_session).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    source_dir, stem = _session_stem(source_path)
    if not isinstance(suffix, str) or not suffix.startswith("_") or "/" in suffix or "\\" in suffix:
        raise ValueError("suffix must start with '_' and contain no path separators.")
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be True or False.")
    if session_filter is None and "source_file" in packed.meta:
        matches = [v for v in packed.meta.source_file.dropna().unique()
                   if _session_stem(v) == (source_dir, stem)]
        if len(matches) != 1:
            raise ValueError("source_file does not identify this session; supply an explicit session_filter.")
        session_filter = {"source_file": matches[0]}
    meta = _selected_meta(packed, session_filter)
    for name in (*SESSION_IDS, "source_file"):
        if name in meta and meta[name].nunique(dropna=False) > 1:
            raise ValueError(f"Multiple {name} values; export one session with session_filter.")
    joblib_path, scalar_path = (source_dir / (stem + suffix) for suffix in ("_ERPA.joblib", "_Scalars.csv"))
    for path in (joblib_path, scalar_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing original ERPA companion: {path}")
    saved, scalars = joblib.load(joblib_path), read_identity_csv(scalar_path)
    continuous_path = source_dir / (stem + "_Continuous.parquet")
    if continuous is None and continuous_path.is_file():
        continuous = continuous_path
    continuous = _continuous_table(continuous)
    id_column = _shared_id(meta, scalars, saved, continuous)
    frame = packed_to_viewer_frame(packed, id_column=id_column, continuous=continuous,
                                   include_measures=include_measures, session_filter=session_filter,
                                   angle_reference=angle_reference)
    dest = Path(output_dir).expanduser().resolve() if output_dir is not None else source_dir
    files = SessionFiles(dest, stem + suffix)
    outputs = [files.path(kind) for kind in ("Continuous", "joblib", "scalars")]
    originals = [source_dir / (stem+s) for s in SUFFIXES]
    if any(dst.resolve() == src.resolve() or (dst.exists() and src.exists() and dst.samefile(src))
           for dst in outputs for src in originals):
        raise ValueError("Output paths would overwrite original ERPA companions.")
    if not overwrite and any(path.exists() for path in outputs):
        raise FileExistsError("Export already exists; use a different suffix or overwrite=True.")
    validate_session(files, "Continuous", saved, scalars, frame)
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="_erpa_motifs_", dir=dest) as directory:
        temp = Path(directory)
        staged = [temp / p.name for p in outputs]
        frame.to_parquet(staged[0], index=False)
        shutil.copy2(joblib_path, staged[1])
        shutil.copy2(scalar_path, staged[2])
        install_files(staged, outputs, temp)
    return outputs[0]


__all__ = ["SIGNALS", "COMPARISON_MEASURES", "packed_to_viewer_frame", "save_packed_for_viewer"]

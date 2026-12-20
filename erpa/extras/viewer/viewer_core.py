"""Data and plotting helpers for ERPA Viewer (no Qt dependency).

Saved values are never re-filtered, resampled, normalized, or joined by row order.
Decision-anchored cumulative traces are shifted at display time so they start
at zero at center entry while saved tables remain unchanged.
"""

from __future__ import annotations

from erpa._identity import IDENTITY_COLUMNS, INVALID_ID_TEXT, id_text, read_identity_csv

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
from erpa_dynamics.schema import viewer_measure_catalog
from erpa.spatiotemporal.schema import is_qc_column

from erpa.colors import OKABE_ITO

import numpy as np
import pandas as pd

SUFFIXES = {
    "joblib": "_ERPA.joblib",
    "scalars": "_Scalars.csv",
    "Continuous": "_Continuous.parquet",
}
IDS = ("trial_uid", "trial", "idx")
DEFAULT_HEADING_EVERY = 1
DEFAULT_ALIGNMENT = "saved"

DEFAULT_MEASURES = (
    "choice_axis_progress_norm",
    "lin_speed",
    "choice_axis_velocity_norm_s",
    "cross_track_velocity_norm_s",
    "heading_choice_contrast",
)
MOTIF_DISCOVERY_MEASURES = (
    "head_to_chosen_cos",
    "head_to_chosen_sin",
    "path_to_chosen_cos",
    "path_to_chosen_sin",
    "head_path_alignment",
    "abs_head_yaw_rate",
    "abs_path_turn_rate",
    "lin_speed",
)
LAMA_MOTIF_MEASURES = MOTIF_DISCOVERY_MEASURES
MEASURE_PRESETS: dict[str, tuple[str, ...]] = {
    "Default": DEFAULT_MEASURES,
    "Motif discovery": MOTIF_DISCOVERY_MEASURES,
}
# Signed deviation measures rendered with equal-magnitude y-limits.
SYMMETRIC_LIMIT_MEASURES = frozenset(
    {
        "deviation_from_center_entry_norm",
        "deviation_from_center_exit_norm",
        "axis_position_norm",
        "choice_axis_progress_norm",
        "deviation_unchosen_axis_norm",
        "along_chosen_norm",
        "cross_track_offset_norm",
    }
)
# Decision-anchored cumulative measures include the single pre-entry step into
# center_entry when pre_s > 0. Reset them to zero at center_entry for display in
# the Viewer and plot_erpa_trial without modifying saved tables.
DECISION_CUMULATIVE_RESET_MEASURES = frozenset(
    {
        "decision_cumulative_path_norm",
        "decision_cumulative_abs_choice_axis_motion_norm",
        "decision_cumulative_abs_xtrack_motion_norm",
        "decision_cumulative_abs_lateral_motion_norm",
        "decision_cumulative_abs_path_turn_rad",
        "decision_cumulative_abs_head_turn_rad",
        "decision_cumulative_unchosen_path_norm",
        "decision_time_moving_unchosen_s",
        "decision_time_heading_unchosen_s",
        "decision_low_speed_time_s",
    }
)
EVENTS = ("center_entry", "center_exit", "choice_entry")
# Time-series event colors.
EVENT_COLORS = {
    "center_entry": OKABE_ITO["blue"],
    "center_exit": OKABE_ITO["vermilion"],
    "choice_entry": OKABE_ITO["bluish_green"],
    "reward": OKABE_ITO["reddish_purple"],
}
METADATA = {
    *IDS,
    "trial_key",
    "trial_id",
    "array_row",
    *IDENTITY_COLUMNS,
    "choice",
    "target",
    "cue",
    "trial_type",
    "error",
    "rewarded",
    "frame",
    "framerate",
    "time_s",
    "time_abs_s",
    "time_from_center_exit",
    "time_from_center_entry",
    "sampling",
    "rt",
    "retrieval",
    "t_dev",
    *(e + "_time_s" for e in EVENTS),
}
CATALOG = viewer_measure_catalog()


@dataclass(frozen=True)
class SessionFiles:
    """The three files of one saved session.

    A saved session has ``<stem>_ERPA.joblib``, ``<stem>_Scalars.csv``, and
    ``<stem>_Continuous.parquet`` in one folder. This record contains the
    folder and the shared stem.

    Attributes
    ----------
    directory : pathlib.Path
        Folder that contains the files.
    stem : str
        Shared start of the file names, for example ``"R01_s1"``.

    Examples
    --------
    >>> from pathlib import Path
    >>> from erpa.extras.viewer.viewer_core import SessionFiles
    >>> files = SessionFiles(Path("processed"), "R01_s1")
    >>> files.path("scalars").name
    'R01_s1_Scalars.csv'
    """
    directory: Path
    stem: str

    def path(self, kind: str) -> Path:
        """Return the path of one of the session's files.

        Parameters
        ----------
        kind : {"joblib", "scalars", "Continuous"}
            Which file.

        Returns
        -------
        pathlib.Path
            The file path. The file may not exist.

        Examples
        --------
        >>> from pathlib import Path
        >>> from erpa.extras.viewer.viewer_core import SessionFiles
        >>> SessionFiles(Path("processed"), "R01_s1").path("Continuous").name
        'R01_s1_Continuous.parquet'
        """
        return self.directory / (self.stem + SUFFIXES[kind])

    def available(self) -> list[str]:
        """List the frame-by-frame tables that exist for this session.

        Returns
        -------
        list of str
            ``["Continuous"]`` when the ``_Continuous.parquet`` file exists,
            otherwise an empty list.

        Examples
        --------
        >>> import pathlib, tempfile
        >>> from erpa.extras.viewer.viewer_core import SessionFiles
        >>> folder = pathlib.Path(tempfile.mkdtemp())
        >>> files = SessionFiles(folder, "R01_s1")
        >>> files.available()
        []
        >>> files.path("Continuous").touch()
        >>> files.available()
        ['Continuous']
        """
        return [r for r in ("Continuous",) if self.path(r).is_file()]


def resolve_session(path: str | Path) -> SessionFiles:
    """Find a saved session from any one of its files.

    Parameters
    ----------
    path : str or path
        Any file of the session: ``_ERPA.joblib``, ``_Scalars.csv``, or
        ``_Continuous.parquet``. Names are case-sensitive.

    Returns
    -------
    SessionFiles
        The session's folder and stem.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file name does not end in a session suffix.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> from erpa.extras.viewer.viewer_core import resolve_session
    >>> folder = pathlib.Path(tempfile.mkdtemp())
    >>> (folder / "R01_s1_Scalars.csv").touch()
    >>> files = resolve_session(folder / "R01_s1_Scalars.csv")
    >>> files.stem, files.path("joblib").name
    ('R01_s1', 'R01_s1_ERPA.joblib')
    """
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(str(p))
    for suffix in SUFFIXES.values():
        if p.name.endswith(suffix):
            stem = p.name[: -len(suffix)]
            if stem:
                return SessionFiles(p.parent, stem)
    raise ValueError(
        "Choose a *_ERPA.joblib, *_Scalars.csv, or *_Continuous.parquet file. "
        "Companion names are case-sensitive."
    )


def discover_sessions(directory: str | Path) -> list[SessionFiles]:
    """List every saved session in a folder.

    A session is listed when any of its three files is present.

    Parameters
    ----------
    directory : str or path
        Folder to search. Subfolders are not searched.

    Returns
    -------
    list of SessionFiles
        One entry per session stem, in sorted order.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> from erpa.extras.viewer.viewer_core import discover_sessions
    >>> folder = pathlib.Path(tempfile.mkdtemp())
    >>> for name in ("R01_s1_ERPA.joblib", "R01_s1_Scalars.csv", "R02_s1_ERPA.joblib"):
    ...     (folder / name).touch()
    >>> [files.stem for files in discover_sessions(folder)]
    ['R01_s1', 'R02_s1']
    """
    directory = Path(directory)
    stems = set()
    for suffix in SUFFIXES.values():
        for p in directory.glob("*" + suffix):
            stems.add(p.name[: -len(suffix)])
    return [SessionFiles(directory, s) for s in sorted(stems)]


def _usable_id(frame: pd.DataFrame, column: str, unique: bool) -> bool:
    if column not in frame or frame[column].isna().any():
        return False
    s = frame[column].map(id_text)
    if s.isin(INVALID_ID_TEXT).any():
        return False
    return not (unique and s.duplicated().any())


def select_id(trials: list[dict], scalars: pd.DataFrame, signals: pd.DataFrame) -> str:
    """Choose the trial-name column shared by a session's three files.

    The candidates are ``trial_uid``, ``trial``, and ``idx``, in that order.
    A column is chosen when it is complete and unique in the trials and the
    trial table, present in the frame table, and shares at least one trial
    across all three. Trials are never matched by row position.

    Parameters
    ----------
    trials : list of dict
        Trials from the ``_ERPA.joblib`` file.
    scalars : pandas.DataFrame
        The trial table.
    signals : pandas.DataFrame
        The frame-by-frame table.

    Returns
    -------
    str
        The chosen column name.

    Raises
    ------
    ValueError
        If no column works.

    Examples
    --------
    >>> import pandas as pd
    >>> from erpa.extras.viewer.viewer_core import select_id
    >>> trials = [{"trial": 1}, {"trial": 2}]
    >>> scalars = pd.DataFrame({"trial": [1, 2], "rt": [0.4, 0.5]})
    >>> signals = pd.DataFrame({"trial": [1, 1, 2, 2], "time_s": [0.0, 0.04, 0.0, 0.04]})
    >>> select_id(trials, scalars, signals)
    'trial'
    """
    meta = pd.DataFrame([{k: t.get(k) for k in IDS} for t in trials])
    for k in IDS:
        if (
            _usable_id(meta, k, True)
            and _usable_id(scalars, k, True)
            and _usable_id(signals, k, False)
        ):
            sets = [set(d[k].map(id_text)) for d in (meta, scalars, signals)]
            if sets[0] & sets[1] & sets[2]:
                return k
    raise ValueError(
        "No valid shared unique trial ID across joblib, scalars, and signals. "
        "Expected trial_uid, trial, or idx; row-position matching is forbidden."
    )


def constant_event(g: pd.DataFrame, name: str) -> float:
    """Return an event time that must be the same in every row of one trial.

    Parameters
    ----------
    g : pandas.DataFrame
        One trial's rows of a frame-by-frame table.
    name : str
        Event-time column, for example ``"center_exit_time_s"``.

    Returns
    -------
    float
        The event time, in seconds. NaN when the column is missing or
        empty.

    Raises
    ------
    ValueError
        If the value changes within the trial, which points to mixed-up
        trial names.

    Examples
    --------
    >>> import pandas as pd
    >>> from erpa.extras.viewer.viewer_core import constant_event
    >>> rows = pd.DataFrame({"time_s": [0.0, 0.04, 0.08], "center_exit_time_s": 0.28})
    >>> constant_event(rows, "center_exit_time_s"), constant_event(rows, "choice_entry_time_s")
    (0.28, nan)
    """
    if name not in g:
        return float("nan")
    x = pd.to_numeric(g[name], errors="coerce").to_numpy(float)
    good = x[np.isfinite(x)]
    if not len(good):
        return float("nan")
    if not np.allclose(good, good[0], atol=1e-8, rtol=0):
        raise ValueError(f"{name} changes within a trial; check trial IDs.")
    return float(good[0])


@dataclass
class SessionData:
    """A loaded and checked session, ready for the Viewer.

    ``load_viewer_session`` returns this record. Only trials present in all
    three files are kept, matched by the column in ``id_column``.

    Attributes
    ----------
    files : SessionFiles
        The session's files.
    representation : str
        The frame table used, ``"Continuous"``.
    saved : dict
        The contents of the ``_ERPA.joblib`` file.
    scalars : pandas.DataFrame
        The trial table, indexed by trial key.
    signals : pandas.DataFrame
        The frame-by-frame table.
    id_column : str
        Column used to match trials across the files.
    keys : list of str
        Keys of the matched trials, in session order.
    trials_by_key, scalar_by_key, rows_by_key
        Look-ups from trial key to the trial, its trial-table row, and its
        frame-table rows.
    warnings : list of str
        Notes about unmatched trials.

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
    >>> written = result.save(folder / "processed")
    >>> session_file = written["R01_s1_ERPA.joblib"]
    >>> from erpa.extras.viewer.viewer_core import load_viewer_session, resolve_session
    >>> data = load_viewer_session(resolve_session(session_file))
    >>> data.id_column, len(data.keys)
    ('trial_uid', 8)
    >>> data.keys[0]
    '["R01","s1",1]'
    """
    files: SessionFiles
    representation: str
    saved: dict
    scalars: pd.DataFrame
    signals: pd.DataFrame
    id_column: str
    keys: list[str]
    trials_by_key: dict[str, dict]
    scalar_by_key: pd.DataFrame
    rows_by_key: dict[str, np.ndarray]
    warnings: list[str]

    def trial(self, key: str) -> tuple[dict, pd.Series, pd.DataFrame]:
        """Return one trial's saved record, trial-table row, and frame rows.

        Parameters
        ----------
        key : str
            A trial key from ``keys``.

        Returns
        -------
        trial : dict
            The saved trial.
        scalar : pandas.Series
            Its trial-table row.
        frames : pandas.DataFrame
            Its frame-by-frame rows, in time order.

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
        >>> written = result.save(folder / "processed")
        >>> session_file = written["R01_s1_ERPA.joblib"]
        >>> from erpa.extras.viewer.viewer_core import load_viewer_session, resolve_session
        >>> data = load_viewer_session(resolve_session(session_file))
        >>> trial, scalar, frames = data.trial(data.keys[2])
        >>> trial["trial"], float(scalar["rt"]), frames.shape[0]
        (3, 0.5, 25)
        """
        g = self.signals.iloc[self.rows_by_key[key]].sort_values(
            "time_s", kind="stable"
        )
        return self.trials_by_key[key], self.scalar_by_key.loc[key], g


def validate_session(
    files: SessionFiles,
    representation: str,
    saved: dict,
    scalars: pd.DataFrame,
    signals: pd.DataFrame,
) -> SessionData:
    """Check a session's three tables against each other and build the Viewer record.

    Trials are matched by a shared name column, never by row order. For
    every matched trial, shared labels such as ``choice`` and ``error`` must
    agree, frame times must be finite and unique, event times must be in
    order, and frame numbers must fit the saved path. A pooled file from
    ``merge_processed_sessions`` is refused, because it contains several port
    layouts.

    Parameters
    ----------
    files : SessionFiles
        The session's files.
    representation : str
        Frame table to use. Only ``"Continuous"`` is supported.
    saved : dict
        Contents of the ``_ERPA.joblib`` file.
    scalars : pandas.DataFrame
        The trial table.
    signals : pandas.DataFrame
        The frame-by-frame table.

    Returns
    -------
    SessionData
        The checked session.

    Raises
    ------
    ValueError
        If any check fails.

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
    >>> written = result.save(folder / "processed")
    >>> session_file = written["R01_s1_ERPA.joblib"]
    >>> import joblib
    >>> from erpa._identity import read_identity_csv
    >>> from erpa.extras.viewer.viewer_core import resolve_session, validate_session
    >>> files = resolve_session(session_file)
    >>> data = validate_session(files, "Continuous", joblib.load(files.path("joblib")),
    ...                         read_identity_csv(files.path("scalars")),
    ...                         pd.read_parquet(files.path("Continuous")))
    >>> len(data.keys), data.warnings
    (8, [])
    """
    if representation != "Continuous":
        raise ValueError("Only the 'Continuous' representation is supported.")
    if not isinstance(saved, Mapping) or "trials" not in saved:
        raise ValueError("Expected an ERPA session dictionary with saved['trials'].")
    if saved.get("format") == "erpa_pooled_sessions_v1":
        raise ValueError("This joblib contains multiple session geometries. Open an individual session's companions in the Viewer.")
    trials = list(saved["trials"])
    if not trials or not all(isinstance(t, Mapping) for t in trials):
        raise ValueError("saved['trials'] must contain trial dictionaries.")
    if scalars.empty or signals.empty:
        raise ValueError("The scalar or signal table is empty.")
    if "time_s" not in signals:
        raise ValueError("The signal table must contain its native time_s column.")
    signals = signals.reset_index(drop=True).copy()
    # Populate chosen-mirrored sine/cosine projections on the fly for older
    # continuous files that saved only the angle columns.
    if "head_angle_chosen_rad" in signals.columns:
        _h = pd.to_numeric(signals["head_angle_chosen_rad"], errors="coerce").to_numpy(dtype=float)
        if "head_to_chosen_cos" not in signals.columns:
            signals["head_to_chosen_cos"] = np.cos(_h)
        if "head_to_chosen_sin" not in signals.columns:
            signals["head_to_chosen_sin"] = np.sin(_h)
    if "path_angle_chosen_rad" in signals.columns:
        _p = pd.to_numeric(signals["path_angle_chosen_rad"], errors="coerce").to_numpy(dtype=float)
        if "path_to_chosen_cos" not in signals.columns:
            signals["path_to_chosen_cos"] = np.cos(_p)
        if "path_to_chosen_sin" not in signals.columns:
            signals["path_to_chosen_sin"] = np.sin(_p)
    scalars = scalars.copy()
    id_col = select_id(trials, scalars, signals)
    trial_map = {id_text(t[id_col]): t for t in trials}
    scalars.index = scalars[id_col].map(id_text)
    scalars.index.name = "_viewer_id"
    series_ids = signals[id_col].map(id_text)
    rows = {
        str(k): np.asarray(ix, int)
        for k, ix in series_ids.groupby(series_ids, sort=False).groups.items()
    }
    common = set(trial_map) & set(scalars.index) & set(rows)
    keys = [id_text(t[id_col]) for t in trials if id_text(t[id_col]) in common]
    messages = []
    if not keys:
        raise ValueError("No trials match all three files.")
    counts = (len(trials), len(scalars), len(rows))
    if counts != (len(keys),) * 3:
        messages.append(
            f"Matched {len(keys)} trials; joblib/scalars/signals counts = {counts}. "
            "Unmatched trials are not plotted."
        )
    # Cross-check *all* shared identifiers: do not accept a convenient but wrong join.
    for key in keys:
        t = trial_map[key]
        s = scalars.loc[key]
        g = signals.iloc[rows[key]]
        times = pd.to_numeric(g.time_s, errors="coerce").to_numpy(float)
        if not np.isfinite(times).all() or len(np.unique(times)) != len(times):
            raise ValueError(f"Trial {key}: nonfinite or repeated time_s values.")
        xy = np.asarray(t.get("centroid"), float)
        if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy):
            raise ValueError(
                f"Trial {key}: saved centroid must have shape (frames, 2)."
            )
        for col in (*IDS, "choice", "error", "target", "trial_type"):
            values = []
            for obj in (t, s):
                if col in obj and pd.notna(obj[col]) and id_text(obj[col]) != "-1":
                    values.append(id_text(obj[col]))
            if col in g:
                vals = {id_text(v) for v in g[col].dropna() if id_text(v) != "-1"}
                if len(vals) > 1:
                    raise ValueError(
                        f"Trial {key}: {col} varies within the signal rows."
                    )
                values.extend(vals)
            if len(set(values)) > 1:
                raise ValueError(
                    f"Trial {key}: {col} disagrees between files: {values}."
                )
        # Event columns are relative to time_s, not absolute behavior timestamps.
        es = [constant_event(g, e + "_time_s") for e in EVENTS]
        if np.isfinite(es).all() and (es[0] > es[1] + 1e-8 or es[1] > es[2] + 1e-8):
            raise ValueError(f"Trial {key}: event times are out of order.")
        if "frame" in g:
            f = pd.to_numeric(g.frame, errors="coerce").to_numpy(float)
            if (
                not np.isfinite(f).all()
                or not np.allclose(f, np.round(f))
                or np.any(f < 0)
                or np.any(f >= len(xy))
            ):
                raise ValueError(
                    f"Trial {key}: local frame indices do not fit the saved trajectory."
                )
    return SessionData(
        files,
        representation,
        dict(saved),
        scalars,
        signals,
        id_col,
        keys,
        trial_map,
        scalars,
        rows,
        messages,
    )


def load_viewer_session(files: SessionFiles, representation: str = "Continuous") -> SessionData:
    """Read and check a saved session for the Viewer.

    Load only joblib files that you trust. Loading a joblib file can run
    code stored in it.

    Parameters
    ----------
    files : SessionFiles
        The session's files, from ``resolve_session``.
    representation : str, optional
        Frame table to use. Default is ``"Continuous"``.

    Returns
    -------
    SessionData
        The checked session.

    Raises
    ------
    FileNotFoundError
        If a file is missing.
    ValueError
        If the files disagree. See ``validate_session``.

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
    >>> written = result.save(folder / "processed")
    >>> session_file = written["R01_s1_ERPA.joblib"]
    >>> from erpa.extras.viewer.viewer_core import load_viewer_session, resolve_session
    >>> data = load_viewer_session(resolve_session(session_file))
    >>> type(data).__name__, len(data.keys)
    ('SessionData', 8)
    """
    import joblib

    for kind in ("joblib", "scalars", representation):
        if not files.path(kind).is_file():
            raise FileNotFoundError(f"Missing companion file: {files.path(kind)}")
    saved = joblib.load(files.path("joblib"))
    scalar = read_identity_csv(files.path("scalars"))
    try:
        signals = pd.read_parquet(files.path(representation))
    except ImportError as exc:
        raise ImportError(
            "Install pyarrow in the ERPA environment, restart Python, and reopen the viewer."
        ) from exc
    return validate_session(files, representation, saved, scalar, signals)


def available_measures(data: SessionData) -> list[str]:
    """List the frame-by-frame signals that the Viewer can plot for a session.

    Identity columns, times, events, quality checks, and text columns are
    left out.

    Parameters
    ----------
    data : SessionData
        A loaded session.

    Returns
    -------
    list of str
        Signal names, in table order.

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
    >>> written = result.save(folder / "processed")
    >>> session_file = written["R01_s1_ERPA.joblib"]
    >>> from erpa.extras.viewer.viewer_core import (available_measures,
    ...     load_viewer_session, resolve_session)
    >>> names = available_measures(load_viewer_session(resolve_session(session_file)))
    >>> len(names), "lin_speed" in names, "time_s" in names
    (31, True, False)
    """
    metadata = METADATA | set(data.signals.attrs.get("viewer_metadata_columns", []))
    columns = [
        c
        for c in data.signals
        if c not in metadata
        and not c.startswith("Unnamed:")
        and not is_qc_column(c)
        and pd.api.types.is_numeric_dtype(data.signals[c])
    ]
    return list(dict.fromkeys(columns))


def default_measures(data: SessionData) -> list[str]:
    """Return the signals the Viewer shows first.

    A table exported by ``packed_to_viewer_frame`` names its own panel.
    Otherwise the standard Viewer signals are used. Signals the session
    lacks are left out.

    Parameters
    ----------
    data : SessionData
        A loaded session.

    Returns
    -------
    list of str
        Signal names, in display order.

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
    >>> written = result.save(folder / "processed")
    >>> session_file = written["R01_s1_ERPA.joblib"]
    >>> from erpa.extras.viewer.viewer_core import (default_measures,
    ...     load_viewer_session, resolve_session)
    >>> default_measures(load_viewer_session(resolve_session(session_file)))
    ['choice_axis_progress_norm', 'lin_speed', 'choice_axis_velocity_norm_s', 'cross_track_velocity_norm_s', 'heading_choice_contrast']
    """
    available = available_measures(data)
    names = data.signals.attrs.get("viewer_default_measures", DEFAULT_MEASURES)
    if not isinstance(names, (list, tuple)) or not all(isinstance(n, str) for n in names):
        names = DEFAULT_MEASURES
    return list(dict.fromkeys(name for name in names if name in available))


def phenotype_column(data: SessionData) -> str | None:
    """Return the name of the phenotype column of the trial table, if any.

    Parameters
    ----------
    data : SessionData
        A loaded session.

    Returns
    -------
    str or None
        ``"phenotype"`` or ``"phenotype_label"`` when present, else None.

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
    >>> written = result.save(folder / "processed")
    >>> session_file = written["R01_s1_ERPA.joblib"]
    >>> from erpa.extras.viewer.viewer_core import (load_viewer_session,
    ...     phenotype_column, resolve_session)
    >>> data = load_viewer_session(resolve_session(session_file))
    >>> phenotype_column(data) is None
    True
    >>> data.scalars["phenotype"] = "Direct"
    >>> phenotype_column(data)
    'phenotype'
    """
    for col in ("phenotype", "phenotype_label"):
        if col in data.scalars.columns:
            return col
    return None


def sortable_scalar_columns(data: SessionData) -> list[str]:
    """List the numeric trial-table columns that can sort trials in the Viewer.

    Identity, label, and True or False columns are left out.

    Parameters
    ----------
    data : SessionData
        A loaded session.

    Returns
    -------
    list of str
        Column names, in table order.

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
    >>> written = result.save(folder / "processed")
    >>> session_file = written["R01_s1_ERPA.joblib"]
    >>> from erpa.extras.viewer.viewer_core import (load_viewer_session,
    ...     resolve_session, sortable_scalar_columns)
    >>> columns = sortable_scalar_columns(load_viewer_session(resolve_session(session_file)))
    >>> "peak_lin_vel" in columns, "trial" in columns
    (True, False)
    """
    skip = set(METADATA)
    out = []
    for col in data.scalars.columns:
        if col in skip or str(col).startswith("Unnamed:"):
            continue
        vals = data.scalars[col]
        if pd.api.types.is_bool_dtype(vals):
            continue
        if pd.api.types.is_numeric_dtype(vals):
            out.append(col)
    return out


def has_trial_type_column(data: SessionData) -> bool:
    """Tell whether the session contains a usable ``trial_type`` label.

    Parameters
    ----------
    data : SessionData
        A loaded session.

    Returns
    -------
    bool
        True when ``trial_type`` has at least one value in the trial table
        or the saved trials.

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
    >>> written = result.save(folder / "processed")
    >>> session_file = written["R01_s1_ERPA.joblib"]
    >>> from erpa.extras.viewer.viewer_core import (has_trial_type_column,
    ...     load_viewer_session, resolve_session)
    >>> has_trial_type_column(load_viewer_session(resolve_session(session_file)))
    False
    """
    if "trial_type" in data.scalars.columns:
        vals = pd.to_numeric(data.scalars["trial_type"], errors="coerce")
        if vals.notna().any():
            return True
    for t in data.trials_by_key.values():
        if "trial_type" in t and pd.notna(t["trial_type"]):
            return True
    return False


def filter_trial_keys(
    data: SessionData,
    *,
    outcome: str = "all",
    phenotype: str = "all",
    sort_by: str | None = None,
    descending: bool = False,
) -> list[str]:
    """Choose and order the trials shown in the Viewer's list.

    Parameters
    ----------
    data : SessionData
        A loaded session.
    outcome : {"all", "correct", "error", "single", "dual"}, optional
        ``"correct"`` and ``"error"`` keep trials by ``error``. ``"single"``
        and ``"dual"`` keep trials with ``trial_type`` 0 or 1. Default is
        ``"all"``.
    phenotype : str, optional
        Keep only trials with this phenotype. Default is ``"all"``.
    sort_by : str or None, optional
        Trial-table column to sort by. Missing values go last. None keeps
        session order.
    descending : bool, optional
        Sort from largest to smallest. Default is False.

    Returns
    -------
    list of str
        The kept trial keys.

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
    >>> written = result.save(folder / "processed")
    >>> session_file = written["R01_s1_ERPA.joblib"]
    >>> from erpa.extras.viewer.viewer_core import (filter_trial_keys,
    ...     load_viewer_session, resolve_session)
    >>> data = load_viewer_session(resolve_session(session_file))
    >>> filter_trial_keys(data, outcome="error")
    ['["R01","s1",5]', '["R01","s1",8]']
    """
    pcol = phenotype_column(data)
    kept = []
    for key in data.keys:
        t = data.trials_by_key[key]
        s = data.scalar_by_key.loc[key]
        err = s.get("error", t.get("error", np.nan))
        err_num = pd.to_numeric(err, errors="coerce")
        ttype = s.get("trial_type", t.get("trial_type", np.nan))
        ttype_num = pd.to_numeric(ttype, errors="coerce")
        if outcome == "correct" and not (pd.notna(err_num) and float(err_num) == 0):
            continue
        if outcome == "error" and not (pd.notna(err_num) and float(err_num) == 1):
            continue
        if outcome == "single" and not (pd.notna(ttype_num) and float(ttype_num) == 0):
            continue
        if outcome == "dual" and not (pd.notna(ttype_num) and float(ttype_num) == 1):
            continue
        if phenotype != "all" and pcol is not None:
            val = s.get(pcol)
            if pd.isna(val) or str(val) != str(phenotype):
                continue
        kept.append(key)

    if sort_by and sort_by in data.scalar_by_key.columns:
        def _sort_key(k):
            v = pd.to_numeric(data.scalar_by_key.loc[k, sort_by], errors="coerce")
            if pd.isna(v) or not np.isfinite(float(v)):
                return (1, 0.0)
            return (0, -float(v) if descending else float(v))

        kept.sort(key=_sort_key)
    return kept


def measure_info(name: str, representation: str = "Continuous", attrs: Mapping | None = None) -> dict:
    """Return the label, unit, and description of a signal for display.

    Units are filled in from the table's saved units. Signals exported for
    motif search are labeled with their angle reference. Unknown columns get
    a plain label and the note that they are plotted as saved.

    Parameters
    ----------
    name : str
        Signal name.
    representation : str, optional
        Frame table, ``"Continuous"``. Default is ``"Continuous"``.
    attrs : dict or None, optional
        The frame table's ``attrs``, which contain its units.

    Returns
    -------
    dict
        ``label``, ``unit``, ``family``, ``description``, and display
        settings.

    Examples
    --------
    >>> from erpa.extras.viewer.viewer_core import measure_info
    >>> info = measure_info("lin_speed", attrs={"linear_unit": "cm"})
    >>> info["label"], info["unit"]
    ('Linear speed', 'cm/s')
    >>> measure_info("my_custom_signal")["label"]
    'my custom signal'
    """
    attrs = attrs or {}
    info = dict(CATALOG.get(name, {}))
    if not info and name == "decision_cumulative_abs_lateral_motion_norm":
        info = dict(CATALOG.get("decision_cumulative_abs_xtrack_motion_norm", {}))
    export = attrs.get("erpa_movement_export", {})
    if representation == "Continuous" and export:
        from erpa_dynamics.analysis.movement_motifs import MOVEMENT_SIGNALS, MOVEMENT_UNITS, movement_labels
        if name in MOVEMENT_SIGNALS:
            reference = export.get("angle_reference")
            labels = dict(zip(MOVEMENT_SIGNALS, movement_labels(reference)))
            units = dict(zip(MOVEMENT_SIGNALS, MOVEMENT_UNITS))
            info.update(label=labels[name], unit=units[name], family="Movement motifs",
                        wrapped=False, plot_kind="line", coordinate_frame=reference,
                        description=("Unscaled exported movement signal. " +
                            ("Angles use the chosen-side axis frame, zero at the choice-axis perpendicular. "
                             if reference == "chosen_axis" else
                             "Angles use the instantaneous centroid-to-chosen-port bearing. ") +
                            "Extra display measures do not change the motif search."))
    info.setdefault("label", name.replace("_", " "))
    info.setdefault("family", "Additional saved signals")
    info.setdefault(
        "description", "Saved column; plotted without numerical modification."
    )
    unit = info.get("unit", "saved units")
    if name == "head_yaw_rate":
        info["label"] = "Head yaw velocity (signed)"
        info["description"] = "Signed derivative of smoothed, unwrapped head angle."
    elif name == "heading_choice_contrast":
        info["label"] = "Heading choice contrast"
    if name.startswith("lin_"):
        linear_unit = attrs.get("linear_unit", "saved linear unit")
        if attrs.get("lin_speed_source") == "derived_centroid_px_s":
            linear_unit = attrs.get("coordinate_unit", "px")
        unit = unit.replace("{linear}", str(linear_unit))
    unit = unit.replace("{coord}", str(attrs.get("coordinate_unit", "px")))
    unit = unit.replace("{linear}", str(attrs.get("linear_unit", "saved linear unit")))
    info["unit"] = unit
    return info


def plot_clock(
    g: pd.DataFrame, align: str, attrs: Mapping
) -> tuple[np.ndarray, dict, str]:
    """Return a trial's frame times shifted so a chosen event is at zero.

    Parameters
    ----------
    g : pandas.DataFrame
        One trial's frame-by-frame rows, with ``time_s`` and event-time
        columns, in seconds.
    align : {"saved", "center_entry", "center_exit", "choice_entry"}
        Event at time zero. ``"saved"`` keeps the saved time origin.
    attrs : dict
        The frame table's ``attrs``, used to name the saved origin.

    Returns
    -------
    time : numpy.ndarray
        Shifted frame times, in seconds.
    events : dict of str to float
        Shifted event times, in seconds.
    label : str
        Axis label, such as ``"Time from center exit (s)"``.

    Raises
    ------
    ValueError
        If the chosen event is missing or ``align`` is unknown.

    Examples
    --------
    >>> import pandas as pd
    >>> from erpa.extras.viewer.viewer_core import plot_clock
    >>> rows = pd.DataFrame({"time_s": [0.0, 0.04, 0.08], "center_entry_time_s": 0.0,
    ...                      "center_exit_time_s": 0.04, "choice_entry_time_s": 0.08})
    >>> time, events, label = plot_clock(rows, "center_exit", {})
    >>> time.round(2), label
    (array([-0.04,  0.  ,  0.04]), 'Time from center exit (s)')
    """
    events = {e: constant_event(g, e + "_time_s") for e in EVENTS}
    if align == "saved":
        shift = 0.0
        origin = attrs.get("time_zero", attrs.get("start_event", "saved origin"))
        # Prefer explicit per-trial zero markers; never infer from negative time alone.
        zero = [e for e, v in events.items() if np.isfinite(v) and abs(v) < 1e-8]
        if len(zero) == 1:
            origin = zero[0]
        label = "Time from " + str(origin).replace("_", " ") + " (s)"
    elif align in EVENTS:
        shift = events[align]
        if not np.isfinite(shift):
            raise ValueError(
                f"{align}_time_s is missing: cannot realign this trial safely."
            )
        label = "Time from " + align.replace("_", " ") + " (s)"
    else:
        raise ValueError(f"Unknown time alignment: {align}")
    return (
        g.time_s.to_numpy(float) - shift,
        {e: v - shift for e, v in events.items()},
        label,
    )



def display_signal_values(
    g: pd.DataFrame, name: str, y: np.ndarray
) -> np.ndarray:
    """Return signal values ready for Viewer and trial-plot display.

    Decision-anchored cumulative traces include the single step into the
    center-entry frame when pre-entry context is saved. For display only,
    subtract that center-entry offset from samples at and after center entry
    so the plotted trace starts at zero at center entry while saved tables
    remain unchanged.

    Parameters
    ----------
    g : pandas.DataFrame
        One trial's frame-by-frame rows, with ``time_s`` and
        ``center_entry_time_s``, in seconds.
    name : str
        Signal column name.
    y : array_like
        Saved signal values, one per row of ``g``.

    Returns
    -------
    numpy.ndarray
        Display values, with decision-cumulative traces anchored to zero at
        center entry.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa.extras.viewer.viewer_core import display_signal_values
    >>> rows = pd.DataFrame({"time_s": [-0.04, 0.0, 0.04, 0.08],
    ...                      "center_entry_time_s": 0.0})
    >>> raw = np.array([0.0, 0.03, 0.15, 0.40])
    >>> display_signal_values(rows, "decision_cumulative_path_norm", raw).round(2)
    array([0.  , 0.  , 0.12, 0.37])
    >>> display_signal_values(rows, "lin_speed", raw).round(2)
    array([0.  , 0.03, 0.15, 0.4 ])
    """
    arr = np.asarray(y, dtype=float).copy()
    if name not in DECISION_CUMULATIVE_RESET_MEASURES or "time_s" not in g:
        return arr
    entry_s = constant_event(g, "center_entry_time_s")
    if not np.isfinite(entry_s):
        return arr
    t_raw = pd.to_numeric(g["time_s"], errors="coerce").to_numpy(dtype=float)
    if t_raw.shape != arr.shape:
        return arr
    post = np.isfinite(t_raw) & (t_raw >= entry_s - 1e-12)
    if not post.any():
        return arr
    i0 = int(np.flatnonzero(post)[0])
    baseline = arr[i0]
    if not np.isfinite(baseline) or baseline == 0.0:
        return arr
    pre = np.isfinite(t_raw) & (t_raw < entry_s - 1e-12) & np.isfinite(arr)
    arr[pre] = 0.0
    post_valid = post & np.isfinite(arr)
    arr[post_valid] = np.maximum(arr[post_valid] - baseline, 0.0)
    return arr


def broken_line(
    t: np.ndarray, y: np.ndarray, wrapped: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Insert breaks in a signal at time gaps so a plot does not join across them.

    A NaN point is inserted after any step longer than 1.75 times the
    typical frame interval. For a wrapped angle, a break is also inserted
    where the value jumps by more than pi. No sample is removed.

    Parameters
    ----------
    t : array_like
        Sample times, in seconds.
    y : array_like
        Signal values, one per time.
    wrapped : bool, optional
        True for an angle wrapped to one turn, in radians. Default is False.

    Returns
    -------
    t_out, y_out : numpy.ndarray
        Times and values with NaN breaks inserted.

    Examples
    --------
    A gap between 0.08 s and 0.20 s gets a break.

    >>> import numpy as np
    >>> from erpa.extras.viewer.viewer_core import broken_line
    >>> t, y = broken_line(np.array([0.0, 0.04, 0.08, 0.20, 0.24]),
    ...                    np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    >>> t
    array([0.  , 0.04, 0.08,  nan, 0.2 , 0.24])
    """
    t, y = np.asarray(t, float), np.asarray(y, float)
    if len(t) < 2:
        return t.copy(), y.copy()
    dt = np.diff(t)
    typical = np.median(dt[dt > 0])
    split = dt > 1.75 * typical
    if wrapped:
        split |= np.abs(np.diff(y)) > np.pi
    after = set(np.flatnonzero(split).tolist())
    tx, yy = [], []
    for i in range(len(t)):
        tx.append(t[i])
        yy.append(y[i])
        if i in after:
            tx.append(np.nan)
            yy.append(np.nan)
    return np.asarray(tx), np.asarray(yy)


def build_figure(
    data: SessionData,
    key: str,
    measures: list[str],
    align: str = DEFAULT_ALIGNMENT,
    *,
    heading_every: int = DEFAULT_HEADING_EVERY,
    compact_labels: bool = True,
    trajectory_range: str = "default",
    crop_signals: bool = False,
    crop_margin_s: float = 0.05,
    figure=None,
):
    """Draw one trial's path with head direction, and its signal panels.

    The figure has a top-down path with head direction marks, and one panel
    per signal with event markers. ``trajectory_range="full"`` draws the
    whole saved path. ``"decision"`` draws center entry through choice
    entry only. Both events must be valid frames in order. A missing event
    raises an error instead of drawing the full path. This choice never
    crops the signal panels or changes any saved value.

    Parameters
    ----------
    data : SessionData
        A loaded session.
    key : str
        Trial key from ``data.keys``.
    measures : list of str
        Signals to plot, in order.
    align : str, optional
        Event at time zero: ``"saved"``, ``"center_entry"``,
        ``"center_exit"``, or ``"choice_entry"``. Default is ``"saved"``.
    heading_every : int, optional
        Draw head direction every this many frames. Default is 1.
    compact_labels : bool, optional
        Use short signal labels. Default is True.
    trajectory_range : {"default", "decision", "full"}, optional
        Path span to draw. ``"default"`` matches the time shown in the
        continuous plots, ``"decision"`` draws center entry through choice
        entry, and ``"full"`` draws the entire saved trajectory. Default is
        ``"default"``.
    crop_signals : bool, optional
        Limit signal panels to the decision window plus ``crop_margin_s``.
        Default is False.
    crop_margin_s : float, optional
        Margin around the decision window when cropping, in seconds.
        Default is 0.05.
    figure : matplotlib.figure.Figure or None, optional
        An empty figure to draw into. The Viewer leaves it unset. Default is
        None.

    Returns
    -------
    matplotlib.figure.Figure
        The figure. The signal panels are in ``fig.erpa_viewer_signal_axes``.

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
    >>> written = result.save(folder / "processed")
    >>> session_file = written["R01_s1_ERPA.joblib"]
    >>> import matplotlib.pyplot as plt
    >>> from erpa.extras.viewer.viewer_core import (build_figure,
    ...     load_viewer_session, resolve_session)
    >>> data = load_viewer_session(resolve_session(session_file))
    >>> fig = build_figure(data, data.keys[2], ["lin_speed"], align="center_exit")
    >>> len(fig.erpa_viewer_signal_axes)
    1
    >>> plt.close(fig)
    """
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from erpa.plotting._trajectory_renderer import (
        draw_trajectory,
        get_saved_ports,
        get_node_names,
        get_saved_pixel_to_cm,
        transform_xy,
        DEFAULT_HEAD_LENGTH_PX,
        _event_frame,
        _heading_array,
        _xy,
    )

    if not isinstance(trajectory_range, str) or trajectory_range not in (
        "default",
        "decision",
        "full",
    ):
        raise ValueError("trajectory_range must be 'default', 'decision', or 'full'.")
    if not measures:
        raise ValueError("Select at least one available measure (the viewer starts with six).")
    trial, scalar, g = data.trial(key)
    ports = get_saved_ports(data.saved)
    node_names = get_node_names(data.saved, trial)
    pixel_to_cm = get_saved_pixel_to_cm(data.saved)
    t, plot_events, xlabel = plot_clock(g, align, data.signals.attrs)
    crop_active = False
    x_bounds: tuple[float, float] | None = None
    if len(t) > 1:
        x_lo, x_hi = float(t[0]), float(t[-1])
        if (
            crop_signals
            and np.isfinite(plot_events.get("center_entry", np.nan))
            and np.isfinite(plot_events.get("choice_entry", np.nan))
        ):
            margin = max(0.0, float(crop_margin_s))
            c_lo = max(x_lo, float(plot_events["center_entry"]) - margin)
            c_hi = min(x_hi, float(plot_events["choice_entry"]) + margin)
            if c_hi > c_lo:
                x_lo, x_hi = c_lo, c_hi
                crop_active = True
        x_bounds = (x_lo, x_hi)

    n_frames = len(_xy(trial["centroid"], "Saved centroid"))
    trajectory_window = None
    if trajectory_range == "default":
        if "frame" in g:
            sub_g = g
            if crop_active and x_bounds is not None and len(t) == len(g):
                in_win = (t >= x_bounds[0]) & (t <= x_bounds[1])
                if in_win.any():
                    sub_g = g.loc[in_win]
            frames = pd.to_numeric(sub_g["frame"], errors="coerce").to_numpy(dtype=float)
            finite_frames = frames[np.isfinite(frames)]
            if len(finite_frames):
                lo_f = max(0, min(n_frames - 1, int(round(float(finite_frames.min())))))
                hi_f = max(0, min(n_frames - 1, int(round(float(finite_frames.max())))))
                if hi_f >= lo_f:
                    trajectory_window = (lo_f, hi_f)
    elif trajectory_range == "decision":
        try:
            center = _event_frame(trial, "center_entry", n_frames)
            choice_entry = _event_frame(trial, "choice_entry", n_frames)
            if choice_entry < center:
                raise ValueError(
                    "Saved event order is reversed: choice_entry occurs before center_entry."
                )
            trajectory_window = (center, choice_entry)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "Cannot display center entry to choice entry: "
                + str(exc)
                + " Re-extract this trial with both event frames inside the saved trajectory, "
                "or select Full saved path."
            ) from exc

    # The Viewer owns the canvas and toolbar and deletes them on replacement.
    # Create an unregistered Figure for embedding: pyplot.figure() would retain
    # a global figure manager after the old Qt widgets have been deleted.
    fig = Figure() if figure is None else figure
    fig.set_size_inches(11.2, max(6.1, 1.20 * len(measures)))
    # The selected trajectory range receives the entire left-hand column.
    # Keep equal x/y scale inside it; do not stretch or recalculate geometry.
    outer = fig.add_gridspec(1, 2, width_ratios=(1.08, 1.35), wspace=0.06)
    left = outer[0, 0].subgridspec(1, 1)
    full_ax = fig.add_subplot(left[0, 0])
    full_ax.set_gid("erpa-full-trajectory")

    full_result = draw_trajectory(
        full_ax,
        trial,
        ports,
        node_names=node_names,
        show_entry_triangles=False,
        show_heading=True,
        heading_every=heading_every,
        head_length_px=DEFAULT_HEAD_LENGTH_PX,
        orientation="paper",
        legend=False,
        pixel_to_cm=pixel_to_cm,
        window=trajectory_window,
    )
    full_ax.set_axis_off()
    spatial_title = {
        "default": "Trajectory (continuous window)",
        "decision": "Center entry to choice entry",
        "full": "Full saved trajectory",
    }[trajectory_range]
    full_ax.set_title(spatial_title, loc="left", fontsize=9, pad=14)
    full_result["trajectory_range"] = trajectory_range

    fig.erpa_viewer_messages = list(dict.fromkeys(full_result["messages"]))
    # Retain the diagnostic attribute names for file-info/export consumers.
    fig.erpa_entry_plots = [full_result]
    fig.erpa_viewer_spatial_axes = (full_ax,)
    fig.erpa_viewer_entry_triangles = False
    fig.erpa_viewer_heading = True
    fig.erpa_viewer_display_mode = "heading"
    fig.erpa_viewer_trajectory_range = trajectory_range
    fig.erpa_viewer_trajectory_window = tuple(full_result["window"])

    # Reserve a separate header row so the event key cannot cover signal data
    # or the first subplot title when the window is resized or exported.
    right = outer[0, 1].subgridspec(
        len(measures) + 1, 1, height_ratios=(0.10, *([1.0] * len(measures)))
    )
    legend_ax = fig.add_subplot(right[0, 0])
    legend_ax.set_axis_off()
    legend_ax.set_gid("erpa-event-legend-panel")
    reward_time = np.nan
    if "retrieval" in scalar and np.isfinite(plot_events.get("choice_entry", np.nan)):
        raw_ret = pd.to_numeric(scalar["retrieval"], errors="coerce")
        if np.isfinite(raw_ret) and float(raw_ret) > 0:
            candidate = float(plot_events["choice_entry"]) + float(raw_ret)
            if x_bounds is None or (x_bounds[0] <= candidate <= x_bounds[1]):
                reward_time = candidate

    event_handles = [
        Line2D(
            [],
            [],
            color=EVENT_COLORS[event],
            linestyle="--",
            linewidth=0.85,
            label=event.replace("_", " "),
        )
        for event in EVENTS
        if np.isfinite(plot_events[event])
    ]
    if np.isfinite(reward_time):
        event_handles.append(
            Line2D(
                [],
                [],
                color=EVENT_COLORS["reward"],
                linestyle="--",
                linewidth=0.85,
                label="reward",
            )
        )
    event_legend = None
    if event_handles:
        event_legend = legend_ax.legend(
            handles=event_handles,
            fontsize=7,
            ncol=len(event_handles),
            loc="center",
            frameon=False,
            borderaxespad=0,
            handlelength=2.0,
            columnspacing=1.2,
        )
        event_legend.set_gid("erpa-event-legend")
    fig.erpa_viewer_event_legend = event_legend

    signal_axes = []
    for i, name in enumerate(measures):
        if name not in g:
            raise KeyError(f"{name} is absent from the active representation.")
        ax = fig.add_subplot(
            right[i + 1, 0], sharex=signal_axes[0] if signal_axes else None
        )
        ax.set_gid("erpa-signal-" + name)
        info = measure_info(name, data.representation, data.signals.attrs)
        y = display_signal_values(
            g, name, pd.to_numeric(g[name], errors="coerce").to_numpy(float)
        )
        tx, yy = broken_line(t, y, bool(info.get("wrapped", False)))
        ax.plot(
            tx,
            yy,
            color=OKABE_ITO["blue"],
            linewidth=1.25,
            drawstyle="steps-post" if info.get("plot_kind") == "step" else "default",
        )
        if crop_active and x_bounds is not None:
            in_win = (t >= x_bounds[0]) & (t <= x_bounds[1])
            finite = y[in_win & np.isfinite(y)]
            if not len(finite):
                finite = y[np.isfinite(y)]
        else:
            finite = y[np.isfinite(y)]
        if len(finite):
            if name in SYMMETRIC_LIMIT_MEASURES:
                span = float(np.abs(finite).max())
                pad = 0.05 * span if span > 0 else 0.05
                ax.set_ylim(-span - pad, span + pad)
                ax.axhline(
                    0,
                    color=OKABE_ITO["silver"],
                    linestyle="--",
                    linewidth=0.75,
                    zorder=0,
                )
            elif info.get("plot_kind") == "step":
                ax.set_ylim(-0.05, 1.05)
            elif finite.min() >= 0:
                pad = 0.05 * (finite.max() - finite.min())
                if pad == 0:
                    pad = 0.05
                ax.set_ylim(
                    0 if finite.min() == 0 else finite.min() - pad,
                    finite.max() + pad,
                )
            elif crop_active:
                span = float(finite.max() - finite.min())
                pad = 0.05 * span if span > 0 else 0.05
                ax.set_ylim(float(finite.min()) - pad, float(finite.max()) + pad)
        for event in EVENTS:
            if np.isfinite(plot_events[event]):
                marker = ax.axvline(
                    plot_events[event],
                    linestyle="--",
                    color=EVENT_COLORS[event],
                    linewidth=0.85,
                    label=event.replace("_", " "),
                )
                marker.set_gid("erpa-event-" + event)
        if np.isfinite(reward_time):
            marker = ax.axvline(
                reward_time,
                linestyle="--",
                color=EVENT_COLORS["reward"],
                linewidth=0.85,
                label="reward",
            )
            marker.set_gid("erpa-event-reward")
        title = info["label"] if compact_labels else f'{info["label"]}  |  {name}'
        ax.set_title(title, loc="left", fontsize=9, pad=4)
        ax.tick_params(labelsize=8)
        unit = info["unit"]
        if compact_labels:
            unit = unit.replace("normalized distance", "normalized\ndistance")
        ax.set_ylabel(unit, fontsize=9)
        ax.grid(True, alpha=0.18)
        if not np.isfinite(y).any():
            ax.text(
                0.5,
                0.5,
                "No finite values in this trial",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=9,
            )
        if x_bounds is not None:
            ax.set_xlim(*x_bounds)
            if info.get("plot_kind") == "step":
                ax.set_ylim(-0.05, 1.05)
        if i < len(measures) - 1:
            ax.tick_params(labelbottom=False)
        signal_axes.append(ax)
    signal_axes[-1].set_xlabel(xlabel)

    trial_type = scalar.get("trial_type", trial.get("trial_type", "?"))
    error = scalar.get("error", trial.get("error", "?"))
    trial_type = id_text(trial_type) if pd.notna(trial_type) else "?"
    error = id_text(error) if pd.notna(error) else "?"
    title = (
        f"{data.files.stem}  |  {data.representation}  |  {data.id_column}={key}"
        f"  |  trial_type={trial_type}, error={error}"
    )
    fig.suptitle(title, fontsize=10, wrap=True)
    fig.set_layout_engine(
        "constrained", w_pad=7 / 72, h_pad=5 / 72, wspace=0.06, hspace=0.04
    )
    from erpa_dynamics.reversal_spec import REVERSAL_MEASURES

    for spec in REVERSAL_MEASURES:
        if not ({spec.count, spec.event} & set(measures)):
            continue
        valid = scalar.get(spec.prefix + "_counts_valid")
        if valid is not None and str(valid).lower() not in ("true", "1", "1.0"):
            reason = scalar.get(spec.prefix + "_count_qc_reason", "incomplete coverage")
            fig.erpa_viewer_messages.append(
                f"{spec.label}: total failed QC ({reason}); displayed count is an observed lower bound."
            )
    # Precompute aligned spatial coordinates for the linked signal-to-trajectory cursor.
    centroid = _xy(trial["centroid"], "Saved centroid")
    n_frames = len(centroid)
    disp_xy = transform_xy(centroid, orientation="paper")
    heading = _heading_array(trial, n_frames)
    if heading is not None:
        raw_tip = centroid + float(DEFAULT_HEAD_LENGTH_PX) * np.column_stack(
            [np.cos(heading), np.sin(heading)]
        )
        disp_tip = transform_xy(raw_tip, orientation="paper")
    else:
        disp_tip = None
    if "frame" in g:
        row_frames = pd.to_numeric(g["frame"], errors="coerce").to_numpy(dtype=float)
        row_frames = np.where(np.isfinite(row_frames), np.round(row_frames), -1).astype(int)
    else:
        row_frames = np.clip(np.arange(len(t), dtype=int), 0, max(0, n_frames - 1))

    fig.erpa_viewer_cursor_data = {
        "t": np.asarray(t, dtype=float),
        "frames": row_frames,
        "xy": disp_xy,
        "tip_xy": disp_tip,
    }
    fig.erpa_viewer_crop_signals = bool(crop_active)
    fig.erpa_viewer_signal_count = len(measures)
    fig.erpa_viewer_signal_axes = tuple(signal_axes)
    return fig
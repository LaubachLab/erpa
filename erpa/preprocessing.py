"""Measured-port preprocessing and pooling with explicit animal/session identities.

The tutorial and preprocessing notebooks use these functions. Each saved session
contains the retained trials, behavior, full-session series, measured ports,
calibration, extraction settings, and quality-control results. A pooled joblib
retains those session dictionaries as well as a combined trial list; select a
session before using a function that accepts one port layout.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import warnings
from collections.abc import Mapping, Sequence

import joblib
import numpy as np
import pandas as pd

from erpa._identity import read_identity_csv
from erpa._output import output_directory, write_files as _write_files
from erpa.core.config import RigConfig
from erpa.core.ports import ports_from_h5
from erpa.core.pose_qc import flag_pose_gaps
from erpa.core.session import load_session
from erpa.spatiotemporal.measures import build_measure_table
from erpa.trajectory_analysis import (
    SCALAR_METRICS,
    append_trajectory_scalars,
    compute_metric_table,
    order_path_scalars,
)
from erpa_dynamics.continuous import (
    ContinuousMeasureConfig,
    build_continuous_measure_table,
)
from erpa_dynamics.schema import METADATA_COLUMNS, resolve_measure_selection
from erpa_dynamics.continuous.events import sample_continuous_at_events
from erpa_dynamics.continuous.reversals import (
    append_reversal_summary,
    summarize_reversals,
)
from erpa_dynamics.reversal_spec import ReversalConfig

__all__ = [
    "extract_port_geometry",
    "process_session",
    "ProcessedSession",
    "merge_processed_sessions",
    "select_session",
    "trajectory_paths",
    "output_directory",
]

IDENTITY = ["animal_id", "session_id", "trial"]
CHOICE_ENTRY_SNAPSHOTS = {
    "cumulative_abs_head_turn_rad": "cum_head_turn",
}
CENTER_EXIT_SNAPSHOTS = {
    "cumulative_abs_path_turn_rad": "cum_path_turn_exit",
    "cumulative_abs_head_turn_rad": "cum_head_turn_exit",
}


def _identifier(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"{name} must be a nonempty string; identifiers are not inferred from filenames."
        )
    return value


def extract_port_geometry(
    references: Mapping, output_dir, *, port_nodes=None, overwrite=False
):
    """Measure the ports of several sessions and save them for later use.

    Each session has a SLEAP file that tracks fixed port landmarks. The
    port centers and a landmark stability table are saved to one folder.
    Read them back with ``read_saved_port_geometry``. The physical port
    spacing is not measured from the images. Set it in ``RigConfig``.

    Parameters
    ----------
    references : dict
        Port-landmark files keyed by ``(animal_id, session_id)``.
    output_dir : str or path
        New folder for the results.
    port_nodes : dict
        Landmark names for each port, keyed by ``"center"``, ``"choice_L"``,
        and ``"choice_R"``.
    overwrite : bool, optional
        Replace an existing folder. The old contents are restored if the
        write fails. Default is False.

    Returns
    -------
    dict
        ``port_centers``: one row per session and port, with ``x_px`` and
        ``y_px`` in pixels. ``recording_geometry``: distances between ports,
        in pixels. ``port_corner_observations``: stability of each
        landmark. ``records``: the saved records. ``paths``: the written
        files ``ports_by_session.json``, ``port_centers.csv``,
        ``recording_geometry.csv``, and ``port_corner_observations.csv``.

    Raises
    ------
    ValueError
        If no files are given or a key is not an ``(animal_id, session_id)``
        pair.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import h5py
    >>> import numpy as np
    >>> from erpa.core.ports import read_saved_port_geometry
    >>> from erpa.preprocessing import extract_port_geometry
    >>> folder = pathlib.Path(tempfile.mkdtemp())
    >>> marks = np.array([[900, 350], [900, 180], [900, 520]], dtype=float)  # pixels
    >>> with h5py.File(folder / "ports.analysis.h5", "w") as h5:
    ...     h5["tracks"] = np.repeat(marks.T[None, :, :, None], 10, axis=-1)
    ...     h5["node_names"] = [b"center_port", b"left_port", b"right_port"]
    >>> saved = extract_port_geometry({("R01", "s1"): folder / "ports.analysis.h5"},
    ...     folder / "ports", port_nodes={"center": "center_port",
    ...     "choice_L": "left_port", "choice_R": "right_port"})
    >>> saved["port_centers"]
      animal_id session_id      port   x_px   y_px
    0       R01         s1    center  900.0  350.0
    1       R01         s1  choice_L  900.0  180.0
    2       R01         s1  choice_R  900.0  520.0
    >>> records = read_saved_port_geometry(saved["paths"]["ports_by_session.json"],
    ...                                    saved["paths"]["port_centers.csv"])
    >>> list(records)
    [('R01', 's1')]
    """
    if not references:
        raise ValueError("Supply at least one port-reference H5.")
    records, centers, corners, geometry = [], [], [], []
    for key, source in references.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError("Port references need (animal_id, session_id) keys.")
        animal, session = (_identifier(v, n) for v, n in zip(key, IDENTITY))
        identity = dict(animal_id=animal, session_id=session)
        ports, metadata = ports_from_h5(source, port_nodes=port_nodes)
        records.append({**identity, **metadata})
        centers.extend(
            {**identity, "port": name, "x_px": float(xy[0]), "y_px": float(xy[1])}
            for name, xy in ports.items()
        )
        corners.extend({**identity, **row} for row in metadata["corner_coordinates"])
        geometry.append(
            {
                **identity,
                "h5_path": metadata["h5_path"],
                "choice_span_px": metadata["choice_span_px"],
                **{
                    f"center_to_{side}_px": float(
                        np.linalg.norm(ports[f"choice_{side}"] - ports["center"])
                    )
                    for side in ("L", "R")
                },
            }
        )
    tables = {
        "port_centers": pd.DataFrame(centers),
        "recording_geometry": pd.DataFrame(geometry),
        "port_corner_observations": pd.DataFrame(corners),
    }
    writers = {
        f"{name}.csv": lambda path, t=table: t.to_csv(path, index=False)
        for name, table in tables.items()
    }
    writers["ports_by_session.json"] = lambda path: path.write_text(
        json.dumps(records, indent=2) + "\n"
    )
    paths = _write_files(
        output_dir, writers, overwrite=overwrite, protected=references.values()
    )
    return {**tables, "records": records, "paths": paths}


def _trial_identity(trials, animal, session):
    rows = []
    for trial in trials:
        value = trial.get("trial")
        if (
            isinstance(value, (bool, np.bool_))
            or not np.isscalar(value)
            or pd.isna(value)
        ):
            raise ValueError("Every trial requires an trial number.")
        number = float(value)
        if not np.isfinite(number) or not number.is_integer():
            raise ValueError("trial must be a finite integer.")
        absolute = int(number)
        # JSON encoding avoids collisions from delimiters in animal/session names.
        uid = json.dumps(
            [animal, session, absolute], ensure_ascii=False, separators=(",", ":")
        )
        row = dict(
            animal_id=animal,
            session_id=session,
            trial=absolute,
            trial_uid=uid,
            idx=int(trial["idx"]),
        )
        for field in IDENTITY[:2]:
            if field in trial and str(trial[field]) != row[field]:
                raise ValueError(
                    f"Behavioral {field} conflicts with the requested session."
                )
        trial.update(row)
        rows.append(row)
    identity = pd.DataFrame(rows)
    if (
        identity.empty
        or identity.duplicated(IDENTITY).any()
        or identity["idx"].duplicated().any()
    ):
        raise ValueError(
            "A session must contain trials with unique trial and idx values."
        )
    return identity


def _attach_identity(table, identity):
    """Join metadata by idx within one session and reject inconsistent existing values."""
    if "idx" not in table:
        raise ValueError("A processed table has no idx column.")
    lookup = identity.set_index("idx")
    if not table["idx"].isin(lookup.index).all():
        raise ValueError("A processed row has no matching trial.")
    out = table.copy()
    for column in lookup:
        expected = out["idx"].map(lookup[column])
        if column in out and not out[column].eq(expected).all():
            raise ValueError(f"Processed {column} disagrees with trial identity.")
        out[column] = expected
    first = [*IDENTITY, "trial_uid", "idx"]
    return out.loc[:, first + [c for c in out if c not in first]]


def trajectory_paths(session, scalars, continuous, *, xy_cols=("x_raw", "y_raw")):
    """Return each trial's path from center entry to choice entry in task coordinates.

    The raw, unsmoothed centroid positions are rotated and scaled into a
    frame set by each session's ports. The center port sits at the origin.
    The first coordinate runs along the choice axis toward the chosen port,
    where it reaches 1. The second coordinate is the perpendicular distance
    from that axis. Both are in units of the center-to-chosen-port
    distance, so sessions with different camera scales line up.

    Parameters
    ----------
    session : dict
        One processed session, ``ProcessedSession.session``, or a pooled
        file from ``merge_processed_sessions``.
    scalars : pandas.DataFrame
        Trial table, one row per trial, with ``animal_id``, ``session_id``,
        ``trial``, and ``choice``.
    continuous : pandas.DataFrame
        Frame-by-frame table with centroid positions and event times.
    xy_cols : tuple of str, optional
        Columns containing the centroid position, in pixels. Default is
        ``("x_raw", "y_raw")``.

    Returns
    -------
    paths : dict
        One array of shape (n_frames, 2) per trial, keyed by
        ``(animal_id, session_id, trial)``. Values are in units of the
        center-to-chosen-port distance.
    frames : dict
        The port frame of each session and chosen side, keyed by
        ``(animal_id, session_id, choice)``.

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
    >>> from erpa.preprocessing import trajectory_paths
    >>> paths, frames = trajectory_paths(result.session, result.scalars,
    ...                                  result.continuous)
    >>> len(paths)
    8
    >>> path = paths[("R01", "s1", 1)]          # center entry to choice entry
    >>> path.shape
    (21, 2)
    >>> path[[0, -1]].round(3)                  # starts at center, ends at port
    array([[-0.   ,  0.235],
           [ 1.   ,  0.235]])
    """
    from erpa.plotting.trajectory_analysis import (
        make_port_frames,
        take_continuous_paths,
    )

    sessions = (
        session["sessions"]
        if "sessions" in session
        else {(session["animal_id"], session["session_id"]): session}
    )
    port_rows = []
    for (animal, name), saved in sessions.items():
        for port, xy in saved["ports"].items():
            port_rows.append(
                dict(
                    animal_id=animal,
                    session_id=name,
                    port=port,
                    x_px=xy[0],
                    y_px=xy[1],
                    pixel_to_cm=saved["series"]["pixel_to_cm"],
                )
            )
    frames = make_port_frames(pd.DataFrame(port_rows), session_cols=IDENTITY[:2])
    paths = take_continuous_paths(
        scalars,
        continuous,
        frames,
        keys=IDENTITY,
        session_cols=IDENTITY[:2],
        xy_cols=xy_cols,
    )
    return paths, frames


@dataclass
class ProcessedSession:
    """One processed session, with the same retained trials in every table.

    ``process_session`` returns this object. Save it with ``save``.

    Attributes
    ----------
    session : dict
        Everything needed to reload or redraw the session. Contains the
        retained ``trials``, the ``behavior`` table, whole-session
        ``series``, measured ``ports`` in pixels, the clock alignment, the
        tracking check ``pose_qc``, the source files, and the settings used.
    scalars : pandas.DataFrame
        One row per retained trial. Contains identity columns, behavior, and
        one column per summary measure. See ``erpa/MEASUREMENTS.md`` for
        names and units.
    continuous : pandas.DataFrame
        One row per video frame of each retained trial. Contains positions in
        pixels, times in seconds, and the frame-by-frame movement measures.
    trajectory_qc : pandas.DataFrame
        One row per trial and path measure. Gives the reason when a measure
        could not be computed.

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
    >>> type(result).__name__
    'ProcessedSession'
    >>> result.scalars.shape[0], result.continuous["trial"].nunique()
    (8, 8)
    >>> result.scalars[["animal_id", "session_id", "trial", "choice", "rt"]].head(3)
      animal_id session_id  trial  choice   rt
    0       R01         s1      1       0  0.5
    1       R01         s1      2       1  0.5
    2       R01         s1      3       0  0.5
    """

    session: dict
    scalars: pd.DataFrame
    continuous: pd.DataFrame
    trajectory_qc: pd.DataFrame

    def save(self, output_dir, *, stem=None, overwrite=False):
        """Save the session's files to a new folder.

        Five files are written. ``_ERPA.joblib`` contains the session for the
        Viewer and for pooling. ``_Scalars.csv`` contains the trial table.
        ``_Continuous.parquet`` contains the frame-by-frame table.
        ``_PoseQC.csv`` and ``_TrajectoryQC.csv`` contain the quality checks.

        Parameters
        ----------
        output_dir : str or path
            Folder for the files. Use a new folder for each run.
        stem : str or None, optional
            Start of each file name. None uses ``"<animal_id>_<session_id>"``.
        overwrite : bool, optional
            Replace existing files. The old files are restored if the write
            fails. Default is False.

        Returns
        -------
        dict of str to pathlib.Path
            The written files, keyed by file name.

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
        >>> sorted(written)
        ['R01_s1_Continuous.parquet', 'R01_s1_ERPA.joblib', 'R01_s1_PoseQC.csv', 'R01_s1_Scalars.csv', 'R01_s1_TrajectoryQC.csv']
        """
        stem = stem or f"{self.session['animal_id']}_{self.session['session_id']}"
        writers = {
            f"{stem}_ERPA.joblib": lambda p: joblib.dump(self.session, p, compress=3),
            f"{stem}_Scalars.csv": lambda p: self.scalars.to_csv(p, index=False),
            f"{stem}_Continuous.parquet": lambda p: self.continuous.to_parquet(
                p, index=False
            ),
            f"{stem}_PoseQC.csv": lambda p: self.session["pose_qc"].trials.to_csv(
                p, index=False
            ),
            f"{stem}_TrajectoryQC.csv": lambda p: self.trajectory_qc.to_csv(
                p, index=False
            ),
        }
        return _write_files(
            output_dir,
            writers,
            overwrite=overwrite,
            protected=self.session["source_files"].values(),
        )


def process_session(
    sleap_file,
    behavioral_csv,
    *,
    animal_id,
    session_id,
    frame0_time,
    sync_time_s,
    config: RigConfig,
    ports_record=None,
    port_reference_h5=None,
    port_nodes=None,
    drift_ppm=0.0,
    continuous_config=None,
    reversal_config=None,
    max_gap=2,
    max_missing_fraction=0.20,
    min_score=None,
    exclude_trials: Sequence[int] = (),
    add_fda=False,
    fda_n_points=30,
    fda_where=None,
    trajectory_metrics=SCALAR_METRICS,
    has_sampling=True,
    drop_bad_trials=False,
    renumber_trials=False,
    write_trial_log=True,
    log_csv=None,
    continuous_measures="standard",
    trajectory_resample_hz=None,
):
    """Process one recorded session from raw files to analysis tables.

    This function loads the pose and trial files with measured ports,
    checks tracking quality in each trial's decision window, and computes
    the trial table and the frame-by-frame table. The same retained trials
    appear in every output.

    Trial numbers are kept as given unless ``renumber_trials=True`` is
    passed; when renumbering is enabled, ``exclude_trials`` refers to the
    renumbered trial numbers.

    Trials are dropped when tracking fails the quality check, when the
    movement from center to the chosen port cannot be measured, or when
    they are listed in ``exclude_trials``. The quality table records why.

    Parameters
    ----------
    sleap_file : str or path
        Path to the SLEAP ``.analysis.h5`` file with the animal's points.
    behavioral_csv : str or path
        Path to the trial file. See ``load_behavior_csv``.
    animal_id : str
        Animal name. Must match the ``animal_id`` column of the trial file.
    session_id : str
        Session name, for example a date.
    frame0_time : float
        Video time at ``sync_time_s``, in seconds.
    sync_time_s : float
        Behavior-clock time that ``frame0_time`` refers to, in seconds.
    config : RigConfig
        Rig and pose-model settings: frame rate, body points, port spacing,
        and trial window.
    ports_record : dict or None, optional
        Saved port positions from ``read_saved_port_geometry``. Give this or
        ``port_reference_h5``, not both.
    port_reference_h5 : str or path or None, optional
        Path to a SLEAP file that tracks the port landmarks.
    port_nodes : dict or None, optional
        Landmark names for each port. Required with ``port_reference_h5``.
    drift_ppm : float, optional
        Rate difference between the behavior and video clocks, in parts per
        million. Default is 0.0.
    continuous_config : ContinuousMeasureConfig or None, optional
        Settings for the frame-by-frame measures. None keeps 0.5 s before
        center entry and 1.0 s after choice entry, smooths with a 0.025-s
        Gaussian, and reports distances in cm.
    reversal_config : ReversalConfig or None, optional
        Settings for counting direction reversals. None uses the defaults.
    max_gap : int, optional
        Longest run of untracked frames allowed in the decision window, in
        video frames. Default is 2.
    max_missing_fraction : float, optional
        Largest untracked fraction of the decision window, from 0 to 1.
        Default is 0.20.
    min_score : float or None, optional
        Lowest SLEAP confidence that counts as tracked. Default is None.
    exclude_trials : sequence of int, optional
        Trial numbers to drop by hand. Default is none.
    add_fda : bool, optional
        Add the speed-registration lag of each trial, from functional data
        analysis. Needs the optional ``fdasrsf`` package. Default is False.
    fda_n_points : int, optional
        Number of points per trial curve for that analysis. Default is 30.
    fda_where : dict or None, optional
        Limit that analysis to trials with given labels, for example
        ``{"error": [0]}``. Default is None.
    trajectory_metrics : sequence of str, optional
        Path-shape measures to add to the trial table. Defaults to the 16
        standard measures. An empty tuple adds none.
    has_sampling : bool, optional
        Set to False for a task with no sampling period. Default is True.
    drop_bad_trials : bool, optional
        If True, drop trials that fail behavioral checks instead of stopping.
        Default is False.
    renumber_trials : bool, optional
        If True, renumber surviving trials consecutively starting at 1.
        Default is False.
    write_trial_log : bool, optional
        If True, write ``<stem>_trial_log.csv`` whenever trials are dropped
        or renumbered. Default is True.
    log_csv : str or path or None, optional
        Custom path for the trial log CSV. Default is None.
    continuous_measures : str or sequence of str, optional
        Frame-by-frame measures to keep. ``"standard"`` keeps the standard
        set. ``"all"`` keeps every measure. Default is ``"standard"``.
    trajectory_resample_hz : float or None, optional
        Common rate, in Hz, for the path-shape measures. Frames are averaged
        down to about this rate first. Set it, for example to 25.0, for
        video faster than about 40 Hz. Default is None.

    Returns
    -------
    ProcessedSession
        The session record, the trial table, the frame-by-frame table, and
        the path-measure quality table.

    Raises
    ------
    ValueError
        If both or neither port sources are given, if the port record names
        another session, if an excluded trial does not exist, or if no trial
        survives the checks.

    Examples
    --------
    Write a small synthetic session, then process it.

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
    >>> result.scalars.shape[0]                    # retained trials
    8
    >>> first = result.scalars.iloc[0]
    >>> print(f"rt {first['rt']:.2f} s, peak speed {first['peak_lin_vel']:.1f} cm/s")
    rt 0.50 s, peak speed 8.9 cm/s
    >>> bool(result.session["pose_qc"].trials["keep"].all())
    True
    """
    animal = _identifier(animal_id, "animal_id")
    name = _identifier(session_id, "session_id")
    if (ports_record is None) == (port_reference_h5 is None):
        raise ValueError("Supply exactly one of ports_record and port_reference_h5.")
    if ports_record is not None:
        for field, value in (("animal_id", animal), ("session_id", name)):
            if field in ports_record and str(ports_record[field]) != value:
                raise ValueError(
                    f"Port geometry {field} does not match the requested session."
                )
    continuous_config = continuous_config or ContinuousMeasureConfig.display(
        smooth_sigma_s=0.025, linear_unit="cm"
    )
    if (
        continuous_config.pre_s > config.pre_s
        or continuous_config.post_s > config.post_s
    ):
        warnings.warn(
            f"continuous_config window (pre_s={continuous_config.pre_s}, "
            f"post_s={continuous_config.post_s}) exceeds RigConfig trial buffer "
            f"(pre_s={config.pre_s}, post_s={config.post_s}); continuous traces "
            "will be clipped to the extracted trial buffer.",
            UserWarning,
            stacklevel=2,
        )
    reversal_config = reversal_config or ReversalConfig()
    trials, behavior, series, ports, frame0 = load_session(
        str(sleap_file),
        str(behavioral_csv),
        frame0_time=frame0_time,
        sync_time_s=sync_time_s,
        config=config,
        ports_record=ports_record,
        port_reference_h5=port_reference_h5,
        port_nodes=port_nodes,
        drift_ppm=drift_ppm,
        has_sampling=has_sampling,
        animal_id=animal,
        drop_bad_trials=drop_bad_trials,
        renumber_trials=renumber_trials,
        write_trial_log=write_trial_log,
        log_csv=log_csv,
    )
    identity = _trial_identity(trials, animal, name)
    required = tuple(
        dict.fromkeys(
            (
                *config.posterior_nodes,
                *(config.centroid_nodes or series["node_names"]),
                *((config.heading_node,) if config.heading_node else ()),
            )
        )
    )
    qc = flag_pose_gaps(
        str(sleap_file),
        trials,
        series=series,
        required_nodes=required,
        max_gap=max_gap,
        max_missing_fraction=max_missing_fraction,
        min_score=min_score,
        strict=False,
    )
    if not np.array_equal(qc.trials["trial"], identity["trial"]):
        raise ValueError("Pose QC trial identities do not match extraction.")
    qc_table = _attach_identity(
        qc.trials.assign(idx=identity["idx"].to_numpy()), identity
    )
    exclusions = set(exclude_trials)
    if exclusions - set(identity["trial"]):
        raise ValueError(
            "An explicit exclusion is absent after behavioral filtering; check trial."
        )
    qc_table["excluded_by_user"] = qc_table["trial"].isin(exclusions)
    candidates = [
        t
        for t, keep in zip(trials, qc_table["keep"] & ~qc_table["excluded_by_user"])
        if keep
    ]
    if not candidates:
        raise ValueError("No trials remain after pose QC and explicit exclusions.")
    scalars = build_measure_table(
        candidates,
        ports,
        pix=series["pixel_to_cm"],
        port_spacing_cm=config.port_spacing_cm,
        entry_config=continuous_config.entry_config(),
        add_fda=add_fda,
        n_points=fda_n_points,
        fda_where=fda_where,
    )
    retained = set(scalars["idx"])
    trials = [t for t in candidates if t["idx"] in retained]
    if not trials:
        raise ValueError("No measurable decision segments remain.")
    for trial in trials:
        trial["decision_segment_valid"] = True
    qc_table["retained"] = qc_table["idx"].isin(retained)
    qc_table["invalid_decision_segment"] = (
        qc_table["keep"] & ~qc_table["excluded_by_user"] & ~qc_table["retained"]
    )
    qc = qc._replace(trials=qc_table)
    identity = identity.loc[identity["idx"].isin(retained)]
    scalars = _attach_identity(scalars, identity)
    continuous = _attach_identity(
        build_continuous_measure_table(
            trials,
            ports,
            config=continuous_config,
            measures="all",
            reversal_config=reversal_config,
            skip_invalid=False,
        ),
        identity,
    )
    if set(continuous["idx"]) != retained:
        raise ValueError("Scalar and continuous cohorts differ.")
    summary = summarize_reversals(
        continuous, group_cols=IDENTITY, config=reversal_config
    )
    scalars = append_reversal_summary(scalars, summary, on=IDENTITY)
    for event, mapping in (
        ("choice_entry", CHOICE_ENTRY_SNAPSHOTS),
        ("center_exit", CENTER_EXIT_SNAPSHOTS),
    ):
        snapshots = sample_continuous_at_events(
            continuous,
            tuple(mapping),
            group_cols=IDENTITY,
            events={event: f"{event}_time_s"},
            method="nearest",
            max_gap_s=1 / float(series["framerate"]),
        )
        rename = {
            f"{src_col}__{event}": dst_col for src_col, dst_col in mapping.items()
        }
        snapshots = snapshots.rename(columns=rename)
        scalars = scalars.merge(
            snapshots, on=IDENTITY, how="left", validate="one_to_one", sort=False
        )
    kept_behavior = behavior.iloc[[t["idx"] for t in trials]].copy()
    kept_behavior["idx"] = [t["idx"] for t in trials]
    kept_behavior = _attach_identity(kept_behavior, identity)
    sources = dict(
        sleap_file=str(Path(sleap_file).expanduser().resolve()),
        behavioral_csv=str(Path(behavioral_csv).expanduser().resolve()),
    )
    if port_reference_h5 is not None:
        sources["port_reference_h5"] = str(
            Path(port_reference_h5).expanduser().resolve()
        )
    if ports_record is not None:
        sources.update(
            {
                key: ports_record[key]
                for key in ("source_json", "source_csv")
                if key in ports_record
            }
        )
    session = dict(
        animal_id=animal,
        session_id=name,
        trials=trials,
        behavior=kept_behavior,
        series=series,
        ports=ports,
        frame0_time=frame0,
        sync_time_s=float(sync_time_s),
        port_geometry=series["port_geometry"],
        extraction_config=series["extraction_config"],
        pose_qc=qc,
        source_files=sources,
        processing_config=dict(
            rig=asdict(config),
            continuous=asdict(continuous_config),
            reversals=asdict(reversal_config),
            add_fda=add_fda,
            fda_n_points=fda_n_points,
            fda_where=fda_where,
            trajectory_resample_hz=trajectory_resample_hz,
            behavior=behavior.attrs["behavior_config"],
            exclude_trials=sorted(exclusions),
        ),
    )
    feature_qc = pd.DataFrame(columns=IDENTITY + ["metric", "status", "reason"])
    if trajectory_metrics:
        paths, _ = trajectory_paths(session, scalars, continuous)
        features, feature_qc = compute_metric_table(
            scalars,
            paths,
            keys=IDENTITY,
            animal_col="animal_id",
            metrics=trajectory_metrics,
            fps=float(series["framerate"]),
            resample_hz=trajectory_resample_hz,
            return_qc=True,
        )
        scalars = append_trajectory_scalars(
            scalars, features, on=IDENTITY, metrics=features.attrs["metric_columns"]
        )
        session["trajectory_analysis"] = features.attrs["trajectory_analysis"]
    scalars = order_path_scalars(scalars)
    if continuous_measures != "all":
        selected_cont = resolve_measure_selection(
            continuous_measures, available=continuous.columns, allow_missing=False
        )
        meta_cols = [
            c for c in continuous.columns if c in METADATA_COLUMNS or c in IDENTITY
        ]
        keep_cols = list(dict.fromkeys([*meta_cols, *selected_cont]))
        cont_attrs = dict(continuous.attrs)
        continuous = continuous[keep_cols].copy()
        continuous.attrs.update(cont_attrs)
        continuous.attrs["measure_profile"] = (
            continuous_measures if isinstance(continuous_measures, str) else "custom"
        )
    return ProcessedSession(session, scalars, continuous, feature_qc)


def _validate_companions(session, scalars, continuous):
    animal = _identifier(session.get("animal_id"), "animal_id")
    name = _identifier(session.get("session_id"), "session_id")
    identity = pd.DataFrame(
        [{c: t[c] for c in [*IDENTITY, "trial_uid", "idx"]} for t in session["trials"]]
    )
    if (
        identity.empty
        or identity.duplicated(IDENTITY).any()
        or identity["trial_uid"].duplicated().any()
        or identity["idx"].duplicated().any()
    ):
        raise ValueError("Session trial identities are missing or duplicated.")
    if (
        not identity["animal_id"].eq(animal).all()
        or not identity["session_id"].eq(name).all()
    ):
        raise ValueError("Session metadata and trial identities disagree.")
    for table, label, unique in (
        (scalars, "Scalars", True),
        (continuous, "Continuous", False),
    ):
        _attach_identity(table, identity)
        if set(table["trial_uid"]) != set(identity["trial_uid"]):
            raise ValueError(f"{label} cohort differs from the joblib trials.")
        if unique and table["trial_uid"].duplicated().any():
            raise ValueError("Duplicate scalar trial rows.")
        if not unique and table.duplicated(["trial_uid", "frame"]).any():
            raise ValueError("Duplicate continuous frames.")
    # Reconstruct the expected sample coordinates from the saved extraction
    # configuration, without recalculating any movement measures.
    from erpa_dynamics.continuous.measures import (
        _full_time,
        _trial_length,
        _window_indices,
    )

    try:
        config = ContinuousMeasureConfig(**session["processing_config"]["continuous"])
    except (KeyError, TypeError) as exc:
        raise ValueError(
            "Saved continuous settings are required to verify frame coverage."
        ) from exc
    required = {"frame", "time_abs_s", "time_s"}
    if not required <= set(continuous):
        raise ValueError(
            f"Continuous companion lacks sample coordinates: {sorted(required - set(continuous))}."
        )
    grouped = {
        key: group.sort_values("frame")
        for key, group in continuous.groupby("trial_uid", sort=False)
    }
    for trial in session["trials"]:
        time = _full_time(trial, _trial_length(trial))
        start, stop, anchor = _window_indices(trial, time, config)
        expected = np.arange(start, stop + 1)
        observed = grouped[trial["trial_uid"]]
        if not np.array_equal(observed["frame"].to_numpy(), expected):
            raise ValueError(
                f"Incomplete or unexpected continuous frame coverage for {trial['trial_uid']}."
            )
        for column, values in (
            ("time_abs_s", time[expected]),
            ("time_s", time[expected] - anchor),
        ):
            if not np.allclose(
                observed[column].to_numpy(float), values, rtol=1e-10, atol=1e-10
            ):
                raise ValueError(
                    f"Continuous {column} disagrees with saved trial {trial['trial_uid']}."
                )
    return animal, name


def merge_processed_sessions(
    joblib_files, output_dir, *, stem="AllAnimals", overwrite=False
):
    """Combine saved sessions into one set of pooled files.

    Each input is a session saved by ``ProcessedSession.save``. Its
    ``_Scalars.csv`` and ``_Continuous.parquet`` files must sit beside it.
    Trial identities, frame coverage, and times are checked against the
    saved settings. A session may appear only once.

    The pooled joblib contains every session record under ``sessions``, plus
    the combined ``trials`` and ``behavior``. It has no shared ports and no
    shared whole-session signals, because each session keeps its own. Use
    ``select_session`` to get one session back.

    Load only joblib files that you trust. Loading a joblib file can run
    code stored in it.

    Parameters
    ----------
    joblib_files : sequence of str or path
        The ``_ERPA.joblib`` files of the sessions to pool.
    output_dir : str or path
        New folder for the pooled files.
    stem : str, optional
        Start of each pooled file name. Default is ``"AllAnimals"``.
    overwrite : bool, optional
        Replace existing files. Default is False.

    Returns
    -------
    dict
        ``session``: the pooled record. ``scalars``: the combined trial
        table. ``continuous``: the combined frame-by-frame table. ``paths``:
        the three written files.

    Raises
    ------
    ValueError
        If a file name does not end in ``_ERPA.joblib``, if a session
        appears twice, if a pooled file is given as input, or if a companion
        file disagrees with its session.

    Examples
    --------
    Process the same recording as two sessions, save both, then pool them.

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
    >>> from erpa.preprocessing import merge_processed_sessions
    >>> second = process_session(folder / "R01.analysis.h5", folder / "R01_trials.csv",
    ...     animal_id="R01", session_id="s2", frame0_time=4.0, sync_time_s=10.0,
    ...     config=rig, port_reference_h5=folder / "ports.analysis.h5",
    ...     port_nodes=port_nodes)
    >>> files = [result.save(folder / "s1")["R01_s1_ERPA.joblib"],
    ...          second.save(folder / "s2")["R01_s2_ERPA.joblib"]]
    >>> pooled = merge_processed_sessions(files, folder / "pooled")
    >>> pooled["scalars"].groupby("session_id").size().to_dict()
    {'s1': 8, 's2': 8}
    >>> sorted(pooled["session"]["sessions"])
    [('R01', 's1'), ('R01', 's2')]
    """
    inputs = [Path(p).expanduser().resolve() for p in joblib_files]
    if not inputs or len(set(inputs)) != len(inputs):
        raise ValueError("Supply one or more distinct session joblib files.")
    sessions, scalar_tables, continuous_tables, sources = {}, [], [], []
    for path in inputs:
        if not path.name.endswith("_ERPA.joblib"):
            raise ValueError("Session filenames must end in _ERPA.joblib.")
        base = path.name[: -len("_ERPA.joblib")]
        scalar_path = path.with_name(f"{base}_Scalars.csv")
        continuous_path = path.with_name(f"{base}_Continuous.parquet")
        saved = joblib.load(path)
        if "sessions" in saved:
            raise ValueError(
                "Select individual session files; a pooled joblib cannot be pooled again."
            )
        scalars = read_identity_csv(scalar_path)
        continuous = pd.read_parquet(continuous_path)
        key = _validate_companions(saved, scalars, continuous)
        if key in sessions:
            raise ValueError(f"Duplicate animal/session identity: {key}")
        sessions[key] = saved
        scalar_tables.append(scalars)
        continuous_tables.append(continuous)
        sources.extend(
            [
                path,
                scalar_path,
                continuous_path,
                *saved.get("source_files", {}).values(),
            ]
        )
    scalars = order_path_scalars(pd.concat(scalar_tables, ignore_index=True))
    continuous = pd.concat(continuous_tables, ignore_index=True)
    if scalars["trial_uid"].duplicated().any():
        raise ValueError("trial_uid is not unique across sessions.")
    pooled = dict(
        format="erpa_pooled_sessions_v1",
        sessions=sessions,
        trials=[t for s in sessions.values() for t in s["trials"]],
        behavior=pd.concat(
            [s["behavior"] for s in sessions.values()], ignore_index=True
        ),
        source_joblib_files=[str(p) for p in inputs],
    )
    writers = {
        f"{stem}_ERPA.joblib": lambda p: joblib.dump(pooled, p, compress=3),
        f"{stem}_Scalars.csv": lambda p: scalars.to_csv(p, index=False),
        f"{stem}_Continuous.parquet": lambda p: continuous.to_parquet(p, index=False),
    }
    paths = _write_files(output_dir, writers, overwrite=overwrite, protected=sources)
    return {
        "session": pooled,
        "scalars": scalars,
        "continuous": continuous,
        "paths": paths,
    }


def select_session(pooled, animal_id, session_id):
    """Get one original session back from a pooled record.

    Use this before any function that needs a single port layout, such as
    the Viewer or a trajectory plot.

    Parameters
    ----------
    pooled : dict
        Pooled record from ``merge_processed_sessions``, or the loaded
        pooled joblib file.
    animal_id : str
        Animal name.
    session_id : str
        Session name.

    Returns
    -------
    dict
        The session record exactly as it was saved, with its own ports,
        cm-per-pixel scale, signals, and trials.

    Raises
    ------
    KeyError
        If the pooled record has no such session.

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
    >>> from erpa.preprocessing import merge_processed_sessions, select_session
    >>> saved = result.save(folder / "s1")["R01_s1_ERPA.joblib"]
    >>> pooled = merge_processed_sessions([saved], folder / "pooled")
    >>> one = select_session(pooled["session"], "R01", "s1")
    >>> len(one["trials"]), one["ports"]["choice_R"]
    (8, array([900., 520.]))
    """
    key = (_identifier(animal_id, "animal_id"), _identifier(session_id, "session_id"))
    return pooled["sessions"][key]

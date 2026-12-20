"""Fixed port geometry from raw SLEAP landmarks or saved session records.

Animal tracking and apparatus geometry can come from separate H5 files. This
module never interpolates landmarks or estimates ports from animal positions.
All coordinates remain in the original video pixel system; the animal and port
reference recordings must use the same camera view, crop, and coordinate scale.

Two sources of port geometry are supported. ``ports_from_h5`` computes ports
directly from landmark tracks in a SLEAP analysis H5. ``read_saved_port_geometry``
loads geometry already computed and saved to a JSON file, optionally
cross-checked against a CSV export of the same values. ``resolve_port_geometry``
is the single entry point that chooses between the two: it accepts exactly one
saved record or reference H5, and is what :func:`erpa.core.session.load_session`
calls when explicit port geometry is supplied.

Reading an H5 needs ``port_nodes``: a mapping from ``center``, ``choice_L``,
and ``choice_R`` to the landmark names tracked in that file. A port can map to
several landmarks, such as four corners, or to one directly tracked point.
"""
from __future__ import annotations

from erpa._identity import identity_csv_dtypes

from collections.abc import Mapping, Sequence
from copy import deepcopy
import hashlib
from io import BytesIO
import json
from os import PathLike
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import warnings

import h5py
import numpy as np
import pandas as pd


PORT_NAMES = ("center", "choice_L", "choice_R")

__all__ = [
    "PORT_NAMES", "ports_from_h5",
    "DEFAULT_MAX_LANDMARK_SPREAD_PX", "DEFAULT_MIN_LANDMARK_VALID_FRACTION",
    "read_saved_port_geometry", "resolve_port_geometry",
]


def _validated_ports(
    values: Mapping[str, Any],
    label: str = "port geometry",
) -> Dict[str, np.ndarray]:
    """Copy the three centers and validate their geometry without symmetrizing.

    Parameters
    ----------
    values : mapping
        Port geometry with exactly the keys in :data:`PORT_NAMES`, each
        mapped to an ``(x, y)`` coordinate.
    label : str, optional
        Label used in error messages.

    Returns
    -------
    dict of str to numpy.ndarray
        Copy of ``values`` with each coordinate as a finite float array of
        shape ``(2,)``.

    Raises
    ------
    ValueError
        If ``values`` does not map exactly the keys in :data:`PORT_NAMES`, if
        a coordinate is not finite or not length 2, if the choice ports
        coincide, or if the center does not project between the choice ports
        along the choice axis.
    """
    if not isinstance(values, Mapping) or set(values) != set(PORT_NAMES):
        raise ValueError(f"{label}: expected exactly these ports: {PORT_NAMES}")
    ports = {name: np.asarray(values[name], dtype=float).copy() for name in PORT_NAMES}
    for name, xy in ports.items():
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError(f"{label}: {name} must have two finite x/y coordinates")
    axis = ports["choice_R"] - ports["choice_L"]
    span = float(np.linalg.norm(axis))
    if not np.isfinite(span) or span <= 0:
        raise ValueError(f"{label}: choice-port centers coincide or are invalid")
    unit = axis / span
    left = float((ports["choice_L"] - ports["center"]) @ unit)
    right = float((ports["choice_R"] - ports["center"]) @ unit)
    if not left < 0 < right:
        raise ValueError(f"{label}: center must project between the choice ports")
    return ports


def _validated_port_nodes(
    port_nodes: Optional[Mapping[str, Union[str, Sequence[str]]]],
) -> Dict[str, Tuple[str, ...]]:
    """Normalize and validate a port-to-landmark-names mapping.

    Parameters
    ----------
    port_nodes : mapping
        Maps each port in :data:`PORT_NAMES` to one landmark name or a
        sequence of landmark names.

    Returns
    -------
    dict of str to tuple of str
        ``port_nodes`` with exactly the keys in :data:`PORT_NAMES`, each value
        normalized to a tuple of nonempty landmark names.

    Raises
    ------
    ValueError
        If ``port_nodes`` is missing or does not map exactly the keys in :data:`PORT_NAMES`,
        if a value is not a name or sequence of names, if any name is empty,
        or if a landmark name is reused across ports.
    """
    if port_nodes is None:
        raise ValueError(
            "Supply port_nodes: a mapping from center, choice_L and choice_R to the "
            "landmark names tracked in the H5."
        )
    mapping = port_nodes
    if not isinstance(mapping, Mapping) or set(mapping) != set(PORT_NAMES):
        raise ValueError(f"port_nodes must map exactly these ports: {PORT_NAMES}")
    result = {}
    for port in PORT_NAMES:
        names = mapping[port]
        if isinstance(names, str):
            names = (names,)
        try:
            names = tuple(names)
        except TypeError as exc:
            raise ValueError(f"port_nodes[{port!r}] must contain exact node names") from exc
        if not names or any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError(f"port_nodes[{port!r}] must contain nonempty node names")
        result[port] = names
    all_names = [name for names in result.values() for name in names]
    if len(set(all_names)) != len(all_names):
        raise ValueError("port_nodes must use each landmark only once")
    return result


DEFAULT_MAX_LANDMARK_SPREAD_PX = 10.0
DEFAULT_MIN_LANDMARK_VALID_FRACTION = 0.25


def _check_landmark_stability(
    rows: List[Dict[str, Any]],
    max_spread_px: Optional[float],
    min_valid_fraction: Optional[float],
) -> None:
    """Warn when a landmark that should be fixed did not hold still.

    A port does not move, so its 5th-to-95th percentile span should be a few
    pixels. A wide span means the model was not consistently finding that
    landmark, and the median it produced is not a port location. That median
    sets ``pixel_to_cm``, which scales every velocity in the session, so a
    quiet failure here is expensive.

    Parameters
    ----------
    rows : list of dict
        Per-landmark records, each with ``node``, ``x_p05_px``, ``x_p95_px``,
        ``y_p05_px``, ``y_p95_px``, and ``valid_fraction`` keys. A
        ``spread_px`` key is added to each record in place.
    max_spread_px : float or None
        Warn when a landmark's percentile spread exceeds this many pixels.
        ``None`` skips this check.
    min_valid_fraction : float or None
        Warn when a landmark's valid fraction is below this value. ``None``
        skips this check.

    Warns
    -----
    UserWarning
        If any landmark exceeds ``max_spread_px`` or falls below
        ``min_valid_fraction``.
    """
    wide, sparse = [], []
    for row in rows:
        spread = max(
            row["x_p95_px"] - row["x_p05_px"], row["y_p95_px"] - row["y_p05_px"]
        )
        row["spread_px"] = float(spread)
        if max_spread_px is not None and spread > max_spread_px:
            wide.append((row["node"], spread))
        if min_valid_fraction is not None and row["valid_fraction"] < min_valid_fraction:
            sparse.append((row["node"], row["valid_fraction"]))
    if wide:
        detail = ", ".join(f"{name} {value:.0f} px" for name, value in wide)
        warnings.warn(
            f"{len(wide)} port landmark(s) vary by more than {max_spread_px:.0f} px "
            f"across frames: {detail}. A fixed landmark should not move, so these "
            "medians may not be port locations. Check pixel_to_cm before using "
            "any velocity from this session.",
            stacklevel=3,
        )
    if sparse:
        detail = ", ".join(f"{name} {value:.0%}" for name, value in sparse)
        warnings.warn(
            f"{len(sparse)} port landmark(s) were observed in fewer than "
            f"{min_valid_fraction:.0%} of frames: {detail}. The median rests on "
            "few observations.",
            stacklevel=3,
        )


def ports_from_h5(
    h5_file: Union[str, PathLike],
    port_nodes: Optional[Mapping[str, Union[str, Sequence[str]]]] = None,
    max_landmark_spread_px: Optional[float] = DEFAULT_MAX_LANDMARK_SPREAD_PX,
    min_landmark_valid_fraction: Optional[float] = DEFAULT_MIN_LANDMARK_VALID_FRACTION,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Measure fixed port positions from tracked port landmarks.

    Each port is marked by one or more landmarks tracked in a SLEAP file,
    for example its four corners. For each landmark, the function takes the
    median position over the frames where it was tracked. The port center is
    the average of its landmark medians. Missing frames are left out. They
    are never filled.

    Parameters
    ----------
    h5_file : str or path
        Path to a SLEAP ``.analysis.h5`` file with one track that contains the
        port landmarks. The file needs no animal points.
    port_nodes : dict
        Landmark names for each port. Keys are ``"center"``, ``"choice_L"``,
        and ``"choice_R"``. Each value is one name or a list of names.
    max_landmark_spread_px : float or None, optional
        Warn when a landmark moves more than this much across frames,
        measured from its 5th to 95th percentile, in pixels. None skips the
        check.
    min_landmark_valid_fraction : float or None, optional
        Warn when a landmark was tracked in less than this fraction of
        frames, from 0 to 1. None skips the check.

    Returns
    -------
    ports : dict of str to numpy.ndarray
        Positions of ``"center"``, ``"choice_L"``, and ``"choice_R"``, in
        pixels.
    metadata : dict
        Where the positions came from and how stable each landmark was. Contains
        the source path, ``ports_px``, a table of landmark positions and
        spreads under ``corner_coordinates``, and ``choice_span_px``, the
        distance between the choice ports in pixels.

    Warns
    -----
    UserWarning
        If a landmark moves too much or is tracked too rarely. Ports do not
        move, so either sign means the median may not mark the port.

    Raises
    ------
    ValueError
        If the file lacks the expected data, contains more than one track,
        lacks a named landmark, or gives an impossible port layout.

    Examples
    --------
    A port file with one landmark per port, tracked for 10 frames.

    >>> import pathlib, tempfile
    >>> import h5py
    >>> import numpy as np
    >>> from erpa import ports_from_h5
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "ports.analysis.h5"
    >>> marks = np.array([[900, 350], [900, 180], [900, 520]], dtype=float)  # pixels
    >>> with h5py.File(path, "w") as h5:
    ...     h5["tracks"] = np.repeat(marks.T[None, :, :, None], 10, axis=-1)
    ...     h5["node_names"] = [b"center_port", b"left_port", b"right_port"]
    >>> ports, info = ports_from_h5(path, {"center": "center_port",
    ...     "choice_L": "left_port", "choice_R": "right_port"})
    >>> ports["choice_L"], info["choice_span_px"]
    (array([900., 180.]), 340.0)
    """
    h5_path = Path(h5_file).expanduser().resolve()
    mapping = _validated_port_nodes(port_nodes)
    ports = {}
    rows = []
    with h5py.File(h5_path, "r") as handle:
        if "node_names" not in handle or "tracks" not in handle:
            raise ValueError(f"{h5_path.name}: needs SLEAP node_names and tracks datasets")
        raw_names = np.asarray(handle["node_names"])
        if raw_names.ndim != 1:
            raise ValueError(f"{h5_path.name}: node_names must be one-dimensional")
        names = [name.decode("utf-8") if isinstance(name, bytes) else str(name)
                 for name in raw_names]
        if len(set(names)) != len(names):
            raise ValueError(f"{h5_path.name}: duplicate node names in H5")
        tracks = handle["tracks"]
        if tracks.ndim != 4 or tracks.shape[1] != 2 or tracks.shape[2] != len(names):
            raise ValueError(f"{h5_path.name}: unexpected SLEAP tracks layout {tracks.shape}")
        if tracks.shape[0] != 1:
            raise ValueError(f"{h5_path.name}: port reference must contain exactly one track")
        missing = sorted({name for group in mapping.values() for name in group} - set(names))
        if missing:
            raise ValueError(f"{h5_path.name}: missing port landmarks {missing}; "
                             "supply port_nodes with the exact labels for this rig")
        n_frames = int(tracks.shape[-1])
        node_index = {name: index for index, name in enumerate(names)}
        for port, node_names in mapping.items():
            landmarks = []
            for name in node_names:
                xy = np.asarray(tracks[0, :, node_index[name], :], dtype=float).T
                valid = np.isfinite(xy).all(axis=1)
                if not valid.any():
                    raise ValueError(f"{h5_path.name}: no valid coordinate pairs for {name}")
                median = np.median(xy[valid], axis=0)
                p05, p95 = np.percentile(xy[valid], [5, 95], axis=0)
                landmarks.append(median)
                rows.append({
                    "port": port, "node": name,
                    "x_px": float(median[0]), "y_px": float(median[1]),
                    "n_frames": n_frames, "n_valid": int(valid.sum()),
                    "valid_fraction": float(valid.mean()),
                    "x_p05_px": float(p05[0]), "x_p95_px": float(p95[0]),
                    "y_p05_px": float(p05[1]), "y_p95_px": float(p95[1]),
                })
            ports[port] = np.mean(landmarks, axis=0)
    _check_landmark_stability(
        rows, max_landmark_spread_px, min_landmark_valid_fraction
    )
    ports = _validated_ports(ports, label=h5_path.name)
    method = "mean of coordinate-wise landmark medians; finite xy pairs only"
    if all(len(names) == 4 for names in mapping.values()):
        method = "mean of four coordinate-wise medians; finite xy pairs only"
    metadata = {
        "source": "h5_corner_medians",
        "source_h5_path": str(h5_path), "h5_path": str(h5_path),
        "center_method": method, "method": method,
        "port_nodes": {port: list(names) for port, names in mapping.items()},
        "ports_px": {port: xy.tolist() for port, xy in ports.items()},
        "corner_coordinates": rows,
        "choice_span_px": float(np.linalg.norm(ports["choice_R"] - ports["choice_L"])),
    }
    return ports, metadata


def _session_key(raw: Mapping[str, Any]) -> Tuple[str, str]:
    """Return a validated ``(animal_id, session_id)`` key from one JSON record.

    Parameters
    ----------
    raw : mapping
        One JSON record, expected to contain ``animal_id`` and ``session_id``.

    Returns
    -------
    tuple of str
        ``(animal_id, session_id)``, each coerced to a nonblank string.

    Raises
    ------
    ValueError
        If ``animal_id`` or ``session_id`` is missing, is not a string or
        integer, is a boolean, or is blank after conversion to string.
    """
    key = []
    for field in ("animal_id", "session_id"):
        value = raw.get(field)
        if value is None or not isinstance(value, (str, int)) or isinstance(value, bool):
            raise ValueError(f"JSON {field} must be a nonempty string or integer")
        value = str(value)
        if not value.strip():
            raise ValueError(f"JSON {field} must not be blank")
        key.append(value)
    return tuple(key)


def read_saved_port_geometry(
    json_path: Union[str, PathLike],
    csv_path: Optional[Union[str, PathLike]] = None,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Read port positions saved for each animal and session.

    The positions are read from a JSON file written by
    ``extract_port_geometry``. A matching CSV file, when given, is used as a
    cross-check. Animal and session names must match exactly. They are not
    trimmed, reformatted, or matched by animal alone.

    Parameters
    ----------
    json_path : str or path
        Path to a JSON file with a list of records. Each record contains
        ``animal_id``, ``session_id``, and ``ports_px``, the port positions in
        pixels.
    csv_path : str or path or None, optional
        Path to a CSV file with columns ``animal_id``, ``session_id``,
        ``port``, ``x_px``, and ``y_px``. When given, it must list the same
        sessions and ports and agree within 1e-6 pixels. Default is None.

    Returns
    -------
    dict
        One record per ``(animal_id, session_id)`` pair. Each record contains
        the saved values, the checked ``ports`` in pixels, and the paths and
        checksums of the source files. Pass one record to ``load_session`` as
        ``ports_record``.

    Raises
    ------
    ValueError
        If the JSON is empty or malformed, if a session appears twice, or if
        the CSV disagrees with the JSON.

    Examples
    --------
    >>> import json, pathlib, tempfile
    >>> from erpa import read_saved_port_geometry
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "ports_by_session.json"
    >>> record = {"animal_id": "R01", "session_id": "2026-03-18",
    ...           "ports_px": {"center": [900, 350], "choice_L": [900, 180],
    ...                        "choice_R": [900, 520]}}          # pixels
    >>> _ = path.write_text(json.dumps([record]))
    >>> records = read_saved_port_geometry(path)
    >>> list(records)
    [('R01', '2026-03-18')]
    >>> records[("R01", "2026-03-18")]["ports"]["choice_R"]
    array([900., 520.])
    """
    json_path = Path(json_path).expanduser().resolve()
    json_bytes = json_path.read_bytes()
    records = json.loads(json_bytes)
    if not isinstance(records, list) or not records:
        raise ValueError("ports_by_session.json must be a nonempty list of session records")
    sources = {
        "source_json": str(json_path),
        "source_json_sha256": hashlib.sha256(json_bytes).hexdigest(),
    }
    table = None
    if csv_path is not None:
        csv_path = Path(csv_path).expanduser().resolve()
        csv_bytes = csv_path.read_bytes()
        table = pd.read_csv(BytesIO(csv_bytes), keep_default_na=False,
                            dtype={**identity_csv_dtypes(), "session_id": str, "port": str})
        required = {"animal_id", "session_id", "port", "x_px", "y_px"}
        missing = required - set(table.columns)
        if missing:
            raise ValueError(f"port_centers.csv is missing columns: {sorted(missing)}")
        for column in ("animal_id", "session_id", "port"):
            if table[column].str.strip().eq("").any():
                raise ValueError(f"port_centers.csv contains a blank {column}")
        if table.duplicated(["animal_id", "session_id", "port"]).any():
            raise ValueError("port_centers.csv contains duplicate animal/session/port entries")
        for column in ("x_px", "y_px"):
            table[column] = pd.to_numeric(table[column], errors="raise")
        if not np.isfinite(table[["x_px", "y_px"]].to_numpy(dtype=float)).all():
            raise ValueError("port_centers.csv contains nonfinite coordinates")
        sources.update({
            "source_csv": str(csv_path),
            "source_csv_sha256": hashlib.sha256(csv_bytes).hexdigest(),
        })
    result = {}
    for raw in records:
        if not isinstance(raw, dict) or not {"animal_id", "session_id", "ports_px"} <= raw.keys():
            raise ValueError("Each JSON record needs animal_id, session_id, and ports_px")
        key = _session_key(raw)
        if key in result:
            raise ValueError(f"Duplicate JSON port geometry for {key}")
        ports = _validated_ports(raw["ports_px"], label=str(key))
        if table is not None:
            matching = table.loc[(table["animal_id"] == key[0]) & (table["session_id"] == key[1])]
            if set(matching["port"]) != set(PORT_NAMES):
                raise ValueError(f"CSV must have all three ports for JSON session {key}")
            csv_ports = matching.set_index("port")
            for name in PORT_NAMES:
                xy_csv = csv_ports.loc[name, ["x_px", "y_px"]].to_numpy(dtype=float)
                if not np.allclose(ports[name], xy_csv, rtol=0, atol=1e-6):
                    raise ValueError(f"JSON/CSV coordinate disagreement for {key}, {name}")
        result[key] = {**raw, "animal_id": key[0], "session_id": key[1],
                       "ports": ports, **sources}
    if table is not None:
        csv_keys = set(table[["animal_id", "session_id"]].itertuples(index=False, name=None))
        if csv_keys != set(result):
            raise ValueError("JSON/CSV session keys differ; "
                             f"CSV-only keys: {sorted(csv_keys - set(result))}")
    return result


def resolve_port_geometry(
    *,
    ports_record: Optional[Mapping[str, Any]] = None,
    port_reference_h5: Optional[Union[str, PathLike]] = None,
    port_nodes: Optional[Mapping[str, Union[str, Sequence[str]]]] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Get port positions from exactly one measured source.

    Pass either a saved record or a port-landmark file. The animal's own
    path is never used. The cm-per-pixel scale is added later by
    ``load_session`` from the choice-port distance and the rig's port
    spacing.

    Parameters
    ----------
    ports_record : dict or None, optional
        One record from ``read_saved_port_geometry``, or one raw record with
        ``ports_px`` in pixels. Default is None.
    port_reference_h5 : str or path or None, optional
        Path to a SLEAP file with tracked port landmarks, read with
        ``ports_from_h5``. Default is None.
    port_nodes : dict or None, optional
        Landmark names for each port. Use only with ``port_reference_h5``.

    Returns
    -------
    ports : dict of str to numpy.ndarray
        Positions of ``"center"``, ``"choice_L"``, and ``"choice_R"``, in
        pixels.
    metadata : dict
        Where the positions came from. Contains ``source``, ``ports_px``, and
        ``choice_span_px``, the choice-port distance in pixels.

    Raises
    ------
    ValueError
        If neither or both sources are given, if ``port_nodes`` is given
        without a file, or if the record is malformed.

    Examples
    --------
    >>> from erpa import resolve_port_geometry
    >>> record = {"ports_px": {"center": [900, 350], "choice_L": [900, 180],
    ...                        "choice_R": [900, 520]}}
    >>> ports, info = resolve_port_geometry(ports_record=record)
    >>> ports["center"], info["choice_span_px"]
    (array([900., 350.]), 340.0)
    """
    if (ports_record is None) == (port_reference_h5 is None):
        raise ValueError("Supply exactly one of ports_record or port_reference_h5")
    if port_reference_h5 is not None:
        return ports_from_h5(port_reference_h5, port_nodes=port_nodes)
    if port_nodes is not None:
        raise ValueError("port_nodes applies only to port_reference_h5, not saved geometry")
    if not isinstance(ports_record, Mapping):
        raise ValueError("ports_record must be a saved session geometry record")
    values = ports_record.get("ports", ports_record.get("ports_px"))
    ports = _validated_ports(values, label="saved H5 ports")
    if "ports" in ports_record and "ports_px" in ports_record:
        saved = _validated_ports(ports_record["ports_px"], label="saved ports_px")
        if any(not np.allclose(ports[name], saved[name], rtol=0, atol=1e-6)
               for name in PORT_NAMES):
            raise ValueError("ports_record ports and ports_px disagree")
    metadata = deepcopy({key: value for key, value in ports_record.items() if key != "ports"})
    metadata.update({
        "source": "saved_h5_corner_medians",
        "source_h5_path": ports_record.get("source_h5_path", ports_record.get("h5_path")),
        "center_method": ports_record.get("center_method", ports_record.get(
            "method", "mean of coordinate-wise landmark medians; finite xy pairs only")),
        "ports_px": {name: xy.tolist() for name, xy in ports.items()},
        "choice_span_px": float(np.linalg.norm(ports["choice_R"] - ports["choice_L"])),
    })
    return ports, metadata

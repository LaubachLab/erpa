"""Shared saved-trajectory geometry for ERPA Viewer and static trial figures.

Supports both full head tracking (Leftear, Rightear, nose) and ear-only data.
For ear-only data, the saved ear midpoint is the head centroid and heading is read
from the saved trial heading angle. Event triangles use the measured ear base,
re-centered on the saved centroid, plus an estimated forward vertex.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Real
from typing import Any

from erpa.colors import OKABE_ITO
from erpa.plotting._display import ORIENTATIONS

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon

__all__ = ["draw_trajectory",
           "entry_head_records", "get_saved_ports", "get_node_names", "transform_xy",
           "get_saved_pixel_to_cm"]

PRE_COLOR = OKABE_ITO["sky_blue"]
POST_COLOR = OKABE_ITO["blue"]
HEADING_COLOR = OKABE_ITO["silver"]
DEFAULT_HEAD_LENGTH_PX = 50.0
DEFAULT_HEADING_EVERY = 5
DEFAULT_PORT_DIAMETER_CM = 2.54
ENTRY_STYLES = {
    "center_entry": ("Center entry", OKABE_ITO["vermilion"], "-"),
    "choice_entry": ("Choice entry", OKABE_ITO["bluish_green"], "-"),
}
PORT_LABELS = {"center": "C", "choice_L": "L", "choice_R": "R"}
EAR_NODES = ("Leftear", "Rightear")


def transform_xy(xy: Any, orientation: str = "paper", transform=None) -> np.ndarray:
    a = np.asarray(xy, dtype=float)
    if a.ndim < 1 or a.shape[-1] != 2:
        raise ValueError("Coordinates must have a final dimension of length 2.")
    if transform is not None:
        if not callable(getattr(transform, "apply", None)):
            raise TypeError("transform must implement apply(xy).")
        out = np.asarray(transform.apply(a.copy()), dtype=float)
        if out.shape != a.shape:
            raise ValueError("The display transform must preserve the coordinate shape.")
        return out.copy()
    if orientation not in ORIENTATIONS:
        raise ValueError("orientation must be 'paper' or 'raw'.")
    return ORIENTATIONS[orientation].apply(a)


def _xy(values: Any, name: str) -> np.ndarray:
    a = np.asarray(values, dtype=float)
    if a.ndim == 3 and a.shape[1:] == (2, 1):
        a = a[:, :, 0]
    if a.ndim != 2 or a.shape[1] != 2 or len(a) == 0:
        raise ValueError(f"{name} must have shape (frames, 2), optionally with a final singleton axis.")
    return a


def _name(x: Any) -> str:
    return (x.decode() if isinstance(x, bytes) else str(x)).strip().casefold()


def _named(values: Mapping) -> dict:
    result = {}
    for key, value in values.items():
        name = _name(key)
        if name in result:
            raise ValueError(f"Ambiguous repeated name: {key!r}.")
        result[name] = value
    return result


def _ports(ports: Any) -> dict[str, np.ndarray]:
    if not isinstance(ports, Mapping):
        raise ValueError("Saved ports must be a named mapping: center, choice_L, choice_R.")
    lookup = _named(ports)
    result = {}
    for key in PORT_LABELS:
        if _name(key) not in lookup:
            raise ValueError(f"Saved port {key!r} is missing.")
        xy = np.asarray(lookup[_name(key)], dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError(f"Saved port {key!r} must be a finite (x, y) center.")
        result[key] = xy.copy()
    return result


def get_saved_ports(saved: Mapping) -> dict[str, np.ndarray]:
    if saved.get("ports") is not None:
        return _ports(saved["ports"])
    series = saved.get("series", {})
    candidates = [saved.get("port_geometry", {})]
    if isinstance(series, Mapping):
        candidates.append(series.get("port_geometry", {}))
    for record in candidates:
        if isinstance(record, Mapping) and record.get("ports_px") is not None:
            return _ports(record["ports_px"])
    raise ValueError("No saved port centers were found in this joblib file.")


def get_saved_pixel_to_cm(saved: Mapping) -> float | None:
    """Read the saved cm/pixel calibration; do not infer it from port spacing.

    ERPA normally saves this in series['pixel_to_cm']. An explicit top-level
    pixel_to_cm is also accepted. None means no physical scale was saved.
    Conflicting or invalid values are errors rather than a guessed scale.
    """
    candidates = []
    series = saved.get("series", {})
    for source, record in (("series", series), ("session", saved)):
        if not isinstance(record, Mapping) or record.get("pixel_to_cm") is None:
            continue
        value = record["pixel_to_cm"]
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not np.isfinite(value) or value <= 0):
            raise ValueError(f"Saved {source}.pixel_to_cm must be a positive finite cm/pixel value.")
        candidates.append((source, float(value)))
    if not candidates:
        return None
    value = candidates[0][1]
    if any(not np.isclose(other, value, rtol=1e-6, atol=0)
           for _, other in candidates[1:]):
        raise ValueError("Conflicting saved pixel_to_cm calibrations; port sizes cannot be set safely.")
    return value


def get_node_names(saved: Mapping, trial: Mapping):
    if trial.get("node_names") is not None:
        return trial["node_names"]
    series = saved.get("series", {})
    if isinstance(series, Mapping) and series.get("node_names") is not None:
        return series["node_names"]
    return saved.get("node_names")


def _node_arrays(trial: Mapping, node_names, requested: Sequence[str], n_frames: int) -> dict[str, np.ndarray]:
    nodes = trial.get("nodes")
    if isinstance(nodes, Mapping):
        lookup = _named(nodes)
        out = {}
        for name in requested:
            key = _name(name)
            if key not in lookup:
                raise KeyError(name)
            arr = _xy(lookup[key], name)
            if len(arr) != n_frames:
                raise ValueError("Head nodes and centroid must cover the same saved frames.")
            out[name] = arr
        return out
    if nodes is None:
        raise ValueError("trial['nodes'] is missing.")
    names = trial.get("node_names") if trial.get("node_names") is not None else node_names
    if names is None or isinstance(names, (str, bytes)):
        raise ValueError("Head-node arrays require saved node_names.")
    names = list(names)
    normalized = [_name(n) for n in names]
    a = np.asarray(nodes, dtype=float)
    if a.ndim == 4 and a.shape[-2:] == (2, 1):
        a = a[..., 0]
    if a.shape != (n_frames, len(names), 2):
        raise ValueError("trial['nodes'] has an unexpected shape.")
    out = {}
    for name in requested:
        key = _name(name)
        if key not in normalized:
            raise KeyError(name)
        out[name] = a[:, normalized.index(key), :]
    return out


def _event_frame(trial: Mapping, event: str, n_frames: int) -> int:
    events = trial.get("events", {})
    if not isinstance(events, Mapping) or event not in events:
        raise ValueError(f"trial['events']['{event}'] is missing.")
    value = events[event]
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{event} must be a saved integer local frame index.")
    if not np.isfinite(value) or value != int(value):
        raise ValueError(f"{event} must be a finite integer local frame index.")
    frame = int(value)
    if not 0 <= frame < n_frames:
        raise ValueError(f"{event} frame {frame} is outside the saved array.")
    return frame


def _heading_array(trial: Mapping, n_frames: int) -> np.ndarray | None:
    for key in ("heading_direction", "heading_dir", "head_angle"):
        if trial.get(key) is not None:
            a = np.asarray(trial[key], dtype=float).reshape(-1)
            if len(a) != n_frames:
                raise ValueError(f"trial['{key}'] must match the saved centroid frames.")
            return a
    return None


def _estimated_vertices(trial: Mapping, node_names, frame: int, head_length_px: float) -> tuple[np.ndarray, str]:
    centroid = _xy(trial["centroid"], "Saved centroid")
    n = len(centroid)
    ears = _node_arrays(trial, node_names, EAR_NODES, n)
    left = ears[EAR_NODES[0]][frame]
    right = ears[EAR_NODES[1]][frame]
    center = centroid[frame]
    if not (np.isfinite(left).all() and np.isfinite(right).all() and np.isfinite(center).all()):
        raise ValueError("Ear or centroid coordinates are nonfinite at this event frame.")
    base_vec = right - left
    width = np.linalg.norm(base_vec)
    if width <= 1e-9:
        raise ValueError("The ear pair is coincident at this event frame.")
    # Preserve the measured ear-to-ear base, but center it exactly on the saved centroid.
    half = 0.5 * base_vec
    base_left = center - half
    base_right = center + half

    # Prefer a measured nose when it is present and finite. Otherwise reconstruct the
    # forward vertex from the saved heading direction used by ERPA's ear-only series.
    source = "estimated"
    try:
        nose = _node_arrays(trial, node_names, ("nose",), n)["nose"][frame]
        if np.isfinite(nose).all() and np.linalg.norm(nose - center) > 1e-9:
            tip = nose.copy()
            source = "measured"
        else:
            raise ValueError
    except (KeyError, ValueError, TypeError):
        heading = _heading_array(trial, n)
        if heading is None or not np.isfinite(heading[frame]):
            raise ValueError("No finite nose or saved heading direction is available at this event frame.")
        tip = center + float(head_length_px) * np.array([np.cos(heading[frame]), np.sin(heading[frame])])
    return np.stack([base_left, base_right, tip]), source


def entry_head_records(trial: Mapping, *, node_names=None,
                       head_length_px: float = DEFAULT_HEAD_LENGTH_PX) -> list[dict]:
    """Return center-entry and choice-entry triangles for full-head or ear-only data."""
    if not np.isfinite(head_length_px) or head_length_px <= 0:
        raise ValueError("head_length_px must be positive and finite.")
    centroid = _xy(trial["centroid"], "Saved centroid")
    n = len(centroid)
    t = trial.get("t")
    try:
        t = np.asarray(t, dtype=float) if t is not None else None
    except (ValueError, TypeError):
        t = None
    records = []
    for event in ENTRY_STYLES:
        record = {"event": event, "frame": None, "time_s": None,
                  "vertices_raw": None, "status": "unavailable", "reason": "",
                  "geometry": None}
        try:
            frame = _event_frame(trial, event, n)
            record["frame"] = frame
            if t is not None and t.shape == (n,) and np.isfinite(t[frame]):
                record["time_s"] = float(t[frame])
            vertices, source = _estimated_vertices(trial, node_names, frame, head_length_px)
            record.update(vertices_raw=vertices, status="drawn", geometry=source)
        except (KeyError, ValueError, TypeError) as exc:
            record["reason"] = str(exc)
        records.append(record)
    if (all(r["frame"] is not None for r in records)
            and records[0]["frame"] > records[1]["frame"]):
        for record in records:
            record.update(status="unavailable", vertices_raw=None,
                          reason="Saved center-entry frame occurs after choice-entry frame.")
    return records


def _path_with_gaps(xy: np.ndarray, times: Any) -> np.ndarray:
    out = xy.copy()
    out[~np.isfinite(out).all(axis=1)] = np.nan
    if times is None:
        return out
    t = np.asarray(times, dtype=float)
    if t.shape != (len(xy),) or not np.isfinite(t).all():
        return out
    if len(t) < 2:
        return out
    dt = np.diff(t)
    if np.any(dt <= 0):
        return out
    typical = np.median(dt)
    if typical <= 0:
        return out
    cuts = set(np.flatnonzero(dt > 1.75 * typical).tolist())
    if not cuts:
        return out
    rows = []
    for i, row in enumerate(out):
        rows.append(row)
        if i in cuts:
            rows.append([np.nan, np.nan])
    return np.asarray(rows)


def _plot_segment(ax, xy, start, stop, color, label, gid, times=None):
    if stop < start:
        return None
    segment = _path_with_gaps(xy[start:stop + 1],
                              None if times is None else np.asarray(times)[start:stop + 1])
    line, = ax.plot(segment[:, 0], segment[:, 1], color=color, linewidth=1.8,
                    alpha=.95, solid_capstyle="round", label=label, zorder=1)
    line.set_gid(gid)
    return line


def _heading_overlay(ax: Axes, trial: Mapping, *, orientation: str, transform,
                     every: int, head_length_px: float, frame_slice: tuple[int, int] | None = None):
    raw = _xy(trial["centroid"], "Saved centroid")
    n = len(raw)
    heading = _heading_array(trial, n)
    if heading is None:
        return [], "Heading display unavailable: no saved heading direction."
    if every < 1:
        raise ValueError("heading_every must be at least 1.")
    lo, hi = (0, n - 1) if frame_slice is None else frame_slice
    frames = np.arange(max(0, lo), min(n - 1, hi) + 1, int(every), dtype=int)
    good = np.isfinite(raw[frames]).all(axis=1) & np.isfinite(heading[frames])
    frames = frames[good]
    if not len(frames):
        return [], "Heading display unavailable: no finite samples in the selected window."
    base = raw[frames]
    tip = base + float(head_length_px) * np.column_stack((np.cos(heading[frames]), np.sin(heading[frames])))
    base_d = transform_xy(base, orientation, transform)
    tip_d = transform_xy(tip, orientation, transform)
    artists = []
    for p0, p1 in zip(base_d, tip_d):
        line, = ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=HEADING_COLOR,
                        linewidth=.75, alpha=.55, zorder=2)
        line.set_gid("erpa-heading-line")
        artists.append(line)
    pts = ax.scatter(tip_d[:, 0], tip_d[:, 1], s=7, color=HEADING_COLOR,
                     alpha=.65, linewidths=0, zorder=3)
    pts.set_gid("erpa-heading-points")
    artists.append(pts)
    return artists, None


def _set_limits(ax: Axes, all_points: list[np.ndarray], arena_bounds=None,
                orientation="paper", transform=None, pad_frac=.08, min_pad=8.0):
    points = np.concatenate([np.asarray(p).reshape(-1, 2) for p in all_points])
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        return
    if arena_bounds is not None:
        bounds = np.asarray(arena_bounds, dtype=float)
        if bounds.shape != (4,) or not np.isfinite(bounds).all():
            raise ValueError("arena_bounds must be raw (xmin, xmax, ymin, ymax).")
        x0, x1, y0, y1 = bounds
        corners = transform_xy([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], orientation, transform)
        points = np.concatenate([points, corners])
    lo, hi = points.min(axis=0), points.max(axis=0)
    pad = np.maximum((hi - lo) * pad_frac, min_pad)
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax.set_aspect("equal", adjustable="box", anchor="C")


def _draw_ports(ax, port_xy, label_ports=True, port_radius_px=None):
    """Draw physical outlines when calibrated, otherwise location markers only.

    Return outline extents so both spatial views retain the entire circles.
    Display orientations and ERPA rotations/reflections preserve the radius.
    """
    extents = []
    for name, point in port_xy.items():
        if port_radius_px is None:
            marker, = ax.plot(point[0], point[1], marker="o", markersize=7,
                              markerfacecolor="white", markeredgecolor=OKABE_ITO["silver"],
                              markeredgewidth=1.15, linestyle="none", zorder=5)
            label_point = point
            label_offset = 8
        else:
            radius = float(port_radius_px)
            marker = Circle(point, radius=radius, facecolor="none",
                            edgecolor=OKABE_ITO["silver"], linewidth=1.15, zorder=5)
            ax.add_patch(marker)
            extents.extend([point + [-radius, -radius], point + [radius, radius]])
            label_point = point + [0, radius]
            label_offset = 3
        marker.set_gid("erpa-port-" + name)
        if label_ports:
            ax.annotate(PORT_LABELS[name], label_point, xytext=(0, label_offset),
                        textcoords="offset points", ha="center", va="bottom",
                        color="0.2", fontsize=8, annotation_clip=False, zorder=7)
    return np.asarray(extents, dtype=float).reshape(-1, 2)


def _draw_event_triangles(ax, records, orientation, transform, all_points, handles, messages):
    for record in records:
        event = record["event"]
        label, color, linestyle = ENTRY_STYLES[event]
        if record["status"] != "drawn":
            messages.append(f"{label} triangle unavailable: {record['reason']}")
            continue
        vertices = transform_xy(record["vertices_raw"], orientation, transform)
        record["vertices_display"] = vertices.copy()
        patch = Polygon(vertices, closed=True, fill=False, edgecolor=color,
                        linewidth=1.6, linestyle=linestyle, zorder=6)
        patch.set_gid("erpa-head-" + event)
        ax.add_patch(patch)
        tip, = ax.plot(vertices[2, 0], vertices[2, 1], marker="o", markersize=3,
                       color=color, linestyle="none", zorder=7)
        tip.set_gid("erpa-head-tip-" + event)
        handles.append(Line2D([], [], color=color, linestyle=linestyle,
                              linewidth=1.6, marker="o", markersize=3, label=label))
        all_points.append(vertices)


def draw_trajectory(ax: Axes, trial: Mapping, ports: Mapping, *, node_names=None,
                    show_entry_triangles: bool = True, show_heading: bool = True,
                    heading_every: int = DEFAULT_HEADING_EVERY,
                    head_length_px: float = DEFAULT_HEAD_LENGTH_PX,
                    orientation: str = "paper", transform=None,
                    label_ports: bool = True, legend: bool = True,
                    arena_bounds=None, window: tuple[int, int] | None = None,
                    compact_window: bool = False,
                    pixel_to_cm: float | None = None,
                    port_diameter_cm: float = DEFAULT_PORT_DIAMETER_CM) -> dict:
    """Draw a full or event-cropped ERPA trajectory with ears-only-compatible heads.

    Port diameter is physical (cm), converted by the saved cm/pixel calibration.
    Without calibration, small location markers remain and a notice is returned.
    No pose coordinates or signal values are scaled or changed.
    """
    if (isinstance(port_diameter_cm, (bool, np.bool_))
            or not isinstance(port_diameter_cm, Real)
            or not np.isfinite(port_diameter_cm) or port_diameter_cm <= 0):
        raise ValueError("port_diameter_cm must be positive and finite.")
    if pixel_to_cm is not None and (isinstance(pixel_to_cm, (bool, np.bool_))
            or not isinstance(pixel_to_cm, Real)
            or not np.isfinite(pixel_to_cm) or pixel_to_cm <= 0):
        raise ValueError("pixel_to_cm must be a positive finite cm/pixel value.")
    port_radius_px = None if pixel_to_cm is None else port_diameter_cm / (2 * pixel_to_cm)
    raw = _xy(trial["centroid"], "Saved centroid")
    n = len(raw)
    xy = transform_xy(raw, orientation, transform)
    port_xy = {name: transform_xy(point, orientation, transform)
               for name, point in _ports(ports).items()}

    center = _event_frame(trial, "center_entry", n)
    if window is None:
        lo, hi = 0, n - 1
    else:
        lo, hi = int(window[0]), int(window[1])
        lo, hi = max(0, lo), min(n - 1, hi)
        if hi < lo:
            raise ValueError("Trajectory display window is reversed.")

    try:
        choice = _event_frame(trial, "choice_entry", n)
    except (KeyError, TypeError, ValueError):
        choice = None

    times = next((trial[k] for k in ("timestamps", "frame_times", "time", "t") if k in trial), None)
    handles = []
    if lo < center:
        line = _plot_segment(ax, xy, lo, min(center, hi), PRE_COLOR,
                             "before center entry", "erpa-centroid-pre", times=times)
        if line is not None:
            handles.append(line)
    if choice is not None and choice >= center:
        if hi >= center and lo <= choice:
            line = _plot_segment(ax, xy, max(center, lo), min(choice, hi), POST_COLOR,
                                 "center to choice", "erpa-centroid-post", times=times)
            if line is not None:
                handles.append(line)
        if hi > choice:
            line = _plot_segment(ax, xy, max(choice, lo), hi, PRE_COLOR,
                                 "after choice entry", "erpa-centroid-post-choice", times=times)
            if line is not None:
                handles.append(line)
    elif hi >= center:
        line = _plot_segment(ax, xy, max(center, lo), hi, POST_COLOR,
                             "after center entry", "erpa-centroid-post", times=times)
        if line is not None:
            handles.append(line)

    port_extents = _draw_ports(ax, port_xy, label_ports=label_ports,
                               port_radius_px=port_radius_px)
    all_points = [xy[lo:hi + 1], np.array(list(port_xy.values())), port_extents]
    messages = []
    if pixel_to_cm is None:
        messages.append("Port size is uncalibrated: no saved pixel_to_cm; circles mark locations only, "
                        f"not the physical {port_diameter_cm:g} cm diameter.")

    records = entry_head_records(trial, node_names=node_names,
                                 head_length_px=head_length_px) if show_entry_triangles else []
    _draw_event_triangles(ax, records, orientation, transform, all_points, handles, messages)

    if show_heading:
        artists, message = _heading_overlay(ax, trial, orientation=orientation, transform=transform,
                                            every=heading_every, head_length_px=head_length_px,
                                            frame_slice=(lo, hi))
        if message:
            messages.append(message)

    if compact_window:
        # Tighter vertical/overall crop for the decision-only map while retaining every port.
        _set_limits(ax, all_points, orientation=orientation, transform=transform,
                    pad_frac=.05, min_pad=max(5.0, .45 * (port_radius_px or 0)))
    else:
        _set_limits(ax, all_points, arena_bounds, orientation, transform)
    ax.set_xlabel("Arena coordinate (px)", fontsize=8)
    ax.set_ylabel("Arena coordinate (px)", fontsize=8)
    ax.tick_params(labelsize=7)
    if legend:
        ax.legend(handles=handles, loc="best", fontsize=6.5, frameon=False,
                  handlelength=2.0, borderaxespad=.5)
    result = {"events": records, "messages": messages, "ports_display": port_xy,
              "centroid_display": xy, "window": (lo, hi),
              "port_radius_px": port_radius_px, "pixel_to_cm": pixel_to_cm}
    ax.erpa_entry_plot = result
    return result
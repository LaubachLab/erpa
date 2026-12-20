"""Interactive viewer for within-animal ERPA trajectory extremes, tertiles, and phenotypes.

One window shows a grid of figures for the active scalar or phenotype grouping:
rows contain the groups (Smallest / Largest for Extremes; Lower / Middle / Upper
for Tertiles; or phenotype labels when a phenotype column is present), and
columns contain 2-D Paths, Choice-axis motion, and Cross-track motion.

Paths panels show the calibrated ports (Center, Chosen, Unchosen), are centered
at x = 0, and use a fixed symmetric x-axis covering both paths and ports.
Choice-axis panels are centered at x = 0 with a fixed symmetric x-range and
thin dashed reference lines at -1 and +1. Cross-track panels are centered
strictly on the plotted cross-track data. Selection, port-frame transforms, and
path extraction use ``erpa.plotting.trajectory_analysis`` (or the legacy
``erpa_scalar_extremes_OI_261123`` module when present).

Key interactive features
------------------------
- Searchable scalar selector with Page Up / Page Down navigation.
- Grouping mode selector: Extremes, Tertiles, and Phenotype (when available),
  with vertical scrolling when showing multi-row grids.
- Vertical-axis selector for 1-D motion panels: Sample index, Elapsed time (s),
  or Normalized trial progress (0-1).
- Per-animal visibility toggles using fixed Okabe-Ito colors.
- Optional medoid trial overlay (a single real trial per group, no averaging or IQR).
- Selecting rows in the trial table overlays those trials in black across all
  three panels of their group.
- Export either individual panel files or a single composite grid sheet, with
  optional highlighted-trial overlays.

Command line
------------
    python erpa_extremes_viewer.py \\
        --scalars MW_Expanded_Scalars.csv \\
        --continuous MW_continuous.parquet \\
        --ports port_centers.csv --rename-ports rat_id=rat

Python
------
    import erpa_extremes_viewer as ev
    ev.launch(scalars, continuous, ports)    # blocks until the window closes

In Jupyter, run %gui qt first, then win = ev.launch(..., block=False).

Batch export without the window:
    data = ev.ExtremesData(scalars, continuous, ports)
    for m in data.measures:
        data.save_composite(m, 5, f"figs/{m}_sheet.pdf")

Requires matplotlib and one Qt binding: PySide6, PyQt6, PyQt5, or PySide2.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import re
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from matplotlib.backends.backend_agg import FigureCanvasAgg

plt.rcParams["svg.fonttype"] = "none"


def _import_qt():
    """Import Qt bindings on demand so headless ExtremesData use needs no Qt."""
    try:
        from matplotlib.backends.qt_compat import QtCore, QtGui, QtWidgets
        from matplotlib.backends.backend_qtagg import (
            FigureCanvasQTAgg,
            NavigationToolbar2QT,
        )
    except ImportError as err:  # pragma: no cover
        raise ImportError(
            "The GUI viewer needs a Qt binding. Install one, for example: pip install PySide6"
        ) from err
    q_action = getattr(QtGui, "QAction", None) or QtWidgets.QAction
    q_shortcut = getattr(QtGui, "QShortcut", None) or QtWidgets.QShortcut
    return (
        QtCore,
        QtGui,
        QtWidgets,
        FigureCanvasQTAgg,
        NavigationToolbar2QT,
        q_action,
        q_shortcut,
    )


__all__ = ["ExtremesData", "ExtremesViewer", "launch", "load_module", "read_table"]

DEFAULT_MODULE = "erpa.plotting.trajectory_analysis"
FALLBACK_MODULE = "erpa_scalar_extremes_OI_261123"
DEFAULT_KEYS = ("animal", "session", "absolute_trial")
DEFAULT_RAT_COL = "animal"
# Task labels and bookkeeping columns that are numeric but are not scalars.
NON_SCALAR_COLUMNS = (
    "idx",
    "target",
    "trial_type",
    "error",
    "cue",
    "presented",
    "response",
)
# (short name, tooltip/description, column header)
PLOTS = (
    ("paths", "2-D port-frame trajectories", "Paths"),
    ("choice", "Choice-axis motion", "Choice axis"),
    ("xtrack", "Cross-track motion", "Cross-track"),
)
GROUPS = ("Smallest", "Largest")
PHENOTYPE_PRIORITY = ("Direct", "Center_dwell", "Choice_dwell")
MODES = (
    ("extremes", "Extremes"),
    ("tertiles", "Tertiles"),
    ("phenotype", "Phenotype"),
)
Y_MODES = (
    ("index", "Sample index"),
    ("time", "Elapsed time (s)"),
    ("progress", "Trial progress (0-1)"),
)
REQUIRED_FUNCTIONS = (
    "select_extremes",
    "make_port_frames",
    "take_continuous_paths",
    "plot_extremes",
)
_FALLBACK_COLORS = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#CC79A7",
    "#56B4E9",
    "#D55E00",
    "#F0E442",
    "#000000",
)
HIGHLIGHT_COLOR = "black"
MEDOID_COLOR = "#222222"
SUMMARY_COLOR = MEDOID_COLOR
PANEL_MIN_SIZE = (420, 310)
# On-screen figure dpi. Qt scales it by the display's pixel ratio, so Retina
# panels stay sharp. Saved figures use rcParams and the dpi passed to savefig.
SCREEN_DPI = 100


def _fmt_key(key) -> str:
    """Readable trial key, e.g. MW10 / 16v1_Choice / 97."""
    return " / ".join(str(v.item() if hasattr(v, "item") else v) for v in key)


def _enum(parent, enum_name, member):
    """Scoped Qt enum lookup with a fallback for Qt5 bindings."""
    try:
        return getattr(getattr(parent, enum_name), member)
    except AttributeError:
        return getattr(parent, member)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def load_module(spec: str | ModuleType | None = None) -> ModuleType:
    """Return the module that selects trials and cuts paths for the extremes viewer.

    Parameters
    ----------
    spec : module, str, or None, optional
        A module, an import name, or the path of a ``.py`` file. None tries
        ``erpa.plotting.trajectory_analysis`` first, then the older
        ``erpa_scalar_extremes_OI_261123`` module or file. An import name
        that fails is retried as a ``.py`` file beside the viewer.

    Returns
    -------
    module
        The plotting module.

    Raises
    ------
    ImportError
        If no module can be loaded.

    Examples
    --------
    >>> from erpa.extras.extremes_viewer.erpa_extremes_viewer import load_module
    >>> load_module().__name__
    'erpa.plotting.trajectory_analysis'
    """
    if isinstance(spec, ModuleType):
        module = spec
    elif spec is None:
        for candidate in (DEFAULT_MODULE, FALLBACK_MODULE):
            try:
                return load_module(candidate)
            except (ModuleNotFoundError, FileNotFoundError):
                continue
        raise ModuleNotFoundError(
            f"Could not import {DEFAULT_MODULE!r} or {FALLBACK_MODULE!r}."
        )
    else:
        path = Path(spec).expanduser()
        if path.suffix == ".py":
            if not path.is_file():
                raise FileNotFoundError(f"Plotting module not found: {path}")
            loader = importlib.util.spec_from_file_location(path.stem, path)
            module = importlib.util.module_from_spec(loader)
            sys.modules[path.stem] = module
            loader.loader.exec_module(module)
        else:
            try:
                module = importlib.import_module(spec)
            except ModuleNotFoundError:
                sibling = Path(__file__).with_name(f"{spec}.py")
                if not sibling.is_file():
                    raise
                return load_module(str(sibling))
    missing = [name for name in REQUIRED_FUNCTIONS if not hasattr(module, name)]
    if missing:
        raise AttributeError(f"{module.__name__} lacks {missing}.")
    return module


def read_table(path) -> pd.DataFrame:
    r"""Read a table from a file, choosing the reader from the file ending.

    Parameters
    ----------
    path : str or path
        A ``.csv``, ``.tsv``, ``.parquet``, ``.feather``, or pickled table
        file.

    Returns
    -------
    pandas.DataFrame
        The table. Identity columns keep text such as ``"001"`` as text.

    Raises
    ------
    ValueError
        If the file ending is not recognized.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import pandas as pd
    >>> from erpa.extras.extremes_viewer.erpa_extremes_viewer import read_table
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "scalars.tsv"
    >>> pd.DataFrame({"animal": ["R01", "R02"], "rt": [0.41, 0.52]}).to_csv(
    ...     path, sep="\t", index=False)
    >>> read_table(path)
      animal    rt
    0    R01  0.41
    1    R02  0.52
    """
    path = Path(path).expanduser()
    suffix = path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if suffix == ".feather":
        return pd.read_feather(path)
    if suffix in (".csv", ".txt"):
        return pd.read_csv(path)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    if suffix in (".pkl", ".pickle"):
        table = pd.read_pickle(path)
        if not isinstance(table, pd.DataFrame):
            raise ValueError(f"{path} does not hold a DataFrame.")
        return table
    raise ValueError(
        f"Unsupported table format {suffix!r}. Use CSV, TSV, Parquet, Feather, "
        "or a pickled DataFrame, or pass DataFrames to launch()."
    )


def scalar_columns(
    scalars: pd.DataFrame, reserved: Sequence[str], exclude: Sequence[str] = ()
) -> list[str]:
    """List the numeric trial-table columns that can be chosen as a measure.

    Keys, task labels, and True or False columns are left out. The order of
    the file is kept.

    Parameters
    ----------
    scalars : pandas.DataFrame
        Trial table.
    reserved : sequence of str
        Columns never offered, such as trial keys.
    exclude : sequence of str, optional
        Extra columns to leave out. Default is none.

    Returns
    -------
    list of str
        The measure columns.

    Examples
    --------
    >>> import pandas as pd
    >>> from erpa.extras.extremes_viewer.erpa_extremes_viewer import scalar_columns
    >>> table = pd.DataFrame({"animal": ["R01"], "trial": [1], "choice": [0],
    ...                       "error": [0], "rt": [0.41], "peak_lin_vel": [24.0]})
    >>> scalar_columns(table, reserved=("animal", "trial", "choice"))
    ['rt', 'peak_lin_vel']
    """
    skip = set(reserved) | set(NON_SCALAR_COLUMNS) | set(exclude)
    out = []
    for column in scalars.columns:
        if column in skip or str(column).startswith("Unnamed"):
            continue
        values = scalars[column]
        if pd.api.types.is_bool_dtype(values):
            continue
        if pd.api.types.is_numeric_dtype(values):
            out.append(column)
    return out


@contextmanager
def _collect_warnings(messages: list):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield
    for item in caught:
        text = str(item.message)
        if text not in messages:
            messages.append(text)


# --------------------------------------------------------------------------
# Data-centered plotting helpers (no port overlays or port-driven limits)
# --------------------------------------------------------------------------


def _y_axis_label(y_mode: str) -> str:
    for code, label in Y_MODES:
        if code == y_mode:
            return label
    raise ValueError(
        f"Unknown y_mode {y_mode!r}; expected one of {[c for c, _ in Y_MODES]}."
    )


def _axis_y(path: np.ndarray, time_s: np.ndarray | None, y_mode: str) -> np.ndarray:
    """Vertical coordinate array matching ``path`` for the chosen ``y_mode``."""
    n = len(path)
    if y_mode == "index":
        return np.arange(n, dtype=float)
    if y_mode == "time":
        if time_s is not None and len(time_s) == n:
            return time_s.astype(float, copy=False)
        return np.arange(n, dtype=float)
    if y_mode == "progress":
        if time_s is not None and len(time_s) == n:
            finite = time_s[np.isfinite(time_s)]
            if len(finite) >= 2 and finite[-1] > finite[0]:
                out = (time_s - finite[0]) / (finite[-1] - finite[0])
                return out
        return np.linspace(0.0, 1.0, n) if n > 1 else np.zeros(n, dtype=float)
    raise ValueError(f"Unknown y_mode {y_mode!r}.")


def _resample_arc_length(path: np.ndarray, n_points: int = 50) -> np.ndarray | None:
    """Resample finite 2-D trajectory points uniformly by arc length."""
    good = np.isfinite(path).all(axis=1)
    pts = path[good]
    if len(pts) < 2:
        return None
    segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(segs)])
    total = float(s[-1])
    if total <= 0:
        return np.repeat(pts[:1], n_points, axis=0)
    grid = np.linspace(0.0, total, n_points)
    return np.column_stack(
        [np.interp(grid, s, pts[:, 0]), np.interp(grid, s, pts[:, 1])]
    )


def _select_medoid_key(
    subset: pd.DataFrame,
    trajectories: dict,
    *,
    keys: Sequence[str],
    measure: str | None = None,
    mode: str = "extremes",
    group=None,
) -> tuple | None:
    """Return the trial key of the single medoid trial for ``subset``.

    - For scalar-ordered groups (Extremes / Tertiles), sorts trials by the
      active scalar and picks the middle trial. When N is even, picks the more
      extreme value of the middle pair (smaller for Smallest/Lower, larger for
      Largest/Upper; farther from the group mean for Middle).
    - For Phenotype mode (or if scalar values are unavailable), picks the
      geometric medoid minimizing the sum of arc-length-resampled path distances.
    """
    if subset.empty:
        return None
    trial_keys = [tuple(row[c] for c in keys) for _, row in subset.iterrows()]
    valid_mask = [k in trajectories for k in trial_keys]
    if not any(valid_mask):
        return None
    work = subset.loc[valid_mask].copy()

    if mode != "phenotype" and measure and measure in work.columns:
        vals = pd.to_numeric(work[measure], errors="coerce")
        finite = vals.notna() & np.isfinite(vals.to_numpy(dtype=float))
        if finite.any():
            work = work.loc[finite].copy()
            work["_medoid_val"] = vals.loc[finite].to_numpy(dtype=float)
            work = work.sort_values(["_medoid_val"] + list(keys), kind="mergesort")
            n = len(work)
            if n % 2 == 1:
                idx = n // 2
            else:
                lo_i, hi_i = n // 2 - 1, n // 2
                g_str = str(group) if group is not None else ""
                if g_str in ("Smallest", "Lower"):
                    idx = lo_i
                elif g_str in ("Largest", "Upper"):
                    idx = hi_i
                else:
                    mean_v = float(work["_medoid_val"].mean())
                    v_lo = float(work["_medoid_val"].iloc[lo_i])
                    v_hi = float(work["_medoid_val"].iloc[hi_i])
                    idx = lo_i if abs(v_lo - mean_v) > abs(v_hi - mean_v) else hi_i
            row = work.iloc[idx]
            return tuple(row[c] for c in keys)

    # Geometric medoid across 2-D trajectories
    cand_keys = [tuple(row[c] for c in keys) for _, row in work.iterrows()]
    resampled = []
    kept_keys = []
    for k in cand_keys:
        r = _resample_arc_length(trajectories[k], 50)
        if r is not None:
            resampled.append(r)
            kept_keys.append(k)
    if not kept_keys:
        return cand_keys[0]
    if len(kept_keys) == 1:
        return kept_keys[0]
    arr = np.stack(resampled, axis=0)  # (N, P, 2)
    diff = arr[:, None, :, :] - arr[None, :, :, :]
    dists = np.sqrt(np.mean(np.sum(diff * diff, axis=-1), axis=-1))
    best = int(np.argmin(dists.sum(axis=1)))
    return kept_keys[best]


def _port_geometry_summary(
    selected: pd.DataFrame,
    port_frames: dict | None,
    session_cols: Sequence[str],
    choice_col: str,
) -> tuple[np.ndarray | None, float, np.ndarray | None]:
    """Return ``(mean_ports_xy, median_radius, all_port_bounds_xy)`` for visible trials.

    ``mean_ports_xy`` has shape (3, 2) for [Center, Chosen, Unchosen].
    ``all_port_bounds_xy`` has shape (M, 2) containing +/- radius corners of all
    matched ports so axis limits cover the full extent of the ports.
    """
    if not port_frames:
        return None, np.nan, None
    matched = []
    seen = set()
    if selected is not None and not selected.empty:
        for _, row in selected.iterrows():
            s_key = tuple(row[c] for c in session_cols)
            choice_val = row[choice_col]
            fkey = s_key + (choice_val,)
            if fkey not in port_frames:
                try:
                    fkey = s_key + (int(choice_val),)
                except (TypeError, ValueError):
                    pass
            if fkey in port_frames and fkey not in seen:
                seen.add(fkey)
                matched.append(port_frames[fkey])
    if not matched:
        matched = list(port_frames.values())
    if not matched:
        return None, np.nan, None

    ports_stack = np.stack([f["ports_xy"] for f in matched], axis=0)
    mean_ports = np.nanmean(ports_stack, axis=0)
    radii = np.array([f.get("radius", np.nan) for f in matched], dtype=float)
    finite_r = radii[np.isfinite(radii) & (radii > 0)]
    med_radius = float(np.median(finite_r)) if len(finite_r) else np.nan

    bound_pts = []
    for f in matched:
        pxy = f["ports_xy"]
        r = f.get("radius", np.nan)
        r_val = float(r) if np.isfinite(r) and r > 0 else 0.0
        for px, py in pxy:
            bound_pts.append([px - r_val, py - r_val])
            bound_pts.append([px + r_val, py + r_val])
    all_bounds = np.asarray(bound_pts, dtype=float) if bound_pts else None
    return mean_ports, med_radius, all_bounds


def _draw_ports(ax, ports_xy: np.ndarray | None, radius: float):
    """Draw Center, Chosen, and Unchosen ports on a 2-D Paths axes."""
    if ports_xy is None or len(ports_xy) != 3:
        return
    labels = ("Center", "Chosen", "Unchosen")
    has_r = bool(np.isfinite(radius) and radius > 0)
    label_offset = (radius + 0.08) if has_r else 0.12
    for (px, py), name in zip(ports_xy, labels):
        if not (np.isfinite(px) and np.isfinite(py)):
            continue
        if has_r:
            patch = Circle(
                (float(px), float(py)),
                radius=float(radius),
                facecolor="#f2f2f2",
                edgecolor="#666666",
                linewidth=1.1,
                alpha=0.80,
                zorder=1,
            )
            ax.add_patch(patch)
        else:
            ax.scatter(
                [float(px)],
                [float(py)],
                s=28,
                facecolor="#f2f2f2",
                edgecolor="#666666",
                linewidths=1.1,
                zorder=1,
            )
        ax.text(
            float(px),
            float(py) - label_offset,
            name,
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#444444",
            zorder=6,
        )


def _animal_color_map(all_animals: Sequence, colors: Sequence[str]) -> dict:
    """Stable mapping from animal label to color across filter toggles."""
    palette = list(colors) or list(_FALLBACK_COLORS)
    return {animal: palette[i % len(palette)] for i, animal in enumerate(all_animals)}


def _group_order(selected: pd.DataFrame, group_col: str, mode: str) -> list:
    """Ordered nonempty group labels present in ``selected``."""
    values = selected[group_col]
    if isinstance(values.dtype, pd.CategoricalDtype):
        return [g for g in values.cat.categories if values.eq(g).any()]
    present = list(pd.unique(values.dropna()))
    if mode == "extremes":
        return [g for g in GROUPS if g in present]
    if mode == "tertiles":
        order = ("Lower", "Middle", "Upper")
        ordered = [g for g in order if g in present]
        return ordered + [g for g in present if g not in ordered]
    # Phenotype mode: pin Direct, Center_dwell, Choice_dwell first (when present),
    # then order remaining phenotypes by descending trial count (ties alphabetically).
    counts = values.value_counts(dropna=True).to_dict()
    ordered = [g for g in PHENOTYPE_PRIORITY if g in present]
    rest = sorted(
        (g for g in present if g not in ordered),
        key=lambda g: (-int(counts.get(g, 0)), str(g)),
    )
    return ordered + rest


def _compute_panel_limits(
    selected: pd.DataFrame,
    trajectories: dict,
    times: dict,
    keys: Sequence[str],
    y_mode: str,
    *,
    port_bounds_xy: np.ndarray | None = None,
) -> dict[str, tuple[tuple[float, float], tuple[float, float]]]:
    """Shared (xlim, ylim) across all groups for each plot type.

    - ``paths``: symmetric x-axis centered at 0 covering both paths and ports;
      inverted y-axis covering both paths and ports (with top label headroom).
    - ``choice``: symmetric x-axis centered at 0 covering the full range of
      choice-axis travel (and at least [-1, +1]).
    - ``xtrack``: centered strictly on the plotted cross-track data.
    """
    pts_list = []
    y_list = []
    for _, row in selected.iterrows():
        key = tuple(row[c] for c in keys)
        path = trajectories[key]
        pts_list.append(path)
        y_list.append(_axis_y(path, times.get(key), y_mode))

    if not pts_list:
        return {
            "paths": ((-1.5, 1.5), (1.0, -1.0)),
            "choice": ((-1.15, 1.15), (0.0, 1.0)),
            "xtrack": ((-1.0, 1.0), (0.0, 1.0)),
        }

    pts = np.concatenate(pts_list)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if not len(pts):
        raise ValueError("No finite trajectory points to plot.")
    lo2 = pts.min(axis=0)
    hi2 = pts.max(axis=0)

    # Paths limits: centered at x = 0, covering both paths and port extents
    paths_max_x = max(float(np.max(np.abs(pts[:, 0]))), 1.0)
    paths_y_lo = float(lo2[1])
    paths_y_hi = float(hi2[1])
    if port_bounds_xy is not None and len(port_bounds_xy):
        finite_ports = port_bounds_xy[np.isfinite(port_bounds_xy).all(axis=1)]
        if len(finite_ports):
            paths_max_x = max(paths_max_x, float(np.max(np.abs(finite_ports[:, 0]))))
            paths_y_lo = min(paths_y_lo, float(finite_ports[:, 1].min()))
            paths_y_hi = max(paths_y_hi, float(finite_ports[:, 1].max()))
    paths_x_pad = max(0.08 * paths_max_x, 0.12)
    paths_xlim = (-(paths_max_x + paths_x_pad), paths_max_x + paths_x_pad)
    paths_y_span = max(paths_y_hi - paths_y_lo, 0.5)
    # Extra headroom at paths_y_lo (top of inverted axis) for port labels
    paths_y_top_pad = max(0.18 * paths_y_span, 0.30)
    paths_y_bot_pad = max(0.10 * paths_y_span, 0.12)
    paths_ylim = (paths_y_hi + paths_y_bot_pad, paths_y_lo - paths_y_top_pad)

    # Choice-axis limits: centered at x = 0, fixed range covering full travel and [-1, +1]
    choice_max_x = max(float(np.max(np.abs(pts[:, 0]))), 1.0)
    choice_pad = max(0.08 * choice_max_x, 0.12)
    choice_xlim = (-(choice_max_x + choice_pad), choice_max_x + choice_pad)

    # Cross-track limits: centered strictly on the plotted cross-track data (unchanged)
    xt_lo = float(lo2[1])
    xt_hi = float(hi2[1])
    xt_mid = 0.5 * (xt_lo + xt_hi)
    xt_half = 0.5 * (xt_hi - xt_lo)
    xt_pad = 0.10 * max(xt_hi - xt_lo, 0.25)
    xtrack_xlim = (xt_mid - xt_half - xt_pad, xt_mid + xt_half + xt_pad)

    y_all = np.concatenate(y_list)
    y_all = y_all[np.isfinite(y_all)]
    if not len(y_all):
        y_lo, y_hi = 0.0, 1.0
    else:
        y_lo, y_hi = float(y_all.min()), float(y_all.max())
    y_span = max(y_hi - y_lo, 1e-6 if y_mode != "index" else 1.0)
    y_pad = 0.05 * y_span
    y_lim = (y_lo - y_pad, y_hi + y_pad)

    return {
        "paths": (paths_xlim, paths_ylim),
        "choice": (choice_xlim, y_lim),
        "xtrack": (xtrack_xlim, y_lim),
    }


def _draw_panel(
    ax,
    plot_type: str,
    subset: pd.DataFrame,
    trajectories: dict,
    times: dict,
    *,
    keys: Sequence[str],
    rat_col: str,
    animals: Sequence,
    color_map: dict,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    y_mode: str = "index",
    mark_ends: bool = False,
    show_medoid: bool = False,
    show_summary: bool | None = None,
    show_range: bool = True,
    measure: str | None = None,
    mode: str = "extremes",
    group=None,
    title: str = "",
    highlight_keys: set[tuple] | None = None,
    show_legend: bool = True,
    ports_xy: np.ndarray | None = None,
    port_radius: float = np.nan,
):
    """Render one panel (paths, choice, or xtrack) on an existing Axes."""
    if show_summary is not None:
        show_medoid = bool(show_summary)
    counts = (
        subset.groupby(rat_col, observed=True).size().reindex(animals, fill_value=0)
    )
    balanced = len(counts) > 0 and counts.nunique() == 1 and counts.iloc[0] > 0

    if plot_type == "paths":
        _draw_ports(ax, ports_xy, port_radius)
    elif plot_type == "choice":
        for xv in (-1.0, 1.0):
            ax.axvline(
                xv,
                color="#888888",
                linestyle="--",
                linewidth=0.8,
                alpha=0.75,
                zorder=1,
            )

    group_paths: list[np.ndarray] = []
    group_times: list[np.ndarray | None] = []
    coord_index = 0 if plot_type == "choice" else 1

    for animal in animals:
        rows = subset.loc[subset[rat_col].eq(animal)]
        a_keys = [tuple(row[c] for c in keys) for _, row in rows.iterrows()]
        a_paths = [trajectories[k] for k in a_keys]
        a_times = [times.get(k) for k in a_keys]
        group_paths.extend(a_paths)
        group_times.extend(a_times)

        color = color_map[animal]
        label = str(animal) if balanced else f"{animal} (n={len(a_paths)})"
        if plot_type == "paths":
            if a_paths:
                combined = np.concatenate(
                    [np.vstack([p, [np.nan, np.nan]]) for p in a_paths]
                )
                xs, ys = combined[:, 0], combined[:, 1]
            else:
                xs = ys = np.empty(0, dtype=float)
        else:
            if a_paths:
                xs = np.concatenate(
                    [np.append(p[:, coord_index], np.nan) for p in a_paths]
                )
                ys = np.concatenate(
                    [
                        np.append(_axis_y(p, t, y_mode), np.nan)
                        for p, t in zip(a_paths, a_times)
                    ]
                )
            else:
                xs = ys = np.empty(0, dtype=float)

        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=1.0,
            alpha=0.70,
            label=label if a_paths else "_nolegend_",
        )

        if mark_ends and a_paths:
            for which, marker in ((0, "o"), (-1, "x")):
                if plot_type == "paths":
                    ex = np.array([p[which, 0] for p in a_paths], dtype=float)
                    ey = np.array([p[which, 1] for p in a_paths], dtype=float)
                else:
                    ex = np.array([p[which, coord_index] for p in a_paths], dtype=float)
                    ey = np.array(
                        [
                            _axis_y(p, t, y_mode)[which]
                            for p, t in zip(a_paths, a_times)
                        ],
                        dtype=float,
                    )
                good = np.isfinite(ex) & np.isfinite(ey)
                if good.any():
                    ax.scatter(
                        ex[good],
                        ey[good],
                        s=11,
                        marker=marker,
                        color=color,
                        alpha=0.75,
                        linewidths=0.7,
                        zorder=3,
                    )

    if show_medoid and group_paths:
        medoid_key = _select_medoid_key(
            subset,
            trajectories,
            keys=keys,
            measure=measure,
            mode=mode,
            group=group,
        )
        if medoid_key is not None and medoid_key in trajectories:
            m_path = trajectories[medoid_key]
            if plot_type == "paths":
                mx, my = m_path[:, 0], m_path[:, 1]
            else:
                mx = m_path[:, coord_index]
                my = _axis_y(m_path, times.get(medoid_key), y_mode)
            ax.plot(
                mx,
                my,
                color=MEDOID_COLOR,
                linewidth=2.3,
                alpha=0.95,
                zorder=4,
                label="Medoid",
            )

    if highlight_keys:
        for _, row in subset.iterrows():
            key = tuple(row[c] for c in keys)
            if key not in highlight_keys:
                continue
            path = trajectories.get(key)
            if path is None:
                continue
            if plot_type == "paths":
                hx, hy = path[:, 0], path[:, 1]
            else:
                hx = path[:, coord_index]
                hy = _axis_y(path, times.get(key), y_mode)
            ax.plot(
                hx,
                hy,
                color=HIGHLIGHT_COLOR,
                linewidth=2.2,
                alpha=0.95,
                zorder=5,
                scalex=False,
                scaley=False,
            )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    if plot_type == "paths":
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Choice-axis position")
        ax.set_ylabel("Cross-track position")
    elif plot_type == "choice":
        ax.set_xlabel("Choice-axis position")
        ax.set_ylabel(_y_axis_label(y_mode))
    else:
        ax.set_xlabel("Cross-track position")
        ax.set_ylabel(_y_axis_label(y_mode))

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9.5)

    full_title = title
    if show_range and measure and measure in subset.columns and len(subset):
        vals = pd.to_numeric(subset[measure], errors="coerce").dropna()
        if len(vals):
            full_title += f"\nPooled range: {vals.min():.4g} to {vals.max():.4g}"
    if full_title:
        ax.set_title(full_title, fontsize=11, pad=10)
    if show_legend:
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0,
            fontsize=8.5,
            frameon=False,
        )


# --------------------------------------------------------------------------
# Data layer (no GUI)
# --------------------------------------------------------------------------


class ExtremesData:
    """Tables, port frames, and stored paths behind the extremes viewer.

    The viewer shows, for one measure at a time, the paths of the trials in
    each group: the Smallest and Largest trials of each animal, the thirds
    of the measure, or the phenotypes. This record contains the tables and
    does the selection and drawing, so it can also be used without a
    window.

    Parameters
    ----------
    scalars : pandas.DataFrame
        Trial table, one row per trial, with the keys, the animal column,
        the chosen side, and the measures.
    continuous : pandas.DataFrame
        Frame-by-frame table with the keys, ``time_col`` in seconds, and the
        positions ``xy_cols`` in pixels.
    ports : pandas.DataFrame
        Long table of port positions for ``make_port_frames``, with
        ``port``, ``x_px``, and ``y_px`` in pixels.
    module : module, str, or None, optional
        The plotting module. See ``load_module``.
    keys : sequence of str, optional
        Columns that name each trial. Default is
        ``("animal", "session", "absolute_trial")``. When these are absent,
        ``animal_id``, ``session_id``, and ``trial`` are used if present.
    rat_col : str, optional
        Column that names the animal. The parameter name is kept for older
        scripts. Default is ``"animal"``.
    session_cols : sequence of str or None, optional
        Columns that name one port layout. None uses the animal column, one
        layout per animal.
    choice_col : str, optional
        Chosen-side column. Default is ``"choice"``.
    phenotype_col : str or None, optional
        Phenotype column. None finds ``phenotype`` or ``phenotype_label``.
    xy_cols : sequence of str, optional
        Position columns, in pixels. Default is ``("x", "y")``.
    time_col : str, optional
        Time column, in seconds. Default is ``"time_s"``.
    start, end : str or float, optional
        Path start and end, as time columns or times in seconds. Default is
        ``"center_entry_time_s"`` and ``"choice_entry_time_s"``.
    frame_col : str or None, optional
        Frame-number column. Default is ``"frame"``.
    max_gap_s : float or None, optional
        Longest time step that is not a break, in seconds.
    port_spacing_cm : float or None, optional
        Distance between adjacent ports, in cm. Default is 4.0.
    port_diameter_cm : float, optional
        Port diameter, in cm. Default is 2.54.
    expected_rats : sequence or None, optional
        The animals that must be present.
    measures : sequence of str or None, optional
        Measures to offer. None offers every numeric measure column.
    exclude : sequence of str, optional
        Columns to leave out when ``measures`` is None.

    Attributes
    ----------
    rats : list
        The animals, sorted.
    colors : tuple of str
        The color cycle, hex codes.
    color_map : dict
        The color of each animal.
    measures : list of str
        The measures offered.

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
    >>> from erpa.extras.extremes_viewer.erpa_extremes_viewer import ExtremesData
    >>> data = ExtremesData(scalars, continuous, ports)
    >>> data.rats, data.keys, data.measures
    (['R01', 'R02', 'R03'], ['animal', 'session', 'trial'], ['rt'])
    >>> data.color_map["R01"]
    '#0072B2'
    """

    def __init__(
        self,
        scalars: pd.DataFrame,
        continuous: pd.DataFrame,
        ports: pd.DataFrame,
        *,
        module=None,
        keys: Sequence[str] = DEFAULT_KEYS,
        rat_col: str = DEFAULT_RAT_COL,
        session_cols: Sequence[str] | None = None,
        choice_col: str = "choice",
        phenotype_col: str | None = None,
        xy_cols: Sequence[str] = ("x", "y"),
        time_col: str = "time_s",
        start="center_entry_time_s",
        end="choice_entry_time_s",
        frame_col: str | None = "frame",
        max_gap_s: float | None = None,
        port_spacing_cm: float | None = 4.0,
        port_diameter_cm: float = 2.54,
        expected_rats: Sequence | None = None,
        measures: Sequence[str] | None = None,
        exclude: Sequence[str] = (),
    ):
        self.module = load_module(module)
        # Auto-detect canonical ('animal') vs legacy ('rat') columns when defaults are used.
        if rat_col == DEFAULT_RAT_COL and rat_col not in scalars.columns:
            detected = next(
                (
                    c
                    for c in ("animal", "animal_id", "rat", "rat_id")
                    if c in scalars.columns
                ),
                rat_col,
            )
            rat_col = detected
        keys_list = list(keys)
        if tuple(keys_list) == DEFAULT_KEYS and not set(keys_list).issubset(
            scalars.columns
        ):
            a_col = rat_col if rat_col in scalars.columns else keys_list[0]
            s_col = next(
                (c for c in ("session", "session_id") if c in scalars.columns),
                "session",
            )
            t_col = next(
                (c for c in ("absolute_trial", "trial") if c in scalars.columns),
                "absolute_trial",
            )
            keys_list = [a_col, s_col, t_col]
        self.keys = keys_list
        self.rat_col = rat_col
        self.session_cols = [rat_col] if session_cols is None else list(session_cols)
        self.choice_col = choice_col
        self.path_options = dict(
            keys=self.keys,
            session_cols=self.session_cols,
            xy_cols=list(xy_cols),
            time_col=time_col,
            choice_col=choice_col,
            start=start,
            end=end,
            frame_col=frame_col,
            max_gap_s=max_gap_s,
        )
        self.expected_rats = expected_rats

        if not set(self.session_cols).issubset(self.keys):
            raise ValueError(
                f"session_cols {self.session_cols} must be part of keys {self.keys}."
            )
        needed = set(self.keys) | {rat_col, choice_col}
        missing = needed - set(scalars.columns)
        if missing:
            raise ValueError(f"scalars is missing columns: {sorted(missing)}")
        missing = set(self.keys) - set(continuous.columns)
        if missing:
            raise ValueError(f"continuous is missing key columns: {sorted(missing)}")
        if continuous[self.keys].isna().any().any():
            raise ValueError(f"continuous has missing values in {self.keys}.")

        self.scalars = scalars.reset_index(drop=True)
        self.continuous = continuous.reset_index(drop=True)

        if phenotype_col is not None:
            if phenotype_col not in self.scalars.columns:
                raise ValueError(f"phenotype_col {phenotype_col!r} not in scalars.")
            self.phenotype_col: str | None = phenotype_col
        else:
            self.phenotype_col = next(
                (
                    c
                    for c in ("phenotype", "phenotype_label")
                    if c in self.scalars.columns
                ),
                None,
            )

        self.load_messages: list[str] = []
        with _collect_warnings(self.load_messages):
            self.port_frames = self.module.make_port_frames(
                ports, self.session_cols, port_spacing_cm, port_diameter_cm
            )

        reserved = set(self.keys) | {rat_col, choice_col} | set(self.session_cols)
        if self.phenotype_col is not None:
            reserved.add(self.phenotype_col)
        if measures is None:
            self.measures = scalar_columns(self.scalars, reserved, exclude)
        else:
            self.measures = list(measures)
            bad = [m for m in self.measures if m not in self.scalars or m in reserved]
            if bad:
                raise ValueError(f"Unknown or reserved measures: {bad}")
        if not self.measures:
            raise ValueError("No numeric scalar columns to offer.")

        # Row positions of each trial in the continuous table, computed once,
        # so each module call receives only the rows of its own trial.
        groups = self.continuous.groupby(self.keys, sort=False).indices
        self._rows = {
            (k if isinstance(k, tuple) else (k,)): v for k, v in groups.items()
        }
        self._paths: dict[tuple, np.ndarray] = {}
        self._times: dict[tuple, np.ndarray] = {}
        self._failures: dict[tuple, str] = {}

    @property
    def rats(self) -> list:
        """The animals in the trial table, sorted."""
        return sorted(self.scalars[self.rat_col].unique(), key=str)

    @property
    def colors(self) -> tuple[str, ...]:
        """The color cycle used for animals, as hex codes."""
        return tuple(getattr(self.module, "OKABE_ITO_COLORS", _FALLBACK_COLORS))

    @property
    def color_map(self) -> dict:
        """The color of each animal, as hex codes."""
        return _animal_color_map(self.rats, self.colors)

    def trial_keys(self, selected: pd.DataFrame) -> list[tuple]:
        """Return the key tuple of each selected trial.

        Parameters
        ----------
        selected : pandas.DataFrame
            Selected trial rows.

        Returns
        -------
        list of tuple
            One tuple of key values per row.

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
        >>> from erpa.extras.extremes_viewer.erpa_extremes_viewer import ExtremesData
        >>> data = ExtremesData(scalars, continuous, ports)
        >>> selected, notes = data.select("rt", 2)
        >>> [tuple(map(str, key)) for key in data.trial_keys(selected)[:2]]
        [('R01', 's1', '1'), ('R01', 's1', '2')]
        """
        columns = [selected[c].to_numpy() for c in self.keys]
        return [tuple(values) for values in zip(*columns)]

    def _scalars_for_selection(self, max_rt: float | None) -> pd.DataFrame:
        if max_rt is None:
            return self.scalars
        if "rt" not in self.scalars.columns:
            raise ValueError(
                "Cannot filter by RT: column 'rt' is not present in scalars."
            )
        rt_vals = pd.to_numeric(self.scalars["rt"], errors="coerce").to_numpy(
            dtype=float
        )
        if "sampling" in self.scalars.columns:
            samp_vals = pd.to_numeric(
                self.scalars["sampling"], errors="coerce"
            ).to_numpy(dtype=float)
            dur = samp_vals + rt_vals
            label = "sampling + rt"
        else:
            dur = rt_vals
            label = "rt"
        mask = np.isfinite(dur) & (dur < float(max_rt))
        filtered = self.scalars.loc[mask]
        if filtered.empty:
            raise ValueError(f"No trials with {label} < {float(max_rt):g} s.")
        return filtered

    def select(self, measure: str, n: int, *, max_rt: float | None = None):
        """Select the Smallest and Largest trials of each animal for one measure.

        This calls ``select_extremes``.

        Parameters
        ----------
        measure : str
            Measure column.
        n : int
            Trials per animal in each tail.
        max_rt : float or None, optional
            Keep only trials with ``sampling + rt < max_rt`` (or ``rt < max_rt``
            when ``sampling`` is absent) before selecting. Default is None (no
            duration filter).

        Returns
        -------
        selected : pandas.DataFrame
            The selected rows, with ``extreme_group`` and ``extreme_rank``.
        messages : list of str
            Warnings raised during selection, such as ties.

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
        >>> from erpa.extras.extremes_viewer.erpa_extremes_viewer import ExtremesData
        >>> data = ExtremesData(scalars, continuous, ports)
        >>> selected, messages = data.select("rt", 2)
        >>> selected["extreme_group"].value_counts().to_dict(), messages
        ({'Smallest': 6, 'Largest': 6}, [])
        """
        messages: list[str] = []
        params = inspect.signature(self.module.select_extremes).parameters
        kwargs = {}
        if "animal_col" in params:
            kwargs["animal_col"] = self.rat_col
        else:
            kwargs["rat_col"] = self.rat_col
        if "expected_animals" in params:
            kwargs["expected_animals"] = self.expected_rats
        else:
            kwargs["expected_rats"] = self.expected_rats
        scalars = self._scalars_for_selection(max_rt)
        with _collect_warnings(messages):
            selected = self.module.select_extremes(
                scalars,
                measure,
                n,
                self.keys,
                **kwargs,
            )
        return selected, messages

    def select_group(
        self,
        measure: str,
        n: int,
        mode: str = "extremes",
        *,
        random_state: int = 0,
        max_rt: float | None = None,
    ):
        """Select trials for one grouping mode.

        Parameters
        ----------
        measure : str
            Measure column.
        n : int
            Trials per animal in each group. For thirds and phenotypes, a random
            draw of at most ``n`` per animal and group.
        mode : {"extremes", "tertiles", "phenotype"}, optional
            Grouping. Default is ``"extremes"``.
        random_state : int, optional
            Seed for the random draw. Default is 0.
        max_rt : float or None, optional
            Keep only trials with ``sampling + rt < max_rt`` (or ``rt < max_rt``
            when ``sampling`` is absent) before selecting. Default is None (no
            duration filter).

        Returns
        -------
        selected : pandas.DataFrame
            The selected rows.
        group_col : str
            Column that contains the group of each row.
        messages : list of str
            Warnings raised during selection.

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
        >>> from erpa.extras.extremes_viewer.erpa_extremes_viewer import ExtremesData
        >>> data = ExtremesData(scalars, continuous, ports)
        >>> selected, group_col, messages = data.select_group("rt", 2, mode="tertiles")
        >>> group_col, len(selected)
        ('tertile', 18)
        """
        if mode == "extremes":
            selected, messages = self.select(measure, n, max_rt=max_rt)
            return selected, "extreme_group", messages

        if mode == "tertiles":
            messages: list[str] = []
            scalars = self._scalars_for_selection(max_rt)
            fn = getattr(self.module, "select_tertiles", None)
            if fn is not None:
                params = inspect.signature(fn).parameters
                kwargs = dict(
                    n_per_animal=n,
                    keys=self.keys,
                    random_state=random_state,
                    ties="rank",
                )
                if "animal_col" in params:
                    kwargs["animal_col"] = self.rat_col
                elif "rat_col" in params:
                    kwargs["rat_col"] = self.rat_col
                with _collect_warnings(messages):
                    selected = fn(scalars, measure, **kwargs)
                return selected, "tertile", messages
            # Built-in within-animal rank tertile fallback for legacy modules.
            work = scalars.copy()
            work[measure] = pd.to_numeric(work[measure], errors="raise")
            finite = np.isfinite(work[measure].to_numpy(dtype=float))
            if (~finite).any():
                messages.append(
                    f"Excluded {int((~finite).sum())} nonfinite {measure} values."
                )
            work = work.loc[finite]
            rng = np.random.default_rng(random_state)
            pieces = []
            for animal in self.rats:
                sub = work.loc[work[self.rat_col].eq(animal)].sort_values(
                    [measure] + self.keys, kind="mergesort"
                )
                if len(sub) < 3:
                    raise ValueError(
                        f"{animal}: fewer than 3 finite {measure} values for tertiles."
                    )
                for label, chunk in zip(
                    ("Lower", "Middle", "Upper"), np.array_split(sub, 3)
                ):
                    chunk = chunk.copy()
                    chunk["tertile"] = label
                    if len(chunk) > n:
                        pick = np.sort(rng.choice(len(chunk), n, replace=False))
                        chunk = chunk.iloc[pick]
                    pieces.append(chunk)
            selected = pd.concat(pieces, ignore_index=True)
            selected["tertile"] = pd.Categorical(
                selected["tertile"],
                categories=["Lower", "Middle", "Upper"],
                ordered=True,
            )
            return selected, "tertile", messages

        if mode == "phenotype":
            if self.phenotype_col is None:
                raise ValueError(
                    "No phenotype column found in scalars (expected 'phenotype' or 'phenotype_label')."
                )
            messages = []
            col = self.phenotype_col
            scalars = self._scalars_for_selection(max_rt)
            work = scalars.loc[scalars[col].notna()].copy()
            if work.empty:
                raise ValueError(f"Column {col!r} has no non-missing phenotype labels.")
            rng = np.random.default_rng(random_state)
            pieces = []
            for _, grp in work.groupby([self.rat_col, col], observed=True, sort=True):
                grp = grp.sort_values(self.keys, kind="mergesort")
                if len(grp) > n:
                    pick = np.sort(rng.choice(len(grp), n, replace=False))
                    grp = grp.iloc[pick]
                pieces.append(grp)
            selected = pd.concat(pieces, ignore_index=True)
            full_counts = work[col].value_counts(dropna=True).to_dict()
            present = list(pd.unique(selected[col].dropna()))
            pinned = [g for g in PHENOTYPE_PRIORITY if g in present]
            rest = sorted(
                (g for g in present if g not in pinned),
                key=lambda g: (-int(full_counts.get(g, 0)), str(g)),
            )
            selected[col] = pd.Categorical(
                selected[col], categories=pinned + rest, ordered=True
            )
            return selected, col, messages

        raise ValueError(f"Unknown mode {mode!r}.")

    def _elapsed_time_for_trial(
        self, row: pd.Series, trial_table: pd.DataFrame
    ) -> np.ndarray | None:
        """Compute elapsed time (s) aligned with ``take_continuous_paths`` output."""
        time_col = self.path_options["time_col"]
        frame_col = self.path_options["frame_col"]
        start = self.path_options["start"]
        end = self.path_options["end"]
        max_gap_s = self.path_options["max_gap_s"]

        table = trial_table.copy()
        table[time_col] = pd.to_numeric(table[time_col], errors="raise")
        table = table.sort_values(time_col, kind="mergesort")
        t = table[time_col].to_numpy(dtype=float)
        if len(t) < 2 or not np.isfinite(t).all():
            return None
        dt = float(np.median(np.diff(t)))

        def _resolve(spec):
            if isinstance(spec, str):
                if spec in table:
                    vals = (
                        pd.to_numeric(table[spec], errors="coerce")
                        .dropna()
                        .to_numpy(float)
                    )
                    return float(vals[0]) if len(vals) else None
                if spec in row and pd.notna(row[spec]):
                    return float(row[spec])
                return None
            return float(spec)

        if start is None and end is None:
            lo, hi = t[0], t[-1]
        else:
            lo, hi = _resolve(start), _resolve(end)
            if lo is None or hi is None:
                return None

        keep = (t >= lo - 1e-9) & (t <= hi + 1e-9)
        table, t = table.loc[keep], t[keep]
        if len(t) < 2:
            return None
        rel_t = t - t[0]
        threshold = 1.5 * dt if max_gap_s is None else max_gap_s
        gaps = np.diff(t) > threshold
        if frame_col is not None and frame_col in table:
            f = pd.to_numeric(table[frame_col], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(f).all():
                gaps |= np.diff(f) > 1
        if gaps.any():
            rel_t = np.insert(rel_t, np.flatnonzero(gaps) + 1, np.nan)
        return rel_t

    def _extract(self, selected: pd.DataFrame, keys: list[tuple]):
        """One take_continuous_paths call for these trials. Raises on any failure."""
        rows = [self._rows[k] for k in keys if k in self._rows]
        table = (
            self.continuous.iloc[np.concatenate(rows)]
            if rows
            else self.continuous.iloc[:0]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = self.module.take_continuous_paths(
                selected, table, self.port_frames, **self.path_options
            )
        paths_list = [out[k] for k in keys]
        times_list = []
        for (_, row), key, path in zip(selected.iterrows(), keys, paths_list):
            t_vec = None
            if key in self._rows:
                t_vec = self._elapsed_time_for_trial(
                    row, self.continuous.iloc[self._rows[key]]
                )
            if t_vec is None or len(t_vec) != len(path):
                t_vec = np.arange(len(path), dtype=float)
            times_list.append(t_vec)
        return paths_list, times_list

    def paths(self, selected: pd.DataFrame):
        """Cut the selected trials' paths in port-frame units, keeping results for reuse.

        New trials are cut together with ``take_continuous_paths``. If that
        fails, each trial is retried alone, so that every failing trial is
        reported.

        Parameters
        ----------
        selected : pandas.DataFrame
            Selected trial rows.

        Returns
        -------
        trajectories : dict
            One path per trial key, of shape (n_frames, 2), in units of the
            center-to-chosen-port distance.
        failures : dict
            An error message per trial key that could not be cut.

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
        >>> from erpa.extras.extremes_viewer.erpa_extremes_viewer import ExtremesData
        >>> data = ExtremesData(scalars, continuous, ports)
        >>> selected, messages = data.select("rt", 2)
        >>> trajectories, failures = data.paths(selected)
        >>> len(trajectories), failures
        (12, {})
        """
        keys = self.trial_keys(selected)
        todo = [
            i
            for i, key in enumerate(keys)
            if key not in self._paths and key not in self._failures
        ]
        if todo:
            todo_keys = [keys[i] for i in todo]
            try:
                batch_paths, batch_times = self._extract(selected.iloc[todo], todo_keys)
                self._paths.update(zip(todo_keys, batch_paths))
                self._times.update(zip(todo_keys, batch_times))
            except ValueError:
                for i in todo:
                    try:
                        (p_one,), (t_one,) = self._extract(
                            selected.iloc[[i]], [keys[i]]
                        )
                        self._paths[keys[i]] = p_one
                        self._times[keys[i]] = t_one
                    except ValueError as err:
                        self._failures[keys[i]] = str(err)
        trajectories, failures = {}, {}
        for key in keys:
            if key in self._paths:
                trajectories[key] = self._paths[key]
            else:
                failures[key] = self._failures[key]
        return trajectories, failures

    def times(self, selected: pd.DataFrame) -> dict[tuple, np.ndarray]:
        """Return the elapsed time of each sample of the selected paths.

        Times are stored when ``paths`` cuts a trial. Call ``paths`` first.
        Trials not yet cut are left out.

        Parameters
        ----------
        selected : pandas.DataFrame
            Selected trial rows.

        Returns
        -------
        dict
            One array per trial key, in seconds from the path start, matching
            ``paths(selected)`` sample for sample.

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
        >>> from erpa.extras.extremes_viewer.erpa_extremes_viewer import ExtremesData
        >>> data = ExtremesData(scalars, continuous, ports)
        >>> selected, messages = data.select("rt", 2)
        >>> trajectories, failures = data.paths(selected)
        >>> times = data.times(selected)
        >>> next(iter(times.values()))[:3]                     # seconds
        array([0.  , 0.04, 0.08])
        """
        return {
            key: self._times[key]
            for key in self.trial_keys(selected)
            if key in self._times
        }

    def _filter_visible(
        self, selected: pd.DataFrame, visible_animals: Sequence | None
    ) -> tuple[pd.DataFrame, list]:
        all_animals = self.rats
        if visible_animals is None:
            keep = [a for a in all_animals if selected[self.rat_col].eq(a).any()]
            return selected, keep
        vis_set = set(visible_animals)
        keep = [a for a in all_animals if a in vis_set]
        filtered = selected.loc[selected[self.rat_col].isin(vis_set)]
        return filtered, keep

    def figures(
        self,
        measure: str,
        selected: pd.DataFrame,
        trajectories: dict,
        *,
        mark_ends: bool = False,
        show_range: bool = True,
        show_medoid: bool = False,
        show_summary: bool | None = None,
        y_mode: str = "index",
        mode: str = "extremes",
        group_col: str = "extreme_group",
        visible_animals: Sequence | None = None,
        highlight_keys: Sequence[tuple] | None = None,
        figsize=None,
    ):
        """Draw every group and panel type as separate figures.

        Three panel types are drawn: the 2-D paths, motion along the choice
        axis, and motion across it.

        Parameters
        ----------
        measure : str
            Measure column, used in titles.
        selected : pandas.DataFrame
            Selected trial rows.
        trajectories : dict
            Paths from ``paths``.
        mark_ends : bool, optional
            Mark path starts and ends. Default is False.
        show_range : bool, optional
            Show the measure's range in titles. Default is True.
        show_medoid : bool, optional
            Overlay the medoid trial of each group. Default is False.
        show_summary : bool or None, optional
            Show a group summary. None decides from the mode.
        y_mode : {"index", "time", "progress"}, optional
            Vertical axis of the motion panels: sample number, elapsed time in
            seconds, or trial progress from 0 to 1. Default is ``"index"``.
        mode : str, optional
            Grouping mode. Default is ``"extremes"``.
        group_col : str, optional
            Column with the group of each row. Default is ``"extreme_group"``.
        visible_animals : sequence or None, optional
            Animals to draw. None draws all.
        highlight_keys : sequence of tuple or None, optional
            Trial keys to overlay in black.
        figsize : tuple of float or None, optional
            Size of each figure, in inches.

        Returns
        -------
        figures : dict
            ``{panel type: {group: figure}}``. Panel types are ``"paths"``,
            ``"choice"``, and ``"xtrack"``.
        messages : list of str
            Warnings raised while drawing.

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
        >>> from erpa.extras.extremes_viewer.erpa_extremes_viewer import ExtremesData
        >>> data = ExtremesData(scalars, continuous, ports)
        >>> selected, messages = data.select("rt", 2)
        >>> trajectories, failures = data.paths(selected)
        >>> figures, messages = data.figures("rt", selected, trajectories)
        >>> {panel: list(groups) for panel, groups in figures.items()}
        {'paths': ['Smallest', 'Largest'], 'choice': ['Smallest', 'Largest'], 'xtrack': ['Smallest', 'Largest']}
        >>> plt.close("all")
        """
        if show_summary is not None:
            show_medoid = bool(show_summary)
        messages: list[str] = []
        filtered, animals = self._filter_visible(selected, visible_animals)
        groups = _group_order(selected, group_col, mode)
        if not groups:
            raise ValueError("No groups available to plot.")
        if filtered.empty:
            raise ValueError("No visible animals selected.")

        times_map = self.times(filtered)
        ports_xy, port_radius, port_bounds = _port_geometry_summary(
            filtered, self.port_frames, self.session_cols, self.choice_col
        )
        limits = _compute_panel_limits(
            filtered,
            trajectories,
            times_map,
            self.keys,
            y_mode,
            port_bounds_xy=port_bounds,
        )
        metric_labels = getattr(self.module, "METRIC_LABELS", {})
        display_name = metric_labels.get(measure, measure)
        size = (7.2, 4.0) if figsize is None else figsize
        cmap = self.color_map
        hl_set = set(highlight_keys) if highlight_keys else None

        out: dict[str, dict[str, Figure]] = {plot: {} for plot, _, _ in PLOTS}
        for plot, _, _ in PLOTS:
            xlim, ylim = limits[plot]
            for group in groups:
                subset = filtered.loc[filtered[group_col].eq(group)]
                fig = Figure(figsize=size)
                FigureCanvasAgg(fig)
                ax = fig.add_subplot(111)
                if mode == "extremes":
                    title = f"{group} values: {display_name}"
                elif mode == "tertiles":
                    title = f"{group} tertile: {display_name}"
                else:
                    title = f"{group}"
                _draw_panel(
                    ax,
                    plot,
                    subset,
                    trajectories,
                    times_map,
                    keys=self.keys,
                    rat_col=self.rat_col,
                    animals=animals,
                    color_map=cmap,
                    xlim=xlim,
                    ylim=ylim,
                    y_mode=y_mode,
                    mark_ends=mark_ends,
                    show_medoid=show_medoid,
                    show_range=show_range and mode != "phenotype",
                    measure=measure,
                    mode=mode,
                    group=group,
                    title=title,
                    highlight_keys=hl_set,
                    show_legend=True,
                    ports_xy=ports_xy if plot == "paths" else None,
                    port_radius=port_radius if plot == "paths" else np.nan,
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
                out[plot][group] = fig
        return out, messages

    def composite_figure(
        self,
        measure: str,
        selected: pd.DataFrame,
        trajectories: dict,
        *,
        mark_ends: bool = False,
        show_range: bool = True,
        show_medoid: bool = False,
        show_summary: bool | None = None,
        y_mode: str = "index",
        mode: str = "extremes",
        group_col: str = "extreme_group",
        visible_animals: Sequence | None = None,
        highlight_keys: Sequence[tuple] | None = None,
        figsize: tuple[float, float] | None = None,
    ) -> Figure:
        """Draw every group and panel type in one grid figure, ready for a slide.

        Rows are groups. Columns are the 2-D paths, motion along the choice
        axis, and motion across it.

        Parameters
        ----------
        measure, selected, trajectories, mark_ends, show_range, show_medoid, show_summary, y_mode, mode, group_col, visible_animals, highlight_keys
            As in ``figures``.
        figsize : tuple of float or None, optional
            Figure size, in inches. None sizes it to the grid.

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
        >>> from erpa.extras.extremes_viewer.erpa_extremes_viewer import ExtremesData
        >>> data = ExtremesData(scalars, continuous, ports)
        >>> selected, messages = data.select("rt", 2)
        >>> trajectories, failures = data.paths(selected)
        >>> fig = data.composite_figure("rt", selected, trajectories)
        >>> len(fig.axes)                                     # 2 groups by 3 panel types
        6
        >>> plt.close(fig)
        """
        if show_summary is not None:
            show_medoid = bool(show_summary)
        filtered, animals = self._filter_visible(selected, visible_animals)
        groups = _group_order(selected, group_col, mode)
        if not groups or filtered.empty:
            raise ValueError("Nothing visible to render in composite figure.")
        times_map = self.times(filtered)
        ports_xy, port_radius, port_bounds = _port_geometry_summary(
            filtered, self.port_frames, self.session_cols, self.choice_col
        )
        limits = _compute_panel_limits(
            filtered,
            trajectories,
            times_map,
            self.keys,
            y_mode,
            port_bounds_xy=port_bounds,
        )
        metric_labels = getattr(self.module, "METRIC_LABELS", {})
        display_name = metric_labels.get(measure, measure)
        cmap = self.color_map
        hl_set = set(highlight_keys) if highlight_keys else None

        n_rows = len(groups)
        size = figsize or (15.5, 4.2 * n_rows + 0.7)
        fig = Figure(figsize=size)
        FigureCanvasAgg(fig)
        axes = fig.subplots(n_rows, len(PLOTS), squeeze=False)

        for r, group in enumerate(groups):
            subset = filtered.loc[filtered[group_col].eq(group)]
            for c, (plot, _, col_title) in enumerate(PLOTS):
                xlim, ylim = limits[plot]
                panel_title = f"{group} — {col_title}" if r == 0 else str(group)
                _draw_panel(
                    axes[r, c],
                    plot,
                    subset,
                    trajectories,
                    times_map,
                    keys=self.keys,
                    rat_col=self.rat_col,
                    animals=animals,
                    color_map=cmap,
                    xlim=xlim,
                    ylim=ylim,
                    y_mode=y_mode,
                    mark_ends=mark_ends,
                    show_medoid=show_medoid,
                    show_range=show_range and mode != "phenotype" and c == 0,
                    measure=measure,
                    mode=mode,
                    group=group,
                    title=panel_title,
                    highlight_keys=hl_set,
                    show_legend=(c == len(PLOTS) - 1),
                    ports_xy=ports_xy if plot == "paths" else None,
                    port_radius=port_radius if plot == "paths" else np.nan,
                )

        header = (
            f"ERPA {mode}: {display_name}"
            if mode != "phenotype"
            else "ERPA trajectories by phenotype"
        )
        fig.suptitle(header, fontsize=13, fontweight="bold", y=0.995)
        if mark_ends:
            fig.text(
                0.5,
                0.008,
                "o = displayed segment start; x = displayed segment end",
                ha="center",
                fontsize=9,
            )
        fig.tight_layout(rect=(0, 0.03 if mark_ends else 0, 1, 0.965))
        return fig

    def save_figures(
        self,
        measure: str,
        n: int,
        path,
        *,
        mark_ends: bool = False,
        show_range: bool = True,
        show_medoid: bool = False,
        show_summary: bool | None = None,
        y_mode: str = "index",
        mode: str = "extremes",
        max_rt: float | None = None,
        visible_animals: Sequence | None = None,
        highlight_keys: Sequence[tuple] | None = None,
        figsize=None,
        dpi: int = 300,
    ) -> list[Path]:
        """Select, draw, and save one image file per group and panel type.

        Parameters
        ----------
        measure : str
            Measure column.
        n : int
            Trials per animal in each group.
        path : str or path
            Base file name. The group and panel type are added before the
            ending, which sets the format, such as ``.png`` or ``.svg``.
        mark_ends, show_range, show_medoid, show_summary, y_mode, mode, visible_animals, highlight_keys, figsize
            As in ``figures``.
        dpi : int, optional
            Resolution, in dots per inch. Default is 300.

        Returns
        -------
        list of pathlib.Path
            The written files.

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
        >>> import pathlib, tempfile
        >>> from erpa.extras.extremes_viewer.erpa_extremes_viewer import ExtremesData
        >>> data = ExtremesData(scalars, continuous, ports)
        >>> folder = pathlib.Path(tempfile.mkdtemp())
        >>> written = data.save_figures("rt", 2, folder / "rt.png", dpi=72)
        >>> [p.name for p in written[:2]], len(written)
        (['rt_paths_smallest.png', 'rt_paths_largest.png'], 6)
        """
        if show_summary is not None:
            show_medoid = bool(show_summary)
        path = Path(path).expanduser()
        suffix = path.suffix or ".png"
        path.parent.mkdir(parents=True, exist_ok=True)
        selected, group_col, _ = self.select_group(measure, n, mode, max_rt=max_rt)
        trajectories, failures = self.paths(selected)
        if failures:
            key, text = next(iter(failures.items()))
            raise ValueError(
                f"{measure}: {len(failures)} selected trials lack paths, "
                f"e.g. {_fmt_key(key)}: {text}"
            )
        figures, _ = self.figures(
            measure,
            selected,
            trajectories,
            mark_ends=mark_ends,
            show_range=show_range,
            show_medoid=show_medoid,
            y_mode=y_mode,
            mode=mode,
            group_col=group_col,
            visible_animals=visible_animals,
            highlight_keys=highlight_keys,
            figsize=figsize,
        )
        written = []
        with plt.rc_context({"svg.fonttype": "none"}):
            for plot, by_group in figures.items():
                for group, fig in by_group.items():
                    slug = re.sub(r"[^\w.-]+", "_", str(group).lower())
                    target = path.with_name(f"{path.stem}_{plot}_{slug}{suffix}")
                    # bbox_inches="tight" keeps titles and outside legends intact.
                    fig.savefig(target, dpi=dpi, bbox_inches="tight")
                    written.append(target)
        return written

    def save_composite(
        self,
        measure: str,
        n: int,
        path,
        *,
        mark_ends: bool = False,
        show_range: bool = True,
        show_medoid: bool = False,
        show_summary: bool | None = None,
        y_mode: str = "index",
        mode: str = "extremes",
        max_rt: float | None = None,
        visible_animals: Sequence | None = None,
        highlight_keys: Sequence[tuple] | None = None,
        figsize: tuple[float, float] | None = None,
        dpi: int = 300,
    ) -> Path:
        """Select, draw, and save one grid figure of every group and panel type.

        Parameters
        ----------
        measure : str
            Measure column.
        n : int
            Trials per animal in each group.
        path : str or path
            Output file. The ending sets the format.
        mark_ends, show_range, show_medoid, show_summary, y_mode, mode, visible_animals, highlight_keys, figsize
            As in ``composite_figure``.
        dpi : int, optional
            Resolution, in dots per inch. Default is 300.

        Returns
        -------
        pathlib.Path
            The written file.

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
        >>> import pathlib, tempfile
        >>> from erpa.extras.extremes_viewer.erpa_extremes_viewer import ExtremesData
        >>> data = ExtremesData(scalars, continuous, ports)
        >>> path = data.save_composite("rt", 2, pathlib.Path(tempfile.mkdtemp()) / "rt_grid.png", dpi=72)
        >>> path.name, path.exists()
        ('rt_grid.png', True)
        """
        if show_summary is not None:
            show_medoid = bool(show_summary)
        path = Path(path).expanduser()
        if not path.suffix:
            path = path.with_suffix(".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        selected, group_col, _ = self.select_group(measure, n, mode, max_rt=max_rt)
        trajectories, failures = self.paths(selected)
        if failures:
            key, text = next(iter(failures.items()))
            raise ValueError(
                f"{measure}: {len(failures)} selected trials lack paths, "
                f"e.g. {_fmt_key(key)}: {text}"
            )
        fig = self.composite_figure(
            measure,
            selected,
            trajectories,
            mark_ends=mark_ends,
            show_range=show_range,
            show_medoid=show_medoid,
            y_mode=y_mode,
            mode=mode,
            group_col=group_col,
            visible_animals=visible_animals,
            highlight_keys=highlight_keys,
            figsize=figsize,
        )
        with plt.rc_context({"svg.fonttype": "none"}):
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
        return path


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------


def _relayout(fig, rect):
    """Repeat the tight layout at the current canvas size."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig.tight_layout(rect=rect)


_VIEWER_CLASS = None


def create_viewer_class():
    """Return the extremes viewer window class, loading the Qt libraries only when needed.

    Needs the optional ``PySide6`` package, installed with the ``viewer``
    extra. Most users call ``launch`` instead.

    Returns
    -------
    type
        A Qt main-window class. Create one with an ``ExtremesData`` record.

    Examples
    --------
    Opening the window needs a desktop session, so this example is shown
    but not run in automatic checks. ::

        from PySide6 import QtWidgets
        from erpa.extras.extremes_viewer.erpa_extremes_viewer import (
            ExtremesData, create_viewer_class)

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        ExtremesViewer = create_viewer_class()
        window = ExtremesViewer(ExtremesData(scalars, continuous, ports), measure="rt")
        window.show()
        app.exec()
    """
    global _VIEWER_CLASS
    if _VIEWER_CLASS is not None:
        return _VIEWER_CLASS
    (
        QtCore,
        QtGui,
        QtWidgets,
        FigureCanvasQTAgg,
        NavigationToolbar2QT,
        QAction,
        QShortcut,
    ) = _import_qt()

    class _ScrollableCanvas(FigureCanvasQTAgg):
        """FigureCanvas that passes wheel/trackpad events up to QScrollArea."""

        def wheelEvent(self, event):
            event.ignore()

    class _Panel(QtWidgets.QWidget):
        """One grid cell: a figure with a compact toolbar, or a text placeholder."""

        def __init__(self, parent=None):
            super().__init__(parent)
            self._layout = QtWidgets.QVBoxLayout(self)
            self._layout.setContentsMargins(0, 0, 0, 0)
            self._layout.setSpacing(0)
            self._placeholder = QtWidgets.QLabel("")
            self._placeholder.setAlignment(
                _enum(QtCore.Qt, "AlignmentFlag", "AlignCenter")
            )
            self._placeholder.setWordWrap(True)
            self._placeholder.setStyleSheet("color: #707070;")
            self._layout.addWidget(self._placeholder)
            self.canvas = None
            self.toolbar = None
            self.figure = None
            self.setMinimumSize(*PANEL_MIN_SIZE)

        def _drop(self):
            if self.figure is not None:
                self.figure.clf()
            for widget in (self.toolbar, self.canvas):
                if widget is not None:
                    self._layout.removeWidget(widget)
                    widget.setParent(None)
                    widget.deleteLater()
            self.toolbar = self.canvas = self.figure = None

        def show_figure(self, fig, rect, dpi=SCREEN_DPI):
            self._drop()
            fig.set_dpi(dpi)
            self.canvas = _ScrollableCanvas(fig)
            self.canvas.mpl_connect(
                "resize_event", lambda event, f=fig, r=rect: _relayout(f, r)
            )
            expanding = _enum(QtWidgets.QSizePolicy, "Policy", "Expanding")
            self.canvas.setSizePolicy(expanding, expanding)
            self.toolbar = NavigationToolbar2QT(self.canvas, self)
            self.toolbar.setIconSize(QtCore.QSize(16, 16))
            self._placeholder.hide()
            self._layout.addWidget(self.toolbar)
            self._layout.addWidget(self.canvas, 1)
            self.toolbar.show()
            self.canvas.show()
            self.figure = fig

        def show_message(self, text):
            self._drop()
            self._placeholder.setText(text)
            self._placeholder.show()

    class ExtremesViewer(QtWidgets.QMainWindow):
        """Main window. Build with an ExtremesData instance; see launch()."""

        def __init__(
            self,
            data: ExtremesData,
            measure: str | None = None,
            n: int = 5,
            mark_ends: bool = False,
            show_range: bool = True,
            show_medoid: bool = False,
            show_summary: bool | None = None,
            mode: str = "extremes",
            y_mode: str = "index",
            max_rt: float | None = None,
            screen_dpi: float = SCREEN_DPI,
        ):
            super().__init__()
            if show_summary is not None:
                show_medoid = bool(show_summary)
            self.data = data
            self.screen_dpi = screen_dpi
            self._rt_limit = 2.0 if max_rt is None else float(max_rt)
            self._panels: dict[tuple, _Panel] = {}
            self._grid_groups: tuple = ()
            self._current = None
            self._row_info: list[tuple] = []
            self._highlights: list = []
            self._animal_boxes: dict = {}
            self._timer = QtCore.QTimer(self)
            self._timer.setSingleShot(True)
            self._timer.setInterval(120)
            self._timer.timeout.connect(self.refresh)

            self._build_controls(
                n, mark_ends, show_range, show_medoid, mode, y_mode, max_rt
            )
            self._build_animal_bar()
            self._build_grid()
            self._build_dock()
            self._status = QtWidgets.QLabel("")
            self.statusBar().addWidget(self._status, 1)

            if measure is not None:
                if measure not in data.measures:
                    raise ValueError(f"{measure!r} is not among the offered scalars.")
                start = data.measures.index(measure)
            elif "rt" in data.measures:
                start = data.measures.index("rt")
            else:
                start = 0
            self.combo.blockSignals(True)
            self.combo.setCurrentIndex(start)
            self.combo.blockSignals(False)
            self.refresh()

        # ----- construction -----

        def _build_controls(
            self, n, mark_ends, show_range, show_medoid, mode, y_mode, max_rt
        ):
            bar = self.addToolBar("Controls")
            bar.setObjectName("controls")
            bar.setMovable(False)

            bar.addWidget(QtWidgets.QLabel(" Mode "))
            self.mode_combo = QtWidgets.QComboBox()
            for code, label in MODES:
                self.mode_combo.addItem(label, code)
            if self.data.phenotype_col is None:
                model = self.mode_combo.model()
                pheno_item = model.item(2)
                if pheno_item is not None:
                    pheno_item.setEnabled(False)
                    pheno_item.setToolTip(
                        "Add a 'phenotype' column to scalars to enable Phenotype mode."
                    )
            mode_idx = next((i for i, (c, _) in enumerate(MODES) if c == mode), 0)
            if mode == "phenotype" and self.data.phenotype_col is None:
                mode_idx = 0
            self.mode_combo.setCurrentIndex(mode_idx)
            self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
            bar.addWidget(self.mode_combo)

            bar.addSeparator()
            bar.addWidget(QtWidgets.QLabel(" Scalar "))
            self.combo = QtWidgets.QComboBox()
            self.combo.setEditable(True)
            self.combo.setInsertPolicy(
                _enum(QtWidgets.QComboBox, "InsertPolicy", "NoInsert")
            )
            self.combo.addItems([str(m) for m in self.data.measures])
            self.combo.setMinimumContentsLength(24)
            self.combo.setMaxVisibleItems(30)
            self.combo.setToolTip("Type any part of a scalar name to search.")
            completer = self.combo.completer()
            completer.setFilterMode(_enum(QtCore.Qt, "MatchFlag", "MatchContains"))
            completer.setCaseSensitivity(
                _enum(QtCore.Qt, "CaseSensitivity", "CaseInsensitive")
            )
            completer.setCompletionMode(
                _enum(QtWidgets.QCompleter, "CompletionMode", "PopupCompletion")
            )
            self.combo.currentIndexChanged.connect(self._schedule)
            self.combo.lineEdit().editingFinished.connect(self._restore_text)
            bar.addWidget(self.combo)

            self.prev_button = QtWidgets.QToolButton()
            self.prev_button.setText("\u25c0")
            self.prev_button.setToolTip("Previous scalar (Page Up)")
            self.prev_button.clicked.connect(lambda: self._step(-1))
            self.next_button = QtWidgets.QToolButton()
            self.next_button.setText("\u25b6")
            self.next_button.setToolTip("Next scalar (Page Down)")
            self.next_button.clicked.connect(lambda: self._step(1))
            bar.addWidget(self.prev_button)
            bar.addWidget(self.next_button)
            for keys, step in (("PgUp", -1), ("PgDown", 1)):
                shortcut = QShortcut(QtGui.QKeySequence(keys), self)
                shortcut.activated.connect(lambda step=step: self._step(step))

            bar.addSeparator()
            bar.addWidget(QtWidgets.QLabel(" n / animal "))
            self.spin = QtWidgets.QSpinBox()
            self.spin.setRange(1, 100)
            self.spin.setValue(n)
            self.spin.setToolTip("Trials per animal in each group.")
            self.spin.valueChanged.connect(self._schedule)
            bar.addWidget(self.spin)

            bar.addSeparator()
            bar.addWidget(QtWidgets.QLabel(" 1-D Y "))
            self.y_combo = QtWidgets.QComboBox()
            for code, label in Y_MODES:
                self.y_combo.addItem(label, code)
            y_idx = next((i for i, (c, _) in enumerate(Y_MODES) if c == y_mode), 0)
            self.y_combo.setCurrentIndex(y_idx)
            self.y_combo.setToolTip(
                "Vertical axis for Choice-axis and Cross-track motion panels."
            )
            self.y_combo.currentIndexChanged.connect(self._schedule)
            bar.addWidget(self.y_combo)

            bar.addSeparator()
            self.ends_box = QtWidgets.QCheckBox("Ends")
            self.ends_box.setToolTip("Mark displayed segment start (o) and end (x).")
            self.ends_box.setChecked(mark_ends)
            self.ends_box.toggled.connect(self._schedule)
            self.range_box = QtWidgets.QCheckBox("Range")
            self.range_box.setToolTip("Show pooled scalar range in panel titles.")
            self.range_box.setChecked(show_range)
            self.range_box.toggled.connect(self._schedule)
            self.medoid_box = QtWidgets.QCheckBox("Medoid")
            self.medoid_box.setToolTip(
                "Overlay the single medoid trial for each group (no averaging or IQR)."
            )
            self.medoid_box.setChecked(show_medoid)
            self.medoid_box.toggled.connect(self._schedule)
            self.summary_box = self.medoid_box
            has_rt = "rt" in self.data.scalars.columns
            has_sampling = "sampling" in self.data.scalars.columns
            self._rt_filter_label = (
                "sampling + rt" if (has_rt and has_sampling) else "rt"
            )
            box_label = (
                f"Sampling + RT < {self._rt_limit:g} s"
                if (has_rt and has_sampling)
                else f"RT < {self._rt_limit:g} s"
            )
            self.rt_filter_box = QtWidgets.QCheckBox(box_label)
            if has_rt:
                self.rt_filter_box.setToolTip(
                    f"Restrict selection to trials with {self._rt_filter_label} < {self._rt_limit:g} s."
                )
            else:
                self.rt_filter_box.setToolTip("Column 'rt' is not present in scalars.")
            self.rt_filter_box.setEnabled(has_rt)
            self.rt_filter_box.setChecked(has_rt and max_rt is not None)
            self.rt_filter_box.toggled.connect(self._schedule)
            bar.addWidget(self.ends_box)
            bar.addWidget(self.range_box)
            bar.addWidget(self.medoid_box)
            bar.addWidget(self.rt_filter_box)

            bar.addSeparator()
            save_menu = QtWidgets.QMenu(self)
            act_comp = QAction("Save composite sheet…", self)
            act_comp.triggered.connect(lambda: self._save(composite=True))
            act_indiv = QAction("Save individual figures…", self)
            act_indiv.triggered.connect(lambda: self._save(composite=False))
            save_menu.addAction(act_comp)
            save_menu.addAction(act_indiv)
            save_menu.addSeparator()
            self.export_hl_action = QAction("Include highlighted trials", self)
            self.export_hl_action.setCheckable(True)
            self.export_hl_action.setChecked(True)
            save_menu.addAction(self.export_hl_action)

            save_btn = QtWidgets.QToolButton()
            save_btn.setText("Save ▾")
            save_btn.setMenu(save_menu)
            save_btn.setPopupMode(
                _enum(QtWidgets.QToolButton, "ToolButtonPopupMode", "InstantPopup")
            )
            save_btn.setToolTip(
                "Export a composite grid sheet or individual panel files."
            )
            bar.addWidget(save_btn)
            self._controls_bar = bar

        def _build_animal_bar(self):
            self.addToolBarBreak()
            bar = self.addToolBar("Animals")
            bar.setObjectName("animals")
            bar.setMovable(False)
            bar.addWidget(QtWidgets.QLabel(" Animals: "))

            btn_all = QtWidgets.QToolButton()
            btn_all.setText("All")
            btn_all.clicked.connect(lambda: self._set_all_animals(True))
            btn_none = QtWidgets.QToolButton()
            btn_none.setText("None")
            btn_none.clicked.connect(lambda: self._set_all_animals(False))
            bar.addWidget(btn_all)
            bar.addWidget(btn_none)
            bar.addSeparator()

            cmap = self.data.color_map
            for animal in self.data.rats:
                cb = QtWidgets.QCheckBox(str(animal))
                cb.setChecked(True)
                color = cmap[animal]
                cb.setStyleSheet(
                    f"QCheckBox {{ color: {color}; font-weight: 600; padding: 0 4px; }}"
                )
                cb.toggled.connect(self._schedule)
                bar.addWidget(cb)
                self._animal_boxes[animal] = cb

        def _set_all_animals(self, checked: bool):
            for cb in self._animal_boxes.values():
                cb.blockSignals(True)
                cb.setChecked(checked)
                cb.blockSignals(False)
            self._schedule()

        def _visible_animals(self) -> list:
            return [a for a, cb in self._animal_boxes.items() if cb.isChecked()]

        def _build_grid(self):
            self._grid_area = QtWidgets.QScrollArea()
            self._grid_area.setWidgetResizable(True)
            self._grid_area.setVerticalScrollBarPolicy(
                _enum(QtCore.Qt, "ScrollBarPolicy", "ScrollBarAsNeeded")
            )
            self._grid_area.setHorizontalScrollBarPolicy(
                _enum(QtCore.Qt, "ScrollBarPolicy", "ScrollBarAsNeeded")
            )
            self.setCentralWidget(self._grid_area)
            self._rebuild_grid(GROUPS)

        def _rebuild_grid(self, groups: Sequence):
            groups_tuple = tuple(groups)
            if groups_tuple == self._grid_groups and self._panels:
                return
            for panel in self._panels.values():
                panel._drop()
            self._panels = {}
            self._grid_groups = groups_tuple

            holder = QtWidgets.QWidget()
            grid = QtWidgets.QGridLayout(holder)
            grid.setContentsMargins(6, 4, 6, 6)
            grid.setHorizontalSpacing(8)
            grid.setVerticalSpacing(6)
            for column, (plot, tip, title) in enumerate(PLOTS):
                label = QtWidgets.QLabel(title)
                font = label.font()
                font.setBold(True)
                label.setFont(font)
                label.setAlignment(_enum(QtCore.Qt, "AlignmentFlag", "AlignCenter"))
                label.setToolTip(tip)
                grid.addWidget(label, 0, column)
                grid.setColumnStretch(column, 1)
                for row, group in enumerate(groups_tuple, start=1):
                    panel = _Panel()
                    grid.addWidget(panel, row, column)
                    self._panels[(plot, group)] = panel
            for row in range(1, len(groups_tuple) + 1):
                grid.setRowMinimumHeight(row, PANEL_MIN_SIZE[1])
                grid.setRowStretch(row, 1)
            holder.setMinimumHeight(
                len(groups_tuple) * PANEL_MIN_SIZE[1]
                + max(len(groups_tuple), 1) * 6
                + 34
            )
            self._grid_area.setWidget(holder)
            self._grid_area.verticalScrollBar().setValue(0)

        def _build_dock(self):
            dock = QtWidgets.QDockWidget("Selected trials", self)
            dock.setObjectName("trials")
            splitter = QtWidgets.QSplitter(_enum(QtCore.Qt, "Orientation", "Vertical"))

            table = QtWidgets.QTableWidget()
            view = QtWidgets.QAbstractItemView
            table.setSelectionBehavior(_enum(view, "SelectionBehavior", "SelectRows"))
            table.setSelectionMode(_enum(view, "SelectionMode", "ExtendedSelection"))
            table.setEditTriggers(_enum(view, "EditTrigger", "NoEditTriggers"))
            table.setAlternatingRowColors(True)
            table.verticalHeader().setVisible(False)
            table.setToolTip(
                "Select rows to overlay those trials in black. Ctrl+C copies rows."
            )
            table.itemSelectionChanged.connect(self._highlight_selection)
            copy = QAction("Copy", table)
            copy.setShortcut(
                QtGui.QKeySequence(_enum(QtGui.QKeySequence, "StandardKey", "Copy"))
            )
            copy.setShortcutContext(
                _enum(QtCore.Qt, "ShortcutContext", "WidgetWithChildrenShortcut")
            )
            copy.triggered.connect(self._copy_rows)
            table.addAction(copy)
            self.table = table

            self.messages = QtWidgets.QPlainTextEdit()
            self.messages.setReadOnly(True)
            self.messages.setPlaceholderText("Module warnings and errors appear here.")

            splitter.addWidget(table)
            splitter.addWidget(self.messages)
            splitter.setSizes([650, 220])
            dock.setWidget(splitter)
            self.addDockWidget(
                _enum(QtCore.Qt, "DockWidgetArea", "RightDockWidgetArea"), dock
            )
            self.resizeDocks(
                [dock], [470], _enum(QtCore.Qt, "Orientation", "Horizontal")
            )
            dock.hide()
            self._controls_bar.addSeparator()
            toggle = dock.toggleViewAction()
            toggle.setText("Trial table")
            self._controls_bar.addAction(toggle)

        # ----- controls -----

        def _schedule(self, *_):
            self._timer.start()

        def _on_mode_changed(self, *_):
            is_pheno = self.mode == "phenotype"
            self.combo.setEnabled(not is_pheno)
            self.prev_button.setEnabled(not is_pheno and self.combo.currentIndex() > 0)
            self.next_button.setEnabled(
                not is_pheno and self.combo.currentIndex() < self.combo.count() - 1
            )
            self.range_box.setEnabled(not is_pheno)
            self._schedule()

        def _restore_text(self):
            index = self.combo.currentIndex()
            if index >= 0 and self.combo.currentText() != self.combo.itemText(index):
                self.combo.setEditText(self.combo.itemText(index))

        def _step(self, step):
            if self.mode == "phenotype":
                return
            index = self.combo.currentIndex() + step
            if 0 <= index < self.combo.count():
                self.combo.setCurrentIndex(index)

        @property
        def measure(self) -> str:
            return self.data.measures[self.combo.currentIndex()]

        @property
        def mode(self) -> str:
            return str(self.mode_combo.currentData() or "extremes")

        @property
        def y_mode(self) -> str:
            return str(self.y_combo.currentData() or "index")

        # ----- refresh -----

        def refresh(self):
            """Select, extract, and draw the current scalar or phenotype grouping."""
            index = self.combo.currentIndex()
            if index < 0:
                return
            is_pheno = self.mode == "phenotype"
            self.prev_button.setEnabled(not is_pheno and index > 0)
            self.next_button.setEnabled(not is_pheno and index < self.combo.count() - 1)
            measure = self.data.measures[index]
            title = (
                "ERPA trajectories: Phenotype"
                if is_pheno
                else f"ERPA {self.mode}: {measure}"
            )
            self.setWindowTitle(title)
            wait = _enum(QtCore.Qt, "CursorShape", "WaitCursor")
            QtWidgets.QApplication.setOverrideCursor(QtGui.QCursor(wait))
            try:
                self._refresh(measure, self.spin.value())
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()

        def _active_max_rt(self) -> float | None:
            if self.rt_filter_box.isEnabled() and self.rt_filter_box.isChecked():
                return self._rt_limit
            return None

        def _refresh(self, measure, n):
            self._current = None
            self._highlights = []
            notes = [("Warning", m) for m in self.data.load_messages]
            mark_ends = self.ends_box.isChecked()
            show_medoid = self.medoid_box.isChecked()
            mode = self.mode
            y_mode = self.y_mode
            visible = self._visible_animals()
            active_max_rt = self._active_max_rt()

            try:
                selected, group_col, found = self.data.select_group(
                    measure, n, mode, max_rt=active_max_rt
                )
            except ValueError as err:
                self._fill_table(None, measure, group_col="extreme_group", failures={})
                self._blank(f"No selection for {measure}.\n\n{err}")
                self._report(
                    notes + [("Error", str(err))], f"{measure}: selection failed"
                )
                return
            notes += [("Warning", m) for m in found]

            groups = _group_order(selected, group_col, mode)
            self._rebuild_grid(groups)

            trajectories, failures = self.data.paths(selected)
            self._fill_table(selected, measure, group_col=group_col, failures=failures)
            if failures:
                k = len(failures)
                self._blank(
                    f"{k} of {len(selected)} selected trials {'has' if k == 1 else 'have'} "
                    "no usable path.\nSelected trials are not replaced. Failing rows "
                    "are marked in the trial table."
                )
                notes += [
                    ("Error", f"{_fmt_key(key)}: {text}")
                    for key, text in failures.items()
                ]
                self._report(
                    notes,
                    f"{measure}: {k} selected trial{'s lack paths' if k > 1 else ' lacks a path'}",
                )
                return

            if not visible:
                self._blank("No animals checked in the Animals bar.")
                self._report(notes, "No animals selected for display")
                return

            try:
                figures, found = self.data.figures(
                    measure,
                    selected,
                    trajectories,
                    mark_ends=mark_ends,
                    show_range=self.range_box.isChecked(),
                    show_medoid=show_medoid,
                    y_mode=y_mode,
                    mode=mode,
                    group_col=group_col,
                    visible_animals=visible,
                )
            except ValueError as err:
                self._blank(f"Plotting failed for {measure}.\n\n{err}")
                self._report(
                    notes + [("Error", str(err))], f"{measure}: plotting failed"
                )
                return
            notes += [("Warning", m) for m in found]

            rect = (0, 0.05 if mark_ends else 0, 1, 1)
            for (plot, group), panel in self._panels.items():
                panel.show_figure(figures[plot][group], rect, self.screen_dpi)
            self._current = (
                measure,
                selected,
                trajectories,
                self.data.times(selected),
                group_col,
                mode,
                y_mode,
            )
            shown_animals = len(visible)
            total_animals = len(self.data.rats)
            label = "phenotype" if mode == "phenotype" else measure
            rt_note = (
                f", {self._rt_filter_label} < {active_max_rt:g} s"
                if active_max_rt is not None
                else ""
            )
            self._report(
                notes,
                f"{label} ({mode}): n={n}, {len(selected)} trials{rt_note}, {shown_animals}/{total_animals} animals visible",
            )

        def _blank(self, text):
            first_group = self._grid_groups[0] if self._grid_groups else GROUPS[0]
            for where, panel in self._panels.items():
                panel.show_message(text if where == ("choice", first_group) else "")

        def _report(self, notes, summary):
            ordered = sorted(notes, key=lambda note: note[0] != "Error")
            lines = [f"{kind}: {text}" for kind, text in ordered]
            self.messages.setPlainText("\n\n".join(lines))
            errors = sum(kind == "Error" for kind, _ in notes)
            warns = len(notes) - errors
            extra = []
            if errors:
                extra.append(f"{errors} error{'s' * (errors != 1)}")
            if warns:
                extra.append(f"{warns} warning{'s' * (warns != 1)}")
            self._status.setText(
                summary + (f"  |  {', '.join(extra)}" if extra else "")
            )

        # ----- trial table -----

        @staticmethod
        def _item(value):
            item = QtWidgets.QTableWidgetItem()
            display = _enum(QtCore.Qt, "ItemDataRole", "DisplayRole")
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                item.setText(str(value))
            elif isinstance(value, (int, np.integer)):
                item.setData(display, int(value))
            elif np.isfinite(value) and float(value).is_integer() and abs(value) < 1e15:
                item.setData(display, int(value))
            else:
                item.setData(display, float(f"{float(value):.6g}"))
            return item

        def _fill_table(self, selected, measure, *, group_col, failures):
            table = self.table
            table.blockSignals(True)
            table.setSortingEnabled(False)
            table.clearSelection()
            table.setRowCount(0)
            self._row_info = []
            if selected is None:
                table.setColumnCount(0)
                table.blockSignals(False)
                return
            columns = list(self.data.keys)
            if self.data.rat_col not in columns:
                columns.insert(0, self.data.rat_col)
            extra_cols = [group_col]
            extra_headers = ["group"]
            if "extreme_rank" in selected.columns:
                extra_cols.append("extreme_rank")
                extra_headers.append("rank")
            if measure in selected.columns and measure not in columns:
                extra_cols.append(measure)
                extra_headers.append(str(measure))
            extra_cols.append(self.data.choice_col)
            extra_headers.append("choice")

            all_cols = columns + extra_cols
            headers = columns + extra_headers + ["path"]
            table.setColumnCount(len(headers))
            table.setHorizontalHeaderLabels(headers)
            table.setRowCount(len(selected))
            keys = self.data.trial_keys(selected)
            values = {c: selected[c].to_numpy() for c in all_cols}
            user = _enum(QtCore.Qt, "ItemDataRole", "UserRole")
            red = QtGui.QBrush(QtGui.QColor("#B00020"))
            for i, key in enumerate(keys):
                self._row_info.append((key, values[group_col][i]))
                for j, column in enumerate(all_cols):
                    item = self._item(values[column][i])
                    if j == 0:
                        item.setData(user, i)
                    table.setItem(i, j, item)
                problem = failures.get(key)
                status = QtWidgets.QTableWidgetItem(
                    "ok" if problem is None else "error"
                )
                if problem is not None:
                    status.setToolTip(problem)
                    status.setForeground(red)
                table.setItem(i, len(all_cols), status)
            table.setSortingEnabled(True)
            table.resizeColumnsToContents()
            table.blockSignals(False)

        def _selected_rows(self):
            return sorted({index.row() for index in self.table.selectedIndexes()})

        def _selected_keys(self) -> list[tuple]:
            user = _enum(QtCore.Qt, "ItemDataRole", "UserRole")
            out = []
            for r in self._selected_rows():
                item = self.table.item(r, 0)
                if item is not None:
                    key, _ = self._row_info[int(item.data(user))]
                    out.append(key)
            return out

        def _copy_rows(self):
            rows = self._selected_rows()
            if not rows:
                return
            headers = [
                self.table.horizontalHeaderItem(j).text()
                for j in range(self.table.columnCount())
            ]
            lines = ["\t".join(headers)]
            for r in rows:
                cells = []
                for j in range(self.table.columnCount()):
                    item = self.table.item(r, j)
                    cells.append("" if item is None else item.text())
                lines.append("\t".join(cells))
            QtWidgets.QApplication.clipboard().setText("\n".join(lines))

        def _highlight_selection(self):
            for artist in self._highlights:
                try:
                    artist.remove()
                except (ValueError, NotImplementedError):
                    pass
            self._highlights = []
            if self._current is not None:
                _, _, trajectories, times_map, _, _, y_mode = self._current
                user = _enum(QtCore.Qt, "ItemDataRole", "UserRole")
                for r in self._selected_rows():
                    item = self.table.item(r, 0)
                    if item is None:
                        continue
                    key, group = self._row_info[int(item.data(user))]
                    path = trajectories.get(key)
                    if path is None:
                        continue
                    y_vec = _axis_y(path, times_map.get(key), y_mode)
                    xy = {
                        "paths": (path[:, 0], path[:, 1]),
                        "choice": (path[:, 0], y_vec),
                        "xtrack": (path[:, 1], y_vec),
                    }
                    for plot, (x, y) in xy.items():
                        panel = self._panels.get((plot, group))
                        if panel is None or panel.figure is None:
                            continue
                        (line,) = panel.figure.axes[0].plot(
                            x,
                            y,
                            color=HIGHLIGHT_COLOR,
                            linewidth=2.2,
                            alpha=0.95,
                            zorder=5,
                            scalex=False,
                            scaley=False,
                        )
                        self._highlights.append(line)
            for panel in self._panels.values():
                if panel.canvas is not None:
                    panel.canvas.draw_idle()

        # ----- saving -----

        def _save(self, *, composite: bool = False):
            if self._current is None:
                self.statusBar().showMessage(
                    "Nothing to save for the current view.", 6000
                )
                return
            measure, _, _, _, _, mode, y_mode = self._current
            stem = re.sub(
                r"[^\w.-]+", "_", "phenotype" if mode == "phenotype" else str(measure)
            )
            suffix = f"{mode}_sheet.svg" if composite else f"{mode}.svg"
            default = str(Path.cwd() / f"{stem}_{suffix}")
            dialog_title = (
                "Save composite summary sheet"
                if composite
                else "Save individual panel figures (one file per panel)"
            )
            path, selected_filter = QtWidgets.QFileDialog.getSaveFileName(
                self,
                dialog_title,
                default,
                "SVG file (*.svg);;PNG image (*.png)",
            )
            if not path:
                return
            if Path(path).suffix.lower() not in (".svg", ".png"):
                ext = ".svg" if "*.svg" in selected_filter else ".png"
                path = f"{path}{ext}"

            hl = self._selected_keys() if self.export_hl_action.isChecked() else None
            common = dict(
                mark_ends=self.ends_box.isChecked(),
                show_range=self.range_box.isChecked(),
                show_medoid=self.medoid_box.isChecked(),
                y_mode=y_mode,
                mode=mode,
                max_rt=self._active_max_rt(),
                visible_animals=self._visible_animals(),
                highlight_keys=hl,
            )
            try:
                if composite:
                    target = self.data.save_composite(
                        measure, self.spin.value(), path, **common
                    )
                    self.statusBar().showMessage(
                        f"Saved composite sheet to {target}", 8000
                    )
                else:
                    written = self.data.save_figures(
                        measure, self.spin.value(), path, **common
                    )
                    self.statusBar().showMessage(
                        f"Saved {len(written)} files to {written[0].parent}", 8000
                    )
            except (OSError, ValueError) as err:
                QtWidgets.QMessageBox.warning(self, "Save failed", str(err))

    _VIEWER_CLASS = ExtremesViewer
    return ExtremesViewer


def __getattr__(name: str):
    if name == "ExtremesViewer":
        return create_viewer_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# --------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------


def _run(app):
    run = getattr(app, "exec", None) or app.exec_
    return run()


def launch(
    scalars,
    continuous: pd.DataFrame | None = None,
    ports: pd.DataFrame | None = None,
    *,
    measure: str | None = None,
    n: int = 5,
    mark_ends: bool = False,
    show_range: bool = True,
    show_medoid: bool = False,
    show_summary: bool | None = None,
    mode: str = "extremes",
    y_mode: str = "index",
    max_rt: float | None = None,
    block: bool = True,
    screen_dpi: float = SCREEN_DPI,
    **options,
) -> ExtremesViewer:
    """Open the extremes viewer.

    Pass an ``ExtremesData`` record, or the three tables plus any of its
    settings. With ``block=True`` the function waits until the window
    closes. Use ``block=False`` where Qt already runs, such as Jupyter after
    ``%gui qt``, and keep the returned window in a variable.

    Parameters
    ----------
    scalars : ExtremesData or pandas.DataFrame
        A prepared record, or the trial table.
    continuous : pandas.DataFrame or None, optional
        Frame-by-frame table. Needed with a trial table.
    ports : pandas.DataFrame or None, optional
        Long port table. Needed with a trial table.
    measure : str or None, optional
        Measure shown first. None uses ``'rt'`` when present, otherwise the first
        one.
    n : int, optional
        Trials per animal in each group. Default is 5.
    mark_ends, show_range, show_medoid, show_summary, mode, y_mode
        Display settings, as in ``ExtremesData.figures``.
    max_rt : float or None, optional
        Upper ``sampling + rt`` (or ``rt`` when ``sampling`` is absent)
        threshold in seconds. When set, the filter checkbox starts checked with
        this limit; when None (default), it starts unchecked at 2 s.
    block : bool, optional
        Wait for the window to close. Default is True.
    screen_dpi : float, optional
        Screen resolution used to size figures, in dots per inch.
        Default is 100.
    **options
        Settings passed to ``ExtremesData``.

    Returns
    -------
    ExtremesViewer
        The open window.

    Examples
    --------
    Opening the window needs a desktop session, so this example is shown
    but not run in automatic checks. ::

        from erpa.extras.extremes_viewer.erpa_extremes_viewer import launch

        window = launch(scalars, continuous, ports, measure="rt", n=5)
    """
    if isinstance(scalars, ExtremesData):
        data = scalars
    else:
        if continuous is None or ports is None:
            raise ValueError("Pass continuous and ports with the scalar table.")
        data = ExtremesData(scalars, continuous, ports, **options)
    _, _, QtWidgets, _, _, _, _ = _import_qt()
    ViewerCls = create_viewer_class()
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([sys.argv[0] if sys.argv else "erpa-extremes"])
    window = ViewerCls(
        data,
        measure=measure,
        n=n,
        mark_ends=mark_ends,
        show_range=show_range,
        show_medoid=show_medoid,
        show_summary=show_summary,
        mode=mode,
        y_mode=y_mode,
        max_rt=max_rt,
        screen_dpi=screen_dpi,
    )
    screen = window.screen().availableGeometry() if window.screen() else None
    if screen is not None:
        window.resize(
            min(1880, int(screen.width() * 0.95)),
            min(1040, int(screen.height() * 0.92)),
        )
    window.show()
    if block:
        _run(app)
    return window


def _none_or(cast):
    def parse(text):
        return None if str(text).lower() == "none" else cast(text)

    return parse


def _bound(text):
    if str(text).lower() == "none":
        return None
    try:
        return float(text)
    except ValueError:
        return text


def _pairs(items, flag):
    out = {}
    for item in items or ():
        old, sep, new = item.partition("=")
        if not (sep and old and new):
            raise SystemExit(f"{flag}: expected OLD=NEW, got {item!r}")
        out[old] = new
    return out


def main(argv=None) -> int:
    """Open the extremes viewer from the command line.

    This runs the ``erpa-extremes-viewer`` command. ``--scalars``,
    ``--continuous``, and ``--ports`` name the three tables. Run
    ``erpa-extremes-viewer --help`` for every option. With ``--save`` the
    figures are written without a window.

    Parameters
    ----------
    argv : list of str or None, optional
        Command-line arguments. None reads them from the command line.

    Returns
    -------
    int
        0 when the command succeeds.

    Examples
    --------
    Opening the window needs a desktop session, so this example is shown
    but not run in automatic checks. ::

        from erpa.extras.extremes_viewer.erpa_extremes_viewer import main

        main(["--scalars", "AllAnimals_Scalars.csv",
              "--continuous", "AllAnimals_Continuous.parquet",
              "--ports", "port_centers.csv"])
    """
    parser = argparse.ArgumentParser(
        description="View within-animal ERPA trajectory extremes, tertiles, and phenotypes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    files = parser.add_argument_group("files")
    files.add_argument("--scalars", required=True, help="One row per trial.")
    files.add_argument("--continuous", required=True, help="Saved smoothed X/Y table.")
    files.add_argument("--ports", required=True, help="Long port-center table.")
    files.add_argument(
        "--module",
        default=None,
        help=(
            f"Plotting module name or .py path "
            f"(default: {DEFAULT_MODULE}, fallback: {FALLBACK_MODULE})."
        ),
    )
    columns = parser.add_argument_group("columns")
    columns.add_argument("--keys", nargs="+", default=list(DEFAULT_KEYS))
    columns.add_argument(
        "--animal-col", "--rat-col", dest="rat_col", default=DEFAULT_RAT_COL
    )
    columns.add_argument(
        "--session-cols",
        nargs="+",
        default=None,
        help="Geometry keys. Default: the animal column alone, one geometry per animal.",
    )
    columns.add_argument("--choice-col", default="choice")
    columns.add_argument(
        "--phenotype-col",
        default=None,
        help="Optional phenotype column name (auto-detects 'phenotype' or 'phenotype_label').",
    )
    columns.add_argument("--xy", nargs=2, default=["x", "y"], metavar=("X", "Y"))
    columns.add_argument("--time-col", default="time_s")
    columns.add_argument(
        "--frame-col", default="frame", help="'none' finds gaps from timestamps alone."
    )
    for flag in ("--rename-scalars", "--rename-continuous", "--rename-ports"):
        columns.add_argument(flag, nargs="+", default=[], metavar="OLD=NEW")
    window = parser.add_argument_group("path window and geometry")
    window.add_argument(
        "--start",
        default="center_entry_time_s",
        help="Column name or number. 'none' for both start and end uses the full window.",
    )
    window.add_argument("--end", default="choice_entry_time_s")
    window.add_argument("--max-gap-s", type=float, default=None)
    window.add_argument(
        "--port-spacing-cm", type=_none_or(float), default=4.0, help="'none' disables."
    )
    window.add_argument("--port-diameter-cm", type=float, default=2.54)
    view = parser.add_argument_group("view")
    view.add_argument("--measures", nargs="+", help="Offer only these scalars.")
    view.add_argument("--exclude", nargs="+", default=[], help="Columns to leave out.")
    view.add_argument("--expected-rats", nargs="+")
    view.add_argument("--measure", help="Scalar shown first.")
    view.add_argument("--mode", choices=[c for c, _ in MODES], default="extremes")
    view.add_argument("--y-mode", choices=[c for c, _ in Y_MODES], default="index")
    view.add_argument("--n", type=int, default=5, help="Trials per animal and group.")
    view.add_argument("--mark-ends", action="store_true")
    view.add_argument(
        "--show-range",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show pooled scalar range in panel titles.",
    )
    view.add_argument(
        "--show-medoid",
        "--show-summary",
        dest="show_medoid",
        action="store_true",
        help="Overlay the single medoid trial for each group.",
    )
    view.add_argument(
        "--max-rt",
        type=float,
        default=None,
        help="Start with the sampling + RT filter checked at this upper bound in seconds (e.g. 2.0).",
    )
    view.add_argument(
        "--screen-dpi", type=float, default=SCREEN_DPI, help="On-screen figure dpi."
    )
    args = parser.parse_args(argv)

    tables = {}
    for name in ("scalars", "continuous", "ports"):
        try:
            table = read_table(getattr(args, name))
        except (OSError, ValueError) as err:
            print(f"error: {name}: {err}", file=sys.stderr)
            return 2
        renames = _pairs(getattr(args, f"rename_{name}"), f"--rename-{name}")
        tables[name] = table.rename(columns=renames)

    try:
        data = ExtremesData(
            tables["scalars"],
            tables["continuous"],
            tables["ports"],
            module=args.module,
            keys=args.keys,
            rat_col=args.rat_col,
            session_cols=args.session_cols,
            choice_col=args.choice_col,
            phenotype_col=args.phenotype_col,
            xy_cols=args.xy,
            time_col=args.time_col,
            start=_bound(args.start),
            end=_bound(args.end),
            frame_col=None if args.frame_col.lower() == "none" else args.frame_col,
            max_gap_s=args.max_gap_s,
            port_spacing_cm=args.port_spacing_cm,
            port_diameter_cm=args.port_diameter_cm,
            expected_rats=args.expected_rats,
            measures=args.measures,
            exclude=args.exclude,
        )
    except (ValueError, AttributeError, ImportError, OSError) as err:
        print(f"error: {err}", file=sys.stderr)
        geometry = args.session_cols or [args.rat_col]
        port_cols = set(tables["ports"].columns)
        if not set(geometry) <= port_cols and "rat_id" in port_cols:
            print(
                f"hint: the port file uses rat_id. Try --rename-ports "
                f"rat_id={args.rat_col}",
                file=sys.stderr,
            )
        return 2

    launch(
        data,
        measure=args.measure,
        n=args.n,
        mark_ends=args.mark_ends,
        show_range=args.show_range,
        show_medoid=args.show_medoid,
        mode=args.mode,
        y_mode=args.y_mode,
        max_rt=args.max_rt,
        screen_dpi=args.screen_dpi,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Thin legacy-parquet migrator for continuous ERPA tables.

New ERPA continuous exports (``process_session`` / ``*_Continuous.parquet``)
default to the 39-measure ``standard`` profile with wall-positive cross-track
orientation (``+`` toward the port wall, ``-`` into the arena). Use this module
to slim archived 130-column continuous parquets and enforce the wall-positive
cross-track sign convention per animal/session without dropping trial rows.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from erpa._identity import ANIMAL_COLUMNS, SESSION_COLUMNS
from erpa.trajectory_analysis.metrics import _infer_wall_side
from ..schema import METADATA_COLUMNS, resolve_measure_selection

__all__ = ["clean_continuous_table", "clean_continuous_file"]

_EXTRA_ID_COLUMNS = ("absolute_trial", *ANIMAL_COLUMNS, *SESSION_COLUMNS)
_CROSS_TRACK_SIGNED_COLUMNS = (
    "cross_track_offset_norm",
    "cross_track_velocity_norm_s",
)


def _orient_cross_track_table(
    frame: pd.DataFrame,
    group_cols: Sequence[str],
) -> dict[str, float]:
    """Invert cross-track columns in place where median cross-track is positive."""
    if "cross_track_offset_norm" not in frame.columns:
        return {}
    signed_cols = [c for c in _CROSS_TRACK_SIGNED_COLUMNS if c in frame.columns]
    active_groups = [c for c in group_cols if c in frame.columns]
    signs: dict[str, float] = {}

    if not active_groups:
        wall_sign = _infer_wall_side(frame["cross_track_offset_norm"].to_numpy(dtype=float))
        if wall_sign < 0.0:
            for col in signed_cols:
                frame[col] = -frame[col].astype(float)
        signs["all"] = float(wall_sign)
        return signs

    for gval, idx in frame.groupby(active_groups, sort=False, observed=True).groups.items():
        wall_sign = _infer_wall_side(frame.loc[idx, "cross_track_offset_norm"].to_numpy(dtype=float))
        if wall_sign < 0.0:
            for col in signed_cols:
                frame.loc[idx, col] = -frame.loc[idx, col].astype(float)
        label = "::".join(str(x) for x in gval) if isinstance(gval, tuple) else str(gval)
        signs[label] = float(wall_sign)
    return signs


def clean_continuous_table(
    continuous: pd.DataFrame,
    *,
    profile: str | Sequence[str] = "standard",
    orient_wall_positive: bool = True,
    group_cols: Sequence[str] = ("animal", "animal_id", "session", "session_id"),
    drop_columns: Sequence[str] = (),
    return_report: bool = False,
):
    """Bring an older frame-by-frame table up to the current standard.

    Older exports contained many more columns. This keeps the trial and frame
    columns plus the chosen measure set, and removes saved row-index
    columns such as ``__index_level_0__``. By default it also orients the
    cross-axis position toward the port wall, separately for each animal and
    session. No rows are dropped.

    Parameters
    ----------
    continuous : pandas.DataFrame
        An older or full frame-by-frame table.
    profile : str or sequence of str, optional
        A measure profile, ``"all"``, or a list of measure names. Default is
        ``"standard"``.
    orient_wall_positive : bool, optional
        Make ``cross_track_offset_norm``, and its velocity when present,
        positive toward the port wall and negative into the arena.
        Default is True.
    group_cols : sequence of str, optional
        Animal and session columns used to orient each recording
        separately.
    drop_columns : sequence of str, optional
        Extra columns to remove. Default is none.
    return_report : bool, optional
        Also return a summary of the changes. Default is False.

    Returns
    -------
    pandas.DataFrame or tuple of (pandas.DataFrame, dict)
        The cleaned table, and the report when requested.

    Examples
    --------
    An old table with a measure that is no longer exported.

    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import clean_continuous_table
    >>> old = pd.DataFrame({"animal": "R01", "session": "s1", "absolute_trial": 1,
    ...     "frame": [0, 1, 2], "time_s": [0.0, 0.04, 0.08],
    ...     "choice_axis_progress_norm": [0.0, 0.5, 1.0],
    ...     "cross_track_offset_norm": [0.4, 0.45, 0.4],      # port spacings
    ...     "lin_speed": [10.0, 20.0, 10.0],                  # cm/s
    ...     "lin_jerk": [1.0, -2.0, 1.0]})
    >>> new = clean_continuous_table(old)
    >>> "lin_jerk" in new.columns
    False
    >>> new["cross_track_offset_norm"].tolist()               # now negative into the arena
    [-0.4, -0.45, -0.4]
    """
    work = continuous
    derived_trig = {}
    if "head_angle_chosen_rad" in work.columns:
        h = pd.to_numeric(work["head_angle_chosen_rad"], errors="coerce").to_numpy(dtype=float)
        if "head_to_chosen_cos" not in work.columns:
            derived_trig["head_to_chosen_cos"] = np.cos(h)
        if "head_to_chosen_sin" not in work.columns:
            derived_trig["head_to_chosen_sin"] = np.sin(h)
    if "path_angle_chosen_rad" in work.columns:
        pa = pd.to_numeric(work["path_angle_chosen_rad"], errors="coerce").to_numpy(dtype=float)
        if "path_to_chosen_cos" not in work.columns:
            derived_trig["path_to_chosen_cos"] = np.cos(pa)
        if "path_to_chosen_sin" not in work.columns:
            derived_trig["path_to_chosen_sin"] = np.sin(pa)
    if (
        "decision_cumulative_abs_xtrack_motion_norm" not in work.columns
        and "decision_cumulative_abs_lateral_motion_norm" in work.columns
    ):
        derived_trig["decision_cumulative_abs_xtrack_motion_norm"] = pd.to_numeric(
            work["decision_cumulative_abs_lateral_motion_norm"], errors="coerce"
        ).to_numpy(dtype=float)
    if derived_trig:
        work = pd.concat([work, pd.DataFrame(derived_trig, index=work.index)], axis=1)

    meta_allowed = set(METADATA_COLUMNS) | set(_EXTRA_ID_COLUMNS)
    meta_cols = [c for c in work.columns if c in meta_allowed and c != "__index_level_0__"]
    selected = resolve_measure_selection(profile, available=work.columns, allow_missing=True)
    excluded = set(drop_columns) | {"__index_level_0__"}
    keep_cols = [c for c in dict.fromkeys([*meta_cols, *selected]) if c not in excluded]

    out = work[keep_cols].copy()
    wall_signs = _orient_cross_track_table(out, group_cols) if orient_wall_positive else {}

    dropped = [c for c in continuous.columns if c not in out.columns]
    report = {
        "profile": profile if isinstance(profile, str) else "custom",
        "n_input_columns": int(len(continuous.columns)),
        "n_output_columns": int(len(out.columns)),
        "dropped_columns": dropped,
        "wall_positive_signs": wall_signs,
    }
    out.attrs["continuous_cleanup"] = report
    return (out, report) if return_report else out


def clean_continuous_file(
    path: str | Path,
    outdir: str | Path,
    *,
    profile: str | Sequence[str] = "standard",
    orient_wall_positive: bool = True,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Write a cleaned copy of a frame-by-frame file to another folder.

    The copy keeps the file name. The original file is never changed.

    Parameters
    ----------
    path : str or path
        The ``_Continuous.parquet`` file to clean.
    outdir : str or path
        Folder for the cleaned copy. It must differ from the file's folder.
    profile : str or sequence of str, optional
        Measure set to keep. Default is ``"standard"``.
    orient_wall_positive : bool, optional
        Orient the cross-axis position toward the port wall. Default is
        True.
    overwrite : bool, optional
        Replace an existing copy. Default is False.

    Returns
    -------
    pandas.DataFrame
        The cleaned table.

    Raises
    ------
    ValueError
        If the copy would replace the original.
    FileExistsError
        If the copy exists and ``overwrite`` is False.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import clean_continuous_file
    >>> folder = pathlib.Path(tempfile.mkdtemp())
    >>> pd.DataFrame({"animal": "R01", "session": "s1", "absolute_trial": 1,
    ...     "frame": [0, 1, 2], "time_s": [0.0, 0.04, 0.08],
    ...     "cross_track_offset_norm": [0.4, 0.45, 0.4],
    ...     "lin_jerk": [1.0, -2.0, 1.0]}).to_parquet(folder / "R01_s1_Continuous.parquet")
    >>> new = clean_continuous_file(folder / "R01_s1_Continuous.parquet", folder / "clean")
    >>> (folder / "clean" / "R01_s1_Continuous.parquet").exists(), "lin_jerk" in new
    (True, False)
    """
    src, dst_dir = Path(path), Path(outdir)
    dst = dst_dir / src.name
    if dst.resolve() == src.resolve():
        raise ValueError("Input and output must be separate files; keep the source parquet intact.")
    if dst.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {dst}; pass overwrite=True to replace.")
    frame = pd.read_parquet(src)
    cleaned = clean_continuous_table(
        frame, profile=profile, orient_wall_positive=orient_wall_positive
    )
    dst_dir.mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet(dst, index=False)
    return cleaned

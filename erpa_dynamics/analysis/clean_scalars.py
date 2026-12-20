"""Thin legacy-CSV migrator from pre-2026.11.12 scalar names to standard short names.

New ERPA scalar tables (``process_session`` / ``*_Scalars.csv``) already emit
the standard short names directly. Use this module only when migrating older
CSV exports to the post-2026.11.12 column names. Cleaning never drops rows.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from erpa._identity import ANIMAL_COLUMNS, IDENTITY_COLUMNS as _IDENTITY
from ..continuous.reversals import compact_reversal_summary
from ..reversal_spec import ReversalConfig, SHORT_REVERSAL_COUNT_NAMES

__all__ = ["clean_scalar_table", "clean_file"]

RENAME_MAP = {
    "deviation_unchosen_init": "dev_unc_init",
    "dev_unchosen": "dev_unc_max",
    "fda_lag": "lin_vel_lag",
    "cumulative_abs_head_turn_rad@choice_entry": "cum_head_turn",
    "cumulative_abs_head_turn_rad@center_exit": "cum_head_turn_exit",
    "cumulative_abs_path_turn_rad@center_exit": "cum_path_turn_exit",
    "trajr_straightness": "straightness",
    "trajr_sinuosity2_rd": "sinuosity",
    "path_theta_stat_rad_per_unit": "path_theta",
    "path_net_turn_rad": "path_net_turn",
    "path_total_turn_rad": "path_total_turn",
}
RENAME_MAP.update(
    {
        name.replace("@", "__"): short
        for name, short in list(RENAME_MAP.items())
        if "@" in name
    }
)
RENAME_MAP.update(
    {
        f"decision_{family}_reversal_count": short
        for family, short in SHORT_REVERSAL_COUNT_NAMES.items()
    }
)

COUNT_COLUMNS = tuple(SHORT_REVERSAL_COUNT_NAMES.values())
MAX_SHORT_NAME_LENGTH = 32

# Center-entry check columns that older versions wrote. Current tables lack them.
LEGACY_ENTRY_QC_COLUMNS = (
    "entry_frame", "entry_frame_valid", "entry_velocity_valid", "entry_position_valid",
    "entry_head_valid", "entry_path_valid", "entry_qc_reason",
)


def _nullable_counts(series: pd.Series, name: str) -> pd.Series:
    values = pd.to_numeric(series, errors="raise")
    present = values.dropna().to_numpy(float)
    if (
        not np.isfinite(present).all()
        or np.any(present < 0)
        or np.any(present != np.floor(present))
    ):
        raise ValueError(
            f"{name} must contain nonnegative integer counts or missing values."
        )
    return values.astype("Int64")


def clean_scalar_table(
    scalars: pd.DataFrame,
    *,
    animal: str | None = None,
    rename_map: Mapping[str, str] | None = None,
    drop_columns: Sequence[str] = (),
    return_report: bool = False,
):
    """Rename the columns of an older trial table to the current short names.

    Older long names, such as ``dev_unchosen`` or
    ``decision_head_yaw_reversal_count``, become their short names, such as
    ``dev_unc_max`` or ``head_yaw_rev_count``. Reversal diagnostics and
    rates, center-entry checks, and saved reversal settings are removed.
    Reversal counts become whole numbers that may be missing. No rows are
    dropped. New tables from ``process_session`` already use the short
    names.

    Parameters
    ----------
    scalars : pandas.DataFrame
        An older trial table.
    animal : str or None, optional
        Animal name to add, as an ``animal`` column, when the table has no
        animal column.
    rename_map : dict or None, optional
        Extra old-to-new column names.
    drop_columns : sequence of str, optional
        Extra columns to remove. Default is none.
    return_report : bool, optional
        Also return a summary of the changes. Default is False.

    Returns
    -------
    pandas.DataFrame or tuple of (pandas.DataFrame, dict)
        The cleaned table, and the report when requested.

    Raises
    ------
    ValueError
        If a reversal count is negative or fractional, or a new name would
        repeat an existing column.

    Examples
    --------
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import clean_scalar_table
    >>> old = pd.DataFrame({"trial": [1, 2], "dev_unchosen": [-0.05, 0.02],
    ...                     "decision_head_yaw_reversal_count": [2.0, None],
    ...                     "entry_qc_reason": ["", ""]})
    >>> new = clean_scalar_table(old, animal="R01")
    >>> sorted(new.columns)
    ['animal', 'dev_unc_max', 'head_yaw_rev_count', 'trial']
    >>> new["head_yaw_rev_count"].tolist()
    [2, <NA>]
    """
    if not isinstance(scalars, pd.DataFrame):
        raise TypeError("scalars must be a pandas DataFrame.")
    if not scalars.columns.is_unique or any(not isinstance(c, str) for c in scalars):
        raise ValueError("Scalar columns must have distinct string names.")
    if isinstance(drop_columns, str):
        raise ValueError("drop_columns must be a sequence of column names.")

    names = dict(RENAME_MAP)
    if rename_map is not None:
        names.update(dict(rename_map))
    if any(
        not isinstance(k, str) or not isinstance(v, str) or not v or len(v) > MAX_SHORT_NAME_LENGTH
        for k, v in names.items()
    ):
        raise ValueError("Rename mappings require string names and targets of 1-32 characters.")

    out = compact_reversal_summary(scalars)
    known_settings = {f"reversal_config_{field}" for field in ReversalConfig.__dataclass_fields__}
    excluded = set(LEGACY_ENTRY_QC_COLUMNS) | known_settings | set(drop_columns)
    out = out.drop(columns=[c for c in out if c in excluded]).copy()

    if animal is not None:
        existing = [c for c in ANIMAL_COLUMNS if c in out]
        for column in existing:
            if not out[column].dropna().astype(str).eq(str(animal)).all():
                raise ValueError(f"Explicit animal conflicts with existing {column} values.")
        if not existing:
            out.insert(0, "animal", str(animal))

    active = {c: names[c] for c in out if c in names and names[c] != c}
    destinations = [active.get(c, c) for c in out]
    if len(destinations) != len(set(destinations)):
        repeated = sorted({c for c in destinations if destinations.count(c) > 1})
        raise ValueError(f"Rename destinations collide: {repeated}.")

    dropped = [c for c in scalars if c not in out]
    integer_sources = {f"decision_{family}_reversal_count" for family in SHORT_REVERSAL_COUNT_NAMES}
    integer_sources.update((*COUNT_COLUMNS, "path_n_steps"))
    integer_columns = [active.get(c, c) for c in out if c in integer_sources]
    out = out.rename(columns=active)
    for column in integer_columns:
        out[column] = _nullable_counts(out[column], column)

    report = {
        "dropped_columns": dropped,
        "renamed_columns": active,
        "integer_columns": integer_columns,
        "unmapped_long_columns": [c for c in out if len(c) > 20 and c not in names.values()],
    }
    out.attrs["scalar_cleanup"] = {"version": "legacy_migrator_v3", **report}
    return (out, report) if return_report else out


def clean_file(
    path: str | Path,
    outdir: str | Path,
    *,
    animal: str | None = None,
    infer_animal_from_filename: bool = False,
    overwrite: bool = False,
    rename_map: Mapping[str, str] | None = None,
    drop_columns: Sequence[str] = (),
) -> pd.DataFrame:
    """Write a renamed copy of an older trial table to another folder.

    The copy keeps the file name. The original file is never changed.

    Parameters
    ----------
    path : str or path
        The ``_Scalars.csv`` file to clean.
    outdir : str or path
        Folder for the cleaned copy. It must differ from the file's folder.
    animal : str or None, optional
        Animal name to add when the table has no animal column.
    infer_animal_from_filename : bool, optional
        Without ``animal`` or an animal column, take the animal name from
        the file name, before the first underscore. Default is False.
    overwrite : bool, optional
        Replace an existing copy. Default is False.
    rename_map : dict or None, optional
        Extra old-to-new column names.
    drop_columns : sequence of str, optional
        Extra columns to remove.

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
    >>> from erpa_dynamics.analysis import clean_file
    >>> folder = pathlib.Path(tempfile.mkdtemp())
    >>> pd.DataFrame({"trial": [1, 2], "dev_unchosen": [-0.05, 0.02]}).to_csv(
    ...     folder / "R01_s1_Scalars.csv", index=False)
    >>> new = clean_file(folder / "R01_s1_Scalars.csv", folder / "clean",
    ...                  infer_animal_from_filename=True)
    >>> new.columns.tolist()
    ['animal', 'trial', 'dev_unc_max']
    """
    path, outdir = Path(path), Path(outdir)
    destination = outdir / path.name
    if destination.resolve() == path.resolve() or (
        destination.exists() and path.exists() and destination.samefile(path)
    ):
        raise ValueError("Input and output must be separate files; keep the full extracted CSV.")
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Output exists: {destination}; pass overwrite=True to replace the migrated copy."
        )
    frame = pd.read_csv(path)
    if infer_animal_from_filename and animal is None and not set(ANIMAL_COLUMNS).intersection(frame):
        animal = path.stem.split("_")[0]
    cleaned = clean_scalar_table(
        frame, animal=animal, rename_map=rename_map, drop_columns=drop_columns
    )
    outdir.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(destination, index=False)
    return cleaned

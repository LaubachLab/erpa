"""Scalar labels, units, and explicit exclusion of QC/configuration columns."""
from __future__ import annotations

import pandas as pd

from erpa._identity import ANIMAL_COLUMNS, SESSION_COLUMNS
from .entry import ENTRY_MEASURE_COLUMNS

LABEL_COLUMNS = (
    "idx", "trial", "trial_uid", *SESSION_COLUMNS, *ANIMAL_COLUMNS,
    "target", "choice", "trial_type", "error", "direct",
    "deviation", "spatial_trial_type",
)
ORIGINAL_MEASURE_COLUMNS = (
    "cue", "sampling", "rt", "vel_choice", "peak_lin_vel", "t_peak_lin_vel",
    "peak_ang_vel", "ang_peak_lag", "t_choice", "dev_unc_max",
    "t_dev", "head_to_chosen",
)


def is_qc_column(name: str) -> bool:
    """Tell whether a column contains a quality check or a setting rather than a measure.

    Quality checks and settings record how a value was obtained, such as
    the fraction of usable frames or a threshold used. They should not be
    analyzed as behavioral measures.

    Parameters
    ----------
    name : str
        Column name.

    Returns
    -------
    bool
        True for a quality-check or settings column, False for a measure.

    Examples
    --------
    >>> from erpa.spatiotemporal.schema import is_qc_column
    >>> is_qc_column("reversal_algorithm"), is_qc_column("peak_lin_vel")
    (True, False)
    >>> is_qc_column("choice_ax_rev_valid_fraction")
    True
    """
    return (
        name == "reversal_algorithm"
        or name.endswith(("_counts_valid", "_valid_fraction", "_count_qc_reason",
                          "_n_decision_frames", "_reversals_observed",
                          "_missing_fraction", "_speed_excluded_fraction",
                          "_decision_duration_s"))
        or name.startswith(("reversal_config_", "reversal_qc_"))
    )


def scalar_measure_catalog() -> pd.DataFrame:
    """List the standard trial measures with their units and reference frames.

    Returns
    -------
    pandas.DataFrame
        One row per measure. ``measure`` is the column name. ``unit`` is
        seconds, cm/s, radians, radians per second, or no unit.
        ``at_center_entry`` is True for values read at center entry.
        ``coordinate_frame`` names the direction from which an angle or a
        position is measured.

    Examples
    --------
    >>> from erpa.spatiotemporal.schema import scalar_measure_catalog
    >>> catalog = scalar_measure_catalog().set_index("measure")
    >>> catalog.loc["rt", "unit"], catalog.loc["peak_ang_vel", "unit"]
    ('s', 'saved ang_vel units (rad/s)')
    >>> bool(catalog.loc["dev_unc_init", "at_center_entry"])
    True
    """
    rows = []
    for name in (*ORIGINAL_MEASURE_COLUMNS, *ENTRY_MEASURE_COLUMNS):
        entry = name in ENTRY_MEASURE_COLUMNS
        base = name.removesuffix("_init") if entry else name
        unit = "dimensionless"
        if name in ("peak_lin_vel", "vel_choice", "vel_init"):
            unit = "saved lin_vel units (normally cm/s)"
        elif name == "peak_ang_vel":
            unit = "saved ang_vel units (rad/s)"
        elif name in ("sampling", "rt", "t_choice", "t_dev", "t_peak_lin_vel", "ang_peak_lag"):
            unit = "s"
        elif base.endswith("_rad"):
            unit = "rad"
        frame = "saved arena"
        if "_chosen_rad" in name and "error" not in name:
            frame = "chosen-mirrored choice-axis perpendicular"
        elif "_target_rad" in name:
            frame = "target-mirrored choice-axis perpendicular"
        elif "error_chosen" in name:
            frame = "animal-to-chosen-port bearing"
        elif name in ("dev_unc_init", "dev_unc_max"):
            frame = "chosen-reflected choice axis (+ toward chosen, - toward unchosen)"
        rows.append(dict(measure=name, unit=unit, at_center_entry=entry, coordinate_frame=frame))
    return pd.DataFrame(rows)

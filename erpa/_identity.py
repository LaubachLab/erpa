"""Identity columns for saved ERPA tables.

ERPA recognizes four identity names: animal, animal_id, session, and session_id.
No other spelling is accepted. The readers below keep these columns as text,
so identifiers such as "001" or "NA" survive a CSV round trip.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ANIMAL_COLUMNS = ("animal", "animal_id")
SESSION_COLUMNS = ("session", "session_id")
IDENTITY_COLUMNS = (*ANIMAL_COLUMNS, *SESSION_COLUMNS)
IDENTITY_TEXT_COLUMNS = (*IDENTITY_COLUMNS, "trial_uid")


def identity_csv_dtypes():
    """Read named identity columns as text, retaining leading zeros."""
    return {name: str for name in IDENTITY_TEXT_COLUMNS}


_DEFAULT_NA_VALUES = (
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan",
    "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None",
    "n/a", "nan", "null",
)


def read_identity_csv(path, *, index_col=None):
    """Preserve textual identities, including 'NA', while parsing numeric missing values."""
    header = list(pd.read_csv(path, nrows=0).columns)
    id_cols = set(identity_csv_dtypes())
    na_map = {
        col: [""] if col in id_cols else list(_DEFAULT_NA_VALUES)
        for col in header
    }
    return pd.read_csv(
        path,
        index_col=index_col,
        dtype={col: str for col in header if col in id_cols},
        keep_default_na=False,
        na_values=na_map,
    )


# Text forms that mark a missing or placeholder trial identifier.
INVALID_ID_TEXT = ("-1", "", "nan", "None")


def id_text(value):
    """Return one identifier as text; integer-valued floats lose their ".0"."""
    if pd.isna(value):
        raise ValueError("Missing trial identifier.")
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            raise ValueError("Nonfinite trial identifier.")
        return str(int(value)) if float(value).is_integer() else str(value)
    return str(value)


def checked_id_text(value):
    """Return ``id_text(value)``, refusing placeholder identifiers such as -1."""
    text = id_text(value)
    if text in INVALID_ID_TEXT:
        raise ValueError(f"Invalid trial identifier {text!r}.")
    return text

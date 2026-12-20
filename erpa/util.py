"""
erpa.util - Small shared helpers
"""

import pandas as pd

# The labels carried for each kept trial. Producers select the subset present.
META_FIELDS = ("idx", "target", "choice", "trial_type", "error",
               "cue", "rt")


def as_meta_frame(meta) -> pd.DataFrame:
    """Return trial information as a table.

    Trial information may arrive as a table already, or as a list with one
    record per trial. Both forms are returned as a table.

    Parameters
    ----------
    meta : pandas.DataFrame or list of dict
        Trial information, one row or one record per trial.

    Returns
    -------
    pandas.DataFrame
        The table itself when ``meta`` is already a table. Otherwise a new
        table with one row per record.

    Examples
    --------
    >>> from erpa.util import as_meta_frame
    >>> as_meta_frame([{"trial": 1, "choice": 0, "rt": 0.42},
    ...                {"trial": 2, "choice": 1, "rt": 0.55}])
       trial  choice    rt
    0      1       0  0.42
    1      2       1  0.55
    """
    if isinstance(meta, pd.DataFrame):
        return meta
    return pd.DataFrame(list(meta))


def scalar_trial_metadata(trial) -> dict:
    """Copy the single-valued labels of a trial and leave out its signals.

    Labels such as trial number, choice, animal, or a treatment group are
    kept. Signals such as position arrays and event tables are left out.
    Curve and shape tools use this to carry trial labels into their
    results, so that later tables can be joined by trial identity.

    Parameters
    ----------
    trial : dict
        One trial from ``build_trials`` or a processed session.

    Returns
    -------
    dict
        Every entry whose name is text and whose value is a single number,
        string, True or False, or missing value.

    Examples
    --------
    >>> import numpy as np
    >>> from erpa.util import scalar_trial_metadata
    >>> trial = {"trial": 7, "choice": 1, "group": "saline", "rt": 0.48,
    ...          "centroid": np.zeros((30, 2)), "events": {"center_entry": 10}}
    >>> scalar_trial_metadata(trial)
    {'trial': 7, 'choice': 1, 'group': 'saline', 'rt': 0.48}
    """
    return {name: value for name, value in trial.items()
            if isinstance(name, str) and pd.api.types.is_scalar(value)}

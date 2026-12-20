"""Optional scalar-defined trial labels; not validated behavioral diagnoses."""
import numpy as np
import pandas as pd


def four_trial_labels(scalars, *, cutoff_s=0.05):
    """Label trials by two simple rules on their summary measures.

    These are working labels defined by thresholds. They are not validated
    behavioral categories. ``direct`` is True when the largest move toward
    the unchosen port, ``t_dev``, happened within ``cutoff_s`` of center
    exit. ``deviation`` is True when ``dev_unc_max`` is negative, that is,
    the path moved toward the unchosen port. A value exactly at a threshold,
    or missing, gives a missing label.

    Parameters
    ----------
    scalars : pandas.DataFrame
        Trial table with ``t_dev`` in seconds and ``dev_unc_max`` in port
        spacings, positive toward the chosen port.
    cutoff_s : float, optional
        Time threshold for ``direct``, in seconds. Default is 0.05.

    Returns
    -------
    pandas.DataFrame
        A copy of ``scalars`` with ``direct`` and ``deviation``, both True,
        False, or missing, and ``spatial_trial_type``, one of
        ``"direct_positive"``, ``"direct_negative"``,
        ``"indirect_positive"``, or ``"indirect_negative"``. Here
        ``positive`` means ``deviation`` is True.

    Raises
    ------
    ValueError
        If ``cutoff_s`` is negative or not finite.

    Examples
    --------
    >>> import pandas as pd
    >>> from erpa_dynamics.analysis import four_trial_labels
    >>> scalars = pd.DataFrame({"trial": [1, 2, 3],
    ...                         "t_dev": [0.0, 0.16, 0.05],              # seconds
    ...                         "dev_unc_max": [0.02, -0.08, -0.03]})    # port spacings
    >>> four_trial_labels(scalars)[["trial", "direct", "deviation", "spatial_trial_type"]]
       trial  direct  deviation spatial_trial_type
    0      1    True      False    direct_negative
    1      2   False       True  indirect_positive
    2      3    <NA>       True               <NA>
    """
    if not np.isfinite(cutoff_s) or cutoff_s < 0:
        raise ValueError("cutoff_s must be finite and nonnegative.")
    out = scalars.copy()
    td = pd.to_numeric(out["t_dev"], errors="raise")
    dv = pd.to_numeric(out["dev_unc_max"], errors="raise")
    direct = pd.Series(pd.NA, index=out.index, dtype="boolean")
    deviation = pd.Series(pd.NA, index=out.index, dtype="boolean")
    direct.loc[np.isfinite(td) & td.lt(cutoff_s)] = True
    direct.loc[np.isfinite(td) & td.gt(cutoff_s)] = False
    deviation.loc[np.isfinite(dv) & dv.lt(0)] = True
    deviation.loc[np.isfinite(dv) & dv.gt(0)] = False
    out["direct"], out["deviation"] = direct, deviation
    label = pd.Series(pd.NA, index=out.index, dtype="string")
    for a in (True, False):
        for b in (True, False):
            mask = (direct.eq(a) & deviation.eq(b)).fillna(False)
            label.loc[mask] = ("direct" if a else "indirect") + ("_positive" if b else "_negative")
    out["spatial_trial_type"] = label
    return out

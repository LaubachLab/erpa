"""Categorical score summaries and identity-based scalar metadata alignment."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, spearmanr

from erpa._identity import IDENTITY_COLUMNS
from erpa.util import as_meta_frame


def selection_mask(meta, where=None):
    """Mark the trials that match a set of labels.

    Use this to choose which trials enter a curve analysis. Each entry of
    ``where`` names a label column and the values to keep. A list keeps any
    of its values. Several columns must all match. A missing label never
    matches. Unknown columns and empty selections raise an error, so a
    misspelled condition cannot silently change the analysis.

    Parameters
    ----------
    meta : pandas.DataFrame or list of dict
        Trial information, one row per trial.
    where : dict or None, optional
        Column names and the values to keep, for example
        ``{"trial_type": 1}`` or ``{"group": ["saline", "drug"]}``. None
        keeps every trial. Default is None.

    Returns
    -------
    numpy.ndarray of bool
        True for each trial to keep, in the order of ``meta``.

    Raises
    ------
    KeyError
        If a column in ``where`` is not in ``meta``.
    ValueError
        If no trial matches.

    Examples
    --------
    >>> import pandas as pd
    >>> from erpa.fda.grouping import selection_mask
    >>> meta = pd.DataFrame({"trial": [1, 2, 3, 4], "choice": [0, 1, 1, 0],
    ...                      "group": ["saline", "saline", "drug", "drug"]})
    >>> selection_mask(meta, {"choice": 1})
    array([False,  True,  True, False])
    >>> selection_mask(meta, {"choice": 1, "group": "drug"})
    array([False, False,  True, False])
    """
    from collections.abc import Mapping

    meta = as_meta_frame(meta)
    mask = np.ones(len(meta), dtype=bool)
    if where is None:
        return mask
    if not isinstance(where, Mapping):
        raise TypeError("where must map categorical columns to values or lists of values.")
    for column, values in where.items():
        if column not in meta:
            raise KeyError(f"Missing selection column {column!r}; join scalar metadata first.")
        values = list(values) if pd.api.types.is_list_like(values) else [values]
        mask &= (meta[column].notna() & meta[column].isin(values)).to_numpy(bool)
    if not mask.any():
        raise ValueError("No trials match the FDA selection.")
    return mask


def select_trials(trials, where=None, *, scalars=None, on=None):
    """Keep only the trials that match a set of labels.

    Use this before ``movement_curves`` and ``register_all`` to choose the
    trials that enter the alignment. The trial order is kept. Labels can
    come from the trials themselves or from a trial table joined by trial
    identity.

    Parameters
    ----------
    trials : list of dict
        Trials from ``build_trials`` or ``load_session``.
    where : dict or None, optional
        Column names and the values to keep, as in ``selection_mask``. None
        keeps every trial. Default is None.
    scalars : pandas.DataFrame or None, optional
        Trial table with extra labels, such as a treatment group added after
        processing. Default is None.
    on : str or list of str or None, optional
        Columns that identify each trial in both sources. None uses shared
        animal and session columns with ``trial_uid``, ``trial``, or ``idx``.

    Returns
    -------
    list of dict
        The matching trials, in their original order.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa import build_trials, compute_session_series
    >>> rng = np.random.default_rng(1)
    >>> ports = {"center": np.array([900.0, 350.0]),                 # pixels
    ...          "choice_L": np.array([900.0, 180.0]),
    ...          "choice_R": np.array([900.0, 520.0])}
    >>> behavior = pd.DataFrame({"trial": np.arange(1, 13),
    ...     "time": 10.0 + 6.0 * np.arange(12), "sampling": 0.3,
    ...     "rt": rng.uniform(0.4, 0.7, 12).round(3), "target": np.arange(12) % 2})
    >>> behavior["choice"] = np.where(behavior.trial.isin([4, 9]),
    ...                               1 - behavior.target, behavior.target)
    >>> behavior["error"] = (behavior.choice != behavior.target).astype(int)
    >>> keys, x, y, head = [0.0], [820.0], [350.0], [0.0]
    >>> for row in behavior.itertuples():
    ...     enter = (row.time - 6.0) * 25.0          # video frame of center entry
    ...     leave = enter + row.sampling * 25.0
    ...     arrive = leave + row.rt * 25.0
    ...     s = 1 if row.choice else -1              # +1 for the right port
    ...     dip, bow = rng.uniform(0.0, 30.0), rng.uniform(10.0, 40.0)   # pixels
    ...     keys += [enter - 15, enter, leave, leave + 4, (leave + arrive) / 2, arrive, arrive + 40]
    ...     x += [820.0, 860.0, 860.0, 855.0, 860.0 - bow, 860.0, 820.0]
    ...     y += [350.0, 350.0, 350.0, 350.0 - s * dip, 350.0 + s * 85.0, 350.0 + s * 170.0, 350.0]
    ...     head += [0.0, 0.0, 0.0, -s * 0.3, s * 0.8, s * 0.5, 0.0]       # radians
    >>> frame = np.arange(int(keys[-1]) + 50)
    >>> cx, cy, h = (np.interp(frame, keys, v) for v in (x, y, head))
    >>> ear = 8.0 * np.c_[np.sin(h), -np.cos(h)]          # half the ear-to-ear line
    >>> pose = {"leftear": (np.c_[cx, cy] + ear)[:, :, None],
    ...         "rightear": (np.c_[cx, cy] - ear)[:, :, None]}
    >>> series = compute_session_series(pose, framerate=25.0,
    ...     posterior_nodes=("leftear", "rightear"), heading_node=None,
    ...     pixel_to_cm=4.0 / 170.0)
    >>> trials = build_trials(behavior, series, frame0_time=4.0, sync_time_s=10.0)
    >>> from erpa.fda import select_trials
    >>> correct = select_trials(trials, {"error": 0})
    >>> len(trials), len(correct)
    (12, 10)

    Labels added later in a separate table can drive the selection.

    >>> labels = pd.DataFrame({"trial": behavior.trial,
    ...                        "dose": ["low", "high"] * 6})
    >>> high = select_trials(trials, {"dose": "high"}, scalars=labels, on="trial")
    >>> [t["trial"] for t in high]
    [2, 4, 6, 8, 10, 12]
    """
    from erpa.util import scalar_trial_metadata

    trials = list(trials)
    meta = align_scalar_metadata(pd.DataFrame([scalar_trial_metadata(t) for t in trials]),
                                 scalars, on=on)
    mask = selection_mask(meta, where)
    return [trial for trial, keep in zip(trials, mask) if keep]


def column_names(value, argument="groupby"):
    """Turn a column selection into a list of column names.

    Parameters
    ----------
    value : str, list of str, or None
        One column name, several names, or None.
    argument : str, optional
        Name of the setting being checked, used in the error message.
        Default is ``"groupby"``.

    Returns
    -------
    list of str
        The names as a list. None gives an empty list.

    Raises
    ------
    ValueError
        If a name is empty, is not text, or appears twice.

    Examples
    --------
    >>> from erpa.fda.grouping import column_names
    >>> column_names("group"), column_names(["group", "choice"]), column_names(None)
    (['group'], ['group', 'choice'], [])
    """
    names = [] if value is None else [value] if isinstance(value, str) else list(value)
    if any(not isinstance(v, str) or not v for v in names) or len(names) != len(set(names)):
        raise ValueError(f"{argument} must contain distinct nonempty column names.")
    return names


def categorical_levels(values):
    """List the categories present in a column of labels.

    Categories keep their declared order when the column has one, as with
    a pandas categorical column. Otherwise they are sorted. Missing labels
    are left out.

    Parameters
    ----------
    values : array_like or pandas.Series
        Labels, one per trial.

    Returns
    -------
    list
        The categories that occur, in order.

    Examples
    --------
    >>> import pandas as pd
    >>> from erpa.fda.grouping import categorical_levels
    >>> categorical_levels(["saline", "drug", "saline", None])
    ['drug', 'saline']
    >>> dose = pd.Categorical(["low", "high", "low"], categories=["low", "high"])
    >>> categorical_levels(dose)
    ['low', 'high']
    """
    values = pd.Series(values)
    if isinstance(values.dtype, pd.CategoricalDtype):
        return [v for v in values.cat.categories if values.eq(v).any()]
    present = list(pd.unique(values.dropna()))
    try:
        return sorted(present)
    except TypeError:
        return sorted(present, key=lambda v: (type(v).__name__, str(v)))


def align_scalar_metadata(meta, scalars=None, *, on=None):
    """Add trial-table columns to curve metadata, matching trials by identity.

    Curve tools return one metadata row per kept curve. This function adds
    columns from a trial table to those rows. Rows are matched by trial
    identity, never by position. The result has exactly the rows, order, and
    index of ``meta``. Extra rows in the trial table are ignored.

    Parameters
    ----------
    meta : pandas.DataFrame or list of dict
        One row of trial information per curve.
    scalars : pandas.DataFrame or None, optional
        Trial table with the columns to add. None returns ``meta`` unchanged.
    on : str or list of str or None, optional
        Columns that identify each trial in both tables. None uses shared
        animal and session columns plus ``trial_uid``, ``trial``, or ``idx``,
        in that order of preference. Name the columns for pooled data.

    Returns
    -------
    pandas.DataFrame
        ``meta`` with the added columns.

    Raises
    ------
    ValueError
        If a curve has no match, if a trial appears twice, or if a shared
        column disagrees between the two tables.

    Examples
    --------
    >>> import pandas as pd
    >>> from erpa.fda import align_scalar_metadata
    >>> meta = pd.DataFrame({"trial": [3, 1, 2], "choice": [1, 0, 1]})
    >>> table = pd.DataFrame({"trial": [1, 2, 3, 4],
    ...                       "group": ["saline", "drug", "drug", "saline"]})
    >>> align_scalar_metadata(meta, table, on="trial")
       trial  choice   group
    0      3       1    drug
    1      1       0  saline
    2      2       1    drug
    """
    meta = as_meta_frame(meta).copy()
    if not meta.columns.is_unique:
        raise ValueError("Metadata columns must be unique.")
    if scalars is None:
        if on is not None:
            raise ValueError("on requires a scalar table to join.")
        return meta
    if not isinstance(scalars, pd.DataFrame) or not scalars.columns.is_unique:
        raise ValueError("scalars must be a DataFrame with unique columns.")
    if on is None:
        shared = set(meta) & set(scalars)
        identity = next((c for c in ('trial_uid','trial','idx') if c in shared), None)
        if identity is None:
            raise ValueError("No shared trial identity; pass on=[...] with matching columns.")
        keys = [c for c in IDENTITY_COLUMNS if c in shared]
        keys.append(identity)
    else:
        keys = column_names(on, 'on')
    if not keys:
        raise ValueError("Provide at least one identity column.")
    for table in (meta, scalars):
        if not set(keys).issubset(table) or table[keys].isna().any().any() or table.duplicated(keys).any():
            raise ValueError("Curve and scalar tables need complete unique trial keys; include animal/session.")
    target = pd.MultiIndex.from_frame(meta[keys]) if len(keys)>1 else pd.Index(meta[keys[0]])
    source = scalars.set_index(keys, drop=False)
    if not target.isin(source.index).all():
        raise ValueError("Some kept curves have no scalar match; metadata cannot be joined by row order.")
    aligned = source.reindex(target).reset_index(drop=True)
    out = meta.copy()
    for name in scalars:
        if name in keys:
            continue
        b = aligned[name]
        if name in meta:
            a = meta[name].reset_index(drop=True)
            both = a.notna() & b.notna()
            if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
                same = np.isclose(a[both].to_numpy(float), b[both].to_numpy(float), rtol=1e-12, atol=1e-12, equal_nan=True)
            else:
                same = a[both].astype(object).eq(b[both].astype(object)).to_numpy()
            if not np.all(same):
                raise ValueError(f"Conflicting metadata column {name!r} across curves and scalars.")
            b = b.combine_first(a)
        out[name] = b.array
    out.attrs['scalar_join_keys'] = keys
    return out


def score_summary(scores, meta, *, groupby=None, continuous=None, var_ratio=None):
    """Compare component scores between groups of trials.

    Each column of ``scores`` is one component from a curve or shape
    analysis. For each grouping column, the scores are compared across its
    categories. Two groups use a two-sided Mann-Whitney test. Three or more
    use a Kruskal-Wallis test. The p-values are not corrected for multiple
    tests, and they treat pooled trials as independent. Categories may be
    text, True or False, whole numbers, or pandas categories. Their order is
    never treated as numeric.

    A trial with a missing label is left out of that comparison only. For a
    numeric variable such as ``rt``, request a Spearman correlation with
    ``continuous``.

    Parameters
    ----------
    scores : numpy.ndarray, shape (n_trials, n_components)
        Component scores, one row per trial.
    meta : pandas.DataFrame
        Trial information, one row per trial, in the order of ``scores``.
    groupby : str or list of str or None, optional
        Label columns to compare. Each is analyzed separately.
        Default is None.
    continuous : str or list of str or None, optional
        Numeric columns to correlate with each component. Default is None.
    var_ratio : array_like or None, optional
        Fraction of variance of each component, from 0 to 1, copied into the
        test table. Default is None.

    Returns
    -------
    dict
        ``table``: one row per component and grouping, with the test,
        statistic, p-value, the two groups compared, and the difference of
        their means, first group minus second.
        ``group_summary``: count, mean, median, and standard deviation of
        the scores in each group.
        ``correlations``: Spearman rho and p-value for each numeric column.
        ``group_columns`` and ``meta`` repeat the inputs.

    Raises
    ------
    KeyError
        If a named column is not in ``meta``.
    ValueError
        If ``scores`` and ``meta`` differ in length, or if a ``continuous``
        column is not numeric.

    Examples
    --------
    Scores of one component for six trials from two treatment groups.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa.fda import score_summary
    >>> scores = np.array([[0.8], [1.1], [0.9], [-0.7], [-1.0], [-0.6]])
    >>> meta = pd.DataFrame({"group": ["saline"] * 3 + ["drug"] * 3,
    ...                      "rt": [0.41, 0.38, 0.45, 0.62, 0.66, 0.58]})
    >>> out = score_summary(scores, meta, groupby="group", continuous="rt")
    >>> out["table"][["PC", "test", "group1", "group2", "mean_difference", "pvalue"]].round(3)
       PC          test group1  group2  mean_difference  pvalue
    0   1  mannwhitneyu   drug  saline             -1.7     0.1
    >>> out["group_summary"][["group", "n", "mean"]].round(2)
        group  n  mean
    0    drug  3 -0.77
    1  saline  3  0.93
    >>> round(float(out["correlations"].loc[0, "rho"]), 2)    # slower trials, lower scores
    -0.94
    """
    scores = np.asarray(scores, float)
    meta = as_meta_frame(meta).copy()
    if scores.ndim != 2 or len(meta) != len(scores) or scores.shape[1] < 1:
        raise ValueError("scores must be (trials, components), with one metadata row per trial.")
    if not meta.columns.is_unique:
        raise ValueError("Metadata columns must be unique.")
    groups, numeric = column_names(groupby), column_names(continuous, 'continuous')
    missing = (set(groups) | set(numeric)) - set(meta)
    if missing:
        raise KeyError(f"Missing grouping/correlation columns: {sorted(missing)}; join the scalar table first.")
    ratios = np.full(scores.shape[1], np.nan) if var_ratio is None else np.asarray(var_ratio, float)
    if ratios.ndim != 1 or len(ratios) < scores.shape[1]:
        raise ValueError("var_ratio must have one value per score component.")
    descriptions, tests, correlations = [], [], []
    for j in range(scores.shape[1]):
        values = scores[:,j]
        if not groups:
            tests.append(dict(PC=j+1, var=ratios[j], grouping=None, n_groups=0,
                              n=int(np.isfinite(values).sum()), test=None, statistic=np.nan,
                              pvalue=np.nan, group1=None, group2=None, mean_difference=np.nan))
        for name in groups:
            labels = meta[name].reset_index(drop=True)
            levels = categorical_levels(labels)
            samples, observed = [], []
            for level in levels:
                mask = labels.eq(level).fillna(False).to_numpy(bool) & np.isfinite(values)
                v = values[mask]
                if not len(v):
                    continue
                observed.append(level); samples.append(v)
                descriptions.append(dict(PC=j+1, grouping=name, group=level, n=len(v),
                                         mean=float(v.mean()), median=float(np.median(v)),
                                         std=float(v.std(ddof=1)) if len(v)>1 else np.nan))
            stat = p = contrast = np.nan
            test = first = second = None
            if len(samples) == 2:
                test = 'mannwhitneyu'
                stat, p = mannwhitneyu(*samples, alternative='two-sided', method='auto')
                first, second = observed
                contrast = float(samples[0].mean() - samples[1].mean())
            elif len(samples) > 2:
                test = 'kruskal'
                pooled = np.concatenate(samples)
                stat, p = (0.,1.) if np.ptp(pooled) == 0 else kruskal(*samples)
            tests.append(dict(PC=j+1, var=ratios[j], grouping=name, n_groups=len(samples),
                              n=sum(map(len,samples)), test=test, statistic=float(stat),
                              pvalue=float(p), group1=first, group2=second, mean_difference=contrast))
        for name in numeric:
            series = meta[name]
            if not pd.api.types.is_numeric_dtype(series.dtype):
                raise ValueError(f"continuous={name!r} requires numeric data; use groupby for categories.")
            x = series.to_numpy(float, na_value=np.nan)
            good = np.isfinite(x) & np.isfinite(values)
            rho = p = np.nan
            if good.sum() >= 2 and np.ptp(x[good]) > 0 and np.ptp(values[good]) > 0:
                rho, p = spearmanr(x[good], values[good])
            correlations.append(dict(PC=j+1, variable=name, n=int(good.sum()), rho=float(rho), pvalue=float(p)))
    return dict(
        table=pd.DataFrame(tests, columns=['PC','var','grouping','n_groups','n','test','statistic','pvalue','group1','group2','mean_difference']),
        group_summary=pd.DataFrame(descriptions, columns=['PC','grouping','group','n','mean','median','std']),
        correlations=pd.DataFrame(correlations, columns=['PC','variable','n','rho','pvalue']),
        group_columns=groups, meta=meta,
    )

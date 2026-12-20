"""
Per-trial measure table assembly.

This module builds a trial-level pandas DataFrame from ERPA trial dictionaries.
The table contains identifier and task-label columns, followed by numeric
behavioral, spatial, kinematic, and optional functional-data measures.
"""

import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from erpa.spatiotemporal.spatial import scalar_feature_matrix
from erpa.spatiotemporal.entry import EntryMeasureConfig
from erpa.util import as_meta_frame


# Identifier and categorical task-label columns. Columns not listed here are
# treated as candidate numeric measures when they have numeric dtype. Behavioral
# scalars such as sampling and RT are measures, not labels. Missing columns are
# ignored.
from erpa.spatiotemporal.schema import LABEL_COLUMNS, is_qc_column


_FDA_IMPORT_HINT = (
    "FDA features require optional dependencies. "
    "Install with `pip install erpa[fda]`."
)


def build_measure_table(
    trials: Sequence[Dict[str, Any]],
    ports: Mapping[str, np.ndarray],
    pix: Optional[float] = None,
    node: str = "centroid",
    node_names: Optional[Sequence[str]] = None,
    port_spacing_cm: float = 4.0,
    add_fda: bool = False,
    add_fda_lag: bool = True,
    add_fda_scores: bool = False,
    n_fda_scores: int = 1,
    key: str = "lin_vel",
    n_points: int = 30,
    max_iter: int = 8,
    return_exclusions: bool = False,
    *,
    continuous: Optional[pd.DataFrame] = None,
    entry_config: Optional[EntryMeasureConfig] = None,
    fda_where: Optional[Mapping[str, Any]] = None,
    reversal_families: Optional[Sequence[str]] = None,
    reversal_config=None,
    reversal_group_cols: Optional[Sequence[str]] = None,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, Dict[str, List[int]]]]:
    """Build the trial table of summary measures for one session.

    The base table comes from ``scalar_feature_matrix`` and needs no
    optional packages. With ``add_fda=True``, the speed curves from center
    exit to choice entry are aligned in time with functional data analysis.
    Two kinds of results can then be added. ``lin_vel_lag`` measures how
    early or late each trial's speed profile runs compared with the group.
    ``fda_score1``, ``fda_score2``, and so on describe the main ways the
    aligned speed curves differ in height. Both depend on the set of trials
    analyzed together.

    A trial can be measurable for the base table but unusable for the
    alignment. It then stays in the table with NaN in the alignment
    columns. Set ``return_exclusions=True`` to list such trials.

    Parameters
    ----------
    trials : list of dict
        Trials from ``load_session`` or ``build_trials``.
    ports : dict
        Positions of ``"center"``, ``"choice_L"``, and ``"choice_R"``, in
        pixels.
    pix : float or None, optional
        Image scale, in cm per pixel. None computes it from the ports.
    node : str, optional
        Body point used for the path. Default is ``"centroid"``.
    node_names : sequence of str or None, optional
        Names of the tracked points. Needed when ``node`` is not
        ``"centroid"``.
    port_spacing_cm : float, optional
        Distance between adjacent ports, in cm. Default is 4.0.
    add_fda : bool, optional
        Add the speed-alignment results. Needs the optional ``fdasrsf``
        package. Default is False.
    add_fda_lag : bool, optional
        Add ``lin_vel_lag`` when ``add_fda`` is True. Default is True.
    add_fda_scores : bool, optional
        Add ``fda_score1`` and later scores when ``add_fda`` is True.
        Default is False.
    n_fda_scores : int, optional
        Number of score columns. Default is 1.
    key : str, optional
        Trial signal to align. Default is ``"lin_vel"``, in cm/s.
    n_points : int, optional
        Number of samples per curve. Default is 30.
    max_iter : int, optional
        Most rounds of alignment. Default is 8.
    return_exclusions : bool, optional
        Also return the trials found by only one of the two steps.
        Default is False.
    continuous : pandas.DataFrame or None, optional
        Frame-by-frame table of the same trials. When given, counts of
        direction reversals are added. Default is None.
    entry_config : EntryMeasureConfig or None, optional
        Settings for the center-entry direction measures.
    fda_where : dict or None, optional
        Align only trials with these labels, for example
        ``{"trial_type": 1}``. Other trials get NaN alignment values.
    reversal_families, reversal_config, reversal_group_cols : optional
        Passed to ``summarize_reversals`` when ``continuous`` is given.

    Returns
    -------
    table : pandas.DataFrame
        One row per measured trial. Label columns come first, then the
        measures. See ``compute_trial_geometry`` and ``erpa/MEASUREMENTS.md``
        for names and units.
    exclusions : dict of str to list of int
        Only with ``return_exclusions=True``. ``"scalar_only"`` lists trials
        in the table but not aligned. ``"fda_only"`` lists trials aligned but
        not in the table.

    Raises
    ------
    ImportError
        If ``add_fda`` is True and ``fdasrsf`` is not installed.
    ValueError
        If ``add_fda`` is True with both outputs turned off, or if
        ``n_fda_scores`` is less than 1.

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
    >>> from erpa.spatiotemporal.measures import build_measure_table
    >>> table = build_measure_table(trials, ports, pix=series["pixel_to_cm"])
    >>> table.shape[0]
    12
    >>> table[["trial", "error", "rt", "peak_lin_vel"]].head(3).round(2)
       trial  error    rt  peak_lin_vel
    0      1      0  0.55         19.68
    1      2      0  0.68         13.53
    2      3      0  0.44         22.08
    """
    feats = scalar_feature_matrix(trials, ports, node=node,
                                  node_names=node_names, pix=pix,
                                  port_spacing_cm=port_spacing_cm,
                                  entry_config=entry_config)
    if "idx" not in feats:
        feats["idx"] = pd.Series(dtype=int)
    feats["idx"] = feats["idx"].astype(int)
    table = feats
    excl = {"scalar_only": [], "fda_only": []}

    if add_fda:
        if not add_fda_lag and not add_fda_scores:
            raise ValueError(
                "add_fda=True but both add_fda_lag and add_fda_scores are False."
            )
        if n_fda_scores < 1:
            raise ValueError("n_fda_scores must be >= 1.")

        table = table.copy()
        if add_fda_lag:
            table["lin_vel_lag"] = np.nan
        if add_fda_scores:
            for j in range(n_fda_scores):
                table[f"fda_score{j + 1}"] = np.nan

        # FDA scalar measures require the optional registration stack. Import
        # here so the base table can be built without those dependencies.
        try:
            from erpa.spatiotemporal.curves import movement_curves
            from erpa.fda.registration import register_all
        except ImportError as exc:
            raise ImportError(_FDA_IMPORT_HINT) from exc

        from erpa.fda.grouping import select_trials
        fda_trials = select_trials(trials, fda_where)
        grid, Y, meta = movement_curves(fda_trials, key=key, n_points=n_points)
        meta = as_meta_frame(meta)
        n_curve = Y.shape[0] if Y.ndim == 2 else 0
        if n_curve >= 3 and n_curve == len(meta):
            # Use at least three components for registration, unless the caller
            # requests more exported fPCA scores.
            n_comp = max(3, n_fda_scores)
            R = register_all(grid, Y, n_comp=n_comp, max_iter=max_iter,
                             phase_joint=False)

            fda_dict = {
                "idx": meta["idx"].astype(int).to_numpy(),
            }

            if add_fda_lag:
                fda_dict["lin_vel_lag"] = np.asarray(R["lag"], float).ravel()

            if add_fda_scores:
                scores = np.asarray(R["amp"], float)
                if scores.ndim == 1:
                    scores = scores[:, None]
                n_scores = min(n_fda_scores, scores.shape[1])
                for j in range(n_scores):
                    fda_dict[f"fda_score{j + 1}"] = scores[:, j]

            # Limit all FDA columns to the shortest returned length before
            # building the DataFrame.
            m = min(len(values) for values in fda_dict.values())
            fda = pd.DataFrame({
                name: values[:m]
                for name, values in fda_dict.items()
            })
            base_attrs = dict(table.attrs)
            table = table.drop(columns=[c for c in fda if c != "idx"], errors="ignore")
            table = table.merge(fda, on="idx", how="left", validate="one_to_one")
            table.attrs.update(base_attrs)
            s_ids, f_ids = set(feats["idx"]), set(fda["idx"])
            excl["scalar_only"] = sorted(s_ids - f_ids)
            excl["fda_only"] = sorted(f_ids - s_ids)
            if excl["scalar_only"]:
                warnings.warn(
                    f"{len(excl['scalar_only'])} trials have scalar features but "
                    f"no FDA scalars after fit selection or curve validation. Their "
                    f"fda_ columns are NaN, not an error."
                )
        else:
            excl["scalar_only"] = sorted(feats["idx"].tolist())
            warnings.warn("FDA scalars skipped: fewer than 3 usable velocity "
                          "curves, or a curve/meta length mismatch.")

    if continuous is not None:
        from erpa_dynamics.continuous.reversals import summarize_reversals, append_reversal_summary
        summaries = summarize_reversals(continuous, group_cols=reversal_group_cols,
                                        families=reversal_families, config=reversal_config)
        table = append_reversal_summary(table, summaries)

    if return_exclusions:
        return table, excl
    return table


def measure_columns(table: pd.DataFrame) -> List[str]:
    """List the numeric measure columns of a trial table.

    Identity and label columns, such as ``trial``, ``choice``, and
    ``error``, are left out. Text columns are left out. Behavioral times
    such as ``sampling`` and ``rt`` are kept, because they are measures.

    Parameters
    ----------
    table : pandas.DataFrame
        Trial table from ``build_measure_table``.

    Returns
    -------
    list of str
        Names of the numeric measure columns, in table order.

    Examples
    --------
    >>> import pandas as pd
    >>> from erpa.spatiotemporal.measures import measure_columns
    >>> table = pd.DataFrame({"trial": [1, 2], "choice": [0, 1], "error": [0, 1],
    ...                       "rt": [0.55, 0.68], "peak_lin_vel": [19.7, 13.5],
    ...                       "note": ["ok", "ok"]})
    >>> measure_columns(table)
    ['rt', 'peak_lin_vel']
    """
    import pandas as pd
    return [c for c in table.columns
            if c not in LABEL_COLUMNS and not is_qc_column(c)
            and not pd.api.types.is_bool_dtype(table[c])
            and pd.api.types.is_numeric_dtype(table[c])]

"""
Outlier screen for trial-level scalar tables.

The screen looks for trials whose scalars are unusual within their own group.
For ERPA, a group is one animal. It runs two unsupervised detectors in each group:

* IsolationForest. Random trees isolate unusual trials after few splits.
* Local Outlier Factor (LOF). Compares each trial's local density with that of
  its nearest neighbors. The score is the maximum LOF over a range of
  neighborhood sizes.

Trials in the top ``flag_fraction`` of both scores form the review list.
The list is a queue for video review, not an exclusion rule. Both detectors
also flag rare real behavior, such as course corrections.

Pipeline
--------
1. Replace signed features listed in ``abs_features`` with their absolute value.
2. Apply log10 to the strictly positive magnitude features in ``log_features``.
   A value 10 times too large and a value 10 times too small then count as
   equally extreme.
3. Within each group, center each feature on its median and divide by
   IQR / 1.349. For normal data this divisor equals the SD. When the IQR is
   zero, the SD is used instead.
4. Fit IsolationForest and LOF within each group.
5. Convert each score to a within-group percentile rank. Flag the top fraction.

Example
-------
A typical screen of a pooled trial table. Replace the file name with
your own. Runnable examples with synthetic data are in each function's
docstring. ::

    from erpa.extras import outlier_screen as osc
    from erpa._identity import read_identity_csv

    scalars = read_identity_csv("AllAnimals_Scalars.csv")
    cfg = osc.ScreenConfig.erpa_defaults()
    res = osc.screen_outliers(scalars, cfg)
    res.review                       # consensus trials, highest priority first
    res.known_bad_ranks()            # positive-control check
    res.signature(["peak_lin_vel", "abs_peak_ang_vel"], threshold=3)
    summary, flags = osc.stability(scalars, cfg)
    osc.group_level_check(scalars, cfg)
    fig = osc.plot_scores(res)
    fig = osc.plot_drivers(res)
    res.save("outlier_screen")

References
----------
Liu, Ting & Zhou (2008). Isolation forest. IEEE ICDM.
Breunig, Kriegel, Ng & Sander (2000). LOF: identifying density-based local
outliers. ACM SIGMOD.
"""

from __future__ import annotations

import dataclasses
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from erpa.colors import OKABE_ITO
from erpa._output import write_files

__all__ = [
    "ScreenConfig",
    "ScreenResult",
    "ERPA_FEATURES",
    "ERPA_LOG_FEATURES",
    "ERPA_ABS_FEATURES",
    "prepare_features",
    "scale_within_groups",
    "screen_outliers",
    "stability",
    "group_level_check",
    "plot_scores",
    "plot_drivers",
]

# ---------------------------------------------------------------------------
# Suggested ERPA feature selections; callers can provide any numeric features.
# ---------------------------------------------------------------------------

ERPA_FEATURES = (
    "rt",
    "peak_lin_vel",
    "vel_init",
    "vel_choice",
    "peak_ang_vel",
    "decision_path_len",
    "decision_excess_path_len",
    "straightness",
    "sinuosity",
    "cum_head_turn_exit",
    "cum_head_turn",
    "sampling",
    "dev_unc_init",
    "head_angle_chosen_rad_init",
    "head_path_alignment_init",
    "dev_unc_max",
    "lin_vel_lag",
    "choice_ax_rev_count",
    "head_yaw_rev_count",
)
"""Suggested features from the full Scalars table, with FDA and turning enabled.

Supply a custom feature tuple for a different extraction. Features must be
finite; requested log transforms require strictly positive values. If zero is
valid for a selected feature, omit it from log_features or use use_log=False.
"""

ERPA_LOG_FEATURES = (
    "rt",
    "peak_lin_vel",
    "vel_init",
    "vel_choice",
    "peak_ang_vel",
    "decision_path_len",
    "cum_head_turn_exit",
    "cum_head_turn",
)
"""Magnitude measures selected for strictly positive log transforms."""

ERPA_ABS_FEATURES = ("peak_ang_vel", "head_angle_chosen_rad_init")
"""Signed measures converted to magnitudes for the suggested screen."""

# Okabe-Ito colors for the plots.
_OI_BLUE = OKABE_ITO["blue"]
_OI_VERMILION = OKABE_ITO["vermilion"]
_GRAY = OKABE_ITO["silver"]
_INK = "#333333"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScreenConfig:
    """Settings for one outlier screen. They are saved with the results.

    Parameters
    ----------
    features : tuple of str
        Trial-table columns to screen.
    log_features : tuple of str, optional
        Columns of ``features`` to take as log10. They must be positive,
        after any absolute value is taken. Then a value ten times too large
        and one ten times too small count as equally unusual. Default is
        none.
    abs_features : tuple of str, optional
        Signed columns of ``features`` to replace by their size. The
        screened column is renamed ``abs_<name>``. Default is none.
    group_col : str or None, optional
        Column that defines the groups screened separately, usually the
        animal. None screens all trials as one group. Default is
        ``"animal_id"``.
    trial_col : str, optional
        Trial column. Default is ``"trial"``.
    session_col : str or None, optional
        Session column, kept in the results. Default is ``"session_id"``.
    flag_fraction : float, optional
        Fraction of each group's trials flagged by each detector, from 0 to
        1. Default is 0.02.
    n_trees : int, optional
        Number of Isolation Forest trees. More trees give steadier scores.
        Default is 2000.
    lof_k_range : tuple of int, optional
        Neighborhood sizes for the Local Outlier Factor. The score is the
        largest over these sizes. Default is ``(10, 20, 30, 40)``.
    random_state : int, optional
        Seed for the Isolation Forest. Default is 0.
    use_log : bool, optional
        Apply the log transform. Default is True.
    missing : {"raise", "drop"}, optional
        ``"raise"`` stops on a missing value. ``"drop"`` drops those trials
        and lists them in ``ScreenResult.dropped``. Default is ``"raise"``.
    edge_window : int, optional
        Trials within this many trials of a group's first or last trial are
        marked as session-edge trials. Default is 5.
    n_drivers : int, optional
        Number of most unusual measures listed for each trial. Default is 3.
    known_bad : tuple, optional
        Trials already known to be bad, as ``(group, trial)`` or
        ``(group, session, trial)``. They serve as checks that the screen
        finds real problems. With ``group_col=None``, give trial numbers
        alone. Default is none.

    Raises
    ------
    ValueError
        If a setting is invalid, or a log or absolute column is not in
        ``features``.

    Examples
    --------
    >>> from erpa.extras.outlier_screen import ScreenConfig
    >>> config = ScreenConfig(features=("rt", "peak_lin_vel", "peak_ang_vel"),
    ...                       log_features=("rt", "peak_lin_vel", "peak_ang_vel"),
    ...                       abs_features=("peak_ang_vel",), known_bad=[("R01", 17)])
    >>> config.group_col, config.flag_fraction
    ('animal_id', 0.02)
    """

    features: tuple[str, ...]
    log_features: tuple[str, ...] = ()
    abs_features: tuple[str, ...] = ()
    group_col: str | None = "animal_id"
    trial_col: str = "trial"
    session_col: str | None = "session_id"
    flag_fraction: float = 0.02
    n_trees: int = 2000
    lof_k_range: tuple[int, ...] = (10, 20, 30, 40)
    random_state: int = 0
    use_log: bool = True
    missing: str = "raise"
    edge_window: int = 5
    n_drivers: int = 3
    known_bad: tuple = field(default_factory=tuple)

    def __post_init__(self):
        # Store sequences as tuples so the config stays hashable and immutable.
        for name in ("features", "log_features", "abs_features", "lof_k_range"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(
            self, "known_bad",
            tuple(tuple(kb) if isinstance(kb, (list, tuple)) else kb for kb in self.known_bad),
        )

        if not self.features or any(not isinstance(c, str) or not c for c in self.features):
            raise ValueError("features must contain nonempty column names")
        for name in ("n_trees", "n_drivers"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.edge_window, bool) or not isinstance(self.edge_window, (int, np.integer)) or self.edge_window < 0:
            raise ValueError("edge_window must be a nonnegative integer")
        if any(isinstance(k, bool) or not isinstance(k, (int, np.integer)) for k in self.lof_k_range):
            raise ValueError("lof_k_range must contain positive integers")
        if len(set(self.features)) != len(self.features):
            raise ValueError("features contains duplicates")
        for name in ("log_features", "abs_features"):
            extra = set(getattr(self, name)) - set(self.features)
            if extra:
                raise ValueError(f"{name} not in features: {sorted(extra)}")
        if not 0 < self.flag_fraction < 0.5:
            raise ValueError("flag_fraction must be between 0 and 0.5")
        if not self.lof_k_range or min(self.lof_k_range) < 1:
            raise ValueError("lof_k_range needs at least one positive value")
        if self.missing not in ("raise", "drop"):
            raise ValueError('missing must be "raise" or "drop"')

    @classmethod
    def erpa_defaults(cls, **overrides) -> "ScreenConfig":
        """Return suggested settings for a full ERPA trial table.

        The defaults screen 20 standard measures, with sensible log and
        absolute-value choices, within each animal.

        Parameters
        ----------
        **overrides
            Settings to change, by name.

        Returns
        -------
        ScreenConfig
            The settings.

        Examples
        --------
        >>> from erpa.extras.outlier_screen import ScreenConfig
        >>> config = ScreenConfig.erpa_defaults(flag_fraction=0.05)
        >>> len(config.features), config.features[:3], config.flag_fraction
        (20, ('rt', 'peak_lin_vel', 'vel_init'), 0.05)
        """
        base = dict(
            features=ERPA_FEATURES,
            log_features=ERPA_LOG_FEATURES,
            abs_features=ERPA_ABS_FEATURES,
            group_col="animal_id",
            trial_col="trial",
        )
        base.update(overrides)
        return cls(**base)

    def replace(self, **changes) -> "ScreenConfig":
        """Return a copy of the settings with some values changed.

        Parameters
        ----------
        **changes
            Settings to change, by name.

        Returns
        -------
        ScreenConfig
            The new settings. The original is unchanged.

        Examples
        --------
        >>> from erpa.extras.outlier_screen import ScreenConfig
        >>> config = ScreenConfig(features=("rt", "peak_lin_vel"))
        >>> config.replace(group_col=None).group_col is None, config.group_col
        (True, 'animal_id')
        """
        return dataclasses.replace(self, **changes)

    def to_dict(self) -> dict:
        """Return the settings as a plain record, ready to save as JSON.

        Returns
        -------
        dict
            Each setting name with its value.

        Examples
        --------
        >>> from erpa.extras.outlier_screen import ScreenConfig
        >>> record = ScreenConfig(features=("rt",)).to_dict()
        >>> record["features"], record["n_trees"]
        (['rt'], 2000)
        """
        d = dataclasses.asdict(self)
        return {k: list(v) if isinstance(v, tuple) else v for k, v in d.items()}

    def screened_name(self, feature: str) -> str:
        """Return the column name a feature gets in the scaled table.

        Signed features listed in ``abs_features`` become ``abs_<name>``. Other
        features keep their name.

        Parameters
        ----------
        feature : str
            A column of ``features``.

        Returns
        -------
        str
            The screened name.

        Examples
        --------
        >>> from erpa.extras.outlier_screen import ScreenConfig
        >>> config = ScreenConfig(features=("rt", "peak_ang_vel"), abs_features=("peak_ang_vel",))
        >>> config.screened_name("peak_ang_vel"), config.screened_name("rt")
        ('abs_peak_ang_vel', 'rt')
        """
        return f"abs_{feature}" if feature in self.abs_features else feature


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def _group_keys(df: pd.DataFrame, cfg: ScreenConfig) -> pd.Series:
    if cfg.group_col is None:
        return pd.Series("all", index=df.index, name="group")
    return df[cfg.group_col]


def _check_and_drop_missing(df: pd.DataFrame, cfg: ScreenConfig) -> tuple[pd.DataFrame, pd.Index]:
    needed = list(cfg.features) + [cfg.trial_col] + ([cfg.group_col] if cfg.group_col else [])
    absent = [c for c in needed if c not in df.columns]
    if absent:
        raise KeyError(f"columns not found: {absent}")
    if not df.index.is_unique:
        raise ValueError("the DataFrame index must be unique; call reset_index() first")
    if cfg.group_col is not None and df[cfg.group_col].isna().any():
        raise ValueError(f"{cfg.group_col} has missing values")

    if df[cfg.trial_col].isna().any():
        raise ValueError(f"{cfg.trial_col} has missing trial identities")
    if df.empty:
        raise ValueError("At least two trials per group are required")
    numeric = df[list(cfg.features)].apply(pd.to_numeric, errors="raise")
    if np.isinf(numeric.to_numpy(float)).any():
        raise ValueError("Feature values must be finite; infinite values were found")
    bad_rows = numeric.isna().any(axis=1)
    if not bad_rows.any():
        return df, pd.Index([])
    if cfg.missing == "raise":
        counts = df[list(cfg.features)].isna().sum().loc[lambda s: s > 0]
        raise ValueError(
            f"{int(bad_rows.sum())} rows have missing feature values. "
            f"Counts by column: {counts.to_dict()}. "
            'Set missing="drop" to drop those rows.'
        )
    warnings.warn(f"dropping {int(bad_rows.sum())} rows with missing feature values")
    return df.loc[~bad_rows], df.index[bad_rows]


def prepare_features(df: pd.DataFrame, cfg: ScreenConfig, use_log: bool | None = None) -> pd.DataFrame:
    """Apply the absolute-value and log transforms to the screened columns.

    No scaling is done here. See ``scale_within_groups``.

    Parameters
    ----------
    df : pandas.DataFrame
        Trial table.
    cfg : ScreenConfig
        Screen settings.
    use_log : bool or None, optional
        Override ``cfg.use_log``. None uses the setting.

    Returns
    -------
    pandas.DataFrame
        One column per feature, named by ``cfg.screened_name``, in the order
        of ``cfg.features``. Log columns are in log10 units.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> # Three animals with 60 trials each. Trial 17 of R01 has a tracking
    >>> # glitch that makes its speed and turning rate far too high.
    >>> scalars = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03"], 60),
    ...     "session_id": "s1", "trial": np.tile(np.arange(1, 61), 3),
    ...     "rt": rng.lognormal(np.log(0.45), 0.2, 180),             # seconds
    ...     "peak_lin_vel": rng.normal(25.0, 3.0, 180),              # cm/s
    ...     "peak_ang_vel": rng.normal(0.0, 2.0, 180)})              # rad/s
    >>> glitch = (scalars.animal_id == "R01") & (scalars.trial == 17)
    >>> scalars.loc[glitch, ["peak_lin_vel", "peak_ang_vel"]] = [140.0, 25.0]
    >>> from erpa.extras.outlier_screen import ScreenConfig, prepare_features
    >>> config = ScreenConfig(features=("rt", "peak_lin_vel", "peak_ang_vel"),
    ...     log_features=("rt", "peak_lin_vel", "peak_ang_vel"), abs_features=("peak_ang_vel",))
    >>> prepare_features(scalars, config).head(2).round(3)
          rt  peak_lin_vel  abs_peak_ang_vel
    0 -0.336         1.387             0.439
    1 -0.358         1.340             0.602
    """
    use_log = cfg.use_log if use_log is None else use_log
    out = {}
    for f in cfg.features:
        x = df[f].astype(float)
        if f in cfg.abs_features:
            x = x.abs()
        if use_log and f in cfg.log_features:
            if (x <= 0).any():
                n = int((x <= 0).sum())
                raise ValueError(f"{f}: {n} values are <= 0 and cannot be log-transformed")
            x = np.log10(x)
        out[cfg.screened_name(f)] = x
    return pd.DataFrame(out, index=df.index)


def _robust_scale(s: pd.Series) -> pd.Series:
    """Center on the median and divide by IQR / 1.349, or by the SD if the IQR is zero."""
    iqr = s.quantile(0.75) - s.quantile(0.25)
    spread = iqr / 1.349 if iqr > 0 else s.std()
    if not spread > 0:
        warnings.warn(f"{s.name} is constant within a group; its scaled value is set to 0")
        return s * 0.0
    return (s - s.median()) / spread


def scale_within_groups(X: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Rescale every column within each group in a way that resists outliers.

    Each value has its group's median subtracted and is divided by the
    group's interquartile range over 1.349. For normal data that divisor
    equals the standard deviation. When the interquartile range is zero, the
    standard deviation is used.

    Parameters
    ----------
    X : pandas.DataFrame
        Transformed features, from ``prepare_features``.
    groups : pandas.Series
        Group of each row, usually the animal.

    Returns
    -------
    pandas.DataFrame
        Scaled values with the same shape and index. A value of 3 lies about
        three standard deviations above the group median.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> # Three animals with 60 trials each. Trial 17 of R01 has a tracking
    >>> # glitch that makes its speed and turning rate far too high.
    >>> scalars = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03"], 60),
    ...     "session_id": "s1", "trial": np.tile(np.arange(1, 61), 3),
    ...     "rt": rng.lognormal(np.log(0.45), 0.2, 180),             # seconds
    ...     "peak_lin_vel": rng.normal(25.0, 3.0, 180),              # cm/s
    ...     "peak_ang_vel": rng.normal(0.0, 2.0, 180)})              # rad/s
    >>> glitch = (scalars.animal_id == "R01") & (scalars.trial == 17)
    >>> scalars.loc[glitch, ["peak_lin_vel", "peak_ang_vel"]] = [140.0, 25.0]
    >>> from erpa.extras.outlier_screen import ScreenConfig, prepare_features, scale_within_groups
    >>> config = ScreenConfig(features=("rt", "peak_lin_vel", "peak_ang_vel"),
    ...     log_features=("rt", "peak_lin_vel", "peak_ang_vel"), abs_features=("peak_ang_vel",))
    >>> scaled = scale_within_groups(prepare_features(scalars, config), scalars["animal_id"])
    >>> scaled[glitch].round(1)                       # the glitch trial stands out
         rt  peak_lin_vel  abs_peak_ang_vel
    16 -0.7          14.0               3.6
    """
    sizes = groups.value_counts()
    if len(X) < 2 or (sizes < 2).any():
        raise ValueError("At least two trials per group are required after missing-value handling")
    parts = [g.apply(_robust_scale) for _, g in X.groupby(groups, sort=False, observed=True)]
    return pd.concat(parts).loc[X.index]


# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------

def _if_score(X: pd.DataFrame, n_trees: int, seed: int) -> np.ndarray:
    try:
        from sklearn.ensemble import IsolationForest
    except ImportError as exc:
        raise ImportError("Outlier screening requires pip install 'erpa[outliers]'.") from exc
    forest = IsolationForest(n_estimators=n_trees, random_state=seed).fit(X)
    return -forest.score_samples(X)


def _lof_score(X: pd.DataFrame, k_range: tuple[int, ...], group_label="") -> np.ndarray:
    try:
        from sklearn.neighbors import LocalOutlierFactor
    except ImportError as exc:
        raise ImportError("Outlier screening requires pip install 'erpa[outliers]'.") from exc
    n = len(X)
    ks = sorted({min(k, n - 1) for k in k_range})
    if ks != sorted(set(k_range)):
        warnings.warn(f"group {group_label!r} has {n} trials; LOF neighborhood sizes clipped to {ks}")
    scores = [-LocalOutlierFactor(n_neighbors=k).fit(X).negative_outlier_factor_ for k in ks]
    return np.max(scores, axis=0)


def _pct(s: pd.Series, groups: pd.Series) -> pd.Series:
    return s.groupby(groups, sort=False, observed=True).rank(pct=True)


def _flags(if_score: pd.Series, lof_score: pd.Series, groups: pd.Series, fraction: float) -> pd.DataFrame:
    threshold = 1 - fraction
    out = pd.DataFrame({"if_pct": _pct(if_score, groups), "lof_pct": _pct(lof_score, groups)})
    out["if_flag"] = out["if_pct"] > threshold
    out["lof_flag"] = out["lof_pct"] > threshold
    out["consensus"] = out["if_flag"] & out["lof_flag"]
    return out


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass
class ScreenResult:
    """Results of an outlier screen.

    ``screen_outliers`` returns this record. ``review`` is the list to check
    on video. It is not an exclusion rule. Both detectors also flag rare
    real behavior.

    Attributes
    ----------
    config : ScreenConfig
        The settings used.
    scores : pandas.DataFrame
        One row per screened trial, indexed like the input. Contains the group,
        trial, position in the session, the two raw scores, their
        percentiles within the group, the flags, a priority, the most
        unusual measures, and the known-bad marker.
    scaled : pandas.DataFrame
        The transformed and scaled features the detectors saw.
    dropped : pandas.Index
        Input rows dropped for missing values.
    review : pandas.DataFrame
        Trials flagged by both detectors, highest priority first, with a
        ``rank`` column.
    single_method : pandas.DataFrame
        Trials flagged by one detector only, with a ``method`` column.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> # Three animals with 60 trials each. Trial 17 of R01 has a tracking
    >>> # glitch that makes its speed and turning rate far too high.
    >>> scalars = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03"], 60),
    ...     "session_id": "s1", "trial": np.tile(np.arange(1, 61), 3),
    ...     "rt": rng.lognormal(np.log(0.45), 0.2, 180),             # seconds
    ...     "peak_lin_vel": rng.normal(25.0, 3.0, 180),              # cm/s
    ...     "peak_ang_vel": rng.normal(0.0, 2.0, 180)})              # rad/s
    >>> glitch = (scalars.animal_id == "R01") & (scalars.trial == 17)
    >>> scalars.loc[glitch, ["peak_lin_vel", "peak_ang_vel"]] = [140.0, 25.0]
    >>> from erpa.extras.outlier_screen import ScreenConfig, screen_outliers
    >>> config = ScreenConfig(features=("rt", "peak_lin_vel", "peak_ang_vel"),
    ...     log_features=("rt", "peak_lin_vel", "peak_ang_vel"),
    ...     abs_features=("peak_ang_vel",), n_trees=200, flag_fraction=0.05)
    >>> result = screen_outliers(scalars, config)
    >>> result.review[["group", "trial", "rank"]].head(2)
      group  trial  rank
    0   R01     17     1
    1   R03      4     2
    """

    config: ScreenConfig
    scores: pd.DataFrame
    scaled: pd.DataFrame
    dropped: pd.Index

    @property
    def review(self) -> pd.DataFrame:
        """Trials flagged by both detectors, highest priority first."""
        r = self.scores[self.scores["consensus"]]
        r = r.sort_values(["priority", "if_score"], ascending=False).reset_index(drop=True)
        r.insert(2, "rank", np.arange(1, len(r) + 1))
        return r

    @property
    def single_method(self) -> pd.DataFrame:
        """Trials flagged by one detector only. These have lower priority."""
        s = self.scores
        r = s[(s["if_flag"] | s["lof_flag"]) & ~s["consensus"]].copy()
        r.insert(2, "method", np.where(r["if_flag"], "IsolationForest", "LOF"))
        return r.sort_values("priority", ascending=False).reset_index(drop=True)

    def known_bad_ranks(self) -> pd.DataFrame:
        """Show where the known-bad trials rank, within their group and overall.

        Rank 1 is the most unusual trial. Known-bad trials that rank near the
        top show that the screen finds real problems.

        Returns
        -------
        pandas.DataFrame
            One row per known-bad trial, with ``consensus`` and its rank by each
            detector within its group and overall, plus the group size.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> rng = np.random.default_rng(0)
        >>> # Three animals with 60 trials each. Trial 17 of R01 has a tracking
        >>> # glitch that makes its speed and turning rate far too high.
        >>> scalars = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03"], 60),
        ...     "session_id": "s1", "trial": np.tile(np.arange(1, 61), 3),
        ...     "rt": rng.lognormal(np.log(0.45), 0.2, 180),             # seconds
        ...     "peak_lin_vel": rng.normal(25.0, 3.0, 180),              # cm/s
        ...     "peak_ang_vel": rng.normal(0.0, 2.0, 180)})              # rad/s
        >>> glitch = (scalars.animal_id == "R01") & (scalars.trial == 17)
        >>> scalars.loc[glitch, ["peak_lin_vel", "peak_ang_vel"]] = [140.0, 25.0]
        >>> from erpa.extras.outlier_screen import ScreenConfig, screen_outliers
        >>> config = ScreenConfig(features=("rt", "peak_lin_vel", "peak_ang_vel"),
        ...     log_features=("rt", "peak_lin_vel", "peak_ang_vel"),
        ...     abs_features=("peak_ang_vel",), n_trees=200, known_bad=[("R01", 17)])
        >>> ranks = screen_outliers(scalars, config).known_bad_ranks()
        >>> ranks[["group", "trial", "if_rank_in_group", "lof_rank_in_group", "n_in_group"]]
          group  trial  if_rank_in_group  lof_rank_in_group  n_in_group
        0   R01     17                 1                  1          60
        """
        s = self.scores
        g = s["group"]
        rank_cols = {
            "if_rank_in_group": s["if_score"].groupby(g).rank(ascending=False),
            "lof_rank_in_group": s["lof_score"].groupby(g).rank(ascending=False),
            "if_rank_overall": s["if_score"].rank(ascending=False),
            "lof_rank_overall": s["lof_score"].rank(ascending=False),
            "n_in_group": g.map(g.value_counts()),
        }
        ranks = pd.DataFrame(rank_cols).astype(int)
        columns = ["group", "trial", "consensus"]
        columns += [c for c in (self.config.session_col, "trial_uid") if c in s and c not in columns]
        out = pd.concat([s[columns], ranks], axis=1)
        return out[s["known_bad"]].reset_index(drop=True)

    def signature(self, columns: list[str], threshold: float = 3.0, top: int = 5) -> dict:
        """Find trials that are unusual on every one of several measures together.

        A pattern of measures can point to one kind of error. For example, a
        tracking jump raises both speed and turning rate.

        Parameters
        ----------
        columns : list of str
            Screened column names, for example ``"abs_peak_ang_vel"``.
        threshold : float, optional
            Scaled value that each column must exceed. Default is 3.0.
        top : int, optional
            Number of top trials listed for each column. Default is 5.

        Returns
        -------
        dict
            ``matches``: trials above the threshold on every column. One
            ``top_<column>`` table per column with its most extreme trials.

        Raises
        ------
        KeyError
            If a column is not a screened column.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> rng = np.random.default_rng(0)
        >>> # Three animals with 60 trials each. Trial 17 of R01 has a tracking
        >>> # glitch that makes its speed and turning rate far too high.
        >>> scalars = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03"], 60),
        ...     "session_id": "s1", "trial": np.tile(np.arange(1, 61), 3),
        ...     "rt": rng.lognormal(np.log(0.45), 0.2, 180),             # seconds
        ...     "peak_lin_vel": rng.normal(25.0, 3.0, 180),              # cm/s
        ...     "peak_ang_vel": rng.normal(0.0, 2.0, 180)})              # rad/s
        >>> glitch = (scalars.animal_id == "R01") & (scalars.trial == 17)
        >>> scalars.loc[glitch, ["peak_lin_vel", "peak_ang_vel"]] = [140.0, 25.0]
        >>> from erpa.extras.outlier_screen import ScreenConfig, screen_outliers
        >>> config = ScreenConfig(features=("rt", "peak_lin_vel", "peak_ang_vel"),
        ...     log_features=("rt", "peak_lin_vel", "peak_ang_vel"),
        ...     abs_features=("peak_ang_vel",), n_trees=200)
        >>> found = screen_outliers(scalars, config).signature(["peak_lin_vel", "abs_peak_ang_vel"])
        >>> found["matches"][["group", "trial"]]
          group  trial
        0   R01     17
        """
        missing = [c for c in columns if c not in self.scaled.columns]
        if missing:
            raise KeyError(f"not in scaled features: {missing}")
        table = pd.concat([self.scores[["group", "trial"]], self.scaled[columns]], axis=1)
        hits = (self.scaled[columns] > threshold).all(axis=1)
        return {
            "matches": table[hits].reset_index(drop=True),
            **{f"top_{c}": table.sort_values(c, ascending=False).head(top).reset_index(drop=True)
               for c in columns},
        }

    def save(self, out_dir: str | Path, *, overwrite: bool = False) -> Path:
        """Save the review list, all scores, and the settings to a new folder.

        Three files are written: ``outlier_review_list.csv``,
        ``outlier_scores_all_trials.csv``, and ``outlier_screen_config.json``.

        Parameters
        ----------
        out_dir : str or path
            New folder for the files.
        overwrite : bool, optional
            Replace an existing folder. Default is False.

        Returns
        -------
        pathlib.Path
            The folder.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> rng = np.random.default_rng(0)
        >>> # Three animals with 60 trials each. Trial 17 of R01 has a tracking
        >>> # glitch that makes its speed and turning rate far too high.
        >>> scalars = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03"], 60),
        ...     "session_id": "s1", "trial": np.tile(np.arange(1, 61), 3),
        ...     "rt": rng.lognormal(np.log(0.45), 0.2, 180),             # seconds
        ...     "peak_lin_vel": rng.normal(25.0, 3.0, 180),              # cm/s
        ...     "peak_ang_vel": rng.normal(0.0, 2.0, 180)})              # rad/s
        >>> glitch = (scalars.animal_id == "R01") & (scalars.trial == 17)
        >>> scalars.loc[glitch, ["peak_lin_vel", "peak_ang_vel"]] = [140.0, 25.0]
        >>> import pathlib, tempfile
        >>> from erpa.extras.outlier_screen import ScreenConfig, screen_outliers
        >>> config = ScreenConfig(features=("rt", "peak_lin_vel", "peak_ang_vel"),
        ...     log_features=("rt", "peak_lin_vel", "peak_ang_vel"),
        ...     abs_features=("peak_ang_vel",), n_trees=200)
        >>> folder = screen_outliers(scalars, config).save(pathlib.Path(tempfile.mkdtemp()) / "screen")
        >>> sorted(p.name for p in folder.iterdir())
        ['outlier_review_list.csv', 'outlier_scores_all_trials.csv', 'outlier_screen_config.json']
        """
        out = Path(out_dir)
        meta = {"config": self.config.to_dict(),
                "n_trials": int(len(self.scores)),
                "n_consensus": int(self.scores["consensus"].sum()),
                "dropped_rows": [int(i) if isinstance(i, (int, np.integer)) else str(i)
                                 for i in self.dropped]}
        write_files(out, {
            "outlier_review_list.csv": lambda p: self.review.to_csv(p, index=False),
            "outlier_scores_all_trials.csv": lambda p: self.scores.to_csv(p, index=False),
            "outlier_screen_config.json": lambda p: p.write_text(json.dumps(meta, indent=2) + "\n"),
        }, overwrite=overwrite)
        return out


def _drivers(row: pd.Series, n: int) -> str:
    top = row.reindex(row.abs().sort_values(ascending=False).index).head(n)
    return "; ".join(f"{k} {v:+.1f}" for k, v in top.items())


def _matches_known_bad(groups: pd.Series, trials: pd.Series, cfg: ScreenConfig, data: pd.DataFrame) -> pd.Series:
    hit = pd.Series(False, index=trials.index)
    for kb in cfg.known_bad:
        if cfg.group_col is None:
            trial = kb[0] if isinstance(kb, tuple) else kb
            match = trials == trial
        elif isinstance(kb, tuple) and len(kb) == 3:
            group, session, trial = kb
            if cfg.session_col not in data:
                raise ValueError("Three-part known_bad identities require the session column")
            match = (groups == group) & (data[cfg.session_col] == session) & (trials == trial)
        else:
            group, trial = kb
            match = (groups == group) & (trials == trial)
        if match.sum() > 1:
            raise ValueError("known_bad identity is ambiguous; include (group, session, trial)")
        hit |= match
    if cfg.known_bad and hit.sum() < len(cfg.known_bad):
        warnings.warn("some known_bad trials were not found in the data")
    return hit


def screen_outliers(df: pd.DataFrame, cfg: ScreenConfig) -> ScreenResult:
    """Find trials whose measures are unusual within their own group.

    Two detectors run separately in each group, usually each animal. An
    Isolation Forest isolates unusual trials in few random splits. The Local
    Outlier Factor compares each trial's local density with that of its
    neighbors. Each score becomes a percentile within the group. Trials in
    the top ``flag_fraction`` of both scores form the review list.

    The list is a queue for video review, not an exclusion rule. Both
    detectors also flag rare real behavior, such as course corrections.
    Needs the optional ``scikit-learn`` package.

    Parameters
    ----------
    df : pandas.DataFrame
        Trial table, one row per trial.
    cfg : ScreenConfig
        Screen settings.

    Returns
    -------
    ScreenResult
        Scores, flags, and the review list.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> # Three animals with 60 trials each. Trial 17 of R01 has a tracking
    >>> # glitch that makes its speed and turning rate far too high.
    >>> scalars = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03"], 60),
    ...     "session_id": "s1", "trial": np.tile(np.arange(1, 61), 3),
    ...     "rt": rng.lognormal(np.log(0.45), 0.2, 180),             # seconds
    ...     "peak_lin_vel": rng.normal(25.0, 3.0, 180),              # cm/s
    ...     "peak_ang_vel": rng.normal(0.0, 2.0, 180)})              # rad/s
    >>> glitch = (scalars.animal_id == "R01") & (scalars.trial == 17)
    >>> scalars.loc[glitch, ["peak_lin_vel", "peak_ang_vel"]] = [140.0, 25.0]
    >>> from erpa.extras.outlier_screen import ScreenConfig, screen_outliers
    >>> config = ScreenConfig(features=("rt", "peak_lin_vel", "peak_ang_vel"),
    ...     log_features=("rt", "peak_lin_vel", "peak_ang_vel"),
    ...     abs_features=("peak_ang_vel",), n_trees=200, flag_fraction=0.05)
    >>> result = screen_outliers(scalars, config)
    >>> first = result.review.iloc[0]
    >>> print(first["group"], first["trial"])
    R01 17
    >>> print(first["drivers"])                       # most unusual measures, scaled
    peak_lin_vel +14.0; abs_peak_ang_vel +3.6; rt -0.7
    """
    data, dropped = _check_and_drop_missing(df, cfg)
    groups = _group_keys(data, cfg)

    Z = scale_within_groups(prepare_features(data, cfg), groups)

    if_score = pd.Series(np.nan, index=Z.index)
    lof_score = pd.Series(np.nan, index=Z.index)
    for g, Xg in Z.groupby(groups, sort=False, observed=True):
        if_score.loc[Xg.index] = _if_score(Xg, cfg.n_trees, cfg.random_state)
        lof_score.loc[Xg.index] = _lof_score(Xg, cfg.lof_k_range, g)

    trials = data[cfg.trial_col]
    pos = trials.groupby(groups, sort=False, observed=True).rank(method="first").astype(int) - 1
    n_in_group = groups.map(groups.value_counts())

    scores = pd.DataFrame({
        "group": groups,
        "trial": trials,
        "group_pos": pos,
        "group_n": n_in_group,
        "edge": (pos < cfg.edge_window) | (pos >= n_in_group - cfg.edge_window),
        "if_score": if_score,
        "lof_score": lof_score,
    })
    scores = pd.concat([scores, _flags(if_score, lof_score, groups, cfg.flag_fraction)], axis=1)
    scores["priority"] = (scores["if_pct"] + scores["lof_pct"]) / 2
    scores["known_bad"] = _matches_known_bad(groups, trials, cfg, data)
    scores["drivers"] = [_drivers(Z.loc[i], cfg.n_drivers) for i in Z.index]
    # Preserve complete identities when trials are pooled across recordings.
    for column in dict.fromkeys((cfg.group_col, cfg.session_col, cfg.trial_col,
                                 "animal_id", "session_id", "trial", "trial_uid")):
        if column in data and column not in scores:
            scores[column] = data[column]

    return ScreenResult(config=cfg, scores=scores, scaled=Z, dropped=dropped)


# ---------------------------------------------------------------------------
# Stability and group-level checks
# ---------------------------------------------------------------------------

def stability(df: pd.DataFrame, cfg: ScreenConfig, seeds=(1, 2, 3, 4, 5),
              k_values=None, include_no_log: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rerun the screen with one change at a time and compare the review lists.

    The reruns use each Isolation Forest seed in ``seeds``, each single LOF
    neighborhood size, and, when asked, no log transform. A trial that stays
    on the list across reruns is a robust finding.

    Parameters
    ----------
    df : pandas.DataFrame
        Trial table.
    cfg : ScreenConfig
        Screen settings.
    seeds : sequence of int, optional
        Isolation Forest seeds to try. Default is ``(1, 2, 3, 4, 5)``.
    k_values : sequence of int or None, optional
        LOF neighborhood sizes to try one at a time. None uses
        ``cfg.lof_k_range``.
    include_no_log : bool, optional
        Also rerun without the log transform. Default is True.

    Returns
    -------
    summary : pandas.DataFrame
        One row per rerun with ``n_flagged`` and ``jaccard_with_main``, the
        overlap with the main list from 0 to 1.
    flags : pandas.DataFrame
        The review flag of every trial in every rerun, one column per rerun.
        ``flags.sum(axis=1)`` counts how often each trial is flagged.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> # Three animals with 60 trials each. Trial 17 of R01 has a tracking
    >>> # glitch that makes its speed and turning rate far too high.
    >>> scalars = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03"], 60),
    ...     "session_id": "s1", "trial": np.tile(np.arange(1, 61), 3),
    ...     "rt": rng.lognormal(np.log(0.45), 0.2, 180),             # seconds
    ...     "peak_lin_vel": rng.normal(25.0, 3.0, 180),              # cm/s
    ...     "peak_ang_vel": rng.normal(0.0, 2.0, 180)})              # rad/s
    >>> glitch = (scalars.animal_id == "R01") & (scalars.trial == 17)
    >>> scalars.loc[glitch, ["peak_lin_vel", "peak_ang_vel"]] = [140.0, 25.0]
    >>> from erpa.extras.outlier_screen import ScreenConfig, stability
    >>> config = ScreenConfig(features=("rt", "peak_lin_vel", "peak_ang_vel"),
    ...     log_features=("rt", "peak_lin_vel", "peak_ang_vel"),
    ...     abs_features=("peak_ang_vel",), n_trees=200, flag_fraction=0.05)
    >>> summary, flags = stability(scalars, config, seeds=(1, 2), k_values=(10, 20))
    >>> summary["rerun"].tolist()
    ['IF seed 1', 'IF seed 2', 'LOF k=10 only', 'LOF k=20 only', 'no log']
    >>> int(flags[glitch].sum(axis=1).iloc[0])        # the glitch is flagged in every rerun
    5
    """
    data, _ = _check_and_drop_missing(df, cfg)
    groups = _group_keys(data, cfg)
    k_values = tuple(cfg.lof_k_range if k_values is None else k_values)

    Z = scale_within_groups(prepare_features(data, cfg), groups)

    # Main scores, computed once and reused.
    base_if = pd.Series(np.nan, index=Z.index)
    base_lof = pd.Series(np.nan, index=Z.index)
    lof_by_k = {k: pd.Series(np.nan, index=Z.index) for k in k_values}
    for g, Xg in Z.groupby(groups, sort=False, observed=True):
        base_if.loc[Xg.index] = _if_score(Xg, cfg.n_trees, cfg.random_state)
        base_lof.loc[Xg.index] = _lof_score(Xg, cfg.lof_k_range, g)
        for k in k_values:
            lof_by_k[k].loc[Xg.index] = _lof_score(Xg, (k,), g)
    main = _flags(base_if, base_lof, groups, cfg.flag_fraction)["consensus"]

    runs = {}
    for seed in seeds:
        s_if = pd.Series(np.nan, index=Z.index)
        for _, Xg in Z.groupby(groups, sort=False, observed=True):
            s_if.loc[Xg.index] = _if_score(Xg, cfg.n_trees, seed)
        runs[f"IF seed {seed}"] = _flags(s_if, base_lof, groups, cfg.flag_fraction)["consensus"]

    for k in k_values:
        runs[f"LOF k={k} only"] = _flags(base_if, lof_by_k[k], groups, cfg.flag_fraction)["consensus"]

    if include_no_log and cfg.use_log and cfg.log_features:
        runs["no log"] = screen_outliers(data, cfg.replace(use_log=False)).scores["consensus"]

    flags = pd.DataFrame(runs)

    def jaccard(a, b):
        union = (a | b).sum()
        return (a & b).sum() / union if union else np.nan

    summary = pd.DataFrame({
        "rerun": list(runs),
        "n_flagged": [int(v.sum()) for v in runs.values()],
        "jaccard_with_main": [round(jaccard(main, v), 2) for v in runs.values()],
    })
    return summary, flags


def group_level_check(df: pd.DataFrame, cfg: ScreenConfig, threshold: float = 3.5) -> pd.DataFrame:
    """Compare each group's median with the other groups, one measure at a time.

    The screen within groups cannot see an error that shifts a whole group,
    such as a wrong pixel scale. This check can. Medians are taken after
    the absolute-value and log transforms. The z-score uses the median and
    median absolute deviation of the group medians. With few groups that
    deviation can be very small, so read any flag against the raw medians.
    A scale error shifts every speed and distance together. A difference
    can also come from tracking, calibration, or real behavior. Inspect the
    recordings.

    Parameters
    ----------
    df : pandas.DataFrame
        Trial table.
    cfg : ScreenConfig
        Screen settings.
    threshold : float, optional
        Size of z above which a group is flagged. Default is 3.5.

    Returns
    -------
    pandas.DataFrame
        One row per group and measure with ``z`` and ``flag``, largest
        first.

    Examples
    --------
    Animal R03 was tracked with the wrong pixel scale, so its speeds are
    40 percent too high.

    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> # Three animals with 60 trials each. Trial 17 of R01 has a tracking
    >>> # glitch that makes its speed and turning rate far too high.
    >>> scalars = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03"], 60),
    ...     "session_id": "s1", "trial": np.tile(np.arange(1, 61), 3),
    ...     "rt": rng.lognormal(np.log(0.45), 0.2, 180),             # seconds
    ...     "peak_lin_vel": rng.normal(25.0, 3.0, 180),              # cm/s
    ...     "peak_ang_vel": rng.normal(0.0, 2.0, 180)})              # rad/s
    >>> glitch = (scalars.animal_id == "R01") & (scalars.trial == 17)
    >>> scalars.loc[glitch, ["peak_lin_vel", "peak_ang_vel"]] = [140.0, 25.0]
    >>> from erpa.extras.outlier_screen import ScreenConfig, group_level_check
    >>> scalars.loc[scalars.animal_id == "R03", "peak_lin_vel"] *= 1.4
    >>> config = ScreenConfig(features=("rt", "peak_lin_vel"),
    ...                       log_features=("rt", "peak_lin_vel"))
    >>> check = group_level_check(scalars, config)
    >>> print(check.loc[0, "group"], check.loc[0, "feature"], bool(check.loc[0, "flag"]))
    R03 peak_lin_vel True
    """
    if cfg.group_col is None:
        raise ValueError("group_level_check needs a group_col")
    data, _ = _check_and_drop_missing(df, cfg)
    X = prepare_features(data, cfg)
    med = X.groupby(data[cfg.group_col]).median()
    dev = med - med.median()
    mad = dev.abs().median() * 1.4826
    z = dev / mad.replace(0, np.nan)
    out = (z.stack().rename("z").reset_index()
           .rename(columns={cfg.group_col: "group", "level_1": "feature"}))
    out["flag"] = out["z"].abs() > threshold
    return out.sort_values("z", key=np.abs, ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Plots. matplotlib is imported only when a plot is made.
# ---------------------------------------------------------------------------

def plot_scores(result: ScreenResult, ncols: int = 4, panel_size: tuple[float, float] = (3.0, 3.0)):
    """Plot each trial's Isolation Forest score against its LOF score, one panel per group.

    Parameters
    ----------
    result : ScreenResult
        Output of ``screen_outliers``.
    ncols : int, optional
        Panels per row. Default is 4.
    panel_size : tuple of float, optional
        Size of each panel, in inches. Default is ``(3.0, 3.0)``.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, not shown or saved.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> # Three animals with 60 trials each. Trial 17 of R01 has a tracking
    >>> # glitch that makes its speed and turning rate far too high.
    >>> scalars = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03"], 60),
    ...     "session_id": "s1", "trial": np.tile(np.arange(1, 61), 3),
    ...     "rt": rng.lognormal(np.log(0.45), 0.2, 180),             # seconds
    ...     "peak_lin_vel": rng.normal(25.0, 3.0, 180),              # cm/s
    ...     "peak_ang_vel": rng.normal(0.0, 2.0, 180)})              # rad/s
    >>> glitch = (scalars.animal_id == "R01") & (scalars.trial == 17)
    >>> scalars.loc[glitch, ["peak_lin_vel", "peak_ang_vel"]] = [140.0, 25.0]
    >>> import matplotlib.pyplot as plt
    >>> from erpa.extras.outlier_screen import ScreenConfig, plot_scores, screen_outliers
    >>> config = ScreenConfig(features=("rt", "peak_lin_vel", "peak_ang_vel"),
    ...     log_features=("rt", "peak_lin_vel", "peak_ang_vel"),
    ...     abs_features=("peak_ang_vel",), n_trees=200)
    >>> fig = plot_scores(screen_outliers(scalars, config), ncols=3)
    >>> len(fig.axes)                                 # one panel per animal
    3
    >>> plt.close(fig)
    """
    import matplotlib.pyplot as plt

    s = result.scores
    frac = result.config.flag_fraction
    groups = list(pd.unique(s["group"]))
    groups = sorted(groups) if all(isinstance(g, str) for g in groups) else groups
    nrows = int(np.ceil(len(groups) / ncols))
    ncols = min(ncols, len(groups))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
                             sharex=True, sharey=True, squeeze=False)

    for ax, g in zip(axes.flat, groups):
        r = s[s["group"] == g]
        layers = [
            (~r["if_flag"] & ~r["lof_flag"], _GRAY, "Not flagged", 10),
            (r["if_flag"] ^ r["lof_flag"], _OI_BLUE, "One method", 18),
            (r["consensus"], _OI_VERMILION, "Both methods", 26),
        ]
        for mask, color, label, size in layers:
            ax.scatter(r.loc[mask, "if_score"], r.loc[mask, "lof_score"], s=size, color=color,
                       edgecolor="white", linewidth=0.5, label=label, zorder=3)
        ax.axvline(r["if_score"].quantile(1 - frac), color=_INK, lw=0.6, ls="--", zorder=1)
        ax.axhline(r["lof_score"].quantile(1 - frac), color=_INK, lw=0.6, ls="--", zorder=1)
        for _, kb in r[r["known_bad"]].iterrows():
            ax.annotate(f"trial {kb['trial']}", (kb["if_score"], kb["lof_score"]),
                        xytext=(-8, -2), textcoords="offset points", ha="right", va="center",
                        fontsize=8, color=_INK)
        ax.set_title(str(g), fontsize=10, color=_INK)
        ax.grid(color="#EEEEEE", lw=0.5, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    for ax in axes.flat[len(groups):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("IsolationForest score")
    for ax in axes[:, 0]:
        ax.set_ylabel("LOF score (max over k)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.02), markerscale=1.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig


def plot_drivers(result: ScreenResult, max_rows: int | None = 40, clip: float = 6.0):
    """Draw the scaled measures of the review-list trials as a heat map.

    Vermilion means the trial is high on a measure. Blue means it is low.

    Parameters
    ----------
    result : ScreenResult
        Output of ``screen_outliers``.
    max_rows : int or None, optional
        Most trials drawn. None draws all. Default is 40.
    clip : float, optional
        Scaled values beyond plus or minus this are drawn at the limit.
        Default is 6.0.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, not shown or saved.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> # Three animals with 60 trials each. Trial 17 of R01 has a tracking
    >>> # glitch that makes its speed and turning rate far too high.
    >>> scalars = pd.DataFrame({"animal_id": np.repeat(["R01", "R02", "R03"], 60),
    ...     "session_id": "s1", "trial": np.tile(np.arange(1, 61), 3),
    ...     "rt": rng.lognormal(np.log(0.45), 0.2, 180),             # seconds
    ...     "peak_lin_vel": rng.normal(25.0, 3.0, 180),              # cm/s
    ...     "peak_ang_vel": rng.normal(0.0, 2.0, 180)})              # rad/s
    >>> glitch = (scalars.animal_id == "R01") & (scalars.trial == 17)
    >>> scalars.loc[glitch, ["peak_lin_vel", "peak_ang_vel"]] = [140.0, 25.0]
    >>> import matplotlib.pyplot as plt
    >>> from erpa.extras.outlier_screen import ScreenConfig, plot_drivers, screen_outliers
    >>> config = ScreenConfig(features=("rt", "peak_lin_vel", "peak_ang_vel"),
    ...     log_features=("rt", "peak_lin_vel", "peak_ang_vel"),
    ...     abs_features=("peak_ang_vel",), n_trees=200, flag_fraction=0.05)
    >>> fig = plot_drivers(screen_outliers(scalars, config))
    >>> type(fig).__name__
    'Figure'
    >>> plt.close(fig)
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    s = result.scores
    idx = s[s["consensus"]].sort_values(["priority", "if_score"], ascending=False).index
    if max_rows is not None:
        idx = idx[:max_rows]
    if len(idx) == 0:
        raise ValueError("no consensus trials to plot")
    H = result.scaled.loc[idx].clip(-clip, clip)
    labels = [f"{s.at[i, 'group']} t{s.at[i, 'trial']}" + (" (known bad)" if s.at[i, "known_bad"] else "")
              for i in idx]

    cmap = LinearSegmentedColormap.from_list("oi_div", [_OI_BLUE, "#F2F2F2", _OI_VERMILION])
    fig, ax = plt.subplots(figsize=(0.5 * H.shape[1] + 1.5, 0.32 * len(H) + 2.2))
    im = ax.imshow(H.values, cmap=cmap, vmin=-clip, vmax=clip, aspect="auto")
    ax.set_xticks(range(H.shape[1]))
    ax.set_xticklabels([c.replace("@", "\n@") for c in H.columns], rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(len(H)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xticks(np.arange(-0.5, H.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, len(H)), minor=True)
    ax.grid(which="minor", color="white", lw=1)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Scaled value (robust SD within group)")
    fig.tight_layout()
    return fig

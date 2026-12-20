"""
Tabular classification of ERPA measure tables.

This module builds a feature matrix from per-trial scalar measures and evaluates
a HistGradientBoosting classifier with SHAP-based feature importance. The helper
functions support held-out SHAP importance and stratified cross-validation.
"""

import numpy as np
import pandas as pd

from erpa.spatiotemporal.measures import build_measure_table, LABEL_COLUMNS


def build_feature_matrix(trials, ports, pix, target="target", node="centroid",
                         node_names=None, add_fda=True, key="lin_vel",
                         n_points=30, dropna=True):
    """Build a table of trial measures and a label to predict, for classification.

    The trial measures come from ``build_measure_table``. Every numeric
    measure becomes a feature. Label columns such as ``trial``, ``choice``,
    and ``error`` are never used as features.

    Parameters
    ----------
    trials : list of dict
        Trials from ``load_session`` or ``build_trials``.
    ports : dict
        Positions of ``"center"``, ``"choice_L"``, and ``"choice_R"``, in
        pixels.
    pix : float or None
        Image scale, in cm per pixel. None computes it from the ports.
    target : str, optional
        Label to predict, for example ``"target"``, ``"error"``, or
        ``"cue"``. Default is ``"target"``.
    node : str, optional
        Body point used for the path. Default is ``"centroid"``.
    node_names : sequence of str or None, optional
        Names of the tracked points. Needed when ``node`` is not
        ``"centroid"``.
    add_fda : bool, optional
        Include the speed-alignment measures. Needs the optional ``fdasrsf``
        package. Default is True.
    key : str, optional
        Trial signal used for the speed alignment. Default is ``"lin_vel"``.
    n_points : int, optional
        Samples per curve for the speed alignment. Default is 30.
    dropna : bool, optional
        Drop trials with any missing feature or label. Default is True.

    Returns
    -------
    X : pandas.DataFrame
        One row per kept trial and one column per feature.
    y : numpy.ndarray
        The label of each kept trial.
    feature_names : list of str
        The feature names.

    Raises
    ------
    KeyError
        If ``target`` is not in the measure table.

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
    >>> from erpa.extras.classification.classification import build_feature_matrix
    >>> for trial in trials:
    ...     trial["cue"] = 1                  # a cue code, as in a real trial file
    >>> X, y, names = build_feature_matrix(trials, ports, series["pixel_to_cm"],
    ...                                    target="choice", add_fda=False)
    >>> X.shape[0], y.tolist()[:6]
    (12, [0, 1, 0, 0, 0, 1])
    >>> "rt" in names and "trial" not in names
    True
    """
    table = build_measure_table(trials, ports, pix, node=node,
                                node_names=node_names, add_fda=add_fda,
                                key=key, n_points=n_points)
    if target not in table.columns:
        raise KeyError(f"target '{target}' is not a label column "
                       f"{list(LABEL_COLUMNS)}.")
    feature_names = [c for c in table.columns if c not in LABEL_COLUMNS]
    cols = feature_names + [target]
    sub = table.dropna(subset=cols) if dropna else table
    X = sub[feature_names].reset_index(drop=True)
    y = sub[target].to_numpy()
    return X, y, feature_names


def classifier_importance(X, y, n_estimators=200, test_size=0.3,
                          scoring="balanced_accuracy", random_state=0):
    """Train a classifier on trial measures and rank the measures by importance.

    The trials are split into a training set and a held-out test set. A
    histogram gradient-boosting classifier is trained on the training set.
    SHAP values are computed on the test set, and each measure's importance
    is its mean absolute SHAP value. Needs the optional ``shap`` and
    ``scikit-learn`` packages.

    Parameters
    ----------
    X : pandas.DataFrame
        Features, one row per trial, from ``build_feature_matrix``.
    y : array_like
        The label of each trial.
    n_estimators : int, optional
        Most boosting rounds. Default is 200.
    test_size : float, optional
        Fraction of trials held out for testing, from 0 to 1. Default is 0.3.
    scoring : str, optional
        scikit-learn score used on the test set. Default is
        ``"balanced_accuracy"``.
    random_state : int, optional
        Seed for the split and the model. Default is 0.

    Returns
    -------
    dict
        ``importance``: one row per measure, ordered from most to least
        important, with ``shap_importance`` and ``shap_sd``.
        ``shap_values``: SHAP values of the test trials. ``test_score``: the
        held-out score. ``model``: the fitted classifier.

    Notes
    -----
    The classifier accepts missing values, so trials with missing features
    are not dropped here. Use ``build_feature_matrix(..., dropna=True)`` for
    standard use.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> # Sixty trials from two movement styles: fast direct runs and slow,
    >>> # curved runs. Times in seconds, speeds in cm/s.
    >>> slow = np.repeat([0, 1], 30)
    >>> table = pd.DataFrame({"trial": np.arange(1, 61), "error": slow,
    ...     "rt": rng.normal(0.35 + 0.30 * slow, 0.04),
    ...     "peak_lin_vel": rng.normal(30.0 - 12.0 * slow, 2.0),
    ...     "t_peak_lin_vel": rng.normal(0.15 + 0.15 * slow, 0.02),
    ...     "dev_unc_max": rng.normal(-0.02 - 0.10 * slow, 0.02),
    ...     "head_to_chosen": rng.normal(0.8 - 0.5 * slow, 0.05)})
    >>> from erpa.extras.classification.classification import classifier_importance
    >>> X = table[["rt", "peak_lin_vel", "t_peak_lin_vel", "dev_unc_max", "head_to_chosen"]]
    >>> out = classifier_importance(X, table["error"], n_estimators=50)
    >>> out["test_score"]
    1.0
    >>> len(out["importance"])
    5
    """
    import shap
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import get_scorer

    Xv = X.to_numpy(dtype=float)
    strat = y if len(np.unique(y)) > 1 else None
    Xtr, Xte, ytr, yte = train_test_split(
        Xv, y, test_size=test_size, random_state=random_state, stratify=strat)

    clf = HistGradientBoostingClassifier(
        max_iter=n_estimators, class_weight="balanced",
        random_state=random_state)
    clf.fit(Xtr, ytr)

    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(Xte)
    sv = np.asarray(sv)
    # Handle binary and multiclass SHAP outputs across shap versions:
    # - binary (recent shap): (n_samples, n_features)
    # - binary (older shap): (2, n_samples, n_features)
    # - multiclass (recent shap): (n_samples, n_features, n_classes)
    # - multiclass (older shap): (n_classes, n_samples, n_features)
    n_samples, n_features = Xte.shape
    if sv.ndim == 2:
        abs_sv = np.abs(sv)
    elif sv.ndim == 3:
        if sv.shape[0] == n_samples and sv.shape[1] == n_features:
            if sv.shape[2] == 2:
                sv = sv[:, :, 1]
                abs_sv = np.abs(sv)
            else:
                abs_sv = np.abs(sv).mean(axis=2)
        elif sv.shape[1] == n_samples and sv.shape[2] == n_features:
            if sv.shape[0] == 2:
                sv = sv[1]
                abs_sv = np.abs(sv)
            else:
                abs_sv = np.abs(sv).mean(axis=0)
        else:
            raise ValueError(f"Unexpected SHAP array shape {sv.shape} for Xte {Xte.shape}.")
    else:
        raise ValueError(f"Unexpected SHAP array dimensionality {sv.ndim}.")

    imp = pd.DataFrame({
        "feature": list(X.columns),
        "shap_importance": abs_sv.mean(axis=0),
        "shap_sd": abs_sv.std(axis=0),
    }).sort_values("shap_importance", ascending=False).reset_index(drop=True)

    score = get_scorer(scoring)(clf, Xte, yte)
    return dict(importance=imp, shap_values=sv, test_score=float(score), model=clf)


def cross_val_score(X, y, n_estimators=200, n_splits=5,
                    scoring="balanced_accuracy", random_state=0):
    """Score a classifier on trial measures with stratified cross-validation.

    Each fold keeps the share of each label about the same. A histogram
    gradient-boosting classifier is trained on the other folds and scored
    on the held-out fold. Needs the optional ``scikit-learn`` package.

    Parameters
    ----------
    X : pandas.DataFrame
        Features, one row per trial.
    y : array_like
        The label of each trial.
    n_estimators : int, optional
        Most boosting rounds. Default is 200.
    n_splits : int, optional
        Number of folds. Default is 5.
    scoring : str, optional
        scikit-learn score. Default is ``"balanced_accuracy"``.
    random_state : int, optional
        Seed for the folds and the model. Default is 0.

    Returns
    -------
    dict
        ``scores``: one score per fold. ``mean``: their mean.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> # Sixty trials from two movement styles: fast direct runs and slow,
    >>> # curved runs. Times in seconds, speeds in cm/s.
    >>> slow = np.repeat([0, 1], 30)
    >>> table = pd.DataFrame({"trial": np.arange(1, 61), "error": slow,
    ...     "rt": rng.normal(0.35 + 0.30 * slow, 0.04),
    ...     "peak_lin_vel": rng.normal(30.0 - 12.0 * slow, 2.0),
    ...     "t_peak_lin_vel": rng.normal(0.15 + 0.15 * slow, 0.02),
    ...     "dev_unc_max": rng.normal(-0.02 - 0.10 * slow, 0.02),
    ...     "head_to_chosen": rng.normal(0.8 - 0.5 * slow, 0.05)})
    >>> from erpa.extras.classification.classification import cross_val_score
    >>> X = table[["rt", "peak_lin_vel", "t_peak_lin_vel", "dev_unc_max", "head_to_chosen"]]
    >>> out = cross_val_score(X, table["error"], n_estimators=50, n_splits=5)
    >>> len(out["scores"]), out["mean"]
    (5, 1.0)
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_score as _cvs
    from sklearn.model_selection import StratifiedKFold

    clf = HistGradientBoostingClassifier(
        max_iter=n_estimators, class_weight="balanced",
        random_state=random_state)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True,
                         random_state=random_state)
    scores = _cvs(clf, X.to_numpy(dtype=float), y, cv=cv, scoring=scoring)
    return dict(scores=scores, mean=float(np.mean(scores)))

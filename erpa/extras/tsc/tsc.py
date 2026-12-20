"""Multichannel time-series assembly and MultiRocket feature extraction.

The returned flat features can feed a downstream classifier. The fitted
transformer is also returned so held-out trials use the training transform.
"""

import numpy as np
import pandas as pd

from erpa.spatiotemporal.curves import movement_curves
from erpa.spatiotemporal.spatial import deviation_curves, arclength_signal
from erpa.util import as_meta_frame


DEFAULT_CHANNELS = ("time:lin_vel", "time:ang_vel",
                    "space:deviation", "space:speed")


def _channel(trials, ports, name, n_points, node, node_names):
    """
    Build one named time-series channel.

    Parameters
    ----------
    trials : list of dict
        ERPA trial dictionaries.
    ports : dict
        Port locations used by spatial-frame channels.
    name : str
        Channel name. Supported values are ``"time:lin_vel"``,
        ``"time:ang_vel"``, ``"space:deviation"``, and ``"space:speed"``.
    n_points : int
        Number of samples in the resampled channel.
    node : str
        Position source used by spatial-frame channels.
    node_names : sequence of str or None
        Pose-node names used when ``node`` selects a keypoint.

    Returns
    -------
    grid : numpy.ndarray
        Channel grid.
    Y : numpy.ndarray
        Channel matrix with one row per kept trial.
    meta : pandas.DataFrame
        Trial metadata for the kept channel rows.

    Raises
    ------
    ValueError
        If ``name`` is not a supported channel.
    """
    if name == "time:lin_vel":
        return movement_curves(trials, key="lin_vel", n_points=n_points)
    if name == "time:ang_vel":
        return movement_curves(trials, key="ang_vel", n_points=n_points)
    if name == "space:deviation":
        return deviation_curves(trials, ports, n_points=n_points, node=node,
                                node_names=node_names)
    if name == "space:speed":
        return arclength_signal(trials, key="lin_vel", n_points=n_points,
                                node=node, node_names=node_names)
    raise ValueError(f"unknown channel '{name}'")


def assemble_channels(trials, ports, node_names=None, n_points=30,
                      channels=DEFAULT_CHANNELS, node="centroid"):
    """Stack several per-trial curves into one array for time-series classification.

    Each channel is built on its own. ``"time:..."`` channels stretch the
    movement from center exit to choice entry to a common time base.
    ``"space:..."`` channels resample it at equal steps of distance
    traveled. A trial is kept only if every channel could be built for it.

    Parameters
    ----------
    trials : list of dict
        Trials from ``build_trials`` or ``load_session``.
    ports : dict
        Positions of ``"center"``, ``"choice_L"``, and ``"choice_R"``, in
        pixels.
    node_names : sequence of str or None, optional
        Names of the tracked points. Needed when ``node`` is not
        ``"centroid"``.
    n_points : int, optional
        Samples per channel. Default is 30.
    channels : sequence of str, optional
        Channels to build. Default is ``("time:lin_vel", "time:ang_vel",
        "space:deviation", "space:speed")``.
    node : str, optional
        Body point used for the space channels. Default is ``"centroid"``.

    Returns
    -------
    X : numpy.ndarray, shape (n_trials, n_channels, n_points)
        The stacked curves, as 32-bit floats, each in its own units.
    channel_names : list of str
        The channel names, in the order of the second axis.
    meta : pandas.DataFrame
        One row of trial information per kept trial, in the order of ``X``.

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
    >>> from erpa.extras.tsc.tsc import assemble_channels
    >>> X, names, meta = assemble_channels(trials, ports)
    >>> X.shape, X.dtype
    ((12, 4, 30), dtype('float32'))
    >>> names
    ['time:lin_vel', 'time:ang_vel', 'space:deviation', 'space:speed']
    """
    built, metas = {}, {}
    for name in channels:
        _, Y, m = _channel(trials, ports, name, n_points, node, node_names)
        m = as_meta_frame(m)
        built[name] = pd.DataFrame(Y, index=m["idx"].to_numpy())
        metas[name] = m.set_index("idx")

    common = None
    for name in channels:
        ids = set(built[name].index)
        common = ids if common is None else (common & ids)
    common = sorted(common)

    arrs = [built[name].loc[common].values for name in channels]
    X = np.stack(arrs, axis=1).astype(np.float32)
    meta = metas[channels[0]].loc[common].reset_index()
    return X, list(channels), meta


def multirocket_transform(X, n_kernels=2000, random_state=0):
    """Turn multichannel trial curves into many summary features with MultiRocket.

    MultiRocket filters each channel with a large set of random kernels and
    pools the results, from the curves and from their differences. The flat
    features can feed a linear or gradient-boosting classifier. Needs the
    optional ``aeon`` package.

    Parameters
    ----------
    X : numpy.ndarray, shape (n_trials, n_channels, n_points)
        Curves as 32-bit floats, as from ``assemble_channels``.
    n_kernels : int, optional
        Number of random kernels. Default is 2000.
    random_state : int, optional
        Seed for the kernels. Default is 0.

    Returns
    -------
    X_features : numpy.ndarray, shape (n_trials, n_features)
        The features.
    transformer : MultiRocket
        The fitted transform. Use its ``transform`` method on held-out
        trials instead of fitting again.

    Examples
    --------
    >>> import numpy as np
    >>> from erpa.extras.tsc.tsc import multirocket_transform
    >>> rng = np.random.default_rng(0)
    >>> curves = rng.normal(size=(10, 2, 30)).astype("float32")   # trials, channels, points
    >>> features, transformer = multirocket_transform(curves, n_kernels=84)
    >>> features.shape[0]
    10
    >>> transformer.transform(curves[:3]).shape[0]                # held-out trials
    3
    """
    from aeon.transformations.collection.convolution_based import MultiRocket

    mr = MultiRocket(n_kernels=n_kernels, random_state=random_state)
    mr.fit(X)
    return mr.transform(X), mr

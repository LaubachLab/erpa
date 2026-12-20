"""Decision-window pose QC for SLEAP H5 files paired with ERPA trials.

Scope
-----
This module reports on one interval only. The decision window runs from center
entry through choice entry, inclusive. Tracking quality outside that interval
is not measured and not reported. The trial window that ``build_trials`` saved
is used only to convert stored event indices back to absolute video frames.

What it does
------------
The screen reads the SLEAP ``.analysis.h5`` file directly. It never touches the
cleaned arrays that ``erpa.core.session.load_sleap_data`` returns. That is the
point. ``load_sleap_data`` calls ``_fill_missing_values`` before it calls
``_clean_pose_outliers``, so every NaN in the H5 file is replaced by a linear
ramp and the record of which frames were missing is discarded. Nothing
downstream of ``load_sleap_data`` can distinguish an observed coordinate from
an interpolated one. This module restores that distinction.

Nothing here interpolates, smooths, or edits the data. Counts are reported as
observed.

Main entry point
----------------
``flag_pose_gaps`` returns a :class:`PoseQC` named tuple with three tables.

``PoseQC.trials``
    One row per saved trial. Per-node missing-frame counts and longest gap
    runs inside the decision window.
``PoseQC.traces``
    Long-form raw coordinates for the nodes named in ``trace_nodes``, spanning
    the center frame through the choice frame. Empty when ``trace_nodes`` is
    ``None``.
``PoseQC.nodes``
    One row per node, pooled across every decision window in the session.

``decision_window_report`` collapses those tables into the headline failure
counts for a written summary.

Example
-------
A typical check of one saved session. Replace the file names with your
own. Runnable examples with synthetic data are in each function's
docstring. ::

    import joblib
    from erpa import decision_window_report, flag_pose_gaps

    saved = joblib.load("animal01_session01_ERPA.joblib")
    qc = flag_pose_gaps(
        "animal01_session01.h5",
        saved["trials"],
        required_nodes=("Leftear", "Rightear"),
        trace_nodes=("nose", "Leftear", "Rightear"),
        series=saved["series"],
    )
    print(decision_window_report(qc).to_string(index=False))
"""

import os
import warnings
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd

__all__ = ["PoseQC", "flag_pose_gaps", "decision_window_report", "trace_matrix"]


class PoseQC(NamedTuple):
    """Tracking-quality tables for the decision window of each trial.

    ``flag_pose_gaps`` returns this object. The decision window runs from
    center entry through choice entry. The tables describe the raw pose
    file, before any missing frame was filled.

    Attributes
    ----------
    trials : pandas.DataFrame
        One row per trial. Counts of missing frames, the longest gap for
        each body point, and whether the trial is kept, with the reason
        when it is not.
    traces : pandas.DataFrame
        Raw x and y positions, in pixels, of the requested body points for
        every frame from center entry through choice entry. Empty when no
        points were requested.
    nodes : pandas.DataFrame
        One row per body point, summed over every decision window in the
        session.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import h5py
    >>> import numpy as np
    >>> from erpa import flag_pose_gaps
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "R01.analysis.h5"
    >>> x = np.linspace(800.0, 900.0, 200)                    # pixels
    >>> ears = np.stack([np.c_[x, np.full(200, 342.0)], np.c_[x, np.full(200, 358.0)]])
    >>> with h5py.File(path, "w") as h5:
    ...     h5["tracks"] = ears.transpose(2, 0, 1)[None]
    ...     h5["node_names"] = [b"leftear", b"rightear"]
    >>> trials = [{"trial": 1, "window": (20, 70), "centroid": np.zeros((50, 2)),
    ...            "events": {"center_entry": 10, "choice_entry": 30}}]
    >>> source = {"extraction_config": {"loaded_h5_path": str(path)}}  # trials came from here
    >>> qc = flag_pose_gaps(path, trials, required_nodes=("leftear", "rightear"),
    ...                     series=source)
    >>> qc.trials[["trial", "decision_frames", "missing_frames", "keep"]]
       trial  decision_frames  missing_frames  keep
    0      1               21               0  True
    """

    trials: pd.DataFrame
    traces: pd.DataFrame
    nodes: pd.DataFrame


def _run_lengths(flag: np.ndarray) -> np.ndarray:
    """Return the length of every contiguous ``True`` run in a boolean array.

    Used to separate one long dropout from many isolated dropped frames. Two
    trials can have the same missing-frame count and very different data
    quality. A single six-frame hole in a ten-frame decision window is
    unrecoverable. Six scattered single frames usually are not.

    Parameters
    ----------
    flag : numpy.ndarray
        One-dimensional boolean array.

    Returns
    -------
    numpy.ndarray
        Integer run lengths. Empty when no element is ``True``.
    """
    flag = np.asarray(flag, dtype=bool)
    if flag.size == 0 or not flag.any():
        return np.empty(0, dtype=int)
    padded = np.concatenate(([False], flag, [False]))
    edges = np.diff(padded.astype(np.int8))
    return np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)


def _read_h5(
    h5_file: str,
    min_score: Optional[float],
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    """Read raw coordinates and confidences from a SLEAP analysis file.

    SLEAP writes ``tracks`` with shape ``(tracks, xy, nodes, frames)`` and
    ``point_scores`` with shape ``(tracks, nodes, frames)``. Both are
    transposed here so that time runs along the first axis, which matches the
    convention used everywhere else in ERPA.

    A point counts as observed only when both of its coordinates are finite.
    SLEAP writes NaN for both coordinates when it drops a node, so a
    half-missing point should never occur. The check covers both coordinates
    anyway, because a half-missing point would otherwise pass silently and
    then be interpolated one coordinate at a time by ``_fill_missing_values``.

    Parameters
    ----------
    h5_file : str
        Path to a SLEAP ``.analysis.h5`` file.
    min_score : float or None
        Confidence floor. Points scoring below this value count as missing.
        Pass ``None`` to accept every finite point regardless of confidence.

    Returns
    -------
    names : list of str
        Node names in file order.
    raw : numpy.ndarray
        Coordinates with shape ``(frames, nodes, 2)``. NaN marks a dropped
        point. These are the untouched file values.
    scores : numpy.ndarray
        Point confidences with shape ``(frames, nodes)``.
    present : numpy.ndarray
        Boolean array with shape ``(frames, nodes)``. ``True`` means the point
        was observed and, when ``min_score`` is set, cleared the floor.

    Raises
    ------
    ValueError
        If the file does not contain a single-track, two-dimensional pose array.
    """
    with h5py.File(h5_file, "r") as h5:
        names = [
            x.decode() if isinstance(x, bytes) else str(x) for x in h5["node_names"][:]
        ]
        tracks = h5["tracks"]
        if (
            tracks.ndim != 4
            or tracks.shape[:2] != (1, 2)
            or tracks.shape[2] != len(names)
        ):
            raise ValueError(
                f"Expected tracks shaped (1, 2, {len(names)}, frames); "
                f"found {tracks.shape}. This screen assumes one tracked animal."
            )
        # (xy, nodes, frames) -> (frames, nodes, xy)
        raw = tracks[0][:].transpose(2, 1, 0)
        if "point_scores" in h5:
            scores = h5["point_scores"][0].T.astype(float)
        else:
            scores = np.full(raw.shape[:2], np.nan)

    present = np.isfinite(raw).all(axis=2)
    if min_score is not None:
        # NaN scores fail the comparison, which is the behavior we want. A
        # point with no recorded confidence is not evidence of a detection.
        present &= np.greater_equal(
            scores, min_score, where=np.isfinite(scores), out=np.zeros_like(present)
        )
    return names, raw, scores, present


def _resolve_nodes(requested: Iterable[str], names: Sequence[str], label: str) -> List[str]:
    """Check that requested node names exist in the file and return them as a list.

    Node names are matched exactly, including case. For example, ``Leftear``
    and ``LeftEar`` name different nodes.

    Parameters
    ----------
    requested : iterable of str
        Node names supplied by the caller.
    names : sequence of str
        Node names present in the H5 file.
    label : str
        Argument name, used only in the error message.

    Returns
    -------
    list of str
        The requested names, deduplicated, order preserved.

    Raises
    ------
    ValueError
        If any requested name is absent, or if the request is empty.
    """
    ordered = list(dict.fromkeys(requested))
    if not ordered:
        raise ValueError(f"Specify at least one node in {label}.")
    missing = [n for n in ordered if n not in names]
    if missing:
        near = {n.lower(): n for n in names}
        hint = {n: near.get(n.lower()) for n in missing if n.lower() in near}
        suffix = f" Case-insensitive matches exist: {hint}." if hint else ""
        raise ValueError(
            f"Nodes in {label} absent from the H5 file: {sorted(missing)}."
            f" File holds: {list(names)}.{suffix}"
        )
    return ordered


def _decision_frames(trial: Mapping[str, Any], n_frames: int) -> Tuple[int, int]:
    """Convert one trial's stored indices into absolute center and choice frames.

    ``build_trials`` stores event indices relative to the start of the trial
    window, and stores the window itself as absolute frames. This undoes that
    offset so the decision window can be indexed back into the H5 file.

    The consistency checks matter. ``build_trials`` clips the window to the
    video with ``max(0, start)`` and ``min(n_frames, end)``, so a trial whose
    choice entry falls past the end of the video will present a choice index at
    or beyond the window end. Such a trial has no usable decision window.

    Parameters
    ----------
    trial : mapping
        One trial dictionary from ``erpa.core.session.load_session``.
    n_frames : int
        Number of frames in the H5 file.

    Returns
    -------
    tuple of int
        ``(center_frame, choice_frame)`` in absolute frames, inclusive.

    Raises
    ------
    ValueError
        If the stored indices are not integers, or if the recovered mapping is
        internally inconsistent.
    """
    values = (
        *trial["window"],
        trial["events"]["center_entry"],
        trial["events"]["choice_entry"],
    )
    if not all(
        isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in values
    ):
        raise ValueError("Saved window and event frame indices must be integers.")
    start, stop, local_center, local_choice = map(int, values)
    center = start + local_center
    choice = start + local_choice
    if not 0 <= start <= center <= choice < stop <= n_frames:
        raise ValueError(
            f"invalid frame mapping: window=({start}, {stop}), "
            f"center={center}, choice={choice}, n_frames={n_frames}"
        )
    if len(trial["centroid"]) != stop - start:
        raise ValueError(
            f"saved centroid has {len(trial['centroid'])} frames but the "
            f"window spans {stop - start}"
        )
    return center, choice


def _median_score(all_scores, column: int) -> float:
    """Median confidence for one node, or NaN when it was never scored."""
    if all_scores is None:
        return float("nan")
    values = all_scores[:, column]
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if finite.size else float("nan")


def _check_source_file(h5_file: str, series: Optional[Mapping[str, Any]]) -> None:
    """Confirm the screened file is the one the trials were built from.

    Raises when ``series`` records a different file. Warns when no ``series``
    was supplied, or when the one supplied carries no recorded path, since
    neither case can rule out a swap.
    """
    if series is None:
        warnings.warn(
            "No series supplied, so flag_pose_gaps cannot confirm that this H5 "
            "is the file the trials were built from. Pass series= to check.",
            stacklevel=3,
        )
        return
    config = series.get("extraction_config") or {}
    recorded = config.get("loaded_h5_path")
    if recorded is None:
        recorded = (series.get("port_geometry") or {}).get("loaded_h5_path")
    if recorded is None:
        warnings.warn(
            "The supplied series records no loaded_h5_path, so the screened "
            "file cannot be confirmed. Reload the session with a current "
            "version of erpa to record it.",
            stacklevel=3,
        )
        return
    if os.path.abspath(h5_file) != os.path.abspath(str(recorded)):
        raise ValueError(
            "flag_pose_gaps was given a different file from the one the trials "
            f"were built from.\n  screening: {os.path.abspath(h5_file)}\n  "
            f"trials from: {os.path.abspath(str(recorded))}\n"
            "Screen the animal H5, not the port reference."
        )


def flag_pose_gaps(
    h5_file: str,
    trials: Sequence[Mapping[str, Any]],
    required_nodes: Sequence[str] = ("Leftear", "Rightear"),
    trace_nodes: Optional[Sequence[str]] = None,
    min_score: Optional[float] = None,
    max_gap: int = 2,
    max_missing_fraction: float = 0.20,
    strict: bool = True,
    series: Optional[Mapping[str, Any]] = None,
) -> PoseQC:
    """Check tracking quality in the decision window of each trial.

    The decision window runs from center entry through choice entry. The
    check reads the raw SLEAP file, so it can tell tracked frames from
    missing ones. ``load_sleap_data`` fills missing frames, after which
    they look like real data. Nothing here fills, smooths, or edits the
    data.

    A trial is kept when the required body points meet three rules
    together. No gap is longer than ``max_gap`` frames. No more than
    ``max_missing_fraction`` of the window is missing. The center-entry and
    choice-entry frames are both tracked, because a filled event frame makes
    every event-aligned measure on that trial unreliable.

    Set the thresholds for your data. Suitable gap limits depend on movement
    speed, frame rate, and image scale. One way to calibrate them is to hide
    tracked frames and measure how well filling recovers them.

    Parameters
    ----------
    h5_file : str or path
        Path to the SLEAP ``.analysis.h5`` file that the trials came from.
    trials : list of dict
        Trials from ``load_session``, all from this file. Each needs
        ``trial``, ``window``, and ``events``.
    required_nodes : sequence of str, optional
        Body points that must be tracked for a trial to be kept.
        Default is ``("Leftear", "Rightear")``.
    trace_nodes : sequence of str or None, optional
        Body points whose raw positions are returned in ``traces``. None
        skips the traces. Default is None.
    min_score : float or None, optional
        Lowest SLEAP confidence score that counts as tracked. None counts
        any position as tracked. Default is None.
    max_gap : int, optional
        Longest run of missing frames allowed in a kept trial, in video
        frames. Default is 2.
    max_missing_fraction : float, optional
        Largest fraction of the decision window allowed to be missing, from
        0 to 1. Default is 0.20.
    strict : bool, optional
        When True, a trial whose stored frame numbers do not fit the file
        stops the check with an error. When False, that trial is marked with
        ``mapping_ok`` False and the check goes on. Default is True.
    series : dict or None, optional
        Whole-session signals from ``load_session``. When given, the check
        confirms that ``h5_file`` is the file the trials came from. Pass it
        whenever you have it. Default is None.

    Returns
    -------
    PoseQC
        Three tables: ``trials``, ``traces``, and ``nodes``.

    Raises
    ------
    ValueError
        If the file contains more than one track, if a named point is missing,
        if ``trials`` is empty or has repeated trial numbers, or if a stored
        frame mapping does not fit while ``strict`` is True.

    Examples
    --------
    Two trials from a 200-frame file. The left ear is lost for 4 frames in
    the second trial, so that trial fails the gap rule.

    >>> import pathlib, tempfile
    >>> import h5py
    >>> import numpy as np
    >>> from erpa import flag_pose_gaps
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "R01.analysis.h5"
    >>> x = np.linspace(800.0, 900.0, 200)                    # pixels
    >>> ears = np.stack([np.c_[x, np.full(200, 342.0)], np.c_[x, np.full(200, 358.0)]])
    >>> ears[0, 115:119] = np.nan                             # left ear, frames 115-118
    >>> with h5py.File(path, "w") as h5:
    ...     h5["tracks"] = ears.transpose(2, 0, 1)[None]      # (track, xy, point, frame)
    ...     h5["node_names"] = [b"leftear", b"rightear"]
    >>> trials = [{"trial": t, "window": (start, start + 50),
    ...            "centroid": np.zeros((50, 2)),          # one row per window frame
    ...            "events": {"center_entry": 10, "choice_entry": 30}}
    ...           for t, start in ((1, 20), (2, 100))]
    >>> source = {"extraction_config": {"loaded_h5_path": str(path)}}  # trials came from here
    >>> qc = flag_pose_gaps(path, trials, required_nodes=("leftear", "rightear"),
    ...                     series=source)
    >>> qc.trials[["trial", "missing_frames", "max_gap", "fail_reason", "keep"]]
       trial  missing_frames  max_gap   fail_reason   keep
    0      1               0        0                 True
    1      2               4        4  gap_too_long  False
    """
    if not trials:
        raise ValueError("No saved trials supplied.")
    _check_source_file(h5_file, series)
    if max_gap < 0:
        raise ValueError("max_gap must be zero or positive.")
    if not 0.0 <= max_missing_fraction <= 1.0:
        raise ValueError("max_missing_fraction must lie between 0 and 1.")

    # Steps 1 and 2. Read the file and build the presence mask.
    names, raw, scores, present = _read_h5(h5_file, min_score)
    n_frames = raw.shape[0]

    required = _resolve_nodes(required_nodes, names, "required_nodes")
    traced = _resolve_nodes(trace_nodes, names, "trace_nodes") if trace_nodes else []
    col = {name: names.index(name) for name in set(required) | set(traced)}
    required_idx = [col[n] for n in required]

    # Frames where no required node was observed. The animal was not tracked at
    # all, so no per-node repair can recover these.
    blackout = ~present[:, required_idx].any(axis=1)

    trial_rows: List[Dict[str, Any]] = []
    trace_rows: List[Dict[str, Any]] = []
    # Gap runs pooled across trials, per node, for the session summary.
    pooled: Dict[str, List[np.ndarray]] = {n: [] for n in names}
    pooled_missing: Dict[str, int] = {n: 0 for n in names}
    pooled_scores: List[np.ndarray] = []
    pooled_frames = 0

    for trial in trials:
        trial_id = trial.get("trial")

        # Step 3. Recover the decision window in absolute frames.
        try:
            center, choice = _decision_frames(trial, n_frames)
        except (ValueError, KeyError, TypeError) as err:
            if strict:
                raise ValueError(f"Trial {trial_id}: {err}") from None
            trial_rows.append(
                {
                    "trial": trial_id,
                    "mapping_ok": False,
                    "keep": False,
                    "fail_reason": "bad_frame_mapping",
                }
            )
            continue

        decision = slice(center, choice + 1)
        n_win = choice - center + 1
        pooled_frames += n_win
        pooled_scores.append(scores[decision])

        row: Dict[str, Any] = {
            "trial": trial_id,
            "mapping_ok": True,
            "center_frame": center,
            "choice_frame": choice,
            "decision_frames": n_win,
            "blackout_frames": int(blackout[decision].sum()),
        }

        # Step 4. Per-node accounting inside the decision window. Reporting one
        # column per node shows which node drives an exclusion. Collapsing the
        # required nodes into a single boolean hides that, and in these
        # sessions the answer is usually the nose.
        for name in names:
            gone = ~present[decision, names.index(name)]
            runs = _run_lengths(gone)
            pooled[name].append(runs)
            pooled_missing[name] += int(gone.sum())
            if name in required:
                row[f"missing_{name}"] = int(gone.sum())
                row[f"max_gap_{name}"] = int(runs.max()) if runs.size else 0

        joint = ~present[decision, :][:, required_idx].all(axis=1)
        runs_joint = _run_lengths(joint)
        row["missing_frames"] = int(joint.sum())
        row["missing_fraction"] = float(joint.mean())
        row["max_gap"] = int(runs_joint.max()) if runs_joint.size else 0
        row["center_frame_observed"] = bool(not joint[0])
        row["choice_frame_observed"] = bool(not joint[-1])

        # Step 5. Keep rule, with every failing criterion recorded.
        reasons = []
        if not (row["center_frame_observed"] and row["choice_frame_observed"]):
            reasons.append("anchor_frame_missing")
        if row["max_gap"] > max_gap:
            reasons.append("gap_too_long")
        if row["missing_fraction"] > max_missing_fraction:
            reasons.append("too_much_missing")
        row["keep"] = not reasons
        row["fail_reason"] = ";".join(reasons) if reasons else ""
        trial_rows.append(row)

        # Step 6. Raw coordinates across the decision window.
        for name in traced:
            j = col[name]
            for frame in range(center, choice + 1):
                trace_rows.append(
                    {
                        "trial": trial_id,
                        "node": name,
                        "frame": int(frame),
                        "frames_from_center": int(frame - center),
                        "frames_to_choice": int(frame - choice),
                        "x": float(raw[frame, j, 0]),
                        "y": float(raw[frame, j, 1]),
                        "score": float(scores[frame, j]),
                        "present": bool(present[frame, j]),
                    }
                )

    qc = pd.DataFrame(trial_rows)
    if qc["trial"].isna().any() or qc["trial"].duplicated().any():
        raise ValueError("Use unique, nonmissing trial IDs from ONE session.")

    # Per-node summary, pooled over decision windows only. Gap runs are pooled
    # per trial rather than over a concatenated mask, so a gap at the end of one
    # trial never merges with a gap at the start of the next.
    all_scores = np.concatenate(pooled_scores, axis=0) if pooled_scores else None
    node_rows = []
    for i, name in enumerate(names):
        runs = np.concatenate(pooled[name]) if pooled[name] else np.empty(0, dtype=int)
        gone = pooled_missing[name]
        node_rows.append(
            {
                "node": name,
                "required": name in required,
                "decision_frames": pooled_frames,
                "missing_frames": gone,
                "pct_missing": float(100.0 * gone / pooled_frames) if pooled_frames else np.nan,
                "n_gaps": int(runs.size),
                "median_gap": float(np.median(runs)) if runs.size else 0.0,
                "max_gap": int(runs.max()) if runs.size else 0,
                "pct_gaps_over_2f": float(100.0 * (runs > 2).mean()) if runs.size else 0.0,
                # A node with no scored frame in any decision window has no
                # median. nanmedian would warn and return NaN; report NaN
                # directly instead of emitting a warning per node.
                "median_score": _median_score(all_scores, i),
            }
        )
    node_summary = pd.DataFrame(node_rows)

    traces = (
        pd.DataFrame(trace_rows)
        if trace_rows
        else pd.DataFrame(
            columns=["trial", "node", "frame", "frames_from_center",
                     "frames_to_choice", "x", "y", "score", "present"]
        )
    )

    for frame in (qc, traces, node_summary):
        frame.attrs["h5_file"] = str(h5_file)
        frame.attrs["window"] = "center_entry through choice_entry, inclusive"
        frame.attrs["required_nodes"] = tuple(required)
        frame.attrs["trace_nodes"] = tuple(traced)
        frame.attrs["min_score"] = min_score
        frame.attrs["max_gap"] = int(max_gap)
        frame.attrs["max_missing_fraction"] = float(max_missing_fraction)

    return PoseQC(trials=qc, traces=traces, nodes=node_summary)


def decision_window_report(qc: PoseQC) -> pd.DataFrame:
    """Summarize a tracking-quality check in a short table of counts.

    Parameters
    ----------
    qc : PoseQC
        Result of ``flag_pose_gaps``.

    Returns
    -------
    pandas.DataFrame
        Two columns, ``measure`` and ``value``. Rows give the number of
        trials checked, the median window length in frames, and how many
        trials were fully tracked, had a gap, or were kept. Ready to print or
        paste into a methods section.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import h5py
    >>> import numpy as np
    >>> from erpa import decision_window_report, flag_pose_gaps
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "R01.analysis.h5"
    >>> x = np.linspace(800.0, 900.0, 200)
    >>> ears = np.stack([np.c_[x, np.full(200, 342.0)], np.c_[x, np.full(200, 358.0)]])
    >>> ears[0, 115:119] = np.nan
    >>> with h5py.File(path, "w") as h5:
    ...     h5["tracks"] = ears.transpose(2, 0, 1)[None]
    ...     h5["node_names"] = [b"leftear", b"rightear"]
    >>> trials = [{"trial": t, "window": (start, start + 50),
    ...            "centroid": np.zeros((50, 2)),          # one row per window frame
    ...            "events": {"center_entry": 10, "choice_entry": 30}}
    ...           for t, start in ((1, 20), (2, 100))]
    >>> source = {"extraction_config": {"loaded_h5_path": str(path)}}  # trials came from here
    >>> qc = flag_pose_gaps(path, trials, required_nodes=("leftear", "rightear"),
    ...                     series=source)
    >>> report = decision_window_report(qc)
    >>> print(report.iloc[[0, 1, 9]].to_string(index=False))
                                  measure          value
                          trials screened              2
    decision window length, median frames             21
                              trials kept 1 of 2 (50.0%)
    """
    t = qc.trials
    n = len(t)
    ok = t.get("mapping_ok", pd.Series(True, index=t.index)).fillna(False).astype(bool)
    scored = t.loc[ok].reindex(columns=list(dict.fromkeys([
        *t.columns, "decision_frames", "missing_frames", "blackout_frames",
    ])))
    reasons = scored["fail_reason"].fillna("")

    def pct(k: int) -> str:
        return f"{k} of {n} ({100.0 * k / n if n else 0.0:.1f}%)"

    rows = [
        ("trials screened", str(n)),
        ("decision window length, median frames",
         f"{scored['decision_frames'].median():.0f}"),
        ("trials with a usable frame mapping", pct(int(ok.sum()))),
        ("trials fully observed, no interpolation",
         pct(int((scored["missing_frames"] == 0).sum()))),
        ("trials with any missing frame",
         pct(int((scored["missing_frames"] > 0).sum()))),
        ("trials with a frame where nothing was tracked",
         pct(int((scored["blackout_frames"] > 0).sum()))),
        ("trials failing: anchor frame missing",
         pct(int(reasons.str.contains("anchor_frame_missing").sum()))),
        ("trials failing: gap too long",
         pct(int(reasons.str.contains("gap_too_long").sum()))),
        ("trials failing: too much missing",
         pct(int(reasons.str.contains("too_much_missing").sum()))),
        ("trials kept", pct(int(scored["keep"].sum()))),
    ]
    return pd.DataFrame(rows, columns=["measure", "value"])


def trace_matrix(traces: pd.DataFrame, node: str, value: str = "x") -> pd.DataFrame:
    """Arrange one body point's raw positions as a trial-by-frame table.

    Use this to plot the raw tracking of every trial on one time axis.

    Parameters
    ----------
    traces : pandas.DataFrame
        The ``traces`` table of a ``PoseQC`` result.
    node : str
        Name of the body point.
    value : str, optional
        What to put in each cell. ``"x"`` or ``"y"`` for position in pixels,
        ``"score"`` for the SLEAP confidence score, or ``"present"`` for
        whether the point was tracked. Default is ``"x"``.

    Returns
    -------
    pandas.DataFrame
        One row per trial and one column per frame after center entry.
        Cells are NaN where a trial's decision window is shorter.

    Examples
    --------
    >>> import pathlib, tempfile
    >>> import h5py
    >>> import numpy as np
    >>> from erpa import flag_pose_gaps, trace_matrix
    >>> path = pathlib.Path(tempfile.mkdtemp()) / "R01.analysis.h5"
    >>> x = 800.0 + 2.0 * np.arange(200)                      # pixels
    >>> ears = np.stack([np.c_[x, np.full(200, 342.0)], np.c_[x, np.full(200, 358.0)]])
    >>> ears[0, 112] = np.nan
    >>> with h5py.File(path, "w") as h5:
    ...     h5["tracks"] = ears.transpose(2, 0, 1)[None]
    ...     h5["node_names"] = [b"leftear", b"rightear"]
    >>> trials = [{"trial": t, "window": (start, start + 50),
    ...            "centroid": np.zeros((50, 2)),          # one row per window frame
    ...            "events": {"center_entry": 10, "choice_entry": 30}}
    ...           for t, start in ((1, 20), (2, 100))]
    >>> source = {"extraction_config": {"loaded_h5_path": str(path)}}  # trials came from here
    >>> qc = flag_pose_gaps(path, trials, required_nodes=("leftear", "rightear"),
    ...                     trace_nodes=("leftear",), series=source)
    >>> matrix = trace_matrix(qc.traces, "leftear")      # x position, pixels
    >>> matrix.shape                                      # trials by frames
    (2, 21)
    >>> matrix.loc[2, :3].tolist()                        # frame 2 was not tracked
    [1020.0, 1022.0, nan, 1026.0]
    """
    sub = traces.loc[traces["node"] == node]
    if sub.empty:
        raise ValueError(f"No traces stored for node '{node}'.")
    return sub.pivot(index="trial", columns="frames_from_center", values=value)

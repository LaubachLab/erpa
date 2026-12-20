"""Rate drift between behavior timestamps and video frames.

Behavior events come from one clock, usually MedPC, and the video from another,
the camera. Both nominally agree, but a rate difference of 100 ppm moves an
event by 0.36 s, about nine frames at 25 fps, after one hour. ``frame0_time``
fixes the offset at the first trial. It cannot fix a rate.

:func:`estimate_clock_drift` estimates the rate from the data. The idea is
simple. When behavior time is mapped to the right video frame, the animal is at
its usual distance from the port at the moment of a nose poke. When the mapping
is wrong, the animal is somewhere else, and the median distance to the port is
larger. The function scans a start offset and a drift rate and keeps the pair
that minimizes the median distance at center entry and at choice entry.

What the method assumes
-----------------------
1. The ports are measured. The distance criterion needs fixed port positions
   that do not come from the animal's own trajectory.
2. The approach geometry is stable across the session, so the animal's distance
   from the port at a poke does not itself change with time in session.
3. The error is a constant rate, so lag grows linearly with session time.
4. A single linear clock mapping is adequate. Arbitrary variable-frame-rate
   video needs frame timestamps or a separate synchronization model.

The package checks these assumptions as far as the data allow. Center-entry and
choice-entry events are fitted separately and must agree. The lag is also
measured in blocks of trials, and it must fall on a line. The result carries
flags for anything that does not hold. No amount of agreement inside the data
replaces checking the estimate against the video.

The estimate is applied with ``load_session(..., drift_ppm=...)`` or
``build_trials(..., drift_ppm=...)``. Both use the same mapping, written out
below, where ``sync_time_s`` is the behavior-clock time that ``frame0_time``
refers to and ``b`` is the drift.

    video_time = (behavior_time - sync_time_s) * (1 + b * 1e-6) + frame0_time
    frame      = floor(video_time * framerate)
"""
from __future__ import annotations


from dataclasses import dataclass, field
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from erpa import _validate as check

__all__ = ["ClockDriftEstimate", "estimate_clock_drift", "estimate_frame_rate"]

PORT_KEYS = ("center", "choice_L", "choice_R")

# Search grids. The coarse grid finds the basin. The fine grid refines inside it.
_COARSE_OFFSET_STEP_S = 0.04
_COARSE_DRIFT_STEP_PPM = 10.0
_FINE_OFFSET_HALF_S = 0.06
_FINE_OFFSET_STEP_S = 0.005
_FINE_DRIFT_HALF_PPM = 20.0
_FINE_DRIFT_STEP_PPM = 2.0

# The bootstrap re-optimizes on a local grid around the point estimate.
_BOOT_OFFSET_HALF_S = 0.05
_BOOT_OFFSET_STEP_S = 0.01
_BOOT_DRIFT_HALF_PPM = 60.0
_BOOT_DRIFT_STEP_PPM = 2.0

# Thresholds for the flags.
_AGREEMENT_PPM = 30.0          # center-only and choice-only drift may differ by this much
_LINEARITY_MIN_DRIFT_PPM = 40.0  # below this the block fit is too noisy to test linearity
_LINEARITY_MIN_R2 = 0.8
_FEW_TRIALS = 100
_MEDIAN_GAP_FRACTION = 1.0 / 3.0  # point estimate versus bootstrap median, as a share of the 95% interval


@dataclass(frozen=True, eq=False)
class ClockDriftEstimate:
    """Result of a check for rate drift between the behavior and video clocks.

    ``estimate_clock_drift`` and ``estimate_frame_rate`` return this
    object. Print it for a plain-language report. Use ``as_dict`` to build
    a table with one row per session.

    Attributes
    ----------
    drift_ppm : float
        Rate difference between the clocks, in parts per million. A
        positive value means each event appears later in the video than the
        nominal frame rate predicts. Pass this value to ``load_session``.
    offset_s : float
        Best lag at the first trial, in seconds. Use it to check
        ``frame0_time``. Do not apply it. It also absorbs any steady delay
        between a nose poke and the animal's closest approach.
    drift_ppm_ci : tuple of float or None
        Bootstrap 95% interval for ``drift_ppm``, in parts per million.
        None when no bootstrap was run.
    drift_ppm_boot_median : float or None
        Median of the bootstrap estimates, in parts per million.
    drift_ppm_center, drift_ppm_choice : float
        Drift fitted from center entries alone and from choice entries
        alone, in parts per million. NaN when that event was not available.
    applied_drift_ppm : float
        Drift already used to build this session's trials, in parts per
        million. Zero for a normal load.
    residual_drift_ppm : float
        ``drift_ppm`` minus ``applied_drift_ppm``, in parts per million.
    cost_px : float
        Median distance from the animal to the port at the events under the
        fitted clock mapping, in pixels.
    cost_nominal_px : float
        The same distance with no offset and no drift, in pixels.
    n_trials : int
        Number of trials in the behavior table.
    n_center_events, n_choice_events : int
        Number of center entries and choice entries used in the fit.
    n_center_excluded, n_choice_excluded : int
        Number of events left out because the timing was invalid, the event
        fell outside the video, or the pose was incomplete.
    effective_framerate : float
        Video frames per behavior-clock second, equal to
        ``framerate * (1 + drift_ppm / 1e6)``. This rate aligns the two
        clocks. It is not an independent measure of the camera's speed.
    effective_framerate_ci : tuple of float or None
        Bootstrap 95% interval for ``effective_framerate``.
    drift_frames : float
        Total drift from the first trial to the last, in video frames.
    ci_excludes_zero : bool or None
        True when the bootstrap interval excludes zero. None without a
        bootstrap.
    span_s : float
        Time from the first trial to the last, in seconds.
    framerate : float
        Nominal video frame rate, in Hz.
    frame0_time, sync_time_s : float
        Video time and matching behavior time used for alignment, in
        seconds.
    block_time_s, block_lag_s : numpy.ndarray
        For each block of consecutive trials, the time since the first trial,
        and the best lag, in seconds.
    block_slope_ppm : float
        Slope of a straight line through the block lags, in parts per
        million.
    block_r2 : float
        R squared of that straight line, from 0 to 1.
    flags : tuple of str
        Plain-language warnings. Empty when every check passed.
    provenance : dict
        Inputs and settings of the estimate.

    Examples
    --------
    Sixty trials in which the video clock runs 150 parts per million slow,
    so later events appear later in the video. The animal pokes the center
    port and runs to the chosen port.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa import estimate_clock_drift
    >>> behavior = pd.DataFrame({"time": 10.0 + 30.0 * np.arange(60),
    ...     "sampling": 0.0, "rt": 0.6, "choice": np.arange(60) % 2})
    >>> ports = {"center": (840.0, 350.0), "choice_L": (900.0, 180.0),
    ...          "choice_R": (900.0, 520.0)}                   # pixels
    >>> def video_frame(t):                                    # true clock mapping
    ...     return ((t - 10.0) * (1 + 150e-6) + 4.0) * 25.0
    >>> keys, xy = [0.0], [(700.0, 350.0)]
    >>> for row in behavior.itertuples():
    ...     side = ports["choice_R"] if row.choice else ports["choice_L"]
    ...     for t, p in ((row.time - 1.0, (700.0, 350.0)), (row.time, ports["center"]),
    ...                  (row.time + row.rt, side), (row.time + 3.0, (700.0, 350.0))):
    ...         keys.append(video_frame(t))
    ...         xy.append(p)
    >>> frames = np.arange(int(keys[-1]) + 100)
    >>> xy = np.array(xy)
    >>> series = {"framerate": 25.0, "centroid": np.c_[
    ...     np.interp(frames, keys, xy[:, 0]), np.interp(frames, keys, xy[:, 1])]}
    >>> result = estimate_clock_drift(behavior, series, ports, frame0_time=4.0,
    ...                               sync_time_s=10.0, n_boot=0)
    >>> result.drift_ppm                       # parts per million; true value 150
    152.0
    >>> round(result.effective_framerate, 4)  # video frames per behavior second
    25.0038
    >>> round(result.drift_frames, 1)         # frames of drift over the session
    6.7
    """

    drift_ppm: float
    offset_s: float
    drift_ppm_ci: Optional[Tuple[float, float]]
    drift_ppm_boot_median: Optional[float]
    drift_ppm_center: float
    drift_ppm_choice: float
    applied_drift_ppm: float
    cost_px: float
    cost_nominal_px: float
    n_trials: int
    span_s: float
    framerate: float
    frame0_time: float
    sync_time_s: float
    block_time_s: np.ndarray
    block_lag_s: np.ndarray
    block_slope_ppm: float
    block_r2: float
    flags: Tuple[str, ...]
    n_center_events: int = 0
    n_choice_events: int = 0
    n_center_excluded: int = 0
    n_choice_excluded: int = 0
    provenance: Dict[str, Any] = field(default_factory=dict)

    @property
    def effective_framerate(self) -> float:
        """Video frames per behavior-clock second, in Hz.

        Equal to ``framerate * (1 + drift_ppm / 1e6)``. This rate aligns the
        two clocks. It is not a measurement of the camera's own speed. Keep the
        nominal frame rate in ``RigConfig`` and pass ``drift_ppm`` to
        ``load_session`` instead.
        """
        return self.framerate * (1.0 + self.drift_ppm * 1e-6)

    @property
    def effective_framerate_ci(self) -> Optional[Tuple[float, float]]:
        """Bootstrap 95% interval for ``effective_framerate``, in Hz.

        None when the estimate was run without a bootstrap.
        """
        if self.drift_ppm_ci is None:
            return None
        return tuple(self.framerate * (1.0 + value * 1e-6)
                     for value in self.drift_ppm_ci)

    @property
    def residual_drift_ppm(self) -> float:
        """Drift that remains after the correction already applied, in parts per million.

        Equal to ``drift_ppm - applied_drift_ppm``. A value near zero means the
        applied correction is adequate.
        """
        return self.drift_ppm - self.applied_drift_ppm

    @property
    def drift_frames(self) -> float:
        """Total drift from the first trial to the last, in video frames.

        Equal to ``drift_ppm / 1e6 * span_s * framerate``. A value below about
        one frame rarely matters for event-aligned measures.
        """
        return self.drift_ppm * 1e-6 * self.span_s * self.framerate

    @property
    def ci_excludes_zero(self) -> Optional[bool]:
        """Whether the bootstrap 95% interval for ``drift_ppm`` excludes zero.

        True or False after a bootstrap. None when no bootstrap was run.
        """
        if self.drift_ppm_ci is None:
            return None
        lo, hi = self.drift_ppm_ci
        return bool(lo > 0 or hi < 0)

    def as_dict(self) -> Dict[str, Any]:
        """Return the numerical results as one flat record.

        Use this to build a table with one row per session.

        Returns
        -------
        dict
            Drift values in parts per million, frame rates in Hz, lags and
            spans in seconds, distances in pixels, counts of events, and
            ``n_flags``, the number of warnings. Missing interval limits are
            NaN.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from erpa import estimate_clock_drift
        >>> behavior = pd.DataFrame({"time": 10.0 + 30.0 * np.arange(60),
        ...     "sampling": 0.0, "rt": 0.6, "choice": np.arange(60) % 2})
        >>> ports = {"center": (840.0, 350.0), "choice_L": (900.0, 180.0),
        ...          "choice_R": (900.0, 520.0)}
        >>> keys, xy = [0.0], [(700.0, 350.0)]
        >>> for row in behavior.itertuples():
        ...     side = ports["choice_R"] if row.choice else ports["choice_L"]
        ...     for t, p in ((row.time - 1.0, (700.0, 350.0)), (row.time, ports["center"]),
        ...                  (row.time + row.rt, side), (row.time + 3.0, (700.0, 350.0))):
        ...         keys.append(((t - 10.0) * (1 + 150e-6) + 4.0) * 25.0)   # 150 ppm drift
        ...         xy.append(p)
        >>> frames = np.arange(int(keys[-1]) + 100)
        >>> xy = np.array(xy)
        >>> series = {"framerate": 25.0, "centroid": np.c_[
        ...     np.interp(frames, keys, xy[:, 0]), np.interp(frames, keys, xy[:, 1])]}
        >>> result = estimate_clock_drift(behavior, series, ports, frame0_time=4.0,
        ...                               sync_time_s=10.0, n_boot=0)
        >>> row = result.as_dict()
        >>> row["drift_ppm"], row["n_center_events"], row["n_choice_events"]
        (152.0, 60, 60)
        >>> table = pd.DataFrame([row])            # one row per session
        >>> table.shape[0]
        1
        """
        lo, hi = self.drift_ppm_ci if self.drift_ppm_ci is not None else (np.nan, np.nan)
        fps_lo, fps_hi = self.effective_framerate_ci or (np.nan, np.nan)
        return {
            "drift_ppm": self.drift_ppm,
            "drift_ppm_ci_low": lo,
            "drift_ppm_ci_high": hi,
            "drift_ppm_boot_median": (
                np.nan if self.drift_ppm_boot_median is None else self.drift_ppm_boot_median
            ),
            "offset_s": self.offset_s,
            "drift_ppm_center": self.drift_ppm_center,
            "drift_ppm_choice": self.drift_ppm_choice,
            "applied_drift_ppm": self.applied_drift_ppm,
            "residual_drift_ppm": self.residual_drift_ppm,
            "drift_frames": self.drift_frames,
            "framerate": self.framerate,
            "effective_framerate": self.effective_framerate,
            "effective_framerate_ci_low": fps_lo,
            "effective_framerate_ci_high": fps_hi,
            "cost_nominal_px": self.cost_nominal_px,
            "cost_px": self.cost_px,
            "block_slope_ppm": self.block_slope_ppm,
            "block_r2": self.block_r2,
            "n_trials": self.n_trials,
            "n_center_events": self.n_center_events,
            "n_choice_events": self.n_choice_events,
            "n_center_excluded": self.n_center_excluded,
            "n_choice_excluded": self.n_choice_excluded,
            "span_s": self.span_s,
            "n_flags": len(self.flags),
        }

    def summary(self) -> str:
        """Return a plain-language report of the estimate.

        The report gives the drift, its interval, the start offset, the
        distance from the animal to the port before and after the fit, the
        separate center and choice fits, the block check, and any warnings.
        ``print(result)`` shows the same text.

        Returns
        -------
        str
            Several lines of text.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from erpa import estimate_clock_drift
        >>> behavior = pd.DataFrame({"time": 10.0 + 30.0 * np.arange(60),
        ...     "sampling": 0.0, "rt": 0.6, "choice": np.arange(60) % 2})
        >>> ports = {"center": (840.0, 350.0), "choice_L": (900.0, 180.0),
        ...          "choice_R": (900.0, 520.0)}
        >>> keys, xy = [0.0], [(700.0, 350.0)]
        >>> for row in behavior.itertuples():
        ...     side = ports["choice_R"] if row.choice else ports["choice_L"]
        ...     for t, p in ((row.time - 1.0, (700.0, 350.0)), (row.time, ports["center"]),
        ...                  (row.time + row.rt, side), (row.time + 3.0, (700.0, 350.0))):
        ...         keys.append((t - 6.0) * 25.0)
        ...         xy.append(p)
        >>> frames = np.arange(int(keys[-1]) + 100)
        >>> xy = np.array(xy)
        >>> series = {"framerate": 25.0, "centroid": np.c_[
        ...     np.interp(frames, keys, xy[:, 0]), np.interp(frames, keys, xy[:, 1])]}
        >>> result = estimate_clock_drift(behavior, series, ports, frame0_time=4.0,
        ...                               sync_time_s=10.0, n_boot=0)
        >>> print(result.summary().splitlines()[0])
        Clock drift estimate: 60 trials, span 1770 s, 25 nominal fps
        """
        if self.drift_ppm_ci is None:
            ci = "no bootstrap"
        else:
            ci = f"95% CI [{self.drift_ppm_ci[0]:+.0f}, {self.drift_ppm_ci[1]:+.0f}]"
        lines = [
            f"Clock drift estimate: {self.n_trials} trials, span {self.span_s:.0f} s, "
            f"{self.framerate:g} nominal fps",
            f"  alignment rate {self.effective_framerate:.9g} video frames per behavior-clock second",
            f"  drift          {self.drift_ppm:+.0f} ppm, {ci}, "
            f"{self.drift_frames:+.1f} frames over the session",
            f"  start offset   {self.offset_s:+.3f} s against frame0_time = {self.frame0_time:g} s",
            f"  already applied {self.applied_drift_ppm:+.0f} ppm, "
            f"residual {self.residual_drift_ppm:+.0f} ppm",
            f"  median distance to port at the events: {self.cost_nominal_px:.1f} px nominal, "
            f"{self.cost_px:.1f} px fitted",
            f"  center events alone {self.drift_ppm_center:+.0f} ppm, "
            f"choice events alone {self.drift_ppm_choice:+.0f} ppm",
            f"  block fit      slope {self.block_slope_ppm:+.0f} ppm, R2 {self.block_r2:.3f}",
            f"  eligible events center {self.n_center_events}, choice {self.n_choice_events}; "
            f"excluded {self.n_center_excluded} center, {self.n_choice_excluded} choice",
        ]
        if self.flags:
            lines.append("  flags:")
            lines.extend(f"    - {flag}" for flag in self.flags)
        else:
            lines.append("  flags: none")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        ci = "None" if self.drift_ppm_ci is None else (
            f"({self.drift_ppm_ci[0]:+.0f}, {self.drift_ppm_ci[1]:+.0f})"
        )
        return (
            f"ClockDriftEstimate(drift_ppm={self.drift_ppm:+.0f}, ci={ci}, "
            f"offset_s={self.offset_s:+.3f}, flags={len(self.flags)})"
        )


# --------------------------------------------------------------------------
# The cost surface
# --------------------------------------------------------------------------

def _median(x: np.ndarray) -> np.ndarray:
    """Median over the last axis, ignoring NaN only when some are present.

    ``np.median`` is much faster than ``np.nanmedian`` and the data usually
    contain no NaN, so the fast path is the common one.
    """
    if np.isnan(x).any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            return np.nanmedian(x, axis=-1)
    return np.median(x, axis=-1)


def _combine(parts: Sequence[np.ndarray]) -> np.ndarray:
    """Average per-event-kind costs. A cell with any NaN part stays NaN."""
    stack = np.stack(parts)
    return np.where(np.isnan(stack).any(axis=0), np.nan, stack.mean(axis=0))


class _Problem:
    """Event times, target ports, and pose, arranged for the cost function.

    Parameters
    ----------
    centroid : numpy.ndarray
        Session centroid, shape ``(n_frames, 2)``.
    fps, t0, f0 : float
        Frame rate, first-trial behavior time, and video time of the first trial.
    events : dict
        Maps ``"center"`` and ``"choice"`` to a dict with ``trial`` (row numbers
        of the trials that have this event), ``t`` (behavior times, seconds) and
        ``xy`` (target port coordinates). Only valid events are included.
    n_trials : int
        Number of rows in the behavior table.
    """

    def __init__(self, centroid, fps, t0, f0, events, n_trials):
        self.centroid = centroid
        self.fps = fps
        self.t0 = t0
        self.f0 = f0
        self.events = events
        self.n_trials = n_trials
        # position[kind][row] is the column of that trial in the kind's arrays, or -1.
        self.position = {}
        for kind, ev in events.items():
            pos = np.full(n_trials, -1, dtype=np.int64)
            pos[ev["row"]] = np.arange(len(ev["row"]))
            self.position[kind] = pos

    def distances(self, kind: str, offset_s, drift_ppm) -> np.ndarray:
        """Centroid-to-port distance at the mapped event frames.

        Returns an array of shape ``(len(offset_s), len(drift_ppm), n_events)``.
        An event that maps outside the video gets NaN.

        The mapping is the one ``build_trials`` uses, plus a start offset ``a``:
        ``frame = floor(((t - t0) * (1 + b * 1e-6) + f0 + a) * fps)``.
        """
        ev = self.events[kind]
        t, xy = ev["t"], ev["xy"]
        n_frames = len(self.centroid)
        scale = 1.0 + np.asarray(drift_ppm, dtype=float)[:, None] * 1e-6
        out = np.empty((len(offset_s), len(drift_ppm), len(t)))
        for i, a in enumerate(offset_s):
            frame = np.floor(((t[None, :] - self.t0) * scale + self.f0 + a) * self.fps)
            inside = np.isfinite(frame) & (frame >= 0) & (frame < n_frames)
            index = np.where(inside, frame, 0).astype(np.int64)
            dist = np.linalg.norm(self.centroid[index] - xy[None, :, :], axis=-1)
            out[i] = np.where(inside, dist, np.nan)
        return out

    def cost(self, kinds: Sequence[str], offset_s, drift_ppm) -> np.ndarray:
        """Median distance over trials, averaged over the event kinds.

        Returns an array of shape ``(len(offset_s), len(drift_ppm))``.
        """
        return _combine([_median(self.distances(k, offset_s, drift_ppm)) for k in kinds])


def _grid_minimum(cost: np.ndarray, offset_s, drift_ppm):
    """Location and value of the smallest finite cost on a grid."""
    if not np.isfinite(cost).any():
        raise ValueError(
            "No event maps inside the video for any candidate offset and drift. "
            "Check frame0_time and the behavior times."
        )
    i, j = np.unravel_index(np.argmin(np.where(np.isfinite(cost), cost, np.inf)), cost.shape)
    return float(offset_s[i]), float(drift_ppm[j]), float(cost[i, j]), (int(i), int(j))


class _UnidentifiableDriftError(ValueError):
    pass


def _bounded_grid(values, bound):
    """Restrict an existing search grid to its declared closed domain."""
    return np.unique(np.clip(values, -bound, bound))


def _fit(problem: _Problem, kinds: Sequence[str], max_offset_s: float, max_drift_ppm: float):
    """Two-stage grid search for the offset and drift with the lowest cost.

    Returns ``(offset_s, drift_ppm, cost_px, at_edge)``. ``at_edge`` is True
    when the coarse optimum sits on the border of the search range.
    """
    a_coarse = _bounded_grid(np.r_[np.arange(-max_offset_s, max_offset_s + 1e-9,
                                           _COARSE_OFFSET_STEP_S), max_offset_s], max_offset_s)
    b_coarse = _bounded_grid(np.r_[np.arange(-max_drift_ppm, max_drift_ppm + 1e-9,
                                           _COARSE_DRIFT_STEP_PPM), max_drift_ppm], max_drift_ppm)
    coarse_cost = problem.cost(kinds, a_coarse, b_coarse)
    finite_cost = coarse_cost[np.isfinite(coarse_cost)]
    if finite_cost.size and np.ptp(finite_cost) <= 32 * np.finfo(float).eps * max(1.0, np.max(np.abs(finite_cost))):
        raise _UnidentifiableDriftError(
            "Clock drift is unidentifiable: the cost surface is flat across the search range."
        )
    a0, b0, _, (i, j) = _grid_minimum(coarse_cost, a_coarse, b_coarse)
    at_edge = i in (0, len(a_coarse) - 1) or j in (0, len(b_coarse) - 1)

    a_fine = _bounded_grid(a0 + np.arange(-_FINE_OFFSET_HALF_S, _FINE_OFFSET_HALF_S + 1e-9,
                                         _FINE_OFFSET_STEP_S), max_offset_s)
    b_fine = _bounded_grid(b0 + np.arange(-_FINE_DRIFT_HALF_PPM, _FINE_DRIFT_HALF_PPM + 1e-9,
                                         _FINE_DRIFT_STEP_PPM), max_drift_ppm)
    a1, b1, c1, _ = _grid_minimum(problem.cost(kinds, a_fine, b_fine), a_fine, b_fine)
    at_edge = at_edge or np.isclose(abs(a1), max_offset_s, rtol=0, atol=1e-10) or np.isclose(abs(b1), max_drift_ppm, rtol=0, atol=1e-10)
    return a1, b1, c1, bool(at_edge)


# --------------------------------------------------------------------------
# Uncertainty and linearity
# --------------------------------------------------------------------------

def _bootstrap_drift(problem, kinds, offset_hat, drift_hat, n_boot, rng,
                     max_offset_s, max_drift_ppm) -> np.ndarray:
    """Bootstrap the drift by resampling trials and re-optimizing locally.

    Distances are computed once on a local grid. Each replicate then draws trials
    with replacement, keeping a trial's center and choice events together, and
    takes the best cell. The local grid spans plus or minus 60 ppm.
    """
    a_loc = _bounded_grid(offset_hat + np.arange(-_BOOT_OFFSET_HALF_S, _BOOT_OFFSET_HALF_S + 1e-9,
                                               _BOOT_OFFSET_STEP_S), max_offset_s)
    b_loc = _bounded_grid(drift_hat + np.arange(-_BOOT_DRIFT_HALF_PPM, _BOOT_DRIFT_HALF_PPM + 1e-9,
                                              _BOOT_DRIFT_STEP_PPM), max_drift_ppm)
    cubes = {k: problem.distances(k, a_loc, b_loc) for k in kinds}
    draws = np.empty(n_boot)
    for r in range(n_boot):
        rows = rng.integers(0, problem.n_trials, problem.n_trials)
        parts = []
        for k in kinds:
            cols = problem.position[k][rows]
            cols = cols[cols >= 0]
            parts.append(_median(cubes[k][..., cols]))
        _, draws[r], _, _ = _grid_minimum(_combine(parts), a_loc, b_loc)
    return draws


def _block_lags(problem, kinds, n_blocks, max_offset_s, t_center):
    """Best lag in consecutive blocks of trials, under the nominal rate.

    This is a check that does not assume a straight line. If a constant rate
    error explains the data, the block lags fall on a line through the origin.
    Returns ``(time_s, lag_s)`` with one entry per usable block.
    """
    lags = _bounded_grid(np.arange(-max_offset_s, max_offset_s + 1e-9, 0.02), max_offset_s)
    cubes = {k: problem.distances(k, lags, np.array([0.0]))[:, 0, :] for k in kinds}
    edges = np.linspace(0, problem.n_trials, n_blocks + 1).astype(int)
    times, best = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        parts = []
        for k in kinds:
            cols = problem.position[k][lo:hi]
            cols = cols[cols >= 0]
            parts.append(_median(cubes[k][:, cols]) if len(cols) else np.full(len(lags), np.nan))
        cost = _combine(parts)
        if np.isnan(cost).all():
            continue
        i = int(np.nanargmin(cost))
        lo_i, hi_i = max(i - 2, 0), min(i + 3, len(lags))
        window = slice(lo_i, hi_i)
        if np.isfinite(cost[window]).all() and hi_i - lo_i >= 3:
            quad = np.polyfit(lags[window], cost[window], 2)
            lag = -quad[1] / (2 * quad[0]) if quad[0] > 0 else lags[i]
            if not lags[lo_i] <= lag <= lags[hi_i - 1]:
                lag = lags[i]
        else:
            lag = lags[i]
        times.append(float(np.nanmean(t_center[lo:hi])) - problem.t0)
        best.append(float(lag))
    return np.asarray(times), np.asarray(best)


def _line_fit(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float]:
    """Slope, intercept, and R squared of a least-squares line."""
    if len(x) < 3 or np.ptp(x) == 0:
        return np.nan, np.nan, np.nan
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0 else np.nan
    return float(slope), float(intercept), r2


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------


def _complete_event_envelope(times, centroid, fps, t0, f0, max_offset_s, max_drift_ppm):
    """Keep an event only when every possible candidate frame has finite pose.

    A fixed set prevents candidates from lowering their median by dropping
    observations into pose gaps or outside the video.
    """
    elapsed = np.asarray(times, dtype=float) - t0
    radius = max_drift_ppm * 1e-6
    with np.errstate(invalid="ignore", over="ignore"):
        end_a, end_b = elapsed * (1 - radius), elapsed * (1 + radius)
        low = np.floor((np.minimum(end_a, end_b) + f0 - max_offset_s) * fps)
        high = np.floor((np.maximum(end_a, end_b) + f0 + max_offset_s) * fps)
    inside = np.isfinite(low) & np.isfinite(high) & (low >= 0) & (high < len(centroid))
    lo = np.where(inside, low, 0).astype(np.int64)
    hi = np.where(inside, high, 0).astype(np.int64)
    bad_prefix = np.r_[0, np.cumsum(~np.isfinite(centroid).all(axis=1), dtype=np.int64)]
    return inside & ((bad_prefix[hi + 1] - bad_prefix[lo]) == 0)


def estimate_clock_drift(
    df: pd.DataFrame,
    series: Mapping[str, Any],
    ports: Mapping[str, ArrayLike],
    frame0_time: float,
    *,
    sync_time_s: float,
    applied_drift_ppm: Optional[float] = None,
    n_boot: int = 200,
    n_blocks: int = 10,
    max_abs_drift_ppm: float = 400.0,
    max_abs_offset_s: float = 1.0,
    min_trials: int = 30,
    random_state: Optional[int] = 0,
) -> ClockDriftEstimate:
    """Estimate the rate drift between the behavior clock and the video.

    The behavior events and the video come from two clocks. A small rate
    difference makes events drift out of line with the video as the session
    goes on. At 100 parts per million, an event is off by 0.36 s, about
    nine frames at 25 Hz, after one hour.

    The check uses the animal's position. With the right clock mapping, the
    animal sits close to the port at each nose poke. With a wrong mapping it
    is somewhere else. The function tries a range of start offsets and
    drift rates and keeps the pair that brings the animal closest to the
    port, in the median, at center entry and choice entry. The inputs are
    the objects that ``load_session`` returns.

    Parameters
    ----------
    df : pandas.DataFrame
        Trial table with ``time``, ``sampling``, ``rt``, and ``choice``
        columns. Times are in seconds on the behavior clock.
    series : dict
        Whole-session signals. Needs ``centroid``, of shape (n_frames, 2) in
        pixels, and ``framerate`` in Hz.
    ports : dict
        Measured positions of ``"center"``, ``"choice_L"``, and
        ``"choice_R"``, in pixels. Ports estimated from the animal's own
        path do not work. They carry the same timing error.
    frame0_time : float
        Video time at ``sync_time_s``, in seconds, as passed to
        ``load_session``.
    sync_time_s : float
        Behavior-clock time that ``frame0_time`` refers to, in seconds.
    applied_drift_ppm : float or None, optional
        Drift already used to build this session's trials, in parts per
        million. It sets ``residual_drift_ppm`` only. The fit always starts
        from the nominal rate. None reads the value saved with the session,
        or uses zero.
    n_boot : int, optional
        Number of bootstrap resamples of trials for the 95% interval. 0
        skips the bootstrap. Default is 200.
    n_blocks : int, optional
        Number of blocks of consecutive trials for the straight-line check.
        Default is 10.
    max_abs_drift_ppm : float, optional
        Largest drift tried in either direction, in parts per million.
        Default is 400.0.
    max_abs_offset_s : float, optional
        Largest start offset tried in either direction, in seconds.
        Default is 1.0.
    min_trials : int, optional
        Fewest usable trials of one event type, center or choice entry,
        needed to use that event. Default is 30.
    random_state : int or None, optional
        Seed for the bootstrap. Default is 0.

    Returns
    -------
    ClockDriftEstimate
        The drift estimate, its checks, and any warnings. Print it for a
        report.

    Raises
    ------
    ValueError
        If inputs are missing or malformed, if too few trials have usable
        events, or if no mapping places any event inside the video.

    Notes
    -----
    The score is the median distance, in pixels, from the centroid to the
    port. At center entry the port is the center port. At choice entry it is
    the chosen port. The two medians are averaged. A median ignores the few
    trials in which the animal pauses or tracking fails.

    An event is used only if the pose is tracked in every frame that any
    tried mapping could point to. Every tried mapping therefore uses the same
    events.

    The method assumes measured ports, a stable approach to the ports, and
    a constant rate difference. Video with a frame rate that changes within
    a session needs recorded frame times instead.

    Examples
    --------
    Sixty trials in which the video clock runs 150 parts per million slow.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa import estimate_clock_drift
    >>> behavior = pd.DataFrame({"time": 10.0 + 30.0 * np.arange(60),
    ...     "sampling": 0.0, "rt": 0.6, "choice": np.arange(60) % 2})
    >>> ports = {"center": (840.0, 350.0), "choice_L": (900.0, 180.0),
    ...          "choice_R": (900.0, 520.0)}                   # pixels
    >>> def video_frame(t):                                    # true clock mapping
    ...     return ((t - 10.0) * (1 + 150e-6) + 4.0) * 25.0
    >>> keys, xy = [0.0], [(700.0, 350.0)]
    >>> for row in behavior.itertuples():
    ...     side = ports["choice_R"] if row.choice else ports["choice_L"]
    ...     for t, p in ((row.time - 1.0, (700.0, 350.0)), (row.time, ports["center"]),
    ...                  (row.time + row.rt, side), (row.time + 3.0, (700.0, 350.0))):
    ...         keys.append(video_frame(t))
    ...         xy.append(p)
    >>> frames = np.arange(int(keys[-1]) + 100)
    >>> xy = np.array(xy)
    >>> series = {"framerate": 25.0, "centroid": np.c_[
    ...     np.interp(frames, keys, xy[:, 0]), np.interp(frames, keys, xy[:, 1])]}
    >>> result = estimate_clock_drift(behavior, series, ports, frame0_time=4.0,
    ...                               sync_time_s=10.0, n_boot=50)
    >>> result.drift_ppm                       # true value 150
    152.0
    >>> result.ci_excludes_zero
    True
    """
    n_boot = check.integer(n_boot, "n_boot", 0)
    n_blocks = check.integer(n_blocks, "n_blocks", 1)
    min_trials = check.integer(min_trials, "min_trials", 1)
    max_abs_drift_ppm = check.finite(max_abs_drift_ppm, "max_abs_drift_ppm")
    max_abs_offset_s = check.finite(max_abs_offset_s, "max_abs_offset_s")
    if not 0 < max_abs_drift_ppm < 1e6:
        raise ValueError("max_abs_drift_ppm must be positive and below 1,000,000 ppm.")
    if max_abs_offset_s <= 0:
        raise ValueError("max_abs_offset_s must be positive.")
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("df must be a nonempty pandas DataFrame.")
    if not isinstance(series, Mapping):
        raise ValueError("series must be a mapping.")
    cfg = series.get("extraction_config") or {}
    if cfg.get("port_source") == "locate_ports":
        raise ValueError("Measured ports are required; ports from locate_ports depend on the timing being estimated.")
    if "centroid" not in series or "framerate" not in series:
        raise ValueError("series must contain 'centroid' and 'framerate'.")
    centroid = np.asarray(series["centroid"], dtype=float)
    if centroid.ndim != 2 or centroid.shape[1] != 2 or len(centroid) == 0:
        raise ValueError("series['centroid'] must have shape (n_frames, 2).")
    fps = check.finite(series["framerate"], "series['framerate']")
    if fps <= 0:
        raise ValueError("series['framerate'] must be finite and positive.")
    f0 = check.finite(frame0_time, "frame0_time")

    missing = [c for c in ("time", "sampling", "rt", "choice") if c not in df.columns]
    if missing:
        raise ValueError(f"df is missing required columns: {missing}")
    missing_ports = [k for k in PORT_KEYS if k not in ports]
    if missing_ports:
        raise ValueError(f"ports is missing {missing_ports}; measured ports are required.")
    port_xy = {k: np.asarray(ports[k], dtype=float) for k in PORT_KEYS}
    for k, xy in port_xy.items():
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError(f"ports['{k}'] must be two finite coordinates.")

    t0 = check.finite(sync_time_s, "sync_time_s")

    if applied_drift_ppm is None:
        applied_drift_ppm = cfg.get("drift_ppm", 0.0)
    applied = check.finite(applied_drift_ppm, "applied_drift_ppm")
    if applied <= -1e6:
        raise ValueError("applied_drift_ppm must keep the clock scale positive.")

    # Event times follow build_trials: center entry is `time`, choice entry is
    # `time + sampling + rt`. The choice event targets the port the animal chose.
    t_in = df["time"].to_numpy(dtype=float)
    finite_in = t_in[np.isfinite(t_in)]
    if np.any(np.diff(finite_in) <= 0):
        raise ValueError("Finite trial times must be strictly increasing; check for mixed sessions or repeated clocks.")
    sampling = df["sampling"].to_numpy(dtype=float)
    rt = df["rt"].to_numpy(dtype=float)
    t_ch = t_in + sampling + rt
    choice = df["choice"].to_numpy(dtype=float)
    ok_in = np.isfinite(t_in)
    ok_ch = np.isfinite(t_ch) & (sampling >= 0) & (rt >= 0) & np.isin(choice, (0.0, 1.0))
    ok_in &= _complete_event_envelope(t_in, centroid, fps, t0, f0, max_abs_offset_s, max_abs_drift_ppm)
    ok_ch &= _complete_event_envelope(t_ch, centroid, fps, t0, f0, max_abs_offset_s, max_abs_drift_ppm)
    xy_choice = np.where((choice == 0.0)[:, None], port_xy["choice_L"], port_xy["choice_R"])

    events: Dict[str, Dict[str, np.ndarray]] = {}
    notes: List[str] = []
    n_center, n_choice = int(ok_in.sum()), int(ok_ch.sum())
    excluded_center, excluded_choice = len(df) - n_center, len(df) - n_choice
    if excluded_center or excluded_choice:
        notes.append(
            f"excluded {excluded_center} center-entry and {excluded_choice} choice-entry events: "
            "invalid behavior, video boundaries, or missing pose within the full search envelope."
        )
    if ok_in.sum() >= min_trials:
        rows = np.flatnonzero(ok_in)
        events["center"] = {
            "row": rows, "t": t_in[rows],
            "xy": np.broadcast_to(port_xy["center"], (len(rows), 2)),
        }
    else:
        notes.append("too few center-entry events, so they were not used")
    if ok_ch.sum() >= min_trials:
        rows = np.flatnonzero(ok_ch)
        events["choice"] = {"row": rows, "t": t_ch[rows], "xy": xy_choice[rows]}
    else:
        notes.append("too few choice-entry events, so they were not used")
    if not events:
        raise ValueError(
            f"Need at least min_trials={min_trials} trials with complete search coverage; "
            f"found {int(ok_in.sum())} center and {int(ok_ch.sum())} choice events."
        )

    kinds = list(events)
    problem = _Problem(centroid, fps, t0, f0, events, len(df))

    # Joint fit and the two single-kind fits that test agreement.
    a_hat, b_hat, cost_fit, at_edge = _fit(problem, kinds, max_abs_offset_s, max_abs_drift_ppm)
    cost_nominal = float(problem.cost(kinds, np.array([0.0]), np.array([0.0]))[0, 0])
    b_center = b_choice = np.nan
    if len(kinds) == 2:
        separate = {}
        for kind in kinds:
            try:
                separate[kind] = _fit(problem, [kind], max_abs_offset_s, max_abs_drift_ppm)[1]
            except _UnidentifiableDriftError:
                separate[kind] = np.nan
                notes.append(f"{kind}-entry drift is unidentifiable because its cost surface is flat.")
        b_center, b_choice = separate["center"], separate["choice"]
    elif kinds == ["center"]:
        b_center = b_hat
    else:
        b_choice = b_hat

    ci = boot_median = None
    if n_boot and n_boot > 0:
        rng = np.random.default_rng(random_state)
        draws = _bootstrap_drift(problem, kinds, a_hat, b_hat, n_boot, rng,
                                 max_abs_offset_s, max_abs_drift_ppm)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        ci = (float(lo), float(hi))
        boot_median = float(np.median(draws))

    # Session span describes the behavioral record, including trials whose
    # pose coverage excluded them from the fit.
    t_valid = t_in[np.isfinite(t_in)]
    span_s = float(np.max(t_valid) - t0) if t_valid.size else float("nan")
    block_t, block_lag = _block_lags(problem, kinds, n_blocks, max_abs_offset_s, t_in)
    slope, _, r2 = _line_fit(block_t, block_lag)
    block_slope_ppm = slope * 1e6 if np.isfinite(slope) else np.nan

    # Flags: every check that did not come out clean.
    flags: List[str] = list(notes)
    if at_edge:
        flags.append(
            f"the best mapping sits at the edge of the search range "
            f"(+/-{max_abs_drift_ppm:g} ppm, +/-{max_abs_offset_s:g} s). The true "
            "drift or offset may be larger, or frame0_time may be wrong."
        )
    if ci is not None and ci[0] <= 0 <= ci[1]:
        flags.append("the 95% interval includes zero, so there is no evidence that "
                     "this session needs a correction.")
    if abs(a_hat) > 1.0 / fps + 1e-9:
        flags.append(
            f"the fitted start offset is {a_hat:+.3f} s, more than one frame. "
            "Check frame0_time against the video."
        )
    if len(kinds) == 2 and abs(b_center - b_choice) > _AGREEMENT_PPM:
        flags.append(
            f"center-entry and choice-entry events disagree on drift "
            f"({b_center:+.0f} against {b_choice:+.0f} ppm)."
        )
    if (np.isfinite(block_slope_ppm) and abs(block_slope_ppm) > _LINEARITY_MIN_DRIFT_PPM
            and np.isfinite(r2) and r2 < _LINEARITY_MIN_R2):
        flags.append(
            f"block lags do not fall on a line (R2 = {r2:.2f}), which a constant "
            "rate error would produce. Look for steps, such as a pause in the video."
        )
    if (ci is not None and ci[1] > ci[0]
            and abs(b_hat - boot_median) > _MEDIAN_GAP_FRACTION * (ci[1] - ci[0])):
        flags.append(
            f"the point estimate ({b_hat:+.0f} ppm) differs from the bootstrap median "
            f"({boot_median:+.0f} ppm) by more than a third of the interval width. "
            "The cost surface is flat near its minimum, so treat the estimate as uncertain."
        )
    if len(df) < _FEW_TRIALS:
        flags.append(f"only {len(df)} trials, so the estimate is less certain.")

    return ClockDriftEstimate(
        drift_ppm=float(b_hat), offset_s=float(a_hat), drift_ppm_ci=ci,
        drift_ppm_boot_median=boot_median,
        drift_ppm_center=float(b_center), drift_ppm_choice=float(b_choice),
        applied_drift_ppm=applied, cost_px=float(cost_fit), cost_nominal_px=cost_nominal,
        n_trials=int(len(df)), span_s=span_s, framerate=fps, frame0_time=f0, sync_time_s=t0,
        block_time_s=block_t, block_lag_s=block_lag,
        block_slope_ppm=float(block_slope_ppm), block_r2=float(r2),
        flags=tuple(flags),
        n_center_events=n_center, n_choice_events=n_choice,
        n_center_excluded=excluded_center, n_choice_excluded=excluded_choice,
    )


def estimate_frame_rate(
    sleap_file,
    behavioral_csv,
    *,
    frame0_time,
    sync_time_s,
    nominal_framerate=None,
    config=None,
    centroid_nodes=None,
    has_sampling=True,
    ports_record=None,
    port_reference_h5=None,
    port_nodes=None,
    n_boot=200,
    n_blocks=10,
    max_abs_drift_ppm=400.0,
    max_abs_offset_s=1.0,
    min_trials=30,
    random_state=0,
):
    """Estimate clock drift directly from a pose file and a trial file.

    This is the file-based version of ``estimate_clock_drift``. It reads
    the raw tracked positions with no filling or smoothing. The centroid is
    the average of ``centroid_nodes``. A frame where any of those points is
    missing has no centroid.

    Port positions must be measured. They come from ``ports_record``, from
    ``port_reference_h5``, or from port landmarks in ``sleap_file`` named in
    ``port_nodes``. Ports are never estimated from the animal's path. The
    function only reads files. It writes nothing.

    Parameters
    ----------
    sleap_file : str or path
        Path to the SLEAP ``.analysis.h5`` file with the animal's points.
    behavioral_csv : str or path
        Path to the trial file. It must pass ``load_behavior_csv``.
    frame0_time : float
        Video time at ``sync_time_s``, in seconds, found by hand from the
        video.
    sync_time_s : float
        Behavior-clock time that ``frame0_time`` refers to, in seconds.
    nominal_framerate : float or None, optional
        Nominal video frame rate, in Hz. None uses ``config.framerate``.
    config : RigConfig or None, optional
        Rig settings. Supplies the frame rate and centroid points when they
        are not given directly. Default is None.
    centroid_nodes : sequence of str or None, optional
        Body points averaged to give the centroid. Required here or in
        ``config``.
    has_sampling : bool, optional
        Set to False for a task with no sampling period. Default is True.
    ports_record : dict or None, optional
        Saved port positions from ``read_saved_port_geometry``.
    port_reference_h5 : str or path or None, optional
        Path to a SLEAP file that tracks the port landmarks.
    port_nodes : dict or None, optional
        Landmark names for each port, keyed by ``"center"``, ``"choice_L"``,
        and ``"choice_R"``.
    n_boot, n_blocks, max_abs_drift_ppm, max_abs_offset_s, min_trials, random_state
        Passed to ``estimate_clock_drift``. ``max_abs_drift_ppm`` is in parts
        per million and ``max_abs_offset_s`` in seconds.

    Returns
    -------
    ClockDriftEstimate
        The estimate, with ``effective_framerate`` in video frames per
        behavior-clock second. Apply its ``drift_ppm`` to ``load_session``
        with the nominal frame rate. Do not also replace the frame rate.

    Examples
    --------
    A 30-minute synthetic session in which the video clock runs 150 parts
    per million slow. The animal's pose file and a port-landmark file are
    written to a temporary folder.

    >>> import pathlib, tempfile
    >>> import h5py
    >>> import numpy as np
    >>> import pandas as pd
    >>> from erpa import RigConfig, estimate_frame_rate
    >>> folder = pathlib.Path(tempfile.mkdtemp())
    >>> behavior = pd.DataFrame({"animal_id": "R01", "trial": np.arange(1, 61),
    ...     "time": 10.0 + 30.0 * np.arange(60), "sampling": 0.0, "rt": 0.6,
    ...     "target": np.arange(60) % 2, "choice": np.arange(60) % 2, "error": 0})
    >>> behavior.to_csv(folder / "R01_trials.csv", index=False)
    >>> ports = {"center": (840, 350), "choice_L": (900, 180), "choice_R": (900, 520)}
    >>> keys, path = [0.0], [(700, 350)]
    >>> for row in behavior.itertuples():
    ...     side = ports["choice_R" if row.choice else "choice_L"]
    ...     for t, p in ((row.time - 1.0, (700, 350)), (row.time, ports["center"]),
    ...                  (row.time + row.rt, side), (row.time + 3.0, (700, 350))):
    ...         keys.append(((t - 10.0) * (1 + 150e-6) + 4.0) * 25.0)   # true frame
    ...         path.append(p)
    >>> frame = np.arange(int(keys[-1]) + 100)
    >>> x = np.interp(frame, keys, [p[0] for p in path])               # pixels
    >>> y = np.interp(frame, keys, [p[1] for p in path])
    >>> ears = np.stack([np.c_[x, y - 8], np.c_[x, y + 8]])
    >>> with h5py.File(folder / "R01.analysis.h5", "w") as h5:
    ...     h5["tracks"] = ears.transpose(2, 0, 1)[None]
    ...     h5["node_names"] = [b"leftear", b"rightear"]
    >>> marks = np.array(list(ports.values()), dtype=float)
    >>> with h5py.File(folder / "ports.analysis.h5", "w") as h5:
    ...     h5["tracks"] = np.repeat(marks.T[None, :, :, None], 10, axis=-1)
    ...     h5["node_names"] = [b"center_port", b"left_port", b"right_port"]
    >>> rig = RigConfig(posterior_nodes=("leftear", "rightear"), heading_node=None,
    ...                 centroid_nodes=("leftear", "rightear"))
    >>> result = estimate_frame_rate(folder / "R01.analysis.h5",
    ...     folder / "R01_trials.csv", frame0_time=4.0, sync_time_s=10.0,
    ...     config=rig, port_reference_h5=folder / "ports.analysis.h5",
    ...     port_nodes={"center": "center_port", "choice_L": "left_port",
    ...                 "choice_R": "right_port"}, n_boot=0)
    >>> result.drift_ppm                              # true value 150
    152.0
    >>> round(result.effective_framerate, 4)         # frames per behavior second
    25.0038
    """
    from dataclasses import replace
    from pathlib import Path
    import h5py
    from .config import RIG_DEFAULTS
    from .ports import resolve_port_geometry
    from .session import load_behavior_csv

    default_fps = RIG_DEFAULTS["framerate"] if config is None else config.framerate
    fps = default_fps if nominal_framerate is None else nominal_framerate
    if isinstance(fps, (bool, np.bool_)) or not np.isscalar(fps):
        raise ValueError("nominal_framerate must be finite and positive.")
    fps = float(fps)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("nominal_framerate must be finite and positive.")
    if not np.isscalar(frame0_time) or isinstance(frame0_time, (bool, np.bool_)):
        raise ValueError("frame0_time must be finite nominal-video seconds.")
    frame0_time = float(frame0_time)
    if not np.isfinite(frame0_time):
        raise ValueError("frame0_time must be finite nominal-video seconds.")
    sync_time_s = check.finite(sync_time_s, "sync_time_s")
    configured = None if config is None else config.centroid_nodes
    selected = configured if centroid_nodes is None else centroid_nodes
    if selected is None or isinstance(selected, str):
        raise ValueError("Supply centroid_nodes explicitly or in RigConfig; fixed port nodes must not enter the centroid.")
    selected = tuple(selected)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("centroid_nodes must contain distinct animal node names.")

    h5_path = Path(sleap_file).expanduser().resolve()
    csv_path = Path(behavioral_csv).expanduser().resolve()
    if ports_record is None and port_reference_h5 is None:
        port_reference_h5 = h5_path
    ports, port_metadata = resolve_port_geometry(
        ports_record=ports_record, port_reference_h5=port_reference_h5,
        port_nodes=port_nodes,
    )
    with h5py.File(h5_path, "r") as handle:
        if "node_names" not in handle or "tracks" not in handle:
            raise ValueError("SLEAP H5 needs node_names and tracks datasets.")
        raw_names = np.asarray(handle["node_names"])
        if raw_names.ndim != 1:
            raise ValueError("SLEAP node_names must be one-dimensional.")
        names = [n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in raw_names]
        if len(names) != len(set(names)):
            raise ValueError("SLEAP H5 contains duplicate node names.")
        tracks = handle["tracks"]
        if tracks.ndim != 4 or tracks.shape[1:3] != (2, len(names)) or tracks.shape[0] != 1:
            raise ValueError("SLEAP tracks must have shape (1, 2, n_nodes, n_frames); only one animal track is supported.")
        missing = [n for n in selected if n not in names]
        if missing:
            raise ValueError(f"Missing centroid_nodes in SLEAP H5: {missing}")
        xy = np.stack([np.asarray(tracks[0, :, names.index(n), :], dtype=float).T for n in selected])
    xy[~np.isfinite(xy)] = np.nan
    centroid = xy.mean(axis=0)

    table = load_behavior_csv(str(csv_path), has_sampling=has_sampling)
    series = {"centroid": centroid, "framerate": fps,
              "extraction_config": {"frame_alignment": "constant_rate", "drift_ppm": 0.0,
                                    "port_source": "measured"}}
    estimate = estimate_clock_drift(
        table, series, ports, frame0_time, sync_time_s=sync_time_s,
        n_boot=n_boot, n_blocks=n_blocks,
        max_abs_drift_ppm=max_abs_drift_ppm, max_abs_offset_s=max_abs_offset_s,
        min_trials=min_trials, random_state=random_state,
    )
    provenance = {
        "sleap_file": str(h5_path), "behavioral_csv": str(csv_path),
        "centroid_nodes": list(selected), "pose_source": "raw_SLEAP_no_interpolation",
        "nominal_framerate": fps, "frame0_time": frame0_time,
        "sync_time_s": sync_time_s, "behavior_filter": "load_behavior_csv",
        "port_geometry": port_metadata,
    }
    return replace(estimate, provenance=provenance)

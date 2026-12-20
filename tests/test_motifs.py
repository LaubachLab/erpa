"""Motif search on synthetic trials with planted patterns.

A known pattern is copied into some trials and the rest are noise. The search
must find the planted trials, the channels that carry the pattern, and nothing
in pure noise.
"""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("stumpy")

from erpa_dynamics.analysis import best_trial_matches, discover_lama, pack_trials
from erpa_dynamics.analysis.motif_surrogates import surrogate_search, surrogate_trial_cutoff


def _planted_cohort(n_planted, n_trials=40, n_frames=14, seed=0):
    """Three-channel noise trials; the first n_planted carry one 6-frame pattern."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, 6)
    pattern = np.vstack([np.sin(np.pi * t), np.cos(2 * np.pi * t), t ** 2]) * 3
    trials = []
    for i in range(n_trials):
        x = rng.normal(size=(3, n_frames))
        if i < n_planted:
            x[:, 4:10] = pattern + rng.normal(0, 0.05, (3, 6))
        trials.append(x)
    meta = pd.DataFrame({"animal_id": "A", "session_id": "s", "trial": range(n_trials)})
    return pack_trials(trials, [np.arange(n_frames) / 25.0] * n_trials, meta, ("a", "b", "c"))


def _two_channel_motif_with_decoys(seed=42, fs=25.0):
    """Sixteen trials at 25 Hz. Eight carry a 12-frame pattern on channels 0 and 1.

    Channel 2 is noise. Trial 12 has a missing frame. Pairs of neighboring
    trials contain the two halves of a decoy shape, so the decoy forms only
    across the join between trials and must never be reported.
    """
    rng = np.random.default_rng(seed)
    m, n_trials, planted = 12, 16, 8
    x = np.linspace(-1, 1, m)
    shape = np.stack([np.sin(2 * np.pi * x) + 0.3 * x, np.exp(-(((x - 0.25) / 0.28) ** 2)) - 0.2 * x])
    decoy = np.stack([np.cos(3 * x) + 0.2 * x, np.sin(4 * x) - 0.3 * x, x * x + x])
    trials, clocks, records, known, joins = [], [], [], [], []
    for i in range(n_trials):
        length = 50 + i % 5
        values = rng.normal(size=(3, length))
        if i < planted:
            p = 16 + i % 3
            values[:2, p:p + m] = shape + rng.normal(0, 0.005, (2, m))
            known.append((i, p))
        if i == 12:
            values[:, 24] = np.nan
        trials.append(values)
        clocks.append(np.arange(length) / fs)
        records.append(dict(animal_id="SYNTH", session_id="demo", trial=i + 1))
    for i in range(8, 15, 2):
        trials[i][:, -m // 2:] = decoy[:, :m // 2]
        trials[i + 1][:, :m // 2] = decoy[:, m // 2:]
        joins.append(i)
    packed = pack_trials(trials, clocks, pd.DataFrame(records),
                         ["path_pattern", "head_pattern", "nuisance"], fs)
    starts = [int(packed.meta.iloc[i].start) + p for i, p in known]
    decoy_starts = [int(packed.meta.iloc[i].stop) - m // 2 for i in joins]
    return packed, m, starts, decoy_starts


def test_lama_finds_all_eight_planted_copies_on_the_right_channels():
    packed, m, starts, decoy_starts = _two_channel_motif_with_decoys()
    result = discover_lama(packed, m=m, n_dims=2, k_max=10, progress=False)
    assert set(result.candidates[8]) == set(starts)
    assert set(result.dimensions[8]) == {0, 1}
    assert 8 in result.elbows
    # A match must lie inside one trial and contain no missing frames.
    for start in decoy_starts:
        assert not result.complete[start]
    for k, found in result.candidates.items():
        assert len(np.unique(packed.owner[found])) == k
        for start in found:
            assert np.isfinite(packed.raw[:, start:start + m]).all()
            assert len(np.unique(packed.owner[start:start + m])) == 1


def test_surrogate_search_finds_the_planted_motif_and_how_many_trials_carry_it():
    search = surrogate_search(_planted_cohort(12), m=6, n_dims=3, n_surrogates=9, alpha=0.1, k_max=20)
    assert search.p_value == pytest.approx(0.1)   # the smallest p that nine surrogates allow
    assert search.k_selected == 12
    cutoff = surrogate_trial_cutoff(search, 12)
    best, _ = best_trial_matches(search.result, 12, max_distance=cutoff)
    assert best["match"].iloc[:12].all()
    assert best["match"].iloc[12:].mean() < 0.15


def test_surrogate_search_reports_no_motif_in_noise():
    search = surrogate_search(_planted_cohort(0, seed=4), m=6, n_dims=3, n_surrogates=9, alpha=0.1, k_max=20)
    assert search.p_value > 0.1
    assert search.k_selected is None

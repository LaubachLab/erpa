# Package Validation

Validation of Event-Related Pose Analysis (ERPA) uses analytical synthetic trajectories with hand-calculable ground truths.

## Verified Test Environments

Across Linux test runs recorded on 2026-12-08 and 2026-12-09; all automated checks passed:

| Python and Core Stack | Installed Optional Dependency Groups | Result |
|---|---|---|
| Python 3.12, NumPy 2.3.5, pandas 3.0.6 | All optional dependency groups | `All passed` (57 s) |
| Python 3.12, NumPy 2.5.5, pandas 3.1.2 | `test`, `trajectory`, and `motifs` | `All passed` (57 s) |
| Python 3.10, NumPy 2.2.6, pandas 2.3.3 | GitHub Actions workflow matrix | `All passed` (56 s) |
| Python 3.13, NumPy 2.5.3, pandas 3.0.5 | `test`, `trajectory`, and `motifs` (2026-12-09) | `All passed` (42 s) |

Both wheel (`.whl`) and source (`.tar.gz`) distributions build cleanly. Installing the wheel outside the repository root imports `erpa` and `erpa_dynamics` cleanly and bundles `erpa/MEASUREMENTS.md`, the `erpa/extras/angle_explorer/` guide and figures, `erpa/plotting/COLORS.md`, and GPL-3.0 and LAMA provenance notices.

Install the test dependencies with `pip install -e ".[test,trajectory,motifs]"` and run the test suite from the repository root:

```bash
pytest                  # full test suite
pytest -m "not slow"    # fast synthetic unit and doctest checks only
```

## What Each Test Module Verifies

| Test File | Ground-Truth and Invariant Checks |
|---|---|
| `test_public_api.py` | Confirms that every public symbol listed in `__all__` across `erpa`, `erpa.core`, `erpa.fda`, `erpa.plotting`, `erpa.trajectory_analysis`, `erpa_dynamics`, `erpa_dynamics.analysis`, and `erpa_dynamics.continuous` imports and resolves identically to its submodule definition. |
| `test_inputs_and_alignment.py` | Verifies behavioral CSV validation error messages that name offending trial numbers, mandatory `RigConfig` keypoint declarations, invariance of frame alignment when early trials are deleted, recovery of planted clock drift (`-90`, `0`, and `+120` parts per million, `ppm`), and restoration of late-session port proximity after drift correction. |
| `test_processing.py` | Verifies that user-excluded trials and pose quality control (QC) failures are excluded from all retained tables, and that `merge_processed_sessions` preserves each animal's port geometry, `pixel_to_cm` calibration, and input-file SHA-256 checksums unchanged. |
| `test_measures.py` | Verifies exact bit-level agreement (`atol=1e-12`) between `_init` scalar entry angles and continuous center-entry frames, `+1`, `0`, and `-1` head-path alignment, choice-mirroring sign flips, `dev_unc_init` and `dev_unc_max` polarity, textbook values of all 16 path metrics on straight paths, camera-flip invariance of `chord_bow_signed`, and non-bridging across `NaN` tracking gaps. |
| `test_motifs.py` | Plants noisy multi-channel waveforms alongside cross-trial boundary decoys and `NaN` gaps. Verifies that `discover_lama` recovers every planted trial on the exact signal subset while rejecting cross-trial decoys, and confirms that `surrogate_search` selects the exact planted trial count (`k_selected = 12`) while returning `k_selected = None` on pure noise. |
| `test_docstring_examples.py` | Executes every docstring `Examples` block across all 58 non-`extras` modules in isolated temporary directories via `doctest`. |

## Untested Components and Validation Boundaries

- **Untested interactive apps and notebooks:** `pytest` skips optional interactive graphical user interfaces (GUIs) and workflow scripts under `erpa.extras`, as well as the Jupyter notebooks in `notebooks/Preparation/`. These untested tools include `erpa-viewer`, `erpa-extremes-viewer`, `erpa-angle-explorer`, `outlier_screen.py`, and scripts for classification, clustering, principal component analysis (PCA) ordination, and MultiRocket.
- **Documentation snippets and line coverage:** `pytest` does not execute standalone code blocks in `README.md` and `docs/*.md`, although all 49 original examples were verified manually on `MW02` on 2026-12-09. Statement line coverage was not recorded for release `2026.12.21`.
- **Always verify `frame0_time`, `sync_time_s`, port landmark placement, cross-track orientation, and retained trial counts on every new dataset.**

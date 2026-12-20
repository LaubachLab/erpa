# ERPA tests

The test suite verifies that ERPA aligns trials to video and computes all measures accurately. Most tests use small synthetic recordings with known answers. One test reprocesses the tutorial recording and compares the output with the shipped files.

## Running the tests

Install the package with the optional dependency groups that the tests require:

```
pip install -e ".[test,trajectory,motifs]"
```

Then run the suite from the package folder:

```
pytest                  # everything, under a minute
pytest -m "not slow"    # skip the tutorial-data check
```

## What each file checks

| File | What it checks |
|---|---|
| `test_public_api.py` | Verifies that every advertised name imports. |
| `test_inputs_and_alignment.py` | Checks that the trial file loader rejects invalid files, rig settings name the body points, and dropping early trials leaves the remaining trials unshifted. Also verifies that the clock-drift estimate recovers a planted drift and aligns late events back to the ports. |
| `test_processing.py` | Confirms that excluded and failed trials are absent from every output. Also checks that pooling preserves each animal's trials and calibration while leaving the inputs unchanged. |
| `test_measures.py` | Verifies angle conventions, the signs of `dev_unc_init`, `dev_unc_max`, and `chord_bow_signed`, path metrics on a straight path, tracking gaps, and the split of backward travel into E, W, and O. |
| `test_motifs.py` | Verifies that motif searches recover a planted pattern and report no false motifs in noise. |
| `test_docstring_examples.py` | Runs every Examples section in the docstrings and verifies its printed output. |

## What is not tested

The test suite excludes the optional tools in `erpa/extras`: the viewers, the angle explorer, the outlier screen, and the clustering tools.

## Shared builders

`_builders/drift.py` writes synthetic pose, port, and trial files. `_builders/preprocessing.py` runs `process_session` on them with fixed rig settings. `conftest.py` turns these into two synthetic animals for the tests that need recordings on disk.

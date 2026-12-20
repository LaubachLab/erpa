# ERPA notebooks

## Preparation

The four notebooks in `Preparation/` turn raw SLEAP pose files and trial files into ERPA tables. Run them in order.

| Notebook | What it does |
|---|---|
| [0_ports_from_h5.ipynb](Preparation/0_ports_from_h5.ipynb) | Measures the port positions from port landmarks and saves them. |
| [1_process_sessions.ipynb](Preparation/1_process_sessions.ipynb) | Processes each session into its five output files. |
| [2_merge_sessions.ipynb](Preparation/2_merge_sessions.ipynb) | Pools the processed sessions across sessions and animals. |
| [3_screen_outliers.ipynb](Preparation/3_screen_outliers.ipynb) | Optional. Ranks unusual trials within each animal for review in the Viewer. |

Each notebook starts with a settings cell. Edit the paths and settings there, and then run all cells. Each notebook writes to a new folder and stops if that folder already exists.

Install the notebook dependencies from the repository root:

```bash
python -m pip install -e ".[notebooks,outliers]"
```

See [Preprocessing](../docs/preprocessing.md) for the steps behind notebooks 0 to 2 and [Outlier review](../erpa/extras/OUTLIER_SCREEN.md) for notebook 3.

## Analysis

The analysis notebooks are forthcoming and will accompany the preprint that describes ERPA.

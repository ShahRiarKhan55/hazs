# HAZS

Code for a sampling strategy for ring oscillator frequency prediction with Gaussian process regression on FPGAs.
Hybrid Anchor-Zone Sampling (HAZS) picks anchors with SVAS (Similarity-Variance based Anchor Selection) and the remaining points with AEZ (Adaptive Exclusion Zone), and is compared with SVTS and RVS.

## Folders

- `config.py`: data folder, output folder and run settings
- `notebooks/`: one notebook per method or experiment
- `scripts/`: full runs, tables and figures

## Install

Use Python 3.10. The versions in `requirements.txt` were tested with it, and `git` is needed to install DeepGP.

```
pip install -r requirements.txt
pip install jupyter
```

## Data

The measurement data are not in this repository. Put the files in the folders below, or point `HAZS_DATA_DIR` and `HAZS_HOST_DATA_DIR` at them.

| Data | Folder | Files |
|---|---|---|
| Artix-7, 50 FPGAs, 32 paths | `data/artix7/` | `FPGA-<1..50>/data<1..32>.dat` |
| HOST2018, 217 FPGAs, 6 paths | `data/host2018/<configuration>/`, default `room_D10ms` | `FPGA-<1..217>/data<1..6>.dat` |

Each `.dat` file is a comma separated matrix of ring oscillator frequencies in MHz for one path.
The row is Y, the column is X, and 0 means no measurement at that location.
HOST2018 is a public dataset (Hesselbarth et al.). You need to convert it to this layout; the converter is not included.

## Run

Run the notebooks from `notebooks/` and the scripts from the repository root.
A notebook does one run, and the script beside it does the full set, which takes many hours.
Scripts skip finished work, and everything is written to `outputs/`.

| Order | Notebook | Full run |
|---|---|---|
| 1 | `01_HAZS`, `02_SVTS`, `03_RVS` | `python scripts/run_seeds.py` |
| 2 | `04_regressors` (needs `run_seeds.py`) | `python scripts/run_regressors.py` |
| 3 | `05_grid_search` | `python scripts/run_grid.py` |
| 4 | `06_convergence` | `python scripts/run_convergence.py` |
| 5 | `07_HOST2018` | `python scripts/run_host.py` |

Then make the tables and figures:

```
python scripts/paper_tables.py
python scripts/host_tables.py
python scripts/figures.py
```

## File names

Some output files use older tags; older output files use the tag sde for the AEZ phase.

| In file names | Meaning |
|---|---|
| `hybrid`, `hybrid_svts_sde`, `hybrid_svss_asde` | HAZS |
| `raw_al` | RVS |
| `SVTS_pct`, `SDE_pct` (grid search columns) | SVAS share and AEZ share |

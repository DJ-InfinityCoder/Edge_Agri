# Edge_Agri

This package reproduces the crop recommendation (D1) and fertilizer recommendation (D2) experiments, including model evaluation, C inference benchmarks, and generation of the paper's tables and figures.

## Requirements

Use a Linux environment with Python 3.12, Bash, GCC, and the GNU Binutils `size` command. The benchmark scripts use `/tmp`. Install the Python packages from the package root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The Python dependency file pins scikit-learn to version 1.8.0. The paper used the 1.8 series.

## Datasets

Create the `data/` directory in the package root and place the two extracted Kaggle CSVs there.

| Dataset | Kaggle source | Expected local path | Records |
| --- | --- | --- | ---: |
| D1 — Crop recommendation | [Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) | `data/Crop_recommendation.csv` | 2,200 |
| D2 — Fertilizer recommendation | [Crop and Fertilizer Dataset for Western Maharashtra](https://www.kaggle.com/datasets/sanchitagholap/crop-and-fertilizer-dataset-for-westernmaharashtra) | `data/Crop_and_fertilizer_dataset.csv` | 4,513 |

The D2 archive contains `Crop and fertilizer dataset.csv`. Rename it to `Crop_and_fertilizer_dataset.csv` when placing it in `data/`.

## Reproduce the experiments

Run this command from the package root:

```bash
bash run_all.sh
```

The run script estimates 20–40 minutes on one CPU core. Runtime depends on the host. It regenerates the files in `results/`, `out/`, and `figs/` and can overwrite the included reference outputs. Save a copy of those outputs first if you want to compare them with a new run.

| File or folder | Purpose |
| --- | --- |
| `common.py` | Loads the CSVs, cleans categorical labels, and encodes D2 inputs. |
| `edgelib.py` | Quantizes tree models, generates C inference code, and benchmarks the compiled models. |
| `exp_baselines.py` | Runs the D1 and D2 baseline model comparisons. |
| `exp_edge.py` | Runs the D1 edge model, sensor robustness, and federated experiments. |
| `exp_d2b.py` | Runs the D2 edge model, feature ablation, and district transfer experiments. |
| `gen_tables.py`, `out/` | Generates the LaTeX table rows for baselines, edge benchmarks, ablations, district transfer, federated experiments, and missing sensors. |
| `figs.py`, `figs/` | Generates the paper figures. |
| `results/` | Stores the experimental metrics (JSON) and D2 confusion matrix (NumPy). |

The baseline experiments use stratified 10-fold cross-validation. The main edge experiments use a stratified 80/20 split and select models by 5-fold cross-validation on the training split. The random seed is 42. C inference latency and compiled code size were measured with GCC on an x86-64 host, and timing varies by machine. These are host measurements.

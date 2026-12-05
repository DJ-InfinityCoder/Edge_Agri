#!/usr/bin/env bash
# Reproduces all experiments in the paper (seed 42). Needs python3 + gcc. ~20-40 min on one CPU core.
set -e
cd "$(dirname "$0")"; mkdir -p results figs out
python3 exp_baselines.py   # 10-fold CV baselines, D1 + D2      -> results/baseline_D1.json, baseline_D2.json
python3 exp_edge.py        # D1 edge study (grid, C export, gating, noise, sensors, federated) -> results/edge_D1.json
python3 exp_d2b.py         # D2 edge study (trees/forests, C export, ablation, district transfer) -> results/edge_D2.json, d2_conf.npy
python3 gen_tables.py      # LaTeX table fragments -> out/
python3 figs.py            # figures -> figs/

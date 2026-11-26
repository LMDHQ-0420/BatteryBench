#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
"$PYTHON_BIN" scripts/download_hydra.py
"$PYTHON_BIN" src/preprocess/preprocess_HYDRA.py --resume
mkdir -p results/external/hydra
cp data/preprocessed/HYDRA/manifest.json results/external/hydra/manifest.json

"$PYTHON_BIN" scripts/evaluate_external.py --dataset hydra --task soh_point --gpu 1 --exclude-batlinet &
point_pid=$!
"$PYTHON_BIN" scripts/evaluate_external.py --dataset hydra --task soh_traj --gpu 2 --exclude-batlinet &
traj_pid=$!
"$PYTHON_BIN" scripts/evaluate_external.py --dataset hydra --task rul --gpu 3 --exclude-batlinet &
rul_pid=$!
wait "$point_pid"
wait "$traj_pid"
wait "$rul_pid"

"$PYTHON_BIN" scripts/evaluate_external.py --dataset hydra --task soh_point --gpu 1 --models batlinet &
point_pid=$!
"$PYTHON_BIN" scripts/evaluate_external.py --dataset hydra --task soh_traj --gpu 2 --models batlinet &
traj_pid=$!
"$PYTHON_BIN" scripts/evaluate_external.py --dataset hydra --task rul --gpu 3 --models batlinet &
rul_pid=$!
wait "$point_pid"
wait "$traj_pid"
wait "$rul_pid"
"$PYTHON_BIN" scripts/summarize_results.py

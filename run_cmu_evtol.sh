#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
"$PYTHON_BIN" scripts/download_external_datasets.py
"$PYTHON_BIN" src/preprocess/preprocess_CMU_EVTOL.py
"$PYTHON_BIN" scripts/audit_robobatt.py

"$PYTHON_BIN" scripts/evaluate_cmu_evtol.py --task soh_point --gpu 1 --exclude-batlinet &
point_pid=$!
"$PYTHON_BIN" scripts/evaluate_cmu_evtol.py --task soh_traj --gpu 2 --exclude-batlinet &
traj_pid=$!
"$PYTHON_BIN" scripts/evaluate_cmu_evtol.py --task rul --gpu 3 --exclude-batlinet &
rul_pid=$!
wait "$point_pid"
wait "$traj_pid"
wait "$rul_pid"

"$PYTHON_BIN" scripts/evaluate_cmu_evtol.py --task soh_point --gpu 1 --models batlinet &
point_pid=$!
"$PYTHON_BIN" scripts/evaluate_cmu_evtol.py --task soh_traj --gpu 2 --models batlinet &
traj_pid=$!
"$PYTHON_BIN" scripts/evaluate_cmu_evtol.py --task rul --gpu 3 --models batlinet &
rul_pid=$!
wait "$point_pid"
wait "$traj_pid"
wait "$rul_pid"
"$PYTHON_BIN" scripts/summarize_results.py

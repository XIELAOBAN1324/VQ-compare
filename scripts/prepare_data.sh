#!/usr/bin/env bash
PYTHON_BIN="${PYTHON_BIN:-/home/lsy/.conda/envs/rotvq/bin/python}"
"${PYTHON_BIN}" prepare_data.py --source data/lorel/prep_data.pkl --target data/lorel/lorel_state.npz

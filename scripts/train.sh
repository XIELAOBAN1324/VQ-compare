#!/usr/bin/env bash
PYTHON_BIN="${PYTHON_BIN:-/home/lsy/.conda/envs/rotvq/bin/python}"
"${PYTHON_BIN}" train.py --config configs/lorel_state_train_semantic_stability.yaml

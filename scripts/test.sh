#!/usr/bin/env bash
PYTHON_BIN="${PYTHON_BIN:-/home/lsy/.conda/envs/rotvq/bin/python}"
"${PYTHON_BIN}" test.py --config configs/lorel_state_test_semantic_stability.yaml --checkpoint /path/to/best.pt

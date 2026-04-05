#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/lsy/.conda/envs/rotvq/bin/python}"
TRAIN_DEVICE="${TRAIN_DEVICE:-cuda:0}"
TEST_DEVICE="${TEST_DEVICE:-$TRAIN_DEVICE}"

"${PYTHON_BIN}" scripts/run_softvq_stage_b_sweep.py \
  --python-bin "${PYTHON_BIN}" \
  --train-config configs/lorel_state_train_softvq_lite_mainline.yaml \
  --test-config configs/lorel_state_test_softvq_lite_mainline.yaml \
  --train-device "${TRAIN_DEVICE}" \
  --test-device "${TEST_DEVICE}" \
  "$@"

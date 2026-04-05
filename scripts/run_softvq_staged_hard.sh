#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/lsy/.conda/envs/rotvq/bin/python}"
TRAIN_DEVICE="${TRAIN_DEVICE:-cuda:1}"
TEST_DEVICE="${TEST_DEVICE:-$TRAIN_DEVICE}"
RUN_TEST="${RUN_TEST:-true}"
TRAIN_EXTRA_ARGS="${TRAIN_EXTRA_ARGS:-}"
TEST_EXTRA_ARGS="${TEST_EXTRA_ARGS:-}"

TRAIN_CONFIG="configs/lorel_state_train_softvq_lite_staged_hard.yaml"
TEST_CONFIG="configs/lorel_state_test_softvq_lite_staged_hard.yaml"

echo "==> Training ${TRAIN_CONFIG}"
# shellcheck disable=SC2086
"${PYTHON_BIN}" train.py --config "${TRAIN_CONFIG}" --device "${TRAIN_DEVICE}" ${TRAIN_EXTRA_ARGS}

if [[ "${RUN_TEST}" == "true" ]]; then
  EXPERIMENT_NAME="$("${PYTHON_BIN}" - <<PY
import yaml
from pathlib import Path
with Path("${TRAIN_CONFIG}").open("r", encoding="utf-8") as handle:
    print(yaml.safe_load(handle)["experiment_name"])
PY
)"
  LATEST_RUN="$(find "outputs/${EXPERIMENT_NAME}" -mindepth 1 -maxdepth 1 -type d | sort | tail -n 1)"
  CHECKPOINT="${LATEST_RUN}/best.pt"
  echo "==> Testing ${TEST_CONFIG} with ${CHECKPOINT}"
  # shellcheck disable=SC2086
  "${PYTHON_BIN}" test.py --config "${TEST_CONFIG}" --checkpoint "${CHECKPOINT}" --device "${TEST_DEVICE}" ${TEST_EXTRA_ARGS}
fi

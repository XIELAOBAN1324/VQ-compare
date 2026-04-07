#!/usr/bin/env bash
set -euo pipefail

# Reproduce the best retained results for the four main routes in this repo.
#
# Route mapping used here:
# - `msa`      -> the standard EMA semantic-stability baseline kept in the repo.
#                 The repo does not expose a config literally named "MSA-VQ", so
#                 we map it to the long-running "semantic_stability" EMA baseline.
# - `rotation` -> the best retained rotation-trick EMA baseline.
# - `fsq`      -> the best retained FSQ mainline with diversity regularization.
# - `softvq`   -> the best retained SoftVQ result. This is NOT the default
#                 `softvq_lite_mainline` YAML as-is. The best point comes from a
#                 single Stage-B sweep point:
#                 posterior_entropy_weight=0.02
#                 usage_balance_weight=0.02
#                 temperature_end=0.2
#
# This script supports two workflows:
# 1. MODE=train_and_test
#    Train the selected route from scratch and then test the latest run.
# 2. MODE=test_existing
#    Re-run evaluation on the preserved historical best checkpoint.
#
# Typical usage:
#   bash scripts/reproduce_best_vq_routes.sh
#   ROUTE=fsq bash scripts/reproduce_best_vq_routes.sh
#   ROUTE=softvq MODE=test_existing bash scripts/reproduce_best_vq_routes.sh
#   ROUTE=all TRAIN_DEVICE=cuda:1 TEST_DEVICE=cuda:1 bash scripts/reproduce_best_vq_routes.sh
#   ROUTE=softvq MODE=test_existing TEST_EXTRA_ARGS="--num-workers 0" bash scripts/reproduce_best_vq_routes.sh
#
# Notes:
# - Running `ROUTE=all` with MODE=train_and_test will launch four full experiments.
# - `MODE=test_existing` writes a fresh `test_report.json` into the historical run
#   directory you point at. That is convenient for verification, but it does mean
#   the report file in that run directory is overwritten with the newest test pass.
# - In restricted sandbox environments, PyTorch dataloader workers may fail due to
#   multiprocessing limits. In that case, pass:
#     TRAIN_EXTRA_ARGS="--num-workers 0"
#     TEST_EXTRA_ARGS="--num-workers 0"
# - For SoftVQ, `SOFTVQ_TARGET=best` reproduces the best retained point
#   (`ent002_bal002_temp020`). `SOFTVQ_TARGET=mainline` reproduces the default
#   balanced mainline (`ent005_bal002_temp020`).

PYTHON_BIN="${PYTHON_BIN:-/home/lsy/.conda/envs/rotvq/bin/python}"
DEFAULT_DEVICE="$("${PYTHON_BIN}" - <<'PY'
import torch
print("cuda:0" if torch.cuda.is_available() else "cpu")
PY
)"
TRAIN_DEVICE="${TRAIN_DEVICE:-$DEFAULT_DEVICE}"
TEST_DEVICE="${TEST_DEVICE:-$TRAIN_DEVICE}"

# ROUTE can be: msa | rotation | fsq | softvq | all
ROUTE="${ROUTE:-all}"

# MODE can be: train_and_test | test_existing
MODE="${MODE:-train_and_test}"

# RUN_TEST only matters in train_and_test mode.
RUN_TEST="${RUN_TEST:-true}"

# SoftVQ has two useful targets:
# - best:     the strongest retained result overall (`ent002_bal002_temp020`)
# - mainline: the most balanced quantizer-shaped default (`ent005_bal002_temp020`)
SOFTVQ_TARGET="${SOFTVQ_TARGET:-best}"

# Optional extra CLI flags passed through to train.py / test.py.
# Example:
#   TRAIN_EXTRA_ARGS="--epochs 1 --limit-batches 2"
#   TEST_EXTRA_ARGS="--limit-batches 2"
TRAIN_EXTRA_ARGS="${TRAIN_EXTRA_ARGS:-}"
TEST_EXTRA_ARGS="${TEST_EXTRA_ARGS:-}"

# Historical checkpoints preserved in the repo.
MSA_HISTORICAL_CKPT="outputs/lorel_state_vq_semantic_stability/20260403-235627/best.pt"
ROTATION_HISTORICAL_CKPT="outputs/lorel_state_vq_rotation_trick/20260404-014252/best.pt"
FSQ_HISTORICAL_CKPT="outputs/lorel_state_oldpath_fsq_budget25_diverse_w005_m000/20260404-164857/best.pt"
SOFTVQ_BEST_HISTORICAL_CKPT="outputs/lorel_state_newpath_softvq_lite_mainline_ent002_bal002_temp020/20260405-153043/best.pt"
SOFTVQ_MAINLINE_HISTORICAL_CKPT="outputs/lorel_state_newpath_softvq_lite_mainline_ent005_bal002_temp020/20260405-162101/best.pt"

latest_run_dir() {
  local experiment_name="$1"
  find "outputs/${experiment_name}" -mindepth 1 -maxdepth 1 -type d | sort | tail -n 1
}

run_train_and_optional_test() {
  local train_config="$1"
  local test_config="$2"

  echo "==> Training with ${train_config}"
  if [[ -n "${TRAIN_EXTRA_ARGS}" ]]; then
    # shellcheck disable=SC2206
    local train_extra_args_arr=(${TRAIN_EXTRA_ARGS})
    "${PYTHON_BIN}" train.py --config "${train_config}" --device "${TRAIN_DEVICE}" "${train_extra_args_arr[@]}"
  else
    "${PYTHON_BIN}" train.py --config "${train_config}" --device "${TRAIN_DEVICE}"
  fi

  if [[ "${RUN_TEST}" != "true" ]]; then
    return
  fi

  local experiment_name
  experiment_name="$("${PYTHON_BIN}" - <<PY
import yaml
from pathlib import Path
with Path("${train_config}").open("r", encoding="utf-8") as handle:
    print(yaml.safe_load(handle)["experiment_name"])
PY
)"

  local run_dir
  run_dir="$(latest_run_dir "${experiment_name}")"
  local checkpoint="${run_dir}/best.pt"
  echo "==> Testing ${test_config} with ${checkpoint}"
  if [[ -n "${TEST_EXTRA_ARGS}" ]]; then
    # shellcheck disable=SC2206
    local test_extra_args_arr=(${TEST_EXTRA_ARGS})
    "${PYTHON_BIN}" test.py --config "${test_config}" --checkpoint "${checkpoint}" --device "${TEST_DEVICE}" "${test_extra_args_arr[@]}"
  else
    "${PYTHON_BIN}" test.py --config "${test_config}" --checkpoint "${checkpoint}" --device "${TEST_DEVICE}"
  fi
}

run_test_existing() {
  local test_config="$1"
  local checkpoint="$2"

  if [[ ! -f "${checkpoint}" ]]; then
    echo "Missing checkpoint: ${checkpoint}" >&2
    exit 1
  fi

  echo "==> Re-testing existing checkpoint ${checkpoint}"
  if [[ -n "${TEST_EXTRA_ARGS}" ]]; then
    # shellcheck disable=SC2206
    local test_extra_args_arr=(${TEST_EXTRA_ARGS})
    "${PYTHON_BIN}" test.py --config "${test_config}" --checkpoint "${checkpoint}" --device "${TEST_DEVICE}" "${test_extra_args_arr[@]}"
  else
    "${PYTHON_BIN}" test.py --config "${test_config}" --checkpoint "${checkpoint}" --device "${TEST_DEVICE}"
  fi
}

run_softvq_best_train_and_test() {
  echo "==> Training + testing SoftVQ best retained point"
  echo "    This is the retained best Stage-B point, not the default mainline YAML."
  echo "    Fixed sweep point: ent=0.02, bal=0.02, temp_end=0.2"

  local args=(
    scripts/run_softvq_stage_b_sweep.py
    --python-bin "${PYTHON_BIN}"
    --train-config configs/lorel_state_train_softvq_lite_mainline.yaml
    --test-config configs/lorel_state_test_softvq_lite_mainline.yaml
    --train-device "${TRAIN_DEVICE}"
    --test-device "${TEST_DEVICE}"
    --ent-weights 0.02
    --bal-weights 0.02
    --temp-ends 0.2
  )

  if [[ "${RUN_TEST}" != "true" ]]; then
    args+=(--skip-test)
  fi

  if [[ -n "${TRAIN_EXTRA_ARGS}" ]]; then
    # shellcheck disable=SC2206
    local train_extra_args_arr=(${TRAIN_EXTRA_ARGS})
    args+=(--train-extra-args "${train_extra_args_arr[@]}")
  fi

  if [[ -n "${TEST_EXTRA_ARGS}" ]]; then
    # shellcheck disable=SC2206
    local test_extra_args_arr=(${TEST_EXTRA_ARGS})
    args+=(--test-extra-args "${test_extra_args_arr[@]}")
  fi

  "${PYTHON_BIN}" "${args[@]}"
}

run_route() {
  local route="$1"

  case "${route}" in
    msa)
      # Best retained standard EMA baseline.
      if [[ "${MODE}" == "train_and_test" ]]; then
        run_train_and_optional_test \
          "configs/lorel_state_train_semantic_stability.yaml" \
          "configs/lorel_state_test_semantic_stability.yaml"
      else
        run_test_existing \
          "configs/lorel_state_test_semantic_stability.yaml" \
          "${MSA_HISTORICAL_CKPT}"
      fi
      ;;

    rotation)
      # Best retained rotation route. The plain rotation-trick run is still
      # slightly better than the optimized variant on the main semantic table.
      if [[ "${MODE}" == "train_and_test" ]]; then
        run_train_and_optional_test \
          "configs/lorel_state_train_rotation_trick.yaml" \
          "configs/lorel_state_test_rotation_trick.yaml"
      else
        run_test_existing \
          "configs/lorel_state_test_rotation_trick.yaml" \
          "${ROTATION_HISTORICAL_CKPT}"
      fi
      ;;

    fsq)
      # Best retained FSQ mainline.
      if [[ "${MODE}" == "train_and_test" ]]; then
        run_train_and_optional_test \
          "configs/lorel_state_train_fsq_budget25_diverse_w005_m000.yaml" \
          "configs/lorel_state_test_fsq_budget25_diverse_w005_m000.yaml"
      else
        run_test_existing \
          "configs/lorel_state_test_fsq_budget25_diverse_w005_m000.yaml" \
          "${FSQ_HISTORICAL_CKPT}"
      fi
      ;;

    softvq)
      case "${SOFTVQ_TARGET}" in
        best)
          if [[ "${MODE}" == "train_and_test" ]]; then
            run_softvq_best_train_and_test
          else
            run_test_existing \
              "configs/lorel_state_test_softvq_lite_mainline.yaml" \
              "${SOFTVQ_BEST_HISTORICAL_CKPT}"
          fi
          ;;
        mainline)
          if [[ "${MODE}" == "train_and_test" ]]; then
            run_train_and_optional_test \
              "configs/lorel_state_train_softvq_lite_mainline.yaml" \
              "configs/lorel_state_test_softvq_lite_mainline.yaml"
          else
            run_test_existing \
              "configs/lorel_state_test_softvq_lite_mainline.yaml" \
              "${SOFTVQ_MAINLINE_HISTORICAL_CKPT}"
          fi
          ;;
        *)
          echo "Unsupported SOFTVQ_TARGET: ${SOFTVQ_TARGET}" >&2
          exit 1
          ;;
      esac
      ;;

    *)
      echo "Unsupported ROUTE: ${route}" >&2
      exit 1
      ;;
  esac
}

main() {
  case "${MODE}" in
    train_and_test|test_existing) ;;
    *)
      echo "Unsupported MODE: ${MODE}" >&2
      exit 1
      ;;
  esac

  case "${ROUTE}" in
    all)
      run_route msa
      run_route rotation
      run_route fsq
      run_route softvq
      ;;
    msa|rotation|fsq|softvq)
      run_route "${ROUTE}"
      ;;
    *)
      echo "Unsupported ROUTE: ${ROUTE}" >&2
      exit 1
      ;;
  esac
}

main "$@"


# bash scripts/reproduce_best_vq_routes.sh
# ROUTE=fsq bash scripts/reproduce_best_vq_routes.sh
# ROUTE=softvq MODE=test_existing bash scripts/reproduce_best_vq_routes.sh
# ROUTE=all TRAIN_DEVICE=cuda:1 TEST_DEVICE=cuda:1 bash scripts/reproduce_best_vq_routes.sh


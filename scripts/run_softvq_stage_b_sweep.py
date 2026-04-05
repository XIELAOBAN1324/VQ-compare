from __future__ import annotations

import argparse
import itertools
import subprocess
import tempfile
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage-B SoftVQ-Lite sweeps from a base config pair.")
    parser.add_argument("--python-bin", default="/home/lsy/.conda/envs/rotvq/bin/python")
    parser.add_argument(
        "--train-config",
        default="configs/lorel_state_train_softvq_lite_mainline.yaml",
    )
    parser.add_argument(
        "--test-config",
        default="configs/lorel_state_test_softvq_lite_mainline.yaml",
    )
    parser.add_argument("--train-device", default="cuda:0")
    parser.add_argument("--test-device", default=None)
    parser.add_argument("--ent-weights", nargs="+", type=float, default=[0.02, 0.05, 0.1])
    parser.add_argument("--bal-weights", nargs="+", type=float, default=[0.0, 0.02, 0.05])
    parser.add_argument("--temp-ends", nargs="+", type=float, default=[0.3, 0.2, 0.1])
    parser.add_argument("--train-extra-args", nargs="*", default=[])
    parser.add_argument("--test-extra-args", nargs="*", default=[])
    parser.add_argument("--skip-test", action="store_true")
    return parser.parse_args()


def load_yaml(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def dump_yaml(payload: dict, path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, allow_unicode=True, sort_keys=False)


def latest_run_dir(experiment_name: str) -> Path:
    candidates = sorted(Path("outputs", experiment_name).glob("*"))
    if not candidates:
        raise FileNotFoundError(f"No runs found for experiment {experiment_name}")
    return candidates[-1]


def main() -> None:
    args = parse_args()
    test_device = args.test_device or args.train_device

    base_train_cfg = load_yaml(args.train_config)
    base_test_cfg = load_yaml(args.test_config)

    with tempfile.TemporaryDirectory(prefix="softvq_stage_b_") as temp_dir:
        temp_dir_path = Path(temp_dir)
        for ent_weight, bal_weight, temp_end in itertools.product(
            args.ent_weights,
            args.bal_weights,
            args.temp_ends,
        ):
            suffix = f"ent{ent_weight:.2f}_bal{bal_weight:.2f}_temp{temp_end:.2f}".replace(".", "")
            train_cfg = load_yaml(args.train_config)
            test_cfg = load_yaml(args.test_config)

            train_cfg["experiment_name"] = f"{base_train_cfg['experiment_name']}_{suffix}"
            test_cfg["experiment_name"] = f"{base_test_cfg['experiment_name']}_{suffix}"

            train_cfg["model"]["new_path"]["temperature_end"] = float(temp_end)
            test_cfg["model"]["new_path"]["temperature_end"] = float(temp_end)
            train_cfg["loss"]["new_path"]["posterior_entropy_weight"] = float(ent_weight)
            test_cfg["loss"]["new_path"]["posterior_entropy_weight"] = float(ent_weight)
            train_cfg["loss"]["new_path"]["usage_balance_weight"] = float(bal_weight)
            test_cfg["loss"]["new_path"]["usage_balance_weight"] = float(bal_weight)

            train_path = temp_dir_path / f"train_{suffix}.yaml"
            test_path = temp_dir_path / f"test_{suffix}.yaml"
            dump_yaml(train_cfg, train_path)
            dump_yaml(test_cfg, test_path)

            subprocess.run(
                [
                    args.python_bin,
                    "train.py",
                    "--config",
                    str(train_path),
                    "--device",
                    args.train_device,
                    *args.train_extra_args,
                ],
                check=True,
            )

            if args.skip_test:
                continue

            run_dir = latest_run_dir(train_cfg["experiment_name"])
            checkpoint = run_dir / "best.pt"
            subprocess.run(
                [
                    args.python_bin,
                    "test.py",
                    "--config",
                    str(test_path),
                    "--checkpoint",
                    str(checkpoint),
                    "--device",
                    test_device,
                    *args.test_extra_args,
                ],
                check=True,
            )


if __name__ == "__main__":
    main()

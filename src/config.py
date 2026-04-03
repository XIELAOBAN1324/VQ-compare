from __future__ import annotations

import json
import random
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None


def load_config(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def dump_config(config: Dict[str, Any], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=False)


def resolve_path(path: str | Path, base_dir: str | Path | None = None) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    if base_dir is None:
        return candidate.resolve()
    return (Path(base_dir) / candidate).resolve()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def make_run_dir(output_root: str | Path, experiment_name: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = resolve_path(output_root) / experiment_name / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_json(payload: Dict[str, Any], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def clone_config(config: Dict[str, Any]) -> Dict[str, Any]:
    return deepcopy(config)

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict


FAMILY_KEYS = {"old_path", "new_path", "shared", "common"}


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def resolve_family_section(section_cfg: Dict[str, Any] | None, family: str) -> Dict[str, Any]:
    if not isinstance(section_cfg, dict):
        return {}

    resolved = {}
    for key, value in section_cfg.items():
        if key in FAMILY_KEYS:
            continue
        resolved[key] = deepcopy(value)

    shared_cfg = section_cfg.get("shared", {})
    if isinstance(shared_cfg, dict):
        resolved = deep_merge(resolved, shared_cfg)

    common_cfg = section_cfg.get("common", {})
    if isinstance(common_cfg, dict):
        resolved = deep_merge(resolved, common_cfg)

    family_cfg = section_cfg.get(family, {})
    if isinstance(family_cfg, dict):
        resolved = deep_merge(resolved, family_cfg)

    return resolved


def resolve_experiment_config(config: Dict[str, Any]) -> Dict[str, Any]:
    resolved = deepcopy(config)
    model_cfg = deepcopy(resolved.get("model", {}))
    model_family = str(model_cfg.get("model_family", "old_path")).lower()
    resolved_model_cfg = resolve_family_section(model_cfg, model_family)
    resolved_model_cfg["model_family"] = model_family
    resolved["model"] = resolved_model_cfg

    loss_cfg = deepcopy(resolved.get("loss", {}))
    resolved["loss"] = resolve_family_section(loss_cfg, model_family)

    analysis_cfg = deepcopy(resolved.get("analysis", {}))
    resolved["analysis"] = resolve_family_section(analysis_cfg, model_family)

    return resolved

from __future__ import annotations

from collections import defaultdict
from typing import Dict

import numpy as np
import torch

from src.model import VQCodebookModel


def move_batch_to_device(batch, device: torch.device):
    langs, states, actions, mask = batch
    return list(langs), states.to(device), actions.to(device), mask.to(device)


def _to_scalar_tensor(value, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if value is None:
        return torch.zeros((), device=device, dtype=dtype)
    if isinstance(value, torch.Tensor):
        return value
    return torch.tensor(float(value), device=device, dtype=dtype)


def _loss_weight_key(loss_name: str) -> str:
    if loss_name.endswith("_loss"):
        return f"{loss_name[:-5]}_weight"
    return f"{loss_name}_weight"


def compute_losses(
    model: VQCodebookModel,
    batch,
    loss_cfg: Dict[str, float],
):
    langs, states, actions, mask = batch
    outputs = model(langs, states, actions, mask)
    recon_loss = model.reconstruction_loss(outputs["action_reconstruction"], actions, mask)

    auxiliary_losses = dict(outputs.get("auxiliary_losses", {}))
    quantizer_aux_loss = _to_scalar_tensor(
        auxiliary_losses.get("quantizer_aux_loss", outputs.get("quantizer_aux_loss")),
        device=recon_loss.device,
        dtype=recon_loss.dtype,
    )
    language_losses = model.language_losses(outputs)
    codebook_diversity_weight = loss_cfg.get("codebook_diversity_weight", 0.0)
    codebook_diversity_loss = torch.zeros((), device=recon_loss.device, dtype=recon_loss.dtype)
    if codebook_diversity_weight > 0:
        codebook_diversity_loss = model.codebook_diversity_loss(
            loss_type=loss_cfg.get("codebook_diversity_type", "cosine_margin"),
            margin=loss_cfg.get("codebook_diversity_margin", 0.0),
        )

    total_loss = recon_loss
    quantizer_aux_weight = loss_cfg.get("quantizer_aux_weight", loss_cfg.get("commitment_weight", 1.0))
    total_loss = total_loss + quantizer_aux_weight * quantizer_aux_loss
    auxiliary_losses["quantizer_aux_loss"] = quantizer_aux_loss

    if language_losses:
        if "language_loss" in language_losses:
            weighted_language_loss = language_losses["language_loss"]
            auxiliary_losses["language_loss"] = weighted_language_loss
            total_loss = total_loss + loss_cfg.get("language_weight", 0.0) * weighted_language_loss
        else:
            soft_weight = loss_cfg.get("soft_language_weight")
            hard_weight = loss_cfg.get("hard_language_weight")
            if soft_weight is None and hard_weight is None:
                shared_weight = loss_cfg.get("language_weight", 0.0)
                soft_weight = shared_weight * 0.5
                hard_weight = shared_weight * 0.5
            soft_weight = float(soft_weight or 0.0)
            hard_weight = float(hard_weight or 0.0)

            combined_language_loss = torch.zeros((), device=recon_loss.device, dtype=recon_loss.dtype)
            if "soft_language_loss" in language_losses:
                soft_language_loss = _to_scalar_tensor(
                    language_losses["soft_language_loss"],
                    recon_loss.device,
                    recon_loss.dtype,
                )
                auxiliary_losses["soft_language_loss"] = soft_language_loss
                combined_language_loss = combined_language_loss + soft_weight * soft_language_loss
            if "hard_language_loss" in language_losses:
                hard_language_loss = _to_scalar_tensor(
                    language_losses["hard_language_loss"],
                    recon_loss.device,
                    recon_loss.dtype,
                )
                auxiliary_losses["hard_language_loss"] = hard_language_loss
                combined_language_loss = combined_language_loss + hard_weight * hard_language_loss
            auxiliary_losses["language_loss"] = combined_language_loss
            total_loss = total_loss + combined_language_loss

    if codebook_diversity_weight > 0:
        auxiliary_losses["codebook_diversity_loss"] = codebook_diversity_loss
        total_loss = total_loss + codebook_diversity_weight * codebook_diversity_loss

    handled_loss_names = {
        "quantizer_aux_loss",
        "language_loss",
        "soft_language_loss",
        "hard_language_loss",
        "codebook_diversity_loss",
    }
    for loss_name, loss_value in auxiliary_losses.items():
        if loss_name in handled_loss_names:
            continue
        loss_value = _to_scalar_tensor(loss_value, recon_loss.device, recon_loss.dtype)
        auxiliary_losses[loss_name] = loss_value
        total_loss = total_loss + loss_cfg.get(_loss_weight_key(loss_name), 0.0) * loss_value

    usage_stats = dict(outputs.get("usage_stats", {}))
    hard_code_usage = usage_stats.get("hard_code_usage", usage_stats.get("code_usage", outputs.get("code_usage")))
    if hard_code_usage is None:
        raise ValueError("Model outputs must include usage_stats.code_usage or code_usage.")

    perplexity = _to_scalar_tensor(
        usage_stats.get("perplexity", outputs.get("perplexity")),
        device=recon_loss.device,
        dtype=recon_loss.dtype,
    )

    losses = {
        "loss": total_loss,
        "recon_loss": recon_loss,
        "quantizer_aux_loss": quantizer_aux_loss,
        "commitment_loss": quantizer_aux_loss,
        "perplexity": perplexity,
        "code_usage": hard_code_usage,
    }

    soft_code_usage = usage_stats.get("soft_code_usage")
    if soft_code_usage is not None:
        losses["soft_code_usage"] = soft_code_usage

    for loss_name, loss_value in auxiliary_losses.items():
        losses[loss_name] = loss_value

    for metric_name, metric_value in usage_stats.items():
        if metric_name in {"code_usage", "hard_code_usage", "soft_code_usage", "perplexity"}:
            continue
        losses[metric_name] = metric_value

    return outputs, losses


def run_epoch(
    model: VQCodebookModel,
    dataloader,
    device: torch.device,
    loss_cfg: Dict[str, float],
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip_norm: float | None = None,
    max_batches: int | None = None,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)

    aggregates = defaultdict(list)
    usage_totals = None
    soft_usage_totals = None

    with torch.set_grad_enabled(training):
        for batch_index, batch in enumerate(dataloader, start=1):
            batch = move_batch_to_device(batch, device)
            _, losses = compute_losses(model, batch, loss_cfg)

            if training:
                optimizer.zero_grad(set_to_none=True)
                losses["loss"].backward()
                if grad_clip_norm is not None and grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

            for key, value in losses.items():
                if key in {"code_usage", "soft_code_usage"}:
                    continue
                if isinstance(value, torch.Tensor):
                    if value.ndim != 0:
                        continue
                    aggregates[key].append(value.detach().item())
                elif isinstance(value, (float, int)):
                    aggregates[key].append(float(value))

            usage = losses["code_usage"].detach().cpu().numpy()
            usage_totals = usage if usage_totals is None else usage_totals + usage

            soft_usage = losses.get("soft_code_usage")
            if soft_usage is not None:
                soft_usage_np = soft_usage.detach().cpu().numpy()
                soft_usage_totals = soft_usage_np if soft_usage_totals is None else soft_usage_totals + soft_usage_np

            if max_batches is not None and batch_index >= max_batches:
                break

    usage_distribution = usage_totals / max(float(usage_totals.sum()), 1.0)
    active_codes = int((usage_totals > 0).sum())

    summary = {key: float(np.mean(values)) for key, values in aggregates.items()}
    summary["active_codes"] = active_codes
    summary["code_usage_distribution"] = usage_distribution.tolist()

    if soft_usage_totals is not None:
        soft_usage_distribution = soft_usage_totals / max(float(soft_usage_totals.sum()), 1.0)
        summary["soft_code_usage_distribution"] = soft_usage_distribution.tolist()

    return summary


def checkpoint_payload(
    model: VQCodebookModel,
    config: Dict,
    train_dataset,
    metrics: Dict[str, float],
) -> Dict:
    return {
        "model_state_dict": model.state_dict(),
        "config": config,
        "metrics": metrics,
        "model_metadata": model.model_metadata(),
        "normalization": {
            "state_mean": train_dataset.state_mean,
            "state_std": train_dataset.state_std,
        },
        "splits": {
            "train_indices": train_dataset.split_indices,
        },
    }

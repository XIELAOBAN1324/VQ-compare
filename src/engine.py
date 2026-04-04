from __future__ import annotations

from collections import defaultdict
from typing import Dict

import numpy as np
import torch

from src.model import VQCodebookModel


def move_batch_to_device(batch, device: torch.device):
    langs, states, actions, mask = batch
    return list(langs), states.to(device), actions.to(device), mask.to(device)


def compute_losses(
    model: VQCodebookModel,
    batch,
    loss_cfg: Dict[str, float],
):
    langs, states, actions, mask = batch
    outputs = model(langs, states, actions, mask)
    recon_loss = model.reconstruction_loss(outputs["action_recon"], actions, mask)
    quantizer_aux_loss = outputs["quantizer_aux_loss"]
    language_loss = model.language_loss(outputs)
    codebook_diversity_weight = loss_cfg.get("codebook_diversity_weight", 0.0)
    codebook_diversity_loss = torch.zeros((), device=recon_loss.device)
    if codebook_diversity_weight > 0:
        codebook_diversity_loss = model.codebook_diversity_loss(
            loss_type=loss_cfg.get("codebook_diversity_type", "cosine_margin"),
            margin=loss_cfg.get("codebook_diversity_margin", 0.0),
        )
    quantizer_aux_weight = loss_cfg.get("quantizer_aux_weight", loss_cfg.get("commitment_weight", 1.0))
    total_loss = recon_loss + quantizer_aux_weight * quantizer_aux_loss
    total_loss = total_loss + loss_cfg.get("language_weight", 0.0) * language_loss
    total_loss = total_loss + codebook_diversity_weight * codebook_diversity_loss

    losses = {
        "loss": total_loss,
        "recon_loss": recon_loss,
        "quantizer_aux_loss": quantizer_aux_loss,
        "commitment_loss": quantizer_aux_loss,
        "perplexity": outputs["perplexity"],
        "code_usage": outputs["code_usage"],
    }
    if model.use_language:
        losses["language_loss"] = language_loss
    if codebook_diversity_weight > 0:
        losses["codebook_diversity_loss"] = codebook_diversity_loss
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

            metric_keys = (
                "loss",
                "recon_loss",
                "quantizer_aux_loss",
                "commitment_loss",
                "perplexity",
                "language_loss",
                "codebook_diversity_loss",
            )
            for key in metric_keys:
                if key not in losses:
                    continue
                aggregates[key].append(losses[key].detach().item())

            usage = losses["code_usage"].detach().cpu().numpy()
            usage_totals = usage if usage_totals is None else usage_totals + usage

            if max_batches is not None and batch_index >= max_batches:
                break

    usage_distribution = usage_totals / max(float(usage_totals.sum()), 1.0)
    active_codes = int((usage_totals > 0).sum())

    summary = {key: float(np.mean(values)) for key, values in aggregates.items()}
    summary["active_codes"] = active_codes
    summary["code_usage_distribution"] = usage_distribution.tolist()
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

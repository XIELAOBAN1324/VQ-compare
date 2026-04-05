from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class SoftQuantizerOutput:
    projected_latents: torch.Tensor
    posterior_probs: torch.Tensor
    soft_codes: torch.Tensor
    hard_indices: torch.Tensor
    hard_codes: torch.Tensor
    temperature: torch.Tensor


def normalized_entropy(probabilities: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    probs = probabilities.clamp_min(eps)
    entropy = -(probs * probs.log()).sum(dim=dim)
    support_size = probabilities.size(dim)
    if support_size <= 1:
        return torch.zeros_like(entropy)
    return entropy / torch.log(torch.tensor(float(support_size), device=probabilities.device))


def effective_support_size(probabilities: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    return 1.0 / probabilities.clamp_min(eps).pow(2).sum(dim=dim)


def hard_usage_statistics(indices: torch.Tensor, num_codes: int) -> tuple[torch.Tensor, torch.Tensor]:
    flat_indices = indices.reshape(-1).long()
    counts = torch.bincount(flat_indices, minlength=num_codes).float()
    probs = counts / counts.sum().clamp(min=1.0)
    perplexity = torch.exp(-(probs * (probs + 1e-8).log()).sum())
    return counts, perplexity


class SoftVectorQuantizer(nn.Module):
    def __init__(
        self,
        dim: int,
        num_codes: int,
        codebook_dim: int | None = None,
        temperature: float = 1.0,
        similarity: str = "cosine",
        learnable_temperature: bool = False,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if num_codes is None or int(num_codes) <= 1:
            raise ValueError(f"SoftVQ requires num_codes > 1, got {num_codes}.")

        internal_dim = int(codebook_dim or dim)
        self.num_codes = int(num_codes)
        self.input_dim = int(dim)
        self.codebook_dim = internal_dim
        self.output_dim = int(dim)
        self.similarity = similarity.lower()
        self.eps = float(eps)

        self.project_in = nn.Identity() if self.input_dim == internal_dim else nn.Linear(self.input_dim, internal_dim)
        self.project_out = nn.Identity() if internal_dim == self.output_dim else nn.Linear(internal_dim, self.output_dim)
        self.codebook = nn.Parameter(torch.randn(self.num_codes, internal_dim) * 0.02)

        if learnable_temperature:
            if temperature <= 0:
                raise ValueError(f"temperature must be > 0, got {temperature}.")
            self.log_temperature = nn.Parameter(torch.log(torch.tensor(float(temperature))))
        else:
            self.register_buffer("fixed_temperature", torch.tensor(float(max(temperature, 1e-4))))
            self.log_temperature = None

    def temperature(self) -> torch.Tensor:
        if self.log_temperature is not None:
            return self.log_temperature.exp().clamp_min(1e-4)
        return self.fixed_temperature

    def set_temperature(self, temperature: float | torch.Tensor) -> None:
        if self.log_temperature is not None:
            raise RuntimeError("Cannot set temperature manually when learnable_temperature=True.")
        if isinstance(temperature, torch.Tensor):
            temperature = float(temperature.detach().item())
        self.fixed_temperature.fill_(max(float(temperature), 1e-4))

    def _compute_logits(self, latents: torch.Tensor) -> torch.Tensor:
        temperature = self.temperature()
        if self.similarity == "cosine":
            normalized_latents = F.normalize(latents, dim=-1)
            normalized_codebook = F.normalize(self.codebook, dim=-1)
            return normalized_latents @ normalized_codebook.t() / temperature
        if self.similarity in {"l2", "euclidean"}:
            distances = torch.cdist(latents.reshape(-1, latents.size(-1)), self.codebook)
            logits = -distances.reshape(*latents.shape[:-1], self.num_codes)
            return logits / temperature
        raise ValueError(f"Unsupported SoftVQ similarity: {self.similarity}")

    def forward(self, latents: torch.Tensor) -> SoftQuantizerOutput:
        projected_latents = self.project_in(latents)
        logits = self._compute_logits(projected_latents)
        posterior_probs = logits.softmax(dim=-1)

        soft_codes_internal = posterior_probs @ self.codebook
        hard_indices = posterior_probs.argmax(dim=-1)
        hard_codes_internal = self.codebook[hard_indices.long()]

        soft_codes = self.project_out(soft_codes_internal)
        hard_codes = self.project_out(hard_codes_internal)
        return SoftQuantizerOutput(
            projected_latents=projected_latents,
            posterior_probs=posterior_probs,
            soft_codes=soft_codes,
            hard_indices=hard_indices.long(),
            hard_codes=hard_codes,
            temperature=self.temperature(),
        )

    def lookup(self, indices: torch.Tensor) -> torch.Tensor:
        return self.project_out(self.codebook[indices.long()])

    def lookup_all(self) -> torch.Tensor:
        return self.project_out(self.codebook)

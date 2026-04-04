from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from torch import nn
from vector_quantize_pytorch import VectorQuantize


@dataclass
class QuantizerOutput:
    quantized: torch.Tensor
    indices: torch.Tensor
    commitment_loss: torch.Tensor
    perplexity: torch.Tensor
    code_usage: torch.Tensor

    def as_dict(self) -> Dict[str, torch.Tensor]:
        return {
            "quantized": self.quantized,
            "indices": self.indices,
            "commitment_loss": self.commitment_loss,
            "perplexity": self.perplexity,
            "code_usage": self.code_usage,
        }


class BaseEMAVectorQuantizer(nn.Module):
    def __init__(
        self,
        dim: int,
        codebook_dim: int,
        num_codes: int,
        decay: float = 0.99,
        kmeans_init: bool = True,
        commitment_weight: float = 1.0,
        rotation_trick: bool = False,
        layernorm_after_project_in: bool = False,
        input_adapter: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.num_codes = num_codes
        self.variant = "rotation_trick" if rotation_trick else "standard"
        self.input_adapter = input_adapter
        self.vq = VectorQuantize(
            dim=dim,
            codebook_size=num_codes,
            codebook_dim=codebook_dim,
            decay=decay,
            commitment_weight=commitment_weight,
            kmeans_init=kmeans_init,
            rotation_trick=rotation_trick,
            layernorm_after_project_in=layernorm_after_project_in,
        )

    def forward(self, latents: torch.Tensor) -> QuantizerOutput:
        if self.input_adapter is not None:
            latents = self.input_adapter(latents)
        quantized, indices, commitment_loss = self.vq(latents)
        counts = torch.bincount(indices, minlength=self.num_codes).float()
        probs = counts / counts.sum().clamp(min=1.0)
        perplexity = torch.exp(-(probs * (probs + 1e-8).log()).sum())
        return QuantizerOutput(
            quantized=quantized,
            indices=indices,
            commitment_loss=commitment_loss,
            perplexity=perplexity,
            code_usage=counts,
        )

    def lookup(self, indices: torch.Tensor) -> torch.Tensor:
        return self.vq.get_output_from_indices(indices)


class StandardEMAVectorQuantizer(BaseEMAVectorQuantizer):
    def __init__(self, **kwargs) -> None:
        super().__init__(rotation_trick=False, **kwargs)


class RotationAdapter(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_mult: float = 2.0,
        residual_scale: float = 0.35,
    ) -> None:
        super().__init__()
        hidden_dim = max(dim, int(dim * hidden_mult))
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )
        scale = torch.tensor(float(residual_scale)).atanh()
        self.scale_param = nn.Parameter(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.net(self.norm(x))
        return x + residual * torch.tanh(self.scale_param)


class RotationTrickEMAVectorQuantizer(BaseEMAVectorQuantizer):
    def __init__(
        self,
        dim: int,
        codebook_dim: int,
        num_codes: int,
        decay: float = 0.99,
        kmeans_init: bool = True,
        commitment_weight: float = 1.0,
        layernorm_after_project_in: bool = False,
        use_adapter: bool = False,
        adapter_hidden_mult: float = 2.0,
        adapter_residual_scale: float = 0.35,
    ) -> None:
        adapter = None
        if use_adapter:
            adapter = RotationAdapter(
                dim=dim,
                hidden_mult=adapter_hidden_mult,
                residual_scale=adapter_residual_scale,
            )
        super().__init__(
            dim=dim,
            codebook_dim=codebook_dim,
            num_codes=num_codes,
            decay=decay,
            kmeans_init=kmeans_init,
            commitment_weight=commitment_weight,
            rotation_trick=True,
            layernorm_after_project_in=layernorm_after_project_in,
            input_adapter=adapter,
        )


def build_quantizer(
    variant: str,
    dim: int,
    codebook_dim: int,
    num_codes: int,
    decay: float = 0.99,
    kmeans_init: bool = True,
    commitment_weight: float = 1.0,
    layernorm_after_project_in: bool = False,
    use_adapter: bool = False,
    adapter_hidden_mult: float = 2.0,
    adapter_residual_scale: float = 0.35,
) -> BaseEMAVectorQuantizer:
    variant = variant.lower()
    common_kwargs = {
        "dim": dim,
        "codebook_dim": codebook_dim,
        "num_codes": num_codes,
        "decay": decay,
        "kmeans_init": kmeans_init,
        "commitment_weight": commitment_weight,
        "layernorm_after_project_in": layernorm_after_project_in,
    }

    if variant in {"standard", "ema"}:
        return StandardEMAVectorQuantizer(**common_kwargs)
    if variant in {"rotation_trick", "rotation", "rot"}:
        return RotationTrickEMAVectorQuantizer(
            **common_kwargs,
            use_adapter=use_adapter,
            adapter_hidden_mult=adapter_hidden_mult,
            adapter_residual_scale=adapter_residual_scale,
        )

    raise ValueError(f"Unsupported VQ variant: {variant}")

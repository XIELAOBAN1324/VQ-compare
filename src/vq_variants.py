from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Dict, Sequence

import torch
from torch import nn
from vector_quantize_pytorch import FSQ, VectorQuantize


@dataclass
class QuantizerOutput:
    quantized: torch.Tensor
    indices: torch.Tensor
    quantizer_aux_loss: torch.Tensor
    perplexity: torch.Tensor
    code_usage: torch.Tensor

    def as_dict(self) -> Dict[str, torch.Tensor]:
        return {
            "quantized": self.quantized,
            "indices": self.indices,
            "quantizer_aux_loss": self.quantizer_aux_loss,
            "commitment_loss": self.quantizer_aux_loss,
            "perplexity": self.perplexity,
            "code_usage": self.code_usage,
        }


def usage_statistics(indices: torch.Tensor, num_codes: int) -> tuple[torch.Tensor, torch.Tensor]:
    flat_indices = indices.reshape(-1).long()
    counts = torch.bincount(flat_indices, minlength=num_codes).float()
    probs = counts / counts.sum().clamp(min=1.0)
    perplexity = torch.exp(-(probs * (probs + 1e-8).log()).sum())
    return counts, perplexity


class BaseQuantizer(nn.Module):
    num_codes: int
    variant: str

    def lookup(self, indices: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class BaseEMAVectorQuantizer(BaseQuantizer):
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
        indices = indices.long()
        counts, perplexity = usage_statistics(indices, self.num_codes)
        return QuantizerOutput(
            quantized=quantized,
            indices=indices,
            quantizer_aux_loss=commitment_loss,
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


class FSQQuantizer(BaseQuantizer):
    def __init__(
        self,
        dim: int,
        levels: Sequence[int],
        num_codes: int | None = None,
        num_codebooks: int = 1,
        preserve_symmetry: bool = False,
        projection_has_bias: bool = True,
        noise_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        normalized_levels = tuple(int(level) for level in levels)
        if not normalized_levels:
            raise ValueError("FSQ requires a non-empty fsq_levels configuration.")
        if any(level <= 1 for level in normalized_levels):
            raise ValueError(f"FSQ levels must all be > 1, got {normalized_levels}.")
        if num_codebooks != 1:
            raise ValueError("The current old-path analysis only supports fsq_num_codebooks=1.")

        effective_num_codes = int(prod(normalized_levels))
        if num_codes is not None and int(num_codes) != effective_num_codes:
            raise ValueError(
                f"FSQ levels {normalized_levels} imply {effective_num_codes} codes, "
                f"but config requested num_codes={num_codes}."
            )

        self.num_codes = effective_num_codes
        self.variant = "fsq"
        self.levels = normalized_levels
        self.fsq = FSQ(
            levels=list(normalized_levels),
            dim=dim,
            num_codebooks=num_codebooks,
            preserve_symmetry=preserve_symmetry,
            projection_has_bias=projection_has_bias,
            noise_dropout=noise_dropout,
            return_indices=True,
        )

    def forward(self, latents: torch.Tensor) -> QuantizerOutput:
        quantized, indices = self.fsq(latents.unsqueeze(1))
        quantized = quantized.squeeze(1)
        indices = indices.squeeze(1).long()
        counts, perplexity = usage_statistics(indices, self.num_codes)
        quantizer_aux_loss = torch.zeros((), device=latents.device, dtype=latents.dtype)
        return QuantizerOutput(
            quantized=quantized,
            indices=indices,
            quantizer_aux_loss=quantizer_aux_loss,
            perplexity=perplexity,
            code_usage=counts,
        )

    def lookup(self, indices: torch.Tensor) -> torch.Tensor:
        return self.fsq.indices_to_codes(indices.long())


def build_quantizer(
    variant: str,
    dim: int,
    codebook_dim: int | None = None,
    num_codes: int | None = None,
    decay: float = 0.99,
    kmeans_init: bool = True,
    commitment_weight: float = 1.0,
    layernorm_after_project_in: bool = False,
    use_adapter: bool = False,
    adapter_hidden_mult: float = 2.0,
    adapter_residual_scale: float = 0.35,
    fsq_levels: Sequence[int] | None = None,
    fsq_num_codebooks: int = 1,
    fsq_preserve_symmetry: bool = False,
    fsq_projection_has_bias: bool = True,
    fsq_noise_dropout: float = 0.0,
) -> BaseQuantizer:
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

    if variant in {"standard", "ema", "ema_vq"}:
        if codebook_dim is None or num_codes is None:
            raise ValueError("EMA-VQ quantizers require both codebook_dim and num_codes.")
        return StandardEMAVectorQuantizer(**common_kwargs)
    if variant in {"rotation_trick", "rotation", "rot"}:
        if codebook_dim is None or num_codes is None:
            raise ValueError("Rotation-trick quantizers require both codebook_dim and num_codes.")
        return RotationTrickEMAVectorQuantizer(
            **common_kwargs,
            use_adapter=use_adapter,
            adapter_hidden_mult=adapter_hidden_mult,
            adapter_residual_scale=adapter_residual_scale,
        )
    if variant in {"fsq", "finite_scalar_quantization"}:
        if fsq_levels is None:
            raise ValueError("FSQ quantizers require fsq_levels to be set.")
        return FSQQuantizer(
            dim=dim,
            levels=fsq_levels,
            num_codes=num_codes,
            num_codebooks=fsq_num_codebooks,
            preserve_symmetry=fsq_preserve_symmetry,
            projection_has_bias=fsq_projection_has_bias,
            noise_dropout=fsq_noise_dropout,
        )

    raise ValueError(f"Unsupported VQ variant: {variant}")

from __future__ import annotations

import math
from typing import Any, Dict, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, AutoTokenizer

from src.softvq import (SoftVectorQuantizer, effective_support_size,
                        hard_usage_statistics, normalized_entropy)
from src.vq_variants import build_quantizer


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(values.dtype)
    while weights.ndim < values.ndim:
        weights = weights.unsqueeze(-1)
    return (values * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)


def average_pairwise_cosine(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if values.ndim != 3:
        return torch.zeros((), device=values.device)

    normalized = F.normalize(values, dim=-1)
    similarity = normalized @ normalized.transpose(-1, -2)
    valid = mask.bool()
    pair_mask = valid.unsqueeze(1) & valid.unsqueeze(2)
    offdiag = ~torch.eye(values.size(1), dtype=torch.bool, device=values.device).unsqueeze(0)
    pair_mask = pair_mask & offdiag
    pair_counts = pair_mask.sum(dim=(-1, -2))
    if int((pair_counts > 0).sum().item()) == 0:
        return torch.zeros((), device=values.device)
    per_chunk = (similarity * pair_mask.to(similarity.dtype)).sum(dim=(-1, -2)) / pair_counts.clamp(min=1)
    return per_chunk[pair_counts > 0].mean()


def mean_top1_margin(probabilities: torch.Tensor) -> torch.Tensor:
    if probabilities.ndim == 0 or probabilities.size(-1) <= 1:
        return torch.zeros((), device=probabilities.device, dtype=probabilities.dtype)
    top2 = probabilities.topk(k=2, dim=-1).values
    return (top2[..., 0] - top2[..., 1]).mean()


def hard_soft_agreement(soft_codes: torch.Tensor, hard_codes: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(soft_codes, hard_codes, dim=-1).mean()


def kl_to_uniform(probabilities: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if probabilities.ndim == 0:
        return torch.zeros((), device=probabilities.device, dtype=probabilities.dtype)
    num_codes = probabilities.size(-1)
    probs = probabilities.clamp_min(eps)
    return (probs * (probs.log() + math.log(float(num_codes)))).sum(dim=-1).mean()


class LMWrapper(nn.Module):
    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        normalize: bool = True,
        local_files_only: bool = True,
        train_lm: bool = False,
    ) -> None:
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        self.lm = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)
        self.normalize = normalize
        self.train_lm = train_lm
        self.dim = self.lm.config.hidden_size
        self._cache: dict[str, torch.Tensor] = {}

        if not train_lm:
            self.lm.eval()
            for parameter in self.lm.parameters():
                parameter.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.train_lm:
            self.lm.eval()
        return self

    def _pool(self, hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        if self.lm.config.model_type == "distilbert":
            pooled = hidden_state[:, 0]
        else:
            mask = attention_mask.unsqueeze(-1)
            pooled = (hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        if self.normalize:
            pooled = F.normalize(pooled, dim=-1)
        return pooled

    def _encode_batch(self, texts: Sequence[str], device: torch.device) -> torch.Tensor:
        tokens = self.tokenizer(
            list(texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        tokens = {key: value.to(device) for key, value in tokens.items()}
        outputs = self.lm(**tokens)
        return self._pool(outputs.last_hidden_state, tokens["attention_mask"])

    def forward(self, texts: Sequence[str], device: torch.device) -> torch.Tensor:
        if self.train_lm:
            return self._encode_batch(texts, device)

        self.lm.eval()
        missing = [text for text in texts if text not in self._cache]
        if missing:
            with torch.no_grad():
                encoded = self._encode_batch(missing, device)
            for text, embedding in zip(missing, encoded):
                self._cache[text] = embedding.detach().cpu()

        stacked = torch.stack([self._cache[text] for text in texts], dim=0)
        return stacked.to(device)


class SequenceEncoder(nn.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_size: int,
        option_dim: int,
    ) -> None:
        super().__init__()
        if state_dim / action_dim > 10:
            self.embed_state = nn.Linear(state_dim, hidden_size)
            self.embed_action = nn.Linear(action_dim, hidden_size)
            input_size = hidden_size * 2
        else:
            self.embed_state = nn.Identity()
            self.embed_action = nn.Identity()
            input_size = state_dim + action_dim

        self.rnn = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Linear(hidden_size, option_dim),
        )

    def encode_sequence_features(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        embedded_states = self.embed_state(states)
        embedded_actions = self.embed_action(actions)
        sequence = torch.cat([embedded_states, embedded_actions], dim=-1)
        outputs, _ = self.rnn(sequence)
        return outputs

    def forward(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.encode_sequence_features(states, actions)
        lengths = mask.sum(dim=1).long().clamp(min=1)
        last_hidden = outputs[torch.arange(outputs.size(0), device=outputs.device), lengths - 1]
        return self.proj(last_hidden)

    def forward_sequence(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        return self.proj(self.encode_sequence_features(states, actions))


class MLPSubsequenceDecoder(nn.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_size: int,
        option_dim: int,
    ) -> None:
        super().__init__()
        if state_dim / option_dim > 10:
            self.embed_state = nn.Linear(state_dim, hidden_size)
            self.embed_option = nn.Linear(option_dim, hidden_size)
            state_repr_dim = hidden_size
            option_repr_dim = hidden_size
        else:
            self.embed_state = nn.Identity()
            self.embed_option = nn.Identity()
            state_repr_dim = state_dim
            option_repr_dim = option_dim

        self.head = nn.Sequential(
            nn.Linear(state_repr_dim + option_repr_dim, hidden_size),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Linear(hidden_size, hidden_size),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Linear(hidden_size, hidden_size),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Linear(hidden_size, action_dim),
        )

    def forward(self, states: torch.Tensor, options: torch.Tensor) -> torch.Tensor:
        encoded_states = self.embed_state(states)
        encoded_options = self.embed_option(options)
        features = torch.cat([encoded_states, encoded_options], dim=-1)
        batch_size, horizon, feature_dim = features.shape
        return self.head(features.reshape(batch_size * horizon, feature_dim)).reshape(batch_size, horizon, -1)


class LanguageAlignmentHead(nn.Module):
    def __init__(
        self,
        option_dim: int,
        lang_dim: int,
        hidden_size: int,
        loss_type: str = "clip",
    ) -> None:
        super().__init__()
        self.loss_type = loss_type
        self.project = nn.Sequential(
            nn.Linear(option_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, lang_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, options: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.project(options), dim=-1)

    def loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "mse":
            return F.mse_loss(predictions, targets)
        if self.loss_type == "cosine":
            return (1 - F.cosine_similarity(predictions, targets, dim=-1)).mean()

        logits = predictions @ targets.t()
        logits = logits * self.logit_scale.exp()
        labels = torch.arange(logits.size(0), device=logits.device)
        return 0.5 * (
            F.cross_entropy(logits, labels)
            + F.cross_entropy(logits.t(), labels)
        )


class VQCodebookModel(nn.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_size: int,
        option_dim: int,
        codebook_dim: int | None = None,
        num_codes: int | None = None,
        model_family: str = "old_path",
        quantizer_family: str | None = None,
        vq_variant: str | None = "standard",
        vq_decay: float = 0.99,
        vq_layernorm_after_project_in: bool = False,
        vq_use_adapter: bool = False,
        vq_adapter_hidden_mult: float = 2.0,
        vq_adapter_residual_scale: float = 0.35,
        fsq_levels: Sequence[int] | None = None,
        fsq_num_codebooks: int = 1,
        fsq_preserve_symmetry: bool = False,
        fsq_projection_has_bias: bool = True,
        fsq_noise_dropout: float = 0.0,
        path_variant: str | None = None,
        variant: str | None = None,
        temperature: float = 1.0,
        temperature_start: float | None = None,
        temperature_end: float | None = None,
        temperature_schedule: str = "none",
        similarity: str = "cosine",
        learnable_temperature: bool = False,
        analysis_projection: str = "argmax",
        token_reduction: str = "mean",
        language_view: str = "soft",
        language_strategy: str | None = None,
        hard_language_start_ratio: float = 0.7,
        use_language: bool = True,
        lm_model_name: str = "distilbert-base-uncased",
        train_lm: bool = False,
        local_files_only: bool = True,
        language_loss_type: str = "clip",
    ) -> None:
        super().__init__()
        self.model_family = model_family.lower()
        if self.model_family not in {"old_path", "new_path"}:
            raise ValueError(f"Unsupported model_family: {model_family}")

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_size = hidden_size
        self.option_dim = option_dim
        self.codebook_dim = int(codebook_dim or option_dim)
        self.num_codes = int(num_codes) if num_codes is not None else None

        self.encoder = SequenceEncoder(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_size=hidden_size,
            option_dim=option_dim,
        )
        self.decoder = MLPSubsequenceDecoder(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_size=hidden_size,
            option_dim=option_dim,
        )

        self.path_variant = ""
        self.quantizer = None
        self.soft_quantizer = None
        self.quantizer_family = None
        self.analysis_projection = analysis_projection
        self.token_reduction = token_reduction.lower()
        self.language_view = "soft"
        self.language_strategy = "soft_only"
        self.hard_language_start_ratio = float(hard_language_start_ratio)
        self.learnable_temperature = bool(learnable_temperature)
        self.temperature_schedule = str(temperature_schedule).lower()
        self.temperature_start = float(temperature_start if temperature_start is not None else temperature)
        self.temperature_end = float(temperature_end if temperature_end is not None else self.temperature_start)

        if self.model_family == "old_path":
            selected_quantizer = (quantizer_family or vq_variant or "standard").lower()
            self.quantizer = build_quantizer(
                variant=selected_quantizer,
                dim=option_dim,
                codebook_dim=codebook_dim,
                num_codes=num_codes,
                decay=vq_decay,
                layernorm_after_project_in=vq_layernorm_after_project_in,
                use_adapter=vq_use_adapter,
                adapter_hidden_mult=vq_adapter_hidden_mult,
                adapter_residual_scale=vq_adapter_residual_scale,
                fsq_levels=fsq_levels,
                fsq_num_codebooks=fsq_num_codebooks,
                fsq_preserve_symmetry=fsq_preserve_symmetry,
                fsq_projection_has_bias=fsq_projection_has_bias,
                fsq_noise_dropout=fsq_noise_dropout,
            )
            self.quantizer_family = self.quantizer.variant
            self.path_variant = self.quantizer_family
            self.analysis_projection = "native_hard_code"
            self.effective_num_codes = int(self.quantizer.num_codes)
        else:
            selected_variant = (path_variant or variant or "softvq_lite").lower()
            if selected_variant not in {"softvq_lite", "softvq_token"}:
                raise ValueError(f"Unsupported new_path variant: {selected_variant}")
            if self.num_codes is None:
                raise ValueError("new_path models require num_codes to be set.")
            requested_language_view = str(language_view).lower()
            if requested_language_view not in {"soft", "hard", "dual"}:
                raise ValueError(f"Unsupported language_view: {language_view}")
            if language_strategy is None:
                strategy_by_view = {
                    "soft": "soft_only",
                    "hard": "hard_only",
                    "dual": "dual_sync",
                }
                self.language_strategy = strategy_by_view[requested_language_view]
            else:
                self.language_strategy = str(language_strategy).lower()
            if self.language_strategy not in {"soft_only", "hard_only", "dual_sync", "staged_hard"}:
                raise ValueError(f"Unsupported language_strategy: {language_strategy}")
            view_by_strategy = {
                "soft_only": "soft",
                "hard_only": "hard",
                "dual_sync": "dual",
                "staged_hard": "dual",
            }
            self.language_view = view_by_strategy[self.language_strategy]
            if not 0.0 <= self.hard_language_start_ratio <= 1.0:
                raise ValueError(
                    f"hard_language_start_ratio must be in [0, 1], got {hard_language_start_ratio}"
                )
            self.soft_quantizer = SoftVectorQuantizer(
                dim=option_dim,
                num_codes=self.num_codes,
                codebook_dim=self.codebook_dim,
                temperature=self.temperature_start,
                similarity=similarity,
                learnable_temperature=learnable_temperature,
            )
            self.path_variant = selected_variant
            self.quantizer_family = "softvq"
            self.effective_num_codes = self.num_codes
            if self.analysis_projection.lower() != "argmax":
                raise ValueError(f"Unsupported analysis_projection: {analysis_projection}")
            if self.token_reduction not in {"mean"}:
                raise ValueError(f"Unsupported token_reduction: {token_reduction}")
            if self.learnable_temperature and self.temperature_schedule != "none":
                raise ValueError("temperature_schedule is only supported when learnable_temperature=False.")
            if self.temperature_schedule not in {"none", "linear"}:
                raise ValueError(f"Unsupported temperature_schedule: {temperature_schedule}")

        self.use_language = use_language
        if use_language:
            self.lm = LMWrapper(
                model_name=lm_model_name,
                local_files_only=local_files_only,
                train_lm=train_lm,
            )
            self.language_head = LanguageAlignmentHead(
                option_dim=option_dim,
                lang_dim=self.lm.dim,
                hidden_size=hidden_size,
                loss_type=language_loss_type,
            )
        else:
            self.lm = None
            self.language_head = None

    def _expand_decoder_latent(self, states: torch.Tensor, decoder_latent: torch.Tensor) -> torch.Tensor:
        return decoder_latent.unsqueeze(1).expand(-1, states.size(1), -1)

    def current_temperature(self) -> torch.Tensor:
        if self.soft_quantizer is None:
            return torch.zeros((), device=next(self.parameters()).device)
        return self.soft_quantizer.temperature()

    def update_temperature_for_epoch(self, epoch: int, total_epochs: int) -> None:
        if self.soft_quantizer is None or self.learnable_temperature:
            return
        if self.temperature_schedule == "none":
            self.soft_quantizer.set_temperature(self.temperature_start)
            return

        denominator = max(total_epochs - 1, 1)
        progress = min(max(epoch - 1, 0), denominator) / denominator
        temperature = self.temperature_start + progress * (self.temperature_end - self.temperature_start)
        self.soft_quantizer.set_temperature(temperature)

    def update_language_weights_for_epoch(
        self,
        loss_cfg: Dict[str, float],
        epoch: int,
        total_epochs: int,
    ) -> Dict[str, float]:
        adjusted = dict(loss_cfg)
        if self.model_family != "new_path" or self.language_strategy != "staged_hard":
            return adjusted

        pre_hard_epochs = max(1, int(math.floor(total_epochs * self.hard_language_start_ratio)))
        hard_language_weight = float(adjusted.get("hard_language_weight", 0.0))
        soft_language_weight = adjusted.get("soft_language_weight")
        if soft_language_weight is None:
            soft_language_weight = adjusted.get("language_weight", 0.0)
            adjusted["soft_language_weight"] = float(soft_language_weight)
        if epoch <= pre_hard_epochs:
            adjusted["hard_language_weight"] = 0.0
        else:
            adjusted["hard_language_weight"] = hard_language_weight
        adjusted["language_weight"] = 0.0
        return adjusted

    def _compute_language_alignment_loss(
        self,
        options: torch.Tensor,
        langs: Sequence[str],
    ) -> torch.Tensor:
        if not self.use_language:
            return torch.zeros((), device=options.device)

        unique_langs = []
        lang_to_options: dict[str, list[torch.Tensor]] = {}
        for lang, option in zip(langs, options):
            if lang not in lang_to_options:
                unique_langs.append(lang)
                lang_to_options[lang] = []
            lang_to_options[lang].append(option)

        grouped_options = torch.stack(
            [torch.stack(lang_to_options[lang], dim=0).mean(dim=0) for lang in unique_langs],
            dim=0,
        )
        language_targets = self.lm(unique_langs, grouped_options.device)
        language_preds = self.language_head(grouped_options)
        return self.language_head.loss(language_preds, language_targets)

    def language_losses(self, outputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if not self.use_language:
            return {}

        langs = outputs["langs"]
        soft_loss = self._compute_language_alignment_loss(outputs["decoder_latent"], langs)
        if self.model_family == "old_path" or self.language_strategy == "soft_only":
            return {"language_loss": soft_loss}

        hard_latent = outputs.get("hard_language_latent")
        if hard_latent is None:
            hard_latent = outputs["decoder_latent"]
        hard_loss = self._compute_language_alignment_loss(hard_latent, langs)
        if self.language_strategy == "hard_only":
            return {"language_loss": hard_loss}
        return {
            "soft_language_loss": soft_loss,
            "hard_language_loss": hard_loss,
        }

    def _base_outputs(
        self,
        langs: Sequence[str],
        action_reconstruction: torch.Tensor,
        encoder_latent: torch.Tensor,
        decoder_latent: torch.Tensor,
        analysis_view: Dict[str, torch.Tensor | str],
        usage_stats: Dict[str, torch.Tensor],
        auxiliary_losses: Dict[str, torch.Tensor],
        extra_outputs: Dict[str, torch.Tensor] | None = None,
    ) -> Dict[str, torch.Tensor | Dict[str, torch.Tensor | str] | tuple[str, ...]]:
        outputs: Dict[str, torch.Tensor | Dict[str, torch.Tensor | str] | tuple[str, ...]] = {
            "action_reconstruction": action_reconstruction,
            "action_recon": action_reconstruction,
            "encoder_latent": encoder_latent,
            "latents": encoder_latent,
            "decoder_latent": decoder_latent,
            "langs": tuple(langs),
            "analysis_view": analysis_view,
            "usage_stats": usage_stats,
            "auxiliary_losses": auxiliary_losses,
            "metadata": {
                "model_family": self.model_family,
                "path_variant": self.path_variant,
                "effective_num_codes": self.effective_num_codes,
                "latent_type": "single_hard_code" if self.model_family == "old_path" else self.path_variant,
                "analysis_projection": analysis_view["analysis_projection"],
            },
        }
        if extra_outputs:
            outputs.update(extra_outputs)
        return outputs

    def _forward_old_path(
        self,
        langs: Sequence[str],
        states: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        latents = self.encoder(states, actions, mask)
        quantized = self.quantizer(latents).as_dict()
        decoder_latent = quantized["quantized"]
        reconstructed_actions = self.decoder(states, self._expand_decoder_latent(states, decoder_latent))
        code_indices = quantized["indices"].long()
        soft_assignments = F.one_hot(code_indices, num_classes=self.effective_num_codes).to(decoder_latent.dtype)

        outputs = self._base_outputs(
            langs=langs,
            action_reconstruction=reconstructed_actions,
            encoder_latent=latents,
            decoder_latent=decoder_latent,
            analysis_view={
                "analysis_view": "native_hard_code",
                "analysis_projection": "native_hard_code",
                "code_indices": code_indices,
                "soft_assignments": soft_assignments,
            },
            usage_stats={
                "code_usage": quantized["code_usage"],
                "hard_code_usage": quantized["code_usage"],
                "perplexity": quantized["perplexity"],
            },
            auxiliary_losses={
                "quantizer_aux_loss": quantized["quantizer_aux_loss"],
            },
            extra_outputs={
                **quantized,
                "quantized": decoder_latent,
                "indices": code_indices,
                "posterior_probs": soft_assignments,
                "hard_language_latent": decoder_latent,
            },
        )
        return outputs

    def _forward_new_path_lite(
        self,
        langs: Sequence[str],
        states: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        latents = self.encoder(states, actions, mask)
        soft_output = self.soft_quantizer(latents)
        hard_counts, hard_perplexity = hard_usage_statistics(soft_output.hard_indices, self.effective_num_codes)
        soft_counts = soft_output.posterior_probs.sum(dim=0)
        reconstructed_actions = self.decoder(states, self._expand_decoder_latent(states, soft_output.soft_codes))
        posterior_entropy_loss = normalized_entropy(soft_output.posterior_probs).mean()
        usage_balance_loss = kl_to_uniform(
            soft_output.posterior_probs.mean(dim=0, keepdim=True)
        )

        outputs = self._base_outputs(
            langs=langs,
            action_reconstruction=reconstructed_actions,
            encoder_latent=latents,
            decoder_latent=soft_output.soft_codes,
            analysis_view={
                "analysis_view": "projected_hard_code",
                "analysis_projection": "argmax",
                "code_indices": soft_output.hard_indices,
                "soft_assignments": soft_output.posterior_probs,
            },
            usage_stats={
                "code_usage": hard_counts,
                "hard_code_usage": hard_counts,
                "soft_code_usage": soft_counts,
                "perplexity": hard_perplexity,
                "mean_posterior_entropy": normalized_entropy(soft_output.posterior_probs).mean(),
                "mean_top1_probability": soft_output.posterior_probs.max(dim=-1).values.mean(),
                "mean_top1_margin": mean_top1_margin(soft_output.posterior_probs),
                "effective_support_size": effective_support_size(soft_output.posterior_probs).mean(),
                "soft_usage_entropy": normalized_entropy(
                    soft_counts / soft_counts.sum().clamp(min=1.0)
                ),
                "hard_soft_agreement": hard_soft_agreement(soft_output.soft_codes, soft_output.hard_codes),
                "temperature": self.current_temperature(),
            },
            auxiliary_losses={
                "quantizer_aux_loss": torch.zeros((), device=latents.device, dtype=latents.dtype),
                "posterior_entropy_loss": posterior_entropy_loss,
                "usage_balance_loss": usage_balance_loss,
            },
            extra_outputs={
                "quantized": soft_output.soft_codes,
                "indices": soft_output.hard_indices,
                "posterior_probs": soft_output.posterior_probs,
                "hard_quantized": soft_output.hard_codes,
                "hard_language_latent": soft_output.hard_codes,
                "quantizer_aux_loss": torch.zeros((), device=latents.device, dtype=latents.dtype),
                "commitment_loss": torch.zeros((), device=latents.device, dtype=latents.dtype),
                "perplexity": hard_perplexity,
                "code_usage": hard_counts,
            },
        )
        return outputs

    def _forward_new_path_token(
        self,
        langs: Sequence[str],
        states: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        token_latents = self.encoder.forward_sequence(states, actions)
        soft_output = self.soft_quantizer(token_latents)
        chunk_posterior = masked_mean(soft_output.posterior_probs, mask)
        hard_indices = chunk_posterior.argmax(dim=-1).long()
        hard_counts, hard_perplexity = hard_usage_statistics(hard_indices, self.effective_num_codes)
        soft_counts = chunk_posterior.sum(dim=0)
        decoder_latent = masked_mean(soft_output.soft_codes, mask)
        hard_language_latent = self.soft_quantizer.lookup(hard_indices)
        reconstructed_actions = self.decoder(states, self._expand_decoder_latent(states, decoder_latent))

        outputs = self._base_outputs(
            langs=langs,
            action_reconstruction=reconstructed_actions,
            encoder_latent=token_latents,
            decoder_latent=decoder_latent,
            analysis_view={
                "analysis_view": "projected_hard_code",
                "analysis_projection": "mean_token_posterior_then_argmax",
                "code_indices": hard_indices,
                "soft_assignments": chunk_posterior,
                "token_posteriors": soft_output.posterior_probs,
                "token_mask": mask,
            },
            usage_stats={
                "code_usage": hard_counts,
                "hard_code_usage": hard_counts,
                "soft_code_usage": soft_counts,
                "perplexity": hard_perplexity,
                "mean_posterior_entropy": normalized_entropy(chunk_posterior).mean(),
                "mean_top1_probability": chunk_posterior.max(dim=-1).values.mean(),
                "mean_top1_margin": mean_top1_margin(chunk_posterior),
                "effective_support_size": effective_support_size(chunk_posterior).mean(),
                "soft_usage_entropy": normalized_entropy(
                    soft_counts / soft_counts.sum().clamp(min=1.0)
                ),
                "hard_soft_agreement": hard_soft_agreement(decoder_latent, hard_language_latent),
                "within_chunk_token_agreement": average_pairwise_cosine(soft_output.posterior_probs, mask),
                "temperature": self.current_temperature(),
            },
            auxiliary_losses={
                "quantizer_aux_loss": torch.zeros((), device=token_latents.device, dtype=token_latents.dtype),
            },
            extra_outputs={
                "quantized": decoder_latent,
                "indices": hard_indices,
                "posterior_probs": chunk_posterior,
                "token_posteriors": soft_output.posterior_probs,
                "hard_language_latent": hard_language_latent,
                "quantizer_aux_loss": torch.zeros((), device=token_latents.device, dtype=token_latents.dtype),
                "commitment_loss": torch.zeros((), device=token_latents.device, dtype=token_latents.dtype),
                "perplexity": hard_perplexity,
                "code_usage": hard_counts,
            },
        )
        return outputs

    def forward(
        self,
        langs: Sequence[str],
        states: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if self.model_family == "old_path":
            return self._forward_old_path(langs, states, actions, mask)
        if self.path_variant == "softvq_lite":
            return self._forward_new_path_lite(langs, states, actions, mask)
        return self._forward_new_path_token(langs, states, actions, mask)

    @staticmethod
    def reconstruction_loss(
        reconstructed_actions: torch.Tensor,
        target_actions: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        squared_error = (reconstructed_actions - target_actions).pow(2).mean(dim=-1)
        return (squared_error * mask).sum() / mask.sum().clamp(min=1.0)

    def language_loss(self, outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        language_losses = self.language_losses(outputs)
        if not language_losses:
            return torch.zeros((), device=outputs["decoder_latent"].device)
        return sum(language_losses.values())

    def model_metadata(self) -> Dict[str, Any]:
        metadata: Dict[str, Any] = {
            "model_family": self.model_family,
            "path_variant": self.path_variant,
            "effective_num_codes": self.effective_num_codes,
            "analysis_projection": self.analysis_projection,
            "latent_type": "single_hard_code" if self.model_family == "old_path" else self.path_variant,
            "language_view": self.language_view,
            "language_strategy": self.language_strategy,
        }
        if self.quantizer_family is not None:
            metadata["quantizer_family"] = self.quantizer_family
        if self.model_family == "new_path":
            metadata["quantizer_family"] = "softvq"
            metadata["temperature"] = float(self.current_temperature().detach().item())
            metadata["temperature_schedule"] = self.temperature_schedule
            metadata["hard_language_start_ratio"] = self.hard_language_start_ratio
        if self.model_family == "old_path" and hasattr(self.quantizer, "levels"):
            metadata["fsq_levels"] = list(getattr(self.quantizer, "levels"))
        return metadata

    def _lookup_all_code_vectors(self) -> torch.Tensor:
        if self.model_family == "old_path":
            indices = torch.arange(self.effective_num_codes, device=next(self.parameters()).device)
            return self.quantizer.lookup(indices)
        return self.soft_quantizer.lookup_all()

    def codebook_diversity_loss(
        self,
        loss_type: str = "cosine_margin",
        margin: float = 0.0,
    ) -> torch.Tensor:
        if self.effective_num_codes <= 1:
            return torch.zeros((), device=next(self.parameters()).device)

        code_vectors = self._lookup_all_code_vectors()
        if code_vectors.ndim != 2:
            code_vectors = code_vectors.reshape(self.effective_num_codes, -1)

        normalized = F.normalize(code_vectors, dim=-1)
        cosine = normalized @ normalized.t()
        offdiag_mask = ~torch.eye(self.effective_num_codes, dtype=torch.bool, device=cosine.device)
        offdiag = cosine[offdiag_mask]

        loss_type = loss_type.lower()
        if loss_type == "cosine_squared":
            return offdiag.pow(2).mean()
        if loss_type == "positive_cosine":
            return offdiag.clamp(min=0).mean()
        if loss_type == "cosine_margin":
            return F.relu(offdiag - margin).pow(2).mean()

        raise ValueError(f"Unsupported codebook diversity loss type: {loss_type}")

    @torch.no_grad()
    def collect_analysis_view(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor | str]:
        outputs = self.forward(tuple("" for _ in range(states.size(0))), states, actions, mask)
        analysis_view = dict(outputs["analysis_view"])
        if "token_posteriors" in outputs:
            analysis_view["token_posteriors"] = outputs["token_posteriors"]
        return analysis_view

    @torch.no_grad()
    def encode_to_indices(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.collect_analysis_view(states, actions, mask)["code_indices"]

    @torch.no_grad()
    def decode_from_indices(
        self,
        states: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        if self.model_family == "old_path":
            options = self.quantizer.lookup(indices).unsqueeze(1).expand(-1, states.size(1), -1)
        else:
            options = self.soft_quantizer.lookup(indices).unsqueeze(1).expand(-1, states.size(1), -1)
        return self.decoder(states, options)

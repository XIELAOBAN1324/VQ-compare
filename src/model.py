from __future__ import annotations

from typing import Any, Dict, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, AutoTokenizer

from src.vq_variants import build_quantizer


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
            embeddings = self._encode_batch(texts, device)
            return embeddings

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

    def forward(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        embedded_states = self.embed_state(states)
        embedded_actions = self.embed_action(actions)
        sequence = torch.cat([embedded_states, embedded_actions], dim=-1)
        outputs, _ = self.rnn(sequence)
        lengths = mask.sum(dim=1).long().clamp(min=1)
        last_hidden = outputs[torch.arange(outputs.size(0), device=outputs.device), lengths - 1]
        return self.proj(last_hidden)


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
        use_language: bool = True,
        lm_model_name: str = "distilbert-base-uncased",
        train_lm: bool = False,
        local_files_only: bool = True,
        language_loss_type: str = "clip",
    ) -> None:
        super().__init__()
        self.model_family = model_family.lower()
        if self.model_family != "old_path":
            raise ValueError(f"Unsupported model_family: {model_family}")

        selected_quantizer = (quantizer_family or vq_variant or "standard").lower()
        self.encoder = SequenceEncoder(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_size=hidden_size,
            option_dim=option_dim,
        )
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
        self.effective_num_codes = int(self.quantizer.num_codes)
        self.decoder = MLPSubsequenceDecoder(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_size=hidden_size,
            option_dim=option_dim,
        )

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

    def forward(
        self,
        langs: Sequence[str],
        states: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        latents = self.encoder(states, actions, mask)
        quantized = self.quantizer(latents).as_dict()
        repeated_options = quantized["quantized"].unsqueeze(1).expand(-1, states.size(1), -1)
        reconstructed_actions = self.decoder(states, repeated_options)

        outputs = {
            "action_recon": reconstructed_actions,
            "latents": latents,
            "langs": tuple(langs),
            **quantized,
        }

        return outputs

    @staticmethod
    def reconstruction_loss(
        reconstructed_actions: torch.Tensor,
        target_actions: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        squared_error = (reconstructed_actions - target_actions).pow(2).mean(dim=-1)
        return (squared_error * mask).sum() / mask.sum().clamp(min=1.0)

    def language_loss(self, outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        if not self.use_language:
            return torch.zeros((), device=outputs["quantized"].device)

        unique_langs = []
        lang_to_options: dict[str, list[torch.Tensor]] = {}
        for lang, option in zip(outputs["langs"], outputs["quantized"]):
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

    def model_metadata(self) -> Dict[str, Any]:
        metadata: Dict[str, Any] = {
            "model_family": self.model_family,
            "quantizer_family": self.quantizer_family,
            "effective_num_codes": self.effective_num_codes,
        }
        if hasattr(self.quantizer, "levels"):
            metadata["fsq_levels"] = list(getattr(self.quantizer, "levels"))
        return metadata

    def codebook_diversity_loss(
        self,
        loss_type: str = "cosine_margin",
        margin: float = 0.0,
    ) -> torch.Tensor:
        if self.effective_num_codes <= 1:
            return torch.zeros((), device=next(self.parameters()).device)

        indices = torch.arange(self.effective_num_codes, device=next(self.parameters()).device)
        code_vectors = self.quantizer.lookup(indices)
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
    def encode_to_indices(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        latents = self.encoder(states, actions, mask)
        return self.quantizer(latents).indices

    @torch.no_grad()
    def decode_from_indices(
        self,
        states: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        options = self.quantizer.lookup(indices).unsqueeze(1).expand(-1, states.size(1), -1)
        return self.decoder(states, options)

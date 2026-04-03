from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F
from torch import nn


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


class VectorQuantizer(nn.Module):
    def __init__(
        self,
        dim: int,
        codebook_dim: int,
        num_codes: int,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.codebook_dim = codebook_dim
        self.num_codes = num_codes

        self.project_in = nn.Linear(dim, codebook_dim) if dim != codebook_dim else nn.Identity()
        self.project_out = nn.Linear(codebook_dim, dim) if dim != codebook_dim else nn.Identity()
        self.codebook = nn.Embedding(num_codes, codebook_dim)
        nn.init.uniform_(self.codebook.weight, -1.0 / num_codes, 1.0 / num_codes)

    def forward(self, latents: torch.Tensor) -> Dict[str, torch.Tensor]:
        projected = self.project_in(latents)
        distances = (
            projected.pow(2).sum(dim=1, keepdim=True)
            - 2 * projected @ self.codebook.weight.t()
            + self.codebook.weight.pow(2).sum(dim=1)
        )
        indices = distances.argmin(dim=1)

        quantized_codebook = self.codebook(indices)
        quantized = self.project_out(quantized_codebook)
        quantized_st = latents + (quantized - latents).detach()

        commitment_loss = F.mse_loss(latents, quantized.detach())
        codebook_loss = F.mse_loss(quantized, latents.detach())

        counts = torch.bincount(indices, minlength=self.num_codes).float()
        probs = counts / counts.sum().clamp(min=1.0)
        perplexity = torch.exp(-(probs * (probs + 1e-8).log()).sum())

        return {
            "quantized": quantized_st,
            "indices": indices,
            "commitment_loss": commitment_loss,
            "codebook_loss": codebook_loss,
            "perplexity": perplexity,
            "code_usage": counts,
        }

    def lookup(self, indices: torch.Tensor) -> torch.Tensor:
        return self.project_out(self.codebook(indices))


class SequenceDecoder(nn.Module):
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

        self.rnn = nn.LSTM(input_size=state_repr_dim, hidden_size=hidden_size, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_size + option_repr_dim, hidden_size),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Linear(hidden_size, hidden_size),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Linear(hidden_size, action_dim),
        )

    def forward(
        self,
        states: torch.Tensor,
        options: torch.Tensor,
    ) -> torch.Tensor:
        encoded_states = self.embed_state(states)
        encoded_options = self.embed_option(options)
        decoded_states, _ = self.rnn(encoded_states)
        features = torch.cat([decoded_states, encoded_options], dim=-1)
        return self.head(features)


class VQCodebookModel(nn.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_size: int,
        option_dim: int,
        codebook_dim: int,
        num_codes: int,
    ) -> None:
        super().__init__()
        self.encoder = SequenceEncoder(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_size=hidden_size,
            option_dim=option_dim,
        )
        self.quantizer = VectorQuantizer(
            dim=option_dim,
            codebook_dim=codebook_dim,
            num_codes=num_codes,
        )
        self.decoder = SequenceDecoder(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_size=hidden_size,
            option_dim=option_dim,
        )

    def forward(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        latents = self.encoder(states, actions, mask)
        quantized = self.quantizer(latents)
        repeated_options = quantized["quantized"].unsqueeze(1).expand(-1, states.size(1), -1)
        reconstructed_actions = self.decoder(states, repeated_options)
        return {
            "action_recon": reconstructed_actions,
            "latents": latents,
            **quantized,
        }

    @staticmethod
    def reconstruction_loss(
        reconstructed_actions: torch.Tensor,
        target_actions: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        squared_error = (reconstructed_actions - target_actions).pow(2).mean(dim=-1)
        return (squared_error * mask).sum() / mask.sum().clamp(min=1.0)

    @torch.no_grad()
    def encode_to_indices(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        latents = self.encoder(states, actions, mask)
        return self.quantizer(latents)["indices"]

    @torch.no_grad()
    def decode_from_indices(
        self,
        states: torch.Tensor,
        indices: torch.Tensor,
    ) -> torch.Tensor:
        options = self.quantizer.lookup(indices).unsqueeze(1).expand(-1, states.size(1), -1)
        return self.decoder(states, options)

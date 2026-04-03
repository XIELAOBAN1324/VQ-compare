from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def load_lorel_state_npz(path: str | Path) -> Dict[str, np.ndarray]:
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError(
            f"{path} is not a compact lorel_state .npz file. "
            "Run prepare_data.py to extract a state-only dataset first."
        )

    with np.load(path, allow_pickle=False) as raw:
        states = np.asarray(raw["states"], dtype=np.float32)
        langs = np.asarray(raw["langs"]) if "langs" in raw.files else np.full(len(states), "", dtype="<U1")
        return {
            "states": states,
            "actions": np.asarray(raw["actions"], dtype=np.float32),
            "langs": langs.astype(str),
        }


def build_split_indices(
    num_trajectories: int,
    test_size: int,
    split_seed: int,
) -> Dict[str, np.ndarray]:
    if test_size <= 0 or test_size >= num_trajectories:
        raise ValueError(f"test_size must be in [1, {num_trajectories - 1}], got {test_size}")

    rng = np.random.default_rng(split_seed)
    permutation = rng.permutation(num_trajectories)
    test_indices = np.sort(permutation[:test_size])
    train_indices = np.sort(permutation[test_size:])
    return {"train": train_indices, "test": test_indices}


def compute_state_stats(states: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = states.mean(axis=(0, 1))
    std = states.std(axis=(0, 1))
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def chunk_sequence(
    array: np.ndarray,
    horizon: int,
    pad_value: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    num_traj, traj_len, dim = array.shape
    num_chunks = math.ceil(traj_len / horizon)
    padded_len = num_chunks * horizon

    padded = np.full((num_traj, padded_len, dim), pad_value, dtype=array.dtype)
    padded[:, :traj_len] = array

    mask = np.zeros((num_traj, padded_len), dtype=np.float32)
    mask[:, :traj_len] = 1.0

    padded = padded.reshape(num_traj, num_chunks, horizon, dim)
    mask = mask.reshape(num_traj, num_chunks, horizon)
    return (
        padded.reshape(num_traj * num_chunks, horizon, dim),
        mask.reshape(num_traj * num_chunks, horizon),
    )


@dataclass
class DatasetMetadata:
    split: str
    num_total_trajectories: int
    num_split_trajectories: int
    num_chunks: int
    horizon: int
    state_dim: int
    action_dim: int
    split_seed: int
    test_size: int
    num_unique_langs: int


class LorelStateChunkDataset(Dataset):
    def __init__(
        self,
        data_path: str | Path,
        split: str,
        horizon: int,
        test_size: int,
        split_seed: int,
        normalize_states: bool = False,
        state_mean: np.ndarray | None = None,
        state_std: np.ndarray | None = None,
    ) -> None:
        if split not in {"train", "test"}:
            raise ValueError(f"Unsupported split: {split}")

        raw = load_lorel_state_npz(data_path)
        split_indices = build_split_indices(len(raw["states"]), test_size, split_seed)
        selected = split_indices[split]

        states = raw["states"][selected]
        actions = raw["actions"][selected]
        langs = raw["langs"][selected]

        if normalize_states:
            if state_mean is None or state_std is None:
                state_mean, state_std = compute_state_stats(states)
            states = (states - state_mean) / state_std
        else:
            state_mean = np.zeros(states.shape[-1], dtype=np.float32)
            state_std = np.ones(states.shape[-1], dtype=np.float32)

        states_chunked, mask = chunk_sequence(states, horizon=horizon, pad_value=0.0)
        actions_chunked, _ = chunk_sequence(actions, horizon=horizon, pad_value=0.0)
        num_chunks_per_trajectory = len(states_chunked) // len(selected)

        self.states = torch.from_numpy(states_chunked)
        self.actions = torch.from_numpy(actions_chunked)
        self.mask = torch.from_numpy(mask)
        self.chunk_langs = np.repeat(langs.astype(str), num_chunks_per_trajectory)
        self.state_mean = np.asarray(state_mean, dtype=np.float32)
        self.state_std = np.asarray(state_std, dtype=np.float32)
        self.split_indices = selected
        self.metadata = DatasetMetadata(
            split=split,
            num_total_trajectories=len(raw["states"]),
            num_split_trajectories=len(selected),
            num_chunks=len(states_chunked),
            horizon=horizon,
            state_dim=states.shape[-1],
            action_dim=actions.shape[-1],
            split_seed=split_seed,
            test_size=test_size,
            num_unique_langs=len(np.unique(langs)),
        )

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, index: int) -> Tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.chunk_langs[index], self.states[index], self.actions[index], self.mask[index]

    def split_summary(self) -> Dict[str, int]:
        return {
            "num_total_trajectories": self.metadata.num_total_trajectories,
            "num_split_trajectories": self.metadata.num_split_trajectories,
            "num_chunks": self.metadata.num_chunks,
            "horizon": self.metadata.horizon,
            "state_dim": self.metadata.state_dim,
            "action_dim": self.metadata.action_dim,
            "split_seed": self.metadata.split_seed,
            "test_size": self.metadata.test_size,
            "num_unique_langs": self.metadata.num_unique_langs,
        }

    def analysis_slice(self, num_samples: int | None = None) -> Dict[str, np.ndarray]:
        if num_samples is None:
            num_samples = len(self.states)
        return {
            "langs": self.chunk_langs[:num_samples],
        }

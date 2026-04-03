from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract the lorel_state subset from prep_data.pkl.")
    parser.add_argument("--source", required=True, help="Path to prep_data.pkl.")
    parser.add_argument("--target", required=True, help="Path to the output .npz file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = Path(args.source)
    target = Path(args.target)
    target.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading source dataset: {source}")
    with source.open("rb") as handle:
        raw = pickle.load(handle)

    states = np.asarray(raw["state"], dtype=np.float32)
    actions = np.asarray(raw["actions"], dtype=np.float32)
    langs = np.asarray(raw["langs"])
    np.savez(target, states=states, actions=actions, langs=langs)

    print(f"Saved compact lorel_state dataset to: {target}")
    print(f"states: {states.shape}, actions: {actions.shape}, langs: {langs.shape}")


if __name__ == "__main__":
    main()

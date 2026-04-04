from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.analysis import (build_quality_summary, collect_code_assignments,
                          build_purity_diagnosis,
                          save_semantic_artifacts,
                          summarize_codebook_semantics)
from src.config import clone_config, load_config, write_json
from src.data import LorelStateChunkDataset
from src.engine import run_epoch
from src.model import VQCodebookModel

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a standalone VQ codebook on lorel_state.")
    parser.add_argument("--config", required=True, help="Path to the test YAML config.")
    parser.add_argument("--checkpoint", required=True, help="Path to a model checkpoint.")
    parser.add_argument("--device", default=None, help="Override device, e.g. cpu or cuda:0.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override the configured batch size.")
    parser.add_argument("--num-workers", type=int, default=None, help="Override the dataloader worker count.")
    parser.add_argument("--limit-batches", type=int, default=None, help="Run only the first N evaluation batches.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.batch_size is not None:
        config["loader"]["batch_size"] = args.batch_size
    if args.num_workers is not None:
        config["loader"]["num_workers"] = args.num_workers
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    device_name = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)

    dataset_cfg = clone_config(config["dataset"])
    split = dataset_cfg.pop("split")
    state_mean = np.asarray(checkpoint["normalization"]["state_mean"], dtype=np.float32)
    state_std = np.asarray(checkpoint["normalization"]["state_std"], dtype=np.float32)
    test_dataset = LorelStateChunkDataset(
        split=split,
        state_mean=state_mean,
        state_std=state_std,
        **dataset_cfg,
    )
    dataloader = DataLoader(
        test_dataset,
        batch_size=config["loader"]["batch_size"],
        shuffle=False,
        num_workers=config["loader"]["num_workers"],
        pin_memory=config["loader"].get("pin_memory", True),
        drop_last=False,
    )

    model = VQCodebookModel(**clone_config(config["model"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model_metadata = model.model_metadata()
    effective_num_codes = int(model_metadata["effective_num_codes"])

    metrics = run_epoch(
        model=model,
        dataloader=dataloader,
        device=device,
        loss_cfg=config["loss"],
        max_batches=args.limit_batches,
    )

    analysis_cfg = clone_config(config.get("analysis", {}))
    code_indices = collect_code_assignments(
        model=model,
        dataloader=dataloader,
        device=device,
        max_batches=args.limit_batches,
    )
    analysis_metadata = test_dataset.analysis_slice(num_samples=len(code_indices))
    semantic_summary = summarize_codebook_semantics(
        code_indices=code_indices,
        langs=analysis_metadata["langs"],
        num_codes=effective_num_codes,
        stopwords=analysis_cfg.get("stopwords", []),
        top_k_words=analysis_cfg.get("top_k_words", 24),
        top_k_instructions=analysis_cfg.get("top_k_instructions", 24),
        top_words_per_code=analysis_cfg.get("top_words_per_code", 15),
        top_instructions_per_code=analysis_cfg.get("top_instructions_per_code", 10),
    )
    semantic_artifacts = save_semantic_artifacts(
        summary=semantic_summary,
        output_dir=Path(args.checkpoint).with_name(analysis_cfg.get("output_dirname", "analysis")),
        max_words_in_cloud=analysis_cfg.get("max_words_in_cloud", 20),
    )
    quality_summary = build_quality_summary(
        reconstruction_metrics=metrics,
        semantic_metrics=semantic_summary["metrics"],
        num_codes=effective_num_codes,
    )
    purity_diagnosis = build_purity_diagnosis(semantic_summary["metrics"])
    analysis_report = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "dataset": test_dataset.split_summary(),
        "model_metadata": model_metadata,
        "semantic_metrics": semantic_summary["metrics"],
        "quality_summary": quality_summary,
        "purity_diagnosis": purity_diagnosis,
        "per_code_summary": semantic_summary["per_code_summary"],
        "semantic_artifacts": semantic_artifacts,
    }
    analysis_report_path = Path(semantic_artifacts["analysis_dir"]) / "analysis_report.json"
    write_json(analysis_report, analysis_report_path)

    report = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "device": str(device),
        "dataset": test_dataset.split_summary(),
        "model_metadata": model_metadata,
        "metrics": metrics,
        "semantic_metrics": semantic_summary["metrics"],
        "quality_summary": quality_summary,
        "purity_diagnosis": purity_diagnosis,
        "per_code_summary": semantic_summary["per_code_summary"],
        "semantic_artifacts": semantic_artifacts,
    }
    report_path = Path(args.checkpoint).with_name("test_report.json")
    write_json(report, report_path)

    print(f"Checkpoint: {report['checkpoint']}")
    print(f"Device: {report['device']}")
    print(f"Dataset: {report['dataset']}")
    print(f"Model metadata: {model_metadata}")
    print(f"Metrics: {metrics}")
    print(f"Semantic metrics: {semantic_summary['metrics']}")
    print(f"Quality summary: {quality_summary}")
    print(f"Purity diagnosis: {purity_diagnosis}")
    print(f"Semantic artifacts: {semantic_artifacts}")
    print(f"Saved analysis report to: {analysis_report_path}")
    print(f"Saved report to: {report_path}")


if __name__ == "__main__":
    main()

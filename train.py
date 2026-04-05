from __future__ import annotations

import argparse
import os

import torch
from torch.utils.data import DataLoader

from src.config import clone_config, dump_config, load_config, make_run_dir, set_seed, write_json
from src.data import LorelStateChunkDataset
from src.engine import checkpoint_payload, run_epoch
from src.model import VQCodebookModel
from src.runtime import resolve_experiment_config

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a standalone VQ codebook on lorel_state.")
    parser.add_argument("--config", required=True, help="Path to the training YAML config.")
    parser.add_argument("--device", default=None, help="Override device, e.g. cpu or cuda:0.")
    parser.add_argument("--epochs", type=int, default=None, help="Override the configured epoch count.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override the configured batch size.")
    parser.add_argument("--num-workers", type=int, default=None, help="Override the dataloader worker count.")
    parser.add_argument("--limit-batches", type=int, default=None, help="Run only the first N batches of each epoch.")
    return parser.parse_args()


def make_dataloader(dataset, loader_cfg, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=loader_cfg["batch_size"],
        shuffle=shuffle,
        num_workers=loader_cfg["num_workers"],
        pin_memory=loader_cfg.get("pin_memory", True),
        drop_last=False,
    )


def main() -> None:
    args = parse_args()
    raw_config = load_config(args.config)
    config = resolve_experiment_config(raw_config)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["loader"]["batch_size"] = args.batch_size
    if args.num_workers is not None:
        config["loader"]["num_workers"] = args.num_workers
    set_seed(config["seed"])

    device_name = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)

    run_dir = make_run_dir(config["output_root"], config["experiment_name"])
    dump_config(config, run_dir / "config.yaml")
    if raw_config != config:
        dump_config(raw_config, run_dir / "raw_config.yaml")

    dataset_cfg = clone_config(config["dataset"])
    train_dataset = LorelStateChunkDataset(split="train", **dataset_cfg)
    test_dataset = LorelStateChunkDataset(
        split="test",
        state_mean=train_dataset.state_mean,
        state_std=train_dataset.state_std,
        **dataset_cfg,
    )

    train_loader = make_dataloader(train_dataset, config["loader"], shuffle=True)
    test_loader = make_dataloader(test_dataset, config["loader"], shuffle=False)

    model_cfg = clone_config(config["model"])
    model = VQCodebookModel(**model_cfg).to(device)
    model_metadata = model.model_metadata()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["optimizer"]["lr"],
        weight_decay=config["optimizer"]["weight_decay"],
    )

    best_metric = float("inf")
    history = []

    print(f"Running on {device}")
    print(f"Saving outputs to {run_dir}")
    print(f"Model metadata: {model_metadata}")
    print(f"Train split: {train_dataset.split_summary()}")
    print(f"Test split: {test_dataset.split_summary()}")
    print(f"Unique train instructions: {train_dataset.split_summary()['num_unique_langs']}")

    for epoch in range(1, config["training"]["epochs"] + 1):
        epoch_loss_cfg = clone_config(config["loss"])
        model.update_temperature_for_epoch(epoch, config["training"]["epochs"])
        epoch_loss_cfg = model.update_language_weights_for_epoch(
            epoch_loss_cfg,
            epoch=epoch,
            total_epochs=config["training"]["epochs"],
        )
        language_weight = epoch_loss_cfg.get("language_weight", 0.0)
        soft_language_weight = epoch_loss_cfg.get("soft_language_weight")
        hard_language_weight = epoch_loss_cfg.get("hard_language_weight")
        language_start_epoch = config["training"].get("language_start_epoch", 1)
        language_warmup_epochs = config["training"].get("language_warmup_epochs", 0)
        if epoch < language_start_epoch:
            epoch_loss_cfg["language_weight"] = 0.0
            if soft_language_weight is not None:
                epoch_loss_cfg["soft_language_weight"] = 0.0
            if hard_language_weight is not None:
                epoch_loss_cfg["hard_language_weight"] = 0.0
        elif language_warmup_epochs > 0:
            progress = min(epoch - language_start_epoch + 1, language_warmup_epochs)
            warmup_scale = progress / language_warmup_epochs
            epoch_loss_cfg["language_weight"] = language_weight * warmup_scale
            if soft_language_weight is not None:
                epoch_loss_cfg["soft_language_weight"] = soft_language_weight * warmup_scale
            if hard_language_weight is not None:
                epoch_loss_cfg["hard_language_weight"] = hard_language_weight * warmup_scale

        train_metrics = run_epoch(
            model=model,
            dataloader=train_loader,
            device=device,
            loss_cfg=epoch_loss_cfg,
            optimizer=optimizer,
            grad_clip_norm=config["training"].get("grad_clip_norm"),
            max_batches=args.limit_batches,
        )

        metrics = {"epoch": epoch, "train": train_metrics}
        if epoch % config["training"].get("eval_every", 1) == 0:
            test_metrics = run_epoch(
                model=model,
                dataloader=test_loader,
                device=device,
                loss_cfg=epoch_loss_cfg,
                max_batches=args.limit_batches,
            )
            metrics["test"] = test_metrics

            if test_metrics["recon_loss"] < best_metric:
                best_metric = test_metrics["recon_loss"]
                torch.save(
                    checkpoint_payload(model, config, train_dataset, metrics),
                    run_dir / "best.pt",
                )

        history.append(metrics)
        write_json({"history": history}, run_dir / "metrics.json")

        message = [f"epoch={epoch}"]
        message.append(f"train_recon={train_metrics['recon_loss']:.6f}")
        message.append(f"train_perplexity={train_metrics['perplexity']:.3f}")
        if "temperature" in train_metrics:
            message.append(f"temp={train_metrics['temperature']:.4f}")
        if "mean_posterior_entropy" in train_metrics:
            message.append(f"train_post_ent={train_metrics['mean_posterior_entropy']:.4f}")
        if "mean_top1_probability" in train_metrics:
            message.append(f"train_top1={train_metrics['mean_top1_probability']:.4f}")
        if "mean_top1_margin" in train_metrics:
            message.append(f"train_margin={train_metrics['mean_top1_margin']:.4f}")
        if "effective_support_size" in train_metrics:
            message.append(f"train_support={train_metrics['effective_support_size']:.2f}")
        if "hard_soft_agreement" in train_metrics:
            message.append(f"train_hs_agree={train_metrics['hard_soft_agreement']:.4f}")
        if "language_loss" in train_metrics:
            message.append(f"train_lang={train_metrics['language_loss']:.4f}")
            message.append(f"lang_w={epoch_loss_cfg.get('language_weight', 0.0):.4f}")
        if "soft_language_loss" in train_metrics:
            message.append(f"train_soft_lang={train_metrics['soft_language_loss']:.4f}")
            message.append(f"soft_lang_w={epoch_loss_cfg.get('soft_language_weight', 0.0):.4f}")
        if "hard_language_loss" in train_metrics:
            message.append(f"train_hard_lang={train_metrics['hard_language_loss']:.4f}")
            message.append(f"hard_lang_w={epoch_loss_cfg.get('hard_language_weight', 0.0):.4f}")
        if "codebook_diversity_loss" in train_metrics:
            message.append(f"train_div={train_metrics['codebook_diversity_loss']:.4f}")
            message.append(f"div_w={epoch_loss_cfg.get('codebook_diversity_weight', 0.0):.4f}")
        if "posterior_entropy_loss" in train_metrics:
            message.append(f"train_ent_loss={train_metrics['posterior_entropy_loss']:.4f}")
            message.append(f"ent_w={epoch_loss_cfg.get('posterior_entropy_weight', 0.0):.4f}")
        if "usage_balance_loss" in train_metrics:
            message.append(f"train_bal_loss={train_metrics['usage_balance_loss']:.4f}")
            message.append(f"bal_w={epoch_loss_cfg.get('usage_balance_weight', 0.0):.4f}")
        if "test" in metrics:
            message.append(f"test_recon={metrics['test']['recon_loss']:.6f}")
            message.append(f"active_codes={metrics['test']['active_codes']}")
            if "mean_posterior_entropy" in metrics["test"]:
                message.append(f"test_post_ent={metrics['test']['mean_posterior_entropy']:.4f}")
        print(" | ".join(message))

    torch.save(checkpoint_payload(model, config, train_dataset, history[-1]), run_dir / "last.pt")
    print(f"Training finished. Best test recon loss: {best_metric:.6f}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare SoftVQ test reports using Stage-A/B selection rules.")
    parser.add_argument("paths", nargs="+", help="test_report.json files or run directories containing them")
    return parser.parse_args()


def load_report(path_like: str) -> dict:
    path = Path(path_like)
    if path.is_dir():
        path = path / "test_report.json"
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def ranking_key(report: dict) -> tuple:
    native = report.get("native_soft_metrics", {})
    semantic = report.get("semantic_metrics", {})
    metrics = report.get("metrics", {})

    soft_usage_entropy = float(native.get("soft_usage_entropy", 1.0))
    top1 = float(native.get("mean_top1_probability", 0.0))
    margin = float(native.get("mean_top1_margin", 0.0))
    agreement = float(native.get("hard_soft_agreement", 0.0))
    effective_support = float(native.get("effective_support_size", 0.0))
    instruction_nmi = float(semantic.get("instruction_nmi", 0.0))
    instruction_purity = float(semantic.get("instruction_purity", 0.0))
    active_codes = int(metrics.get("active_codes", 0))
    recon_loss = float(metrics.get("recon_loss", 999.0))
    soft_usage_penalty = 1.0 if soft_usage_entropy < 0.4 else 0.0

    return (
        soft_usage_penalty,
        -top1,
        -margin,
        -agreement,
        -instruction_nmi,
        -instruction_purity,
        -active_codes,
        recon_loss,
    )


def summary_row(report: dict) -> str:
    model = report.get("model_metadata", {})
    native = report.get("native_soft_metrics", {})
    semantic = report.get("semantic_metrics", {})
    metrics = report.get("metrics", {})
    softvq_summary = report.get("softvq_summary", {})

    experiment = Path(report["checkpoint"]).parent.parent.name
    run_id = Path(report["checkpoint"]).parent.name
    return (
        f"{experiment}/{run_id} | "
        f"status={softvq_summary.get('status', 'n/a')} | "
        f"top1={native.get('mean_top1_probability', 0.0):.4f} | "
        f"margin={native.get('mean_top1_margin', 0.0):.4f} | "
        f"support={native.get('effective_support_size', 0.0):.2f} | "
        f"soft_H={native.get('soft_usage_entropy', 0.0):.4f} | "
        f"hs_agree={native.get('hard_soft_agreement', 0.0):.4f} | "
        f"active={metrics.get('active_codes', 0)} | "
        f"nmi={semantic.get('instruction_nmi', 0.0):.4f} | "
        f"purity={semantic.get('instruction_purity', 0.0):.4f} | "
        f"recon={metrics.get('recon_loss', 0.0):.6f} | "
        f"variant={model.get('path_variant', 'n/a')}"
    )


def main() -> None:
    args = parse_args()
    reports = [load_report(path) for path in args.paths]
    ranked = sorted(reports, key=ranking_key)
    for rank, report in enumerate(ranked, start=1):
        print(f"{rank}. {summary_row(report)}")


if __name__ == "__main__":
    main()

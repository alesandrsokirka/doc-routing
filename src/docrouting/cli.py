"""Command-line interface for doc-routing."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from docrouting.config import DocRoutingConfig
from docrouting.fetch import fetch_subset
from docrouting.learning_curve import run_learning_curve
from docrouting.ocr import run_ocr
from docrouting.ood import run_ood_evaluation, run_ood_recalibration
from docrouting.profile import generate_data_profile
from docrouting.reporting import generate_results_report
from docrouting.train_eval import run_evaluate, run_train


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        stream=sys.stdout,
    )


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="doc-routing",
        description="Document classification and confidence-based routing pipeline.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    fetch_parser = subparsers.add_parser(
        "fetch",
        help="Stream and save stratified RVL-CDIP train/test subset.",
    )
    fetch_parser.add_argument("--seed", type=int, default=None)
    fetch_parser.add_argument("--train-per-class", type=int, default=None)
    fetch_parser.add_argument("--test-per-class", type=int, default=None)
    fetch_parser.add_argument("--force", action="store_true")

    ocr_parser = subparsers.add_parser(
        "ocr",
        help="Run cached Tesseract OCR on manifest documents.",
    )
    ocr_parser.add_argument("--workers", type=int, default=None)
    ocr_parser.add_argument("--near-empty-threshold", type=int, default=None)

    profile_parser = subparsers.add_parser(
        "profile",
        help="Generate docs/data_profile.md from manifest.csv and ocr.parquet.",
    )
    profile_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path for the Markdown profile report.",
    )

    train_parser = subparsers.add_parser(
        "train",
        help="Create splits, extract/cache ResNet-18 embeddings, train A/B/C, calibrate & pick thresholds on val.",
    )
    train_parser.add_argument("--batch-size", type=int, default=None)

    subparsers.add_parser(
        "evaluate",
        help="Evaluate frozen models and validation-selected thresholds once on held-out test.",
    )

    subparsers.add_parser(
        "learning-curve",
        help="Retrain Models A/B/C at 40, 80, and 160 docs/class on fixed val/test splits.",
    )

    ood_parser = subparsers.add_parser(
        "ood-eval",
        help="Evaluate frozen models and thresholds on out-of-distribution RVL-CDIP-N.",
    )
    ood_parser.add_argument("--workers", type=int, default=None)
    ood_parser.add_argument("--batch-size", type=int, default=None)

    subparsers.add_parser(
        "ood-recal",
        help="Refit only Platt calibrators and thresholds on ood-calib subsets and test on ood-test.",
    )

    report_parser = subparsers.add_parser(
        "report",
        help="Generate docs/results.md and charts under docs/img/ from saved evaluation results.",
    )
    report_parser.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging()

    config = DocRoutingConfig()

    if args.command == "fetch":
        updates: dict[str, int] = {}
        if args.seed is not None:
            updates["seed"] = args.seed
        if args.train_per_class is not None:
            updates["train_per_class"] = args.train_per_class
        if args.test_per_class is not None:
            updates["test_per_class"] = args.test_per_class
        if updates:
            config = config.model_copy(update=updates)
        fetch_subset(config, force=args.force)
        return 0

    if args.command == "ocr":
        updates = {}
        if args.workers is not None:
            updates["ocr_workers"] = args.workers
        if args.near_empty_threshold is not None:
            updates["near_empty_char_threshold"] = args.near_empty_threshold
        if updates:
            config = config.model_copy(update=updates)
        run_ocr(config)
        return 0

    if args.command == "profile":
        out = args.output or config.profile_output_path
        generate_data_profile(
            manifest_path=config.manifest_path,
            ocr_path=config.ocr_cache_path,
            output_path=out,
            near_empty_threshold=config.near_empty_char_threshold,
            dataset_repo=config.dataset_repo,
        )
        return 0

    if args.command == "train":
        if args.batch_size is not None:
            config = config.model_copy(update={"embedding_batch_size": args.batch_size})
        run_train(config)
        return 0

    if args.command == "evaluate":
        run_evaluate(config)
        return 0

    if args.command == "learning-curve":
        run_learning_curve(config)
        return 0

    if args.command == "ood-eval":
        updates_ood: dict[str, int] = {}
        if args.workers is not None:
            updates_ood["ocr_workers"] = args.workers
        if args.batch_size is not None:
            updates_ood["embedding_batch_size"] = args.batch_size
        if updates_ood:
            config = config.model_copy(update=updates_ood)
        run_ood_evaluation(config)
        return 0

    if args.command == "ood-recal":
        run_ood_recalibration(config)
        return 0

    if args.command == "report":
        out = args.output or config.results_output_path
        generate_results_report(
            train_summary_path=config.models_dir / "train_summary.json",
            eval_results_path=config.models_dir / "eval_results.json",
            output_path=out,
            charts_dir=config.charts_dir,
            learning_curve_path=config.models_dir / "learning_curve.json",
            ood_results_path=config.models_dir / "ood_results.json",
            ood_recal_path=config.models_dir / "ood_recalibration.json",
        )
        return 0

    parser.error(f"Unsupported command: {args.command}")
    return 2

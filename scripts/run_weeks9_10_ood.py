"""Weeks 9-10 GPU Pipeline: Frozen Multi-Corpus Splits, Zero-Shot OOD Eval & Balanced Fine-Tuning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from rich.console import Console

from scam_mil.config import load_config
from scam_mil.data.multi_corpus import (
    build_frozen_multi_corpus_splits,
    load_split_manifest,
    save_split_manifest,
    train_multi_corpus_model,
)
from scam_mil.evaluation.ood_eval import evaluate_ood_suite, evaluate_tfidf_ood_baseline
from scam_mil.inference.export_onnx import export_window_classifier_to_onnx
from scam_mil.inference.predictor import load_predictor
from scam_mil.model.mil_model import WindowScamClassifier
from scam_mil.training.trainer import evaluate_checkpoint_full

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "results" / "corpus_splits_manifest.json"
AUDIT_PATH = ROOT / "results" / "week10_data_audit.json"
SUMMARY_PATH = ROOT / "results" / "weeks9_10_summary.json"


def _save(obj: dict[str, Any]) -> None:
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def main() -> None:
    console = Console()
    cfg = load_config(ROOT / "configs" / "multi_corpus_x50.yaml")

    # 1. Build or load frozen multi-corpus splits (BothBosu + menaattia + Fraud_Call)
    if MANIFEST_PATH.exists():
        console.print(f"[yellow]Loading frozen split manifest from {MANIFEST_PATH}[/yellow]")
        splits = load_split_manifest(MANIFEST_PATH)
    else:
        console.print("[bold cyan]Building frozen leak-free multi-corpus splits...[/bold cyan]")
        splits = build_frozen_multi_corpus_splits(
            cfg.multi_corpus,
            fraud_call_cache_dir=ROOT / "data" / "external" / "fraud_call",
        )
        save_split_manifest(splits, MANIFEST_PATH)
        AUDIT_PATH.write_text(json.dumps(splits.data_audit, indent=2), encoding="utf-8")

    summary: dict[str, Any] = {
        "manifest": str(MANIFEST_PATH),
        "split_counts": {
            "train": {k: len(v) for k, v in splits.by_source("train").items()},
            "val": {k: len(v) for k, v in splits.by_source("val").items()},
            "test": {k: len(v) for k, v in splits.by_source("test").items()},
        },
        "data_audit": splits.data_audit,
    }
    _save(summary)

    # 2. Week 9: Zero-shot OOD evaluation of Phase 0 BothBosu-only baseline + TF-IDF OOD baseline
    baseline_ckpt = ROOT / "runs" / "baseline_x50_dedup" / "best_window_model"
    console.print("[bold cyan]Week 9: Evaluating BothBosu-only X=50 baseline zero-shot on OOD corpora...[/bold cyan]")
    base_pred = load_predictor(baseline_ckpt, backend="pytorch", device="auto")
    base_thr = float(base_pred.metadata.get("best_f1_threshold", 0.50))
    wk9_dir = ROOT / "results" / "week9_ood_zeroshot"
    wk9_res = evaluate_ood_suite(
        predictor=base_pred,
        splits=splits,
        output_dir=wk9_dir,
        source_threshold=base_thr,
        window_size=50,
        stride=20,
        include_stitched_fraud=True,
        console=console,
    )
    summary["week9_zeroshot_mil"] = wk9_res

    console.print("[bold cyan]Week 9b: Running Window TF-IDF OOD baseline (Shen et al. 2025 check)...[/bold cyan]")
    tfidf_res = evaluate_tfidf_ood_baseline(
        train_records=splits.by_source("train").get("bothbosu", []),
        val_records=splits.by_source("val").get("bothbosu", []),
        test_by_corpus=splits.by_source("test"),
        window_size=50,
        stride=20,
    )
    (wk9_dir / "tfidf_ood_baseline.json").write_text(json.dumps(tfidf_res, indent=2), encoding="utf-8")
    summary["week9_zeroshot_tfidf"] = tfidf_res
    _save(summary)

    del base_pred
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Week 10: Domain-balanced multi-corpus MIL fine-tuning
    wk10_out = ROOT / cfg.output_dir
    wk10_ckpt = wk10_out / "best_window_model"
    if not (wk10_ckpt / "window_config.json").exists():
        console.print("[bold cyan]Week 10: Training domain-balanced multi-corpus MIL model...[/bold cyan]")
        train_res = train_multi_corpus_model(
            app_cfg=cfg,
            multi_cfg=cfg.multi_corpus,
            splits=splits,
            output_dir=wk10_out,
            init_checkpoint=None,
            console=console,
        )
        summary["week10_train"] = {
            "best_epoch": train_res["best_epoch"],
            "best_metrics": train_res["best_metrics"],
        }
    else:
        console.print(f"[yellow]Skipping Week 10 training; checkpoint exists at {wk10_ckpt}[/yellow]")
        ts_path = wk10_out / "train_summary.json"
        if ts_path.exists():
            ts = json.loads(ts_path.read_text(encoding="utf-8"))
            summary["week10_train"] = {
                "best_epoch": ts.get("best_epoch"),
                "best_metrics": ts.get("best_metrics"),
            }
    _save(summary)

    # 4. Save standalone weights + export ONNX INT8
    model, _, meta = WindowScamClassifier.load_pretrained(wk10_ckpt, map_location="cpu")
    model.save_single_file(
        ROOT / "models" / "scam_window_deberta_v3_small_multi_x50.safetensors",
        metadata=meta,
        save_dtype=torch.bfloat16,
    )
    onnx_report = export_window_classifier_to_onnx(
        checkpoint_dir=wk10_ckpt,
        output_path=wk10_ckpt / "model.onnx",
        quantize_int8=True,
        keep_fp32=False,
        opset=17,
        run_benchmark=True,
    )
    summary["week10_onnx"] = onnx_report

    # 5. Evaluate Week 10 model on OOD suite + BothBosu 3-tier non-regression gate
    console.print("[bold cyan]Week 10b: Evaluating multi-corpus model across OOD suite + BothBosu 3-tier...[/bold cyan]")
    wk10_pred = load_predictor(wk10_ckpt, backend="pytorch", device="auto")
    wk10_thr = float(wk10_pred.metadata.get("best_f1_threshold", 0.50))
    wk10_ood = evaluate_ood_suite(
        predictor=wk10_pred,
        splits=splits,
        output_dir=ROOT / "results" / "week10_multi_corpus_eval",
        source_threshold=wk10_thr,
        window_size=50,
        stride=20,
        include_stitched_fraud=True,
        console=console,
    )
    summary["week10_ood_eval"] = wk10_ood

    bb_eval = evaluate_checkpoint_full(
        checkpoint_dir=wk10_ckpt,
        output_dir=wk10_out / "eval_bothbosu",
        backend="pytorch",
        device="auto",
        console=console,
    )
    summary["week10_bothbosu_3tier"] = bb_eval
    _save(summary)
    console.print(f"[bold green]Weeks 9-10 complete![/bold green] Summary saved to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()

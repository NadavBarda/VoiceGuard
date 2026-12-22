"""Phase 0 Audit Runner: Clean Deduped X=50 Baseline, 50w ONNX Parity & 4-Fold LOTO Audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rich.console import Console

from scam_mil.config import load_config
from scam_mil.data.dataset import load_scam_dialogue_splits
from scam_mil.data.preprocessing import format_dialogue
from scam_mil.data.windowing import slice_windows
from scam_mil.inference.export_onnx import export_window_classifier_to_onnx
from scam_mil.inference.predictor import load_predictor
from scam_mil.model.mil_model import WindowScamClassifier
from scam_mil.training.trainer import evaluate_checkpoint_full, run_sweep, train_mil_model

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "results" / "phase0_audit_summary.json"


def _compute_full_test_parity(ckpt_dir: Path, cfg_path: Path) -> dict[str, Any]:
    """Compare PyTorch BF16 CUDA vs. ONNX INT8 CPU logits/probs across ALL 320 HF test dialogues."""
    cfg = load_config(cfg_path)
    splits = load_scam_dialogue_splits(cfg)
    win_size = cfg.windowing.window_size
    stride = cfg.windowing.effective_stride
    min_words = cfg.windowing.min_window_words

    all_window_texts: list[str] = []
    for rec in splits.test:
        fmt = format_dialogue(rec.dialogue, speaker_mode=cfg.data.speaker_mode, drop_tags=False)
        wins = slice_windows(
            fmt,
            window_size=win_size,
            stride=stride,
            right_align_tail=True,
            min_window_words=min_words,
        )
        all_window_texts.extend([w.text for w in wins])

    pt_pred = load_predictor(ckpt_dir, backend="pytorch", device="auto")
    int8_pred = load_predictor(ckpt_dir, backend="onnx-int8", device="cpu")

    pt_logits = pt_pred.predict_logits(all_window_texts, batch_size=32)
    int8_logits = int8_pred.predict_logits(all_window_texts, batch_size=32)
    pt_probs = 1.0 / (1.0 + np.exp(-pt_logits))
    int8_probs = 1.0 / (1.0 + np.exp(-int8_logits))

    abs_logit = np.abs(pt_logits - int8_logits)
    abs_prob = np.abs(pt_probs - int8_probs)
    corr = float(np.corrcoef(pt_logits, int8_logits)[0, 1])

    return {
        "num_test_windows": len(all_window_texts),
        "logit_pearson_r": round(corr, 6),
        "mean_abs_logit_diff": round(float(np.mean(abs_logit)), 5),
        "p95_abs_logit_diff": round(float(np.percentile(abs_logit, 95)), 5),
        "max_abs_logit_diff": round(float(np.max(abs_logit)), 5),
        "mean_abs_prob_diff": round(float(np.mean(abs_prob)), 5),
        "p95_abs_prob_diff": round(float(np.percentile(abs_prob, 95)), 5),
        "max_abs_prob_diff": round(float(np.max(abs_prob)), 5),
    }


def _save_summary(summary: dict[str, Any]) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    console = Console()
    cfg_path = ROOT / "configs" / "baseline_x50_dedup.yaml"
    cfg = load_config(cfg_path)
    out_dir = ROOT / cfg.output_dir
    ckpt_dir = out_dir / "best_window_model"

    summary: dict[str, Any] = {
        "config": str(cfg_path),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "deduplicate_train": cfg.data.deduplicate_train,
    }

    # 1. Train clean deduped X=50 baseline (skip if already complete)
    if not (ckpt_dir / "window_config.json").exists():
        console.print("[bold cyan]Phase 0.1: Training clean deduped X=50 baseline...[/bold cyan]")
        train_res = train_mil_model(cfg, console=console)
        summary["baseline_train"] = {
            "best_epoch": train_res["best_epoch"],
            "best_metrics": train_res["best_metrics"],
        }
    else:
        console.print(f"[yellow]Skipping baseline train; checkpoint exists at {ckpt_dir}[/yellow]")
        ts_path = out_dir / "train_summary.json"
        if ts_path.exists():
            ts = json.loads(ts_path.read_text(encoding="utf-8"))
            summary["baseline_train"] = {
                "best_epoch": ts.get("best_epoch"),
                "best_metrics": ts.get("best_metrics"),
            }
    _save_summary(summary)

    # 2. Save portable standalone safetensors
    weights_out = ROOT / "models" / "scam_window_deberta_v3_small_x50_dedup.safetensors"
    model, _, meta = WindowScamClassifier.load_pretrained(ckpt_dir, map_location="cpu")
    model.save_single_file(weights_out, metadata=meta, save_dtype=torch.bfloat16)

    # 3. Full 3-tier PyTorch eval
    console.print("[bold cyan]Phase 0.2: Running PyTorch 3-tier eval...[/bold cyan]")
    eval_pt = evaluate_checkpoint_full(
        checkpoint_dir=ckpt_dir,
        output_dir=out_dir / "eval_pytorch",
        backend="pytorch",
        device="auto",
        console=console,
    )
    summary["eval_pytorch"] = eval_pt
    _save_summary(summary)

    # 4. Export ONNX FP32 -> INT8 with length-matched 50w latency benchmark
    console.print("[bold cyan]Phase 0.3: Exporting ONNX INT8 & running 50-word latency benchmark...[/bold cyan]")
    onnx_report = export_window_classifier_to_onnx(
        checkpoint_dir=ckpt_dir,
        output_path=ckpt_dir / "model.onnx",
        quantize_int8=True,
        keep_fp32=False,
        opset=17,
        run_benchmark=True,
    )
    summary["onnx_export_50w"] = onnx_report

    # 5. Full-test ONNX INT8 3-tier eval + full-test BF16 vs INT8 parity audit
    console.print("[bold cyan]Phase 0.4: Auditing full-test ONNX INT8 vs PyTorch BF16 parity...[/bold cyan]")
    eval_int8 = evaluate_checkpoint_full(
        checkpoint_dir=ckpt_dir,
        output_dir=out_dir / "eval_onnx_int8",
        backend="onnx-int8",
        device="cpu",
        console=console,
    )
    summary["eval_onnx_int8"] = eval_int8
    summary["full_test_bf16_vs_int8_parity"] = _compute_full_test_parity(ckpt_dir, cfg_path)
    _save_summary(summary)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 6. 4-fold LOTO sweep (6 epochs per fold)
    console.print("[bold cyan]Phase 0.5: Running 4-fold LOTO generalization audit...[/bold cyan]")
    loto_cfg = load_config(
        cfg_path,
        overrides=[
            "output_dir=runs/phase0_loto_x50",
            "training.epochs=6",
            "data.val_needle_pos=80",
            "data.val_needle_neg=80",
            "data.test_needle_pos=100",
            "data.test_needle_neg=100",
        ],
    )
    loto_rows = run_sweep(loto_cfg, mode="loto", console=console)
    summary["loto_audit"] = loto_rows
    _save_summary(summary)
    console.print(f"[bold green]Phase 0 audit complete![/bold green] Saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()

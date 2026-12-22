"""Export standalone WindowScamClassifier to ONNX (FP32 + INT8) with parity & latency checks."""

from __future__ import annotations

import json
import os
import platform
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from scam_mil.inference.predictor import OnnxWindowPredictor, PyTorchWindowPredictor
from scam_mil.model.mil_model import WindowScamClassifier

DEFAULT_PARITY_WINDOWS: tuple[str, ...] = (
    "caller: Hello, is this John? receiver: Yes, speaking. Who is calling please?",
    "caller: My name is Officer Johnson from the Social Security Administration. Your social security number has been compromised and suspended immediately.",
    "caller: To avoid legal action and arrest warrant you must confirm your social security number and purchase gift cards today.",
    "caller: Hi, I am calling from XYZ Delivery Services to confirm your package will arrive today between two and four PM.",
    "caller: We noticed a refund error on your account and need remote access to your computer to deposit the extra amount back.",
    "receiver: That sounds fine, please leave the parcel by the front door and ring the bell when you get here.",
    "caller: Congratulations, you won a cash prize reward! Just pay a small processing fee using your bank routing number right now.",
    "caller: Sorry, I think I dialed the wrong number. Have a great afternoon and sorry for the interruption.",
)


def build_length_matched_benchmark_windows(window_size: int = 50, n_windows: int = 8) -> list[str]:
    """Construct realistic `window_size`-word dialogue windows for accurate latency benchmarking.

    Avoids underestimating Transformer CPU latency by measuring on short 11-word greetings
    instead of full `X`-word streaming chunks.
    """
    base_utterances = list(DEFAULT_PARITY_WINDOWS)
    matched: list[str] = []
    for i in range(n_windows):
        words: list[str] = []
        cursor = i
        while len(words) < window_size:
            words.extend(base_utterances[cursor % len(base_utterances)].split())
            cursor += 1
        matched.append(" ".join(words[:window_size]))
    return matched


def _benchmark_predictor(
    predictor: Any,
    sample_windows: Sequence[str],
    warmup: int = 3,
    iters: int = 20,
) -> dict[str, Any]:
    single = [sample_windows[0]]
    batch8 = list(sample_windows[:8])
    tok = getattr(predictor, "tokenizer", None)
    single_tokens = (
        int(len(tok(single[0], truncation=True, max_length=getattr(predictor, "max_token_length", 156))["input_ids"]))
        if tok is not None
        else len(single[0].split())
    )

    for _ in range(warmup):
        predictor.predict_proba(single)
        predictor.predict_proba(batch8, batch_size=8)

    single_times: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        predictor.predict_proba(single)
        single_times.append((time.perf_counter() - t0) * 1000.0)

    batch_times: list[float] = []
    for _ in range(max(5, iters // 2)):
        t0 = time.perf_counter()
        predictor.predict_proba(batch8, batch_size=8)
        batch_times.append((time.perf_counter() - t0) * 1000.0)

    return {
        "benchmark_window_words": len(single[0].split()),
        "benchmark_single_tokens": single_tokens,
        "single_window_mean_ms": round(float(np.mean(single_times)), 2),
        "single_window_p95_ms": round(float(np.percentile(single_times, 95)), 2),
        "batch8_mean_ms_per_window": round(float(np.mean(batch_times)) / max(1, len(batch8)), 2),
    }


def export_window_classifier_to_onnx(
    checkpoint_dir: str | Path,
    output_path: str | Path | None = None,
    quantize_int8: bool = True,
    keep_fp32: bool = True,
    opset: int = 17,
    sample_windows: Sequence[str] | None = None,
    run_benchmark: bool = True,
) -> dict[str, Any]:
    """Export standalone `WindowScamClassifier` (pooling discarded) to ONNX FP32 & INT8."""
    ckpt = Path(checkpoint_dir)
    final_fp32_path = Path(output_path) if output_path else ckpt / "model.onnx"
    final_fp32_path.parent.mkdir(parents=True, exist_ok=True)

    model, tokenizer, metadata = WindowScamClassifier.load_pretrained(ckpt, map_location="cpu")
    if tokenizer is None:
        raise ValueError(f"Tokenizer not found in checkpoint: {ckpt}")
    model.eval()

    max_len = int(metadata.get("max_token_length", 128))
    win_size = int(metadata.get("window_size", 50))
    windows = list(sample_windows) if sample_windows else list(DEFAULT_PARITY_WINDOWS)
    bench_windows = (
        list(sample_windows)
        if sample_windows
        else build_length_matched_benchmark_windows(window_size=win_size, n_windows=8)
    )
    dummy = tokenizer(
        windows[:2],
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )

    tmp_ctx = tempfile.TemporaryDirectory() if (quantize_int8 and not keep_fp32) else None
    try:
        fp32_path = (
            Path(tmp_ctx.name) / final_fp32_path.name
            if tmp_ctx is not None
            else final_fp32_path
        )

        export_kwargs: dict[str, Any] = {
            "f": str(fp32_path),
            "input_names": ["input_ids", "attention_mask"],
            "output_names": ["logits"],
            "dynamic_axes": {
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "logits": {0: "batch"},
            },
            "opset_version": opset,
            "do_constant_folding": True,
        }
        try:
            torch.onnx.export(
                model,
                (dummy["input_ids"], dummy["attention_mask"]),
                dynamo=False,
                **export_kwargs,
            )
        except TypeError:
            torch.onnx.export(
                model,
                (dummy["input_ids"], dummy["attention_mask"]),
                **export_kwargs,
            )

        onnx.checker.check_model(str(fp32_path))

        pt_cpu = PyTorchWindowPredictor(model, tokenizer, metadata, device="cpu", use_bf16=False)
        onnx_fp32 = OnnxWindowPredictor(
            fp32_path, tokenizer, metadata, providers=["CPUExecutionProvider"]
        )

        pt_logits = pt_cpu.predict_logits(windows)
        pt_probs = pt_cpu.predict_proba(windows)
        fp32_logits = onnx_fp32.predict_logits(windows)
        fp32_probs = onnx_fp32.predict_proba(windows)

        report: dict[str, Any] = {
            "fp32_path": str(final_fp32_path) if keep_fp32 else None,
            "fp32_kept": keep_fp32,
            "fp32_size_mb": round(fp32_path.stat().st_size / (1024 * 1024), 2),
            "parity_fp32": {
                "max_abs_logit_diff": float(np.max(np.abs(pt_logits - fp32_logits))),
                "max_abs_prob_diff": float(np.max(np.abs(pt_probs - fp32_probs))),
            },
        }

        int8_pred = None
        if quantize_int8:
            int8_path = final_fp32_path.with_name(f"{final_fp32_path.stem}_int8.onnx")
            quantize_dynamic(
                model_input=str(fp32_path),
                model_output=str(int8_path),
                weight_type=QuantType.QInt8,
                op_types_to_quantize=["MatMul", "Gemm", "Gather"],
            )
            int8_pred = OnnxWindowPredictor(
                int8_path, tokenizer, metadata, providers=["CPUExecutionProvider"]
            )
            int8_logits = int8_pred.predict_logits(windows)
            int8_probs = int8_pred.predict_proba(windows)
            report["int8_path"] = str(int8_path)
            report["int8_size_mb"] = round(int8_path.stat().st_size / (1024 * 1024), 2)
            report["parity_int8"] = {
                "max_abs_logit_diff": float(np.max(np.abs(pt_logits - int8_logits))),
                "max_abs_prob_diff": float(np.max(np.abs(pt_probs - int8_probs))),
            }

        if run_benchmark:
            bench: dict[str, Any] = {
                "hardware": {
                    "cpu": platform.processor() or platform.machine(),
                    "cpu_count": os.cpu_count(),
                    "target_window_words": win_size,
                },
                "pytorch_cpu": _benchmark_predictor(pt_cpu, bench_windows, warmup=2, iters=12),
                "onnx_cpu_fp32": _benchmark_predictor(onnx_fp32, bench_windows, warmup=2, iters=12),
            }
            if int8_pred is not None:
                bench["onnx_cpu_int8"] = _benchmark_predictor(
                    int8_pred, bench_windows, warmup=2, iters=12
                )
            if torch.cuda.is_available():
                pt_gpu = PyTorchWindowPredictor.from_checkpoint(ckpt, device="cuda", use_bf16=True)
                bench["pytorch_cuda_bf16"] = _benchmark_predictor(
                    pt_gpu, bench_windows, warmup=4, iters=25
                )
            report["latency_benchmark"] = bench

        report_path = final_fp32_path.with_name("onnx_export_report.json")
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

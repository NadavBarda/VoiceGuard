"""Week 11 GPU Pipeline: Real Whisper STT (wspr-ncsu/robocall), 10-20% WER Sweep & ASR-Augmented Training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from rich.console import Console

from scam_mil.audio.robocall_loader import load_robocall_dataset
from scam_mil.audio.whisper_pipeline import FasterWhisperTranscriber
from scam_mil.config import load_config
from scam_mil.data.multi_corpus import load_split_manifest, train_multi_corpus_model
from scam_mil.evaluation.asr_eval import (
    run_robocall_whisper_eval,
    run_synthetic_wer_sweep,
    save_asr_benchmark_report,
)
from scam_mil.evaluation.ood_eval import evaluate_ood_suite
from scam_mil.inference.export_onnx import export_window_classifier_to_onnx
from scam_mil.inference.predictor import load_predictor
from scam_mil.model.mil_model import WindowScamClassifier
from scam_mil.training.trainer import evaluate_checkpoint_full

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "results" / "corpus_splits_manifest.json"
SUMMARY_PATH = ROOT / "results" / "week11_asr_whisper_benchmark.json"


def _save(obj: dict[str, Any]) -> None:
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def main() -> None:
    console = Console()
    cfg = load_config(ROOT / "configs" / "multi_corpus_asr_x50.yaml")
    splits = load_split_manifest(MANIFEST_PATH)
    test_by = {k: [r.to_dialogue_record() for r in v] for k, v in splits.by_source("test").items()}

    summary: dict[str, Any] = {}

    # 1. Load stratified wspr-ncsu/robocall audio subset & transcribe with local faster-whisper
    console.print("[bold cyan]Week 11.1: Loading wspr-ncsu/robocall dataset (N=150)...[/bold cyan]")
    robocall_dir = ROOT / "data" / "external" / "robocall"
    samples = load_robocall_dataset(
        cache_dir=robocall_dir,
        max_samples=cfg.asr_bench.robocall_max_samples,
        download_audio=True,
        seed=cfg.asr_bench.seed,
    )
    summary["robocall_loaded_samples"] = len(samples)
    summary["robocall_with_audio"] = sum(1 for s in samples if s.audio_path and s.audio_path.exists())

    # Transcribe full subset with GPU base.en (cached) + benchmark clips on CPU/GPU 3s streaming chunks
    cache_jsonl = robocall_dir / "whisper_base_en_transcripts.jsonl"
    gpu_transcriber = FasterWhisperTranscriber(model_size=cfg.asr_bench.whisper_model, device="auto", compute_type="auto")
    transcript_list = gpu_transcriber.transcribe_samples(samples, cache_path=cache_jsonl)
    transcripts = {t.sample_id: t for t in transcript_list}

    existing_bench = (
        json.loads(SUMMARY_PATH.read_text(encoding="utf-8")).get("whisper_streaming_benchmarks")
        if SUMMARY_PATH.exists()
        else None
    )
    if existing_bench and "gpu_base_en" in existing_bench and "cpu_int8_base_en" in existing_bench:
        chunk_bench_gpu = existing_bench["gpu_base_en"]
        chunk_bench_cpu = existing_bench["cpu_int8_base_en"]
        del gpu_transcriber
    else:
        audio_paths = [s.audio_path for s in samples if s.audio_path and s.audio_path.exists()]
        chunk_bench_gpu = gpu_transcriber.benchmark_chunked_streaming(audio_paths[:20], chunk_sec=cfg.asr_bench.chunk_sec)
        del gpu_transcriber
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        cpu_transcriber = FasterWhisperTranscriber(model_size=cfg.asr_bench.whisper_model, device="cpu", compute_type="int8")
        chunk_bench_cpu = cpu_transcriber.benchmark_chunked_streaming(audio_paths[:10], chunk_sec=cfg.asr_bench.chunk_sec)
        del cpu_transcriber

    summary["whisper_streaming_benchmarks"] = {
        "gpu_base_en": chunk_bench_gpu,
        "cpu_int8_base_en": chunk_bench_cpu,
    }
    _save(summary)

    # 2. Evaluate Clean Week 10 model under Clean/10%/20% WER + Real Whisper Robocall
    wk10_ckpt = ROOT / "runs" / "multi_corpus_x50" / "best_window_model"
    console.print("[bold cyan]Week 11.2: Stress-testing Week 10 clean model under 0/10/20% WER + Whisper robocalls...[/bold cyan]")
    wk10_pred = load_predictor(wk10_ckpt, backend="pytorch", device="auto")
    wk10_thr = float(wk10_pred.metadata.get("best_f1_threshold", 0.50))
    wk10_wer = run_synthetic_wer_sweep(
        wk10_pred, test_by, threshold=wk10_thr, wer_levels=cfg.asr_bench.wer_levels, seed=cfg.asr_bench.seed
    )
    wk10_robo = run_robocall_whisper_eval(
        wk10_pred,
        samples,
        transcriber=None,
        threshold=wk10_thr,
        transcripts=transcripts,
        chunk_sec=cfg.asr_bench.chunk_sec,
        streaming_benchmark=chunk_bench_cpu,
    )
    save_asr_benchmark_report(
        {"synthetic_wer_sweep": wk10_wer, "robocall_whisper": wk10_robo},
        ROOT / "results" / "week11_clean_model_asr",
        title="Week 11 — Clean Week 10 Model ASR Robustness",
    )
    summary["clean_week10_model"] = {"wer_sweep": wk10_wer, "robocall_whisper": wk10_robo}
    _save(summary)

    del wk10_pred
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Train Week 11 ASR-Noise-Augmented multi-corpus model
    wk11_out = ROOT / cfg.output_dir
    wk11_ckpt = wk11_out / "best_window_model"
    if not (wk11_ckpt / "window_config.json").exists():
        console.print("[bold cyan]Week 11.3: Training ASR-augmented multi-corpus MIL model...[/bold cyan]")
        train_res = train_multi_corpus_model(
            app_cfg=cfg,
            multi_cfg=cfg.multi_corpus,
            splits=splits,
            output_dir=wk11_out,
            init_checkpoint=None,
            console=console,
        )
        summary["week11_asr_train"] = {
            "best_epoch": train_res["best_epoch"],
            "best_metrics": train_res["best_metrics"],
        }
    else:
        console.print(f"[yellow]Skipping Week 11 training; checkpoint exists at {wk11_ckpt}[/yellow]")
        ts_path = wk11_out / "train_summary.json"
        if ts_path.exists():
            ts = json.loads(ts_path.read_text(encoding="utf-8"))
            summary["week11_asr_train"] = {
                "best_epoch": ts.get("best_epoch"),
                "best_metrics": ts.get("best_metrics"),
            }
    _save(summary)

    # 4. Save weights + export ONNX INT8
    model, _, meta = WindowScamClassifier.load_pretrained(wk11_ckpt, map_location="cpu")
    model.save_single_file(
        ROOT / "models" / "scam_window_deberta_v3_small_multi_asr_x50.safetensors",
        metadata=meta,
        save_dtype=torch.bfloat16,
    )
    onnx_report = export_window_classifier_to_onnx(
        checkpoint_dir=wk11_ckpt,
        output_path=wk11_ckpt / "model.onnx",
        quantize_int8=True,
        keep_fp32=False,
        opset=17,
        run_benchmark=True,
    )
    summary["week11_onnx"] = onnx_report
    onnx_cpu_ms = onnx_report.get("latency_benchmark", {}).get("onnx_cpu_int8", {}).get("single_window_mean_ms")

    # 5. Re-evaluate ASR-augmented model on Clean/10%/20% WER + Real Whisper Robocall + OOD + BothBosu 3-tier
    console.print("[bold cyan]Week 11.4: Evaluating ASR-augmented model on WER sweep + Whisper robocalls + OOD...[/bold cyan]")
    wk11_pred = load_predictor(wk11_ckpt, backend="pytorch", device="auto")
    wk11_thr = float(wk11_pred.metadata.get("best_f1_threshold", 0.50))
    wk11_wer = run_synthetic_wer_sweep(
        wk11_pred, test_by, threshold=wk11_thr, wer_levels=cfg.asr_bench.wer_levels, seed=cfg.asr_bench.seed
    )
    wk11_robo = run_robocall_whisper_eval(
        wk11_pred,
        samples,
        transcriber=None,
        threshold=wk11_thr,
        transcripts=transcripts,
        onnx_window_ms=onnx_cpu_ms,
        chunk_sec=cfg.asr_bench.chunk_sec,
        streaming_benchmark=chunk_bench_cpu,
    )
    save_asr_benchmark_report(
        {"synthetic_wer_sweep": wk11_wer, "robocall_whisper": wk11_robo},
        ROOT / "results" / "week11_asr_aug_model",
        title="Week 11 — ASR-Augmented Multi-Corpus Model Robustness",
    )
    summary["asr_aug_week11_model"] = {"wer_sweep": wk11_wer, "robocall_whisper": wk11_robo}

    wk11_ood = evaluate_ood_suite(
        predictor=wk11_pred,
        splits=splits,
        output_dir=ROOT / "results" / "week11_ood_eval",
        source_threshold=wk11_thr,
        window_size=50,
        stride=20,
        include_stitched_fraud=True,
        console=console,
    )
    summary["week11_ood_eval"] = wk11_ood

    bb_eval = evaluate_checkpoint_full(
        checkpoint_dir=wk11_ckpt,
        output_dir=wk11_out / "eval_bothbosu",
        backend="pytorch",
        device="auto",
        console=console,
    )
    summary["week11_bothbosu_3tier"] = bb_eval
    _save(summary)
    console.print(f"[bold green]Week 11 ASR & Whisper benchmark complete![/bold green] Saved to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()

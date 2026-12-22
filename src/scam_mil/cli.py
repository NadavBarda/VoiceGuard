"""Unified Typer CLI for MIL training, 3-tier eval, sweeps, ONNX export, and streaming inference."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Literal, Optional

import typer
from rich.console import Console
from rich.table import Table

from scam_mil.config import load_config
from scam_mil.data.dataset import load_scam_dialogue_splits
from scam_mil.evaluation.heatmap import render_cli_heatmap
from scam_mil.evaluation.metrics import DialoguePrediction
from scam_mil.evaluation.window_benchmark import BenchmarkTarget, run_window_size_comparison
from scam_mil.inference.export_onnx import export_window_classifier_to_onnx
from scam_mil.inference.predictor import load_predictor
from scam_mil.inference.streaming import StreamingScamDetector
from scam_mil.model.mil_model import WindowScamClassifier
from scam_mil.training.trainer import evaluate_checkpoint_full, run_sweep, train_mil_model

app = typer.Typer(
    name="scam-mil",
    help="Local Multiple Instance Learning (MIL) scam-window detector.",
    no_args_is_help=True,
)
console = Console()


@app.command()
def train(
    config: Path = typer.Option(Path("configs/default.yaml"), "--config", "-c", help="YAML config path."),
    set_override: list[str] = typer.Option(
        [],
        "--set",
        "-s",
        help="Dot-notation config override, e.g. --set windowing.window_size=40",
    ),
) -> None:
    """Train the MIL scam-window detector and save standalone inference checkpoint."""
    cfg = load_config(config, overrides=set_override)
    res = train_mil_model(cfg, console=console)
    console.print(
        f"[bold green]Training complete.[/bold green] Standalone window model saved to: "
        f"[underline]{res['best_checkpoint']}[/underline]"
    )


@app.command("eval")
def evaluate(
    checkpoint: Path = typer.Option(..., "--checkpoint", help="Path to saved `best_window_model/`."),
    output_dir: Path = typer.Option(Path("runs/eval"), "--output-dir", "-o", help="Directory for eval artifacts."),
    backend: Literal["pytorch", "onnx", "onnx-int8"] = typer.Option("pytorch", "--backend"),
    device: str = typer.Option("auto", "--device"),
    window_size: Optional[int] = typer.Option(None, "--window-size", "-x", help="Override window size X (words)."),
    stride: Optional[int] = typer.Option(None, "--stride", help="Override window stride (words)."),
    threshold: Optional[float] = typer.Option(None, "--threshold", help="Override classification threshold."),
) -> None:
    """Run the 3-tier evaluation suite and generate `report.html`."""
    evaluate_checkpoint_full(
        checkpoint_dir=checkpoint,
        output_dir=output_dir,
        backend=backend,
        device=device,
        window_size_override=window_size,
        stride_override=stride,
        threshold_override=threshold,
        console=console,
    )


@app.command()
def sweep(
    config: Path = typer.Option(Path("configs/default.yaml"), "--config", "-c"),
    mode: Literal["pooling", "loto"] = typer.Option("pooling", "--mode", help="Sweep mode: pooling or loto."),
    set_override: list[str] = typer.Option([], "--set", "-s"),
) -> None:
    """Run a comparison sweep across MIL pooling strategies or Leave-One-Scam-Type-Out."""
    cfg = load_config(config, overrides=set_override)
    rows = run_sweep(cfg, mode=mode, console=console)
    table = Table(title=f"Sweep Summary ({mode})")
    table.add_column("Variant")
    table.add_column("Bag ROC-AUC", justify="right")
    table.add_column("Bag PR-AUC", justify="right")
    table.add_column("Bag F1", justify="right")
    table.add_column("Needle Win AUC", justify="right")
    table.add_column("Top-1 Hit", justify="right")
    table.add_column("Ctrl FPR", justify="right")
    for r in rows:
        table.add_row(
            str(r["variant"]),
            f"{r['test_bag_roc_auc']:.4f}",
            f"{r['test_bag_pr_auc']:.4f}",
            f"{r['test_bag_f1']:.4f}",
            f"{r['needle_window_roc_auc']:.4f}",
            f"{r['needle_top1_hit']:.4f}",
            f"{r['benign_control_fpr']:.4f}",
        )
    console.print(table)


@app.command("export-onnx")
def export_onnx(
    checkpoint: Path = typer.Option(..., "--checkpoint", help="Path to standalone `best_window_model/`."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output ONNX file path."),
    quantize_int8: bool = typer.Option(True, "--quantize-int8/--no-quantize-int8"),
    keep_fp32: bool = typer.Option(True, "--keep-fp32/--drop-fp32", help="Keep FP32 model.onnx alongside INT8."),
    opset: int = typer.Option(17, "--opset"),
    benchmark: bool = typer.Option(True, "--benchmark/--no-benchmark"),
) -> None:
    """Discard MIL pooling and export standalone WindowScamClassifier to ONNX FP32/INT8."""
    report = export_window_classifier_to_onnx(
        checkpoint_dir=checkpoint,
        output_path=output,
        quantize_int8=quantize_int8,
        keep_fp32=keep_fp32,
        opset=opset,
        run_benchmark=benchmark,
    )
    console.print_json(json.dumps(report, indent=2))


@app.command("save-weights")
def save_weights(
    checkpoint: Path = typer.Option(..., "--checkpoint", help="Path to standalone `best_window_model/`."),
    output: Path = typer.Option(
        Path("models/scam_window_x50.safetensors"),
        "--output",
        "-o",
        help="Destination single weights file (`.safetensors` or `.pt`).",
    ),
    dtype: Literal["bf16", "fp16", "fp32"] = typer.Option("bf16", "--dtype", help="Storage tensor dtype."),
) -> None:
    """Save encoder + classification head + metadata into a single portable weights file."""
    import torch

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    model, _, metadata = WindowScamClassifier.load_pretrained(checkpoint, map_location="cpu")
    saved = model.save_single_file(output, metadata=metadata, save_dtype=dtype_map[dtype])
    size_mb = saved.stat().st_size / (1024 * 1024)
    console.print(
        f"[bold green]Saved standalone weights file:[/bold green] {saved} ({size_mb:.2f} MB, dtype={dtype})"
    )


@app.command("compare-windows")
def compare_windows(
    checkpoint: Path = typer.Option(..., "--checkpoint", help="Primary checkpoint for runtime X sweep."),
    window_sizes: str = typer.Option(
        "15,25,35,50,65,80,100",
        "--window-sizes",
        help="Comma-separated window sizes X to benchmark on the primary checkpoint.",
    ),
    extra_checkpoint: list[str] = typer.Option(
        [],
        "--extra",
        help="Additional dedicated checkpoints in `label=path:eval_x:stride` format.",
    ),
    stride_ratio: float = typer.Option(0.4, "--stride-ratio", help="Stride as fraction of X."),
    output_dir: Path = typer.Option(Path("results"), "--output-dir", "-o"),
    backend: Literal["pytorch", "onnx", "onnx-int8"] = typer.Option("pytorch", "--backend"),
    device: str = typer.Option("auto", "--device"),
) -> None:
    """Benchmark multiple window sizes X and write CSV, JSON, and Markdown comparison files."""
    meta_file = checkpoint / "window_config.json"
    trained_x = int(json.loads(meta_file.read_text(encoding="utf-8")).get("window_size", 50)) if meta_file.exists() else 50

    targets: list[BenchmarkTarget] = []
    for raw_x in window_sizes.split(","):
        raw_x = raw_x.strip()
        if not raw_x:
            continue
        x = int(raw_x)
        stride = max(1, int(round(x * stride_ratio)))
        lbl = f"x{trained_x}_eval_x{x}" if x != trained_x else f"x{trained_x}_trained"
        targets.append(
            BenchmarkTarget(
                label=lbl,
                checkpoint_dir=checkpoint,
                trained_window_size=trained_x,
                eval_window_size=x,
                stride=stride,
            )
        )

    for spec in extra_checkpoint:
        # Format: label=path:eval_x:stride
        lbl, rest = spec.split("=", 1)
        parts = rest.split(":")
        ckpt_p = Path(parts[0])
        ex = int(parts[1])
        st = int(parts[2]) if len(parts) > 2 else max(1, int(round(ex * stride_ratio)))
        m_file = ckpt_p / "window_config.json"
        tx = int(json.loads(m_file.read_text(encoding="utf-8")).get("window_size", ex)) if m_file.exists() else ex
        targets.append(
            BenchmarkTarget(
                label=lbl.strip(),
                checkpoint_dir=ckpt_p,
                trained_window_size=tx,
                eval_window_size=ex,
                stride=st,
            )
        )

    run_window_size_comparison(
        targets=targets,
        output_dir=output_dir,
        backend=backend,
        device=device,
        console=console,
    )
    console.print(
        f"[bold green]Comparison saved to:[/bold green] "
        f"{output_dir / 'window_size_comparison.md'} (+ .csv, .json)"
    )


@app.command()
def infer(
    checkpoint: Path = typer.Option(..., "--checkpoint", help="Path to `best_window_model/`."),
    backend: Literal["pytorch", "onnx", "onnx-int8"] = typer.Option("pytorch", "--backend"),
    device: str = typer.Option("auto", "--device"),
    mode: Literal["scan", "stream"] = typer.Option("scan", "--mode"),
    file: Optional[Path] = typer.Option(None, "--file", "-f", help="Path to text transcript file."),
    text: Optional[str] = typer.Option(None, "--text", "-t", help="Inline conversation text."),
    sample_test_idx: Optional[int] = typer.Option(
        None, "--sample-test-idx", help="Load dialogue #N from HF test split for quick demo."
    ),
    window_size: Optional[int] = typer.Option(None, "--window-size", "-x"),
    stride: Optional[int] = typer.Option(None, "--stride"),
    high_threshold: Optional[float] = typer.Option(None, "--high-threshold"),
    low_threshold: Optional[float] = typer.Option(None, "--low-threshold"),
    words_per_sec: float = typer.Option(0.0, "--words-per-sec", help="Simulate real-time streaming pace (0=instant)."),
) -> None:
    """Run full-transcript scan or live streaming scam-window detection."""
    predictor = load_predictor(checkpoint, backend=backend, device=device)
    detector = StreamingScamDetector(
        predictor=predictor,
        window_size=window_size,
        stride=stride,
        high_threshold=high_threshold,
        low_threshold=low_threshold,
    )

    sample_label = 0
    sample_type = "custom"
    sample_id = 0

    if sample_test_idx is not None:
        cfg = load_config(checkpoint / "train_config.yaml") if (checkpoint / "train_config.yaml").exists() else load_config()
        splits = load_scam_dialogue_splits(cfg)
        rec = splits.test[sample_test_idx]
        dialogue = rec.dialogue
        sample_label = rec.label
        sample_type = rec.type
        sample_id = rec.idx
    elif file is not None:
        dialogue = file.read_text(encoding="utf-8")
    elif text is not None:
        dialogue = text
    elif not sys.stdin.isatty():
        dialogue = sys.stdin.read()
    else:
        raise typer.BadParameter("Provide one of --file, --text, --sample-test-idx, or pipe text via stdin.")

    if mode == "scan":
        res = detector.scan_conversation(dialogue)
        pred = DialoguePrediction(
            idx=sample_id,
            label=sample_label,
            type=sample_type,
            formatted=res.formatted,
            windows=res.windows,
            window_probs=res.window_probs,
            max_prob=res.max_prob,
        )
        render_cli_heatmap(pred, threshold=res.threshold, top_k_windows=3, console=console)
        return

    # Streaming mode: feed token-by-token (or small word chunks) through rolling buffer.
    console.print(
        f"[bold cyan]Live Streaming Detector[/bold cyan] | backend={backend} | "
        f"X={detector.window_size}, stride={detector.stride} | "
        f"high={detector.high_threshold:.2f}, low={detector.low_threshold:.2f} "
        f"(consecutive={detector.consecutive_windows})"
    )
    tokens = dialogue.strip().split()
    delay = (1.0 / words_per_sec) if words_per_sec > 0.0 else 0.0

    alerts_fired = 0
    for tok in tokens:
        events = detector.feed(tok)
        for ev in events:
            alerts_fired += int(ev.alert)
            _print_stream_event(ev)
        if delay > 0.0:
            time.sleep(delay)

    tail = detector.flush()
    if tail is not None:
        alerts_fired += int(tail.alert)
        _print_stream_event(tail)

    console.print(
        f"[bold]Stream finished[/bold] | total_words={detector._total_words} | alerts_fired={alerts_fired}"
    )


@app.command("eval-ood")
def eval_ood(
    checkpoint: Path = typer.Option(..., "--checkpoint", help="Path to standalone `best_window_model/`."),
    output_dir: Path = typer.Option(Path("results/ood_eval"), "--output-dir", "-o"),
    manifest: Optional[Path] = typer.Option(None, "--manifest", help="Optional frozen split manifest JSON."),
    backend: Literal["pytorch", "onnx", "onnx-int8"] = typer.Option("pytorch", "--backend"),
    device: str = typer.Option("auto", "--device"),
    include_tfidf: bool = typer.Option(True, "--tfidf/--no-tfidf", help="Also run Window TF-IDF OOD baseline."),
) -> None:
    """Evaluate a Stage 1 checkpoint across BothBosu, menaattia, and Fraud_Call OOD splits."""
    from scam_mil.data.multi_corpus import (
        MultiCorpusConfig,
        build_frozen_multi_corpus_splits,
        load_split_manifest,
        save_split_manifest,
    )
    from scam_mil.evaluation.ood_eval import evaluate_ood_suite, evaluate_tfidf_ood_baseline

    splits = load_split_manifest(manifest) if (manifest and manifest.exists()) else build_frozen_multi_corpus_splits(MultiCorpusConfig())
    if manifest is not None and not manifest.exists():
        save_split_manifest(splits, manifest)

    predictor = load_predictor(checkpoint, backend=backend, device=device)
    src_thr = float(predictor.metadata.get("best_f1_threshold", 0.50))
    win_size = int(predictor.metadata.get("window_size", 50))
    stride = int(predictor.metadata.get("stride", 20))
    summary = evaluate_ood_suite(
        predictor=predictor,
        splits=splits,
        output_dir=output_dir,
        source_threshold=src_thr,
        window_size=win_size,
        stride=stride,
        console=console,
    )
    if include_tfidf:
        train_bb = splits.by_source("train").get("bothbosu", [])
        val_bb = splits.by_source("val").get("bothbosu", [])
        tfidf_res = evaluate_tfidf_ood_baseline(
            train_records=train_bb,
            val_records=val_bb,
            test_by_corpus=splits.by_source("test"),
            window_size=win_size,
            stride=stride,
        )
        (output_dir / "tfidf_ood_baseline.json").write_text(json.dumps(tfidf_res, indent=2), encoding="utf-8")
    console.print(f"[bold green]OOD evaluation saved to:[/bold green] {output_dir} (corpora={len(summary.get('corpora', {}))})")


@app.command("train-multi")
def train_multi(
    config: Path = typer.Option(Path("configs/multi_corpus_x50.yaml"), "--config", "-c"),
    manifest: Optional[Path] = typer.Option(Path("results/corpus_splits_manifest.json"), "--manifest"),
    init_checkpoint: Optional[Path] = typer.Option(None, "--init-checkpoint"),
    set_override: list[str] = typer.Option([], "--set", "-s"),
) -> None:
    """Train a domain-balanced multi-corpus MIL detector on BothBosu + menaattia + Fraud_Call."""
    from scam_mil.data.multi_corpus import (
        build_frozen_multi_corpus_splits,
        load_split_manifest,
        save_split_manifest,
        train_multi_corpus_model,
    )

    cfg = load_config(config, overrides=set_override)
    if manifest and manifest.exists():
        splits = load_split_manifest(manifest)
    else:
        splits = build_frozen_multi_corpus_splits(cfg.multi_corpus)
        if manifest:
            save_split_manifest(splits, manifest)
    res = train_multi_corpus_model(
        app_cfg=cfg,
        multi_cfg=cfg.multi_corpus,
        splits=splits,
        output_dir=Path(cfg.output_dir),
        init_checkpoint=init_checkpoint,
        console=console,
    )
    console.print(f"[bold green]Multi-corpus training complete:[/bold green] {res['best_checkpoint']}")


@app.command("bench-asr")
def bench_asr(
    checkpoint: Path = typer.Option(..., "--checkpoint", help="Path to standalone `best_window_model/`."),
    manifest: Path = typer.Option(Path("results/corpus_splits_manifest.json"), "--manifest"),
    output_dir: Path = typer.Option(Path("results/asr_bench"), "--output-dir", "-o"),
    backend: Literal["pytorch", "onnx", "onnx-int8"] = typer.Option("onnx-int8", "--backend"),
    whisper_model: str = typer.Option("base.en", "--whisper-model"),
    robocall_max: int = typer.Option(150, "--robocall-max"),
) -> None:
    """Run synthetic WER (0/10/20%) sweep and real Whisper robocall benchmark."""
    from scam_mil.audio.robocall_loader import load_robocall_dataset
    from scam_mil.audio.whisper_pipeline import FasterWhisperTranscriber
    from scam_mil.data.multi_corpus import load_split_manifest
    from scam_mil.evaluation.asr_eval import (
        run_robocall_whisper_eval,
        run_synthetic_wer_sweep,
        save_asr_benchmark_report,
    )

    splits = load_split_manifest(manifest)
    predictor = load_predictor(checkpoint, backend=backend, device="auto" if backend == "pytorch" else "cpu")
    thr = float(predictor.metadata.get("best_f1_threshold", 0.50))
    test_by = {k: [r.to_dialogue_record() for r in v] for k, v in splits.by_source("test").items()}
    wer_report = run_synthetic_wer_sweep(predictor, test_by, threshold=thr, wer_levels=(0.0, 0.10, 0.20))

    samples = load_robocall_dataset(max_samples=robocall_max, download_audio=True)
    transcriber = FasterWhisperTranscriber(model_size=whisper_model)
    robo_report = run_robocall_whisper_eval(predictor, samples, transcriber=transcriber, threshold=thr)
    save_asr_benchmark_report(
        {"synthetic_wer_sweep": wer_report, "robocall_whisper": robo_report},
        output_dir,
    )
    console.print(f"[bold green]ASR benchmark saved to:[/bold green] {output_dir}")


@app.command("build-rag")
def build_rag(
    checkpoint: Path = typer.Option(..., "--checkpoint"),
    manifest: Path = typer.Option(Path("results/corpus_splits_manifest.json"), "--manifest"),
    qdrant_path: Path = typer.Option(Path("runs/stage2_qdrant"), "--qdrant-path"),
    embedder_model: str = typer.Option("BAAI/bge-small-en-v1.5", "--embedder"),
    backend: Literal["pytorch", "onnx", "onnx-int8"] = typer.Option("onnx-int8", "--backend"),
) -> None:
    """Build train-only embedded Qdrant dual-template RAG index (zero val/test leakage)."""
    from scam_mil.data.multi_corpus import load_split_manifest
    from scam_mil.verifier.rag_index import DualTemplateRAGIndex, SentenceTransformerEmbedder

    splits = load_split_manifest(manifest)
    predictor = load_predictor(checkpoint, backend=backend, device="auto" if backend == "pytorch" else "cpu")
    embedder = SentenceTransformerEmbedder(model_name=embedder_model, device="cpu")
    index = DualTemplateRAGIndex(embedder=embedder, qdrant_path=qdrant_path)
    stats = index.build_from_train_records(
        [r.to_dialogue_record() for r in splits.train],
        predictor=predictor,
        split_name="train",
    )
    index.save_manifest()
    index.close()
    console.print_json(json.dumps(stats, indent=2))


@app.command("eval-cascade")
def eval_cascade(
    checkpoint: Path = typer.Option(..., "--checkpoint"),
    manifest: Path = typer.Option(Path("results/corpus_splits_manifest.json"), "--manifest"),
    qdrant_path: Path = typer.Option(Path("runs/stage2_qdrant"), "--qdrant-path"),
    fusion_path: Path = typer.Option(Path("runs/stage2_cascade/fusion_model.json"), "--fusion-path"),
    output_dir: Path = typer.Option(Path("results/stage2_cascade"), "--output-dir", "-o"),
    backend: Literal["pytorch", "onnx", "onnx-int8"] = typer.Option("onnx-int8", "--backend"),
) -> None:
    """Run Stage 1 vs Stage 1+2 (RAG + X=80) cascade ablation across 1%-50% scam prevalence."""
    from scam_mil.data.multi_corpus import load_split_manifest
    from scam_mil.evaluation.base_rate import run_cascade_ablation
    from scam_mil.verifier.cascade import Stage2CascadeVerifier, Stage2Config
    from scam_mil.verifier.fusion import Stage2FusionScorer
    from scam_mil.verifier.rag_index import DualTemplateRAGIndex, SentenceTransformerEmbedder

    splits = load_split_manifest(manifest)
    cfg = Stage2Config(qdrant_path=str(qdrant_path))
    predictor = load_predictor(checkpoint, backend=backend, device="auto" if backend == "pytorch" else "cpu")
    embedder = SentenceTransformerEmbedder(model_name=cfg.embedder_model, device="cpu")
    index = DualTemplateRAGIndex.load(embedder=embedder, qdrant_path=qdrant_path)
    fusion = Stage2FusionScorer.load(fusion_path) if fusion_path.exists() else None
    verifier = Stage2CascadeVerifier(predictor=predictor, rag_index=index, fusion=fusion, config=cfg)
    thr = float(predictor.metadata.get("best_f1_threshold", 0.50))
    report = run_cascade_ablation(
        verifier=verifier,
        test_records=[r.to_dialogue_record() for r in splits.test],
        threshold_map={"default": thr},
        output_dir=output_dir,
    )
    index.close()
    console.print(f"[bold green]Cascade ablation saved to:[/bold green] {output_dir} (modes={list(report['modes'].keys())})")


def _print_stream_event(ev: Any) -> None:
    bar_len = 24
    filled = int(round(ev.prob * bar_len))
    bar = "█" * filled + "░" * (bar_len - filled)
    color = "bold red" if ev.alert else ("yellow" if ev.prob >= 0.4 else "green")
    alert_tag = f" [bold white on red] ALERT: {ev.alert_reason} [/bold white on red]" if ev.alert else ""
    snippet = ev.window_text if len(ev.window_text) <= 95 else ev.window_text[:92] + "..."
    console.print(
        f"[{color}]win#{ev.window_idx:02d} [{ev.word_start:03d}-{ev.word_end:03d}] "
        f"p={ev.prob:.3f} {bar}[/{color}]{alert_tag}\n  [dim]{snippet}[/dim]"
    )


if __name__ == "__main__":
    app()

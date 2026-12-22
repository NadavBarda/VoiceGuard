"""Week 12 Pipeline: Train-Only Embedded Qdrant RAG + Val Fusion + 1%-50% Base-Rate Cascade Ablation."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console

from scam_mil.config import load_config
from scam_mil.data.asr_noise import apply_asr_noise
from scam_mil.data.dataset import DialogueRecord
from scam_mil.data.multi_corpus import load_split_manifest
from scam_mil.data.preprocessing import format_dialogue, render_window_text
from scam_mil.data.windowing import slice_windows
from scam_mil.evaluation.base_rate import (
    DEFAULT_PREVALENCES,
    calibrate_two_tier_thresholds,
    run_cascade_ablation,
)
from scam_mil.inference.predictor import load_predictor
from scam_mil.verifier.cascade import Stage2CascadeVerifier
from scam_mil.verifier.fusion import Stage2FusionScorer, extract_fusion_features
from scam_mil.verifier.rag_index import DualTemplateRAGIndex, SentenceTransformerEmbedder

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "results" / "corpus_splits_manifest.json"
SUMMARY_PATH = ROOT / "results" / "week12_stage2_summary.json"


def _collect_val_fusion_dataset(
    val_records: list[DialogueRecord],
    predictor: Any,
    rag_index: DualTemplateRAGIndex,
    window_size: int = 50,
    stride: int = 20,
    wide_window_size: int = 80,
    top_k: int = 5,
    borderline_only_min: float = 0.15,
    borderline_only_max: float = 0.95,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Build val-only feature matrix for Stage 2 LogisticRegression fusion (call-peak + borderline windows)."""
    feats: list[np.ndarray] = []
    labels: list[int] = []
    stats = {"total_val_calls": len(val_records), "selected_windows": 0, "pos_windows": 0, "neg_windows": 0}

    old_max = getattr(predictor, "max_token_length", 128)
    wide_max = max(old_max, min(512, int(wide_window_size * 2.2) + 24))

    for rec in val_records:
        fmt = format_dialogue(rec.dialogue, speaker_mode="keep", drop_tags=False)
        wins = slice_windows(fmt, window_size=window_size, stride=stride, right_align_tail=True, min_window_words=10)
        if not wins:
            continue
        p50_list = predictor.predict_proba([w.text for w in wins], batch_size=32).tolist()
        # Pick peak window per call + any borderline window so fusion learns both call peaks and borderline FPs
        peak_idx = int(np.argmax(p50_list))
        chosen_indices = {peak_idx}
        for i, p50 in enumerate(p50_list):
            if borderline_only_min <= p50 <= borderline_only_max:
                chosen_indices.add(i)

        words = fmt.words
        include_tags = True
        for idx in sorted(chosen_indices):
            w = wins[idx]
            p50 = float(p50_list[idx])
            wide_start = max(0, w.word_end - wide_window_size)
            wide_text, _ = render_window_text(words[wide_start : w.word_end], include_tags=include_tags)
            predictor.max_token_length = wide_max
            p80 = float(predictor.predict_proba([wide_text], batch_size=1)[0])
            predictor.max_token_length = old_max
            rag_res = rag_index.query(w.text, top_k=top_k)
            feats.append(extract_fusion_features(p50, p80, rag_res))
            labels.append(int(rec.label))
            stats["selected_windows"] += 1
            if rec.label == 1:
                stats["pos_windows"] += 1
            else:
                stats["neg_windows"] += 1

    return np.vstack(feats), np.asarray(labels, dtype=np.int64), stats


def _make_noisy_records(records: list[DialogueRecord], wer: float, seed: int = 42) -> list[DialogueRecord]:
    noisy: list[DialogueRecord] = []
    for i, r in enumerate(records):
        txt = apply_asr_noise(
            r.dialogue,
            lowercase=True,
            strip_punctuation=True,
            wer=wer,
            preserve_speaker_tags=False,
            rng=random.Random(seed + i),
        )
        noisy.append(DialogueRecord(idx=r.idx, dialogue=txt, label=r.label, type=r.type))
    return noisy


def main() -> None:
    console = Console()
    cfg = load_config(ROOT / "configs" / "stage2_cascade.yaml")
    s2 = cfg.stage2
    splits = load_split_manifest(MANIFEST_PATH)

    # Prefer Week 11 ASR-augmented model (or fall back to Week 10 model)
    wk11_ckpt = ROOT / "runs" / "multi_corpus_asr_x50" / "best_window_model"
    wk10_ckpt = ROOT / "runs" / "multi_corpus_x50" / "best_window_model"
    stage1_ckpt = wk11_ckpt if (wk11_ckpt / "window_config.json").exists() else wk10_ckpt
    backend = "onnx-int8" if (stage1_ckpt / "model_int8.onnx").exists() else "pytorch"
    console.print(f"[bold cyan]Week 12: Using Stage 1 checkpoint {stage1_ckpt} (backend={backend})[/bold cyan]")

    predictor = load_predictor(stage1_ckpt, backend=backend, device="cpu" if backend == "onnx-int8" else "auto")
    embedder = SentenceTransformerEmbedder(model_name=s2.embedder_model, device="cpu")

    train_recs = [r.to_dialogue_record() for r in splits.train]
    val_recs = [r.to_dialogue_record() for r in splits.val]
    test_recs = [r.to_dialogue_record() for r in splits.test]
    bothbosu_test = [r.to_dialogue_record() for r in splits.by_source("test").get("bothbosu", [])]

    # 1. Load or build train-only embedded Qdrant dual-template RAG index
    qdrant_dir = ROOT / s2.qdrant_path
    try:
        rag_index = DualTemplateRAGIndex.load(embedder=embedder, qdrant_path=qdrant_dir)
        build_stats = rag_index.build_stats
        console.print(f"[yellow]Loaded existing train-only Qdrant index from {qdrant_dir}[/yellow]")
    except FileNotFoundError:
        console.print(f"[bold cyan]Week 12.1: Building train-only embedded Qdrant index at {qdrant_dir}...[/bold cyan]")
        rag_index = DualTemplateRAGIndex(embedder=embedder, qdrant_path=qdrant_dir)
        build_stats = rag_index.build_from_train_records(
            train_recs,
            predictor=predictor,
            window_size=s2.window_size,
            stride=s2.stride,
            scam_min_prob=s2.scam_template_min_prob,
            max_scam_templates=1500,
            max_benign_templates=2000,
            seed=cfg.seed,
            split_name="train",
        )
        rag_index.save_manifest()

    # Verify zero train->val/test leakage programmatically!
    val_leak = rag_index.assert_no_split_leakage([r.dialogue for r in val_recs], strict=False)
    test_leak = rag_index.assert_no_split_leakage([r.dialogue for r in test_recs], strict=False)
    console.print(f"RAG ready: {build_stats} | Leakage check val={val_leak}, test={test_leak}")

    # 2. Fit Stage 2 LogisticRegression fusion strictly on val split
    console.print("[bold cyan]Week 12.2: Fitting Stage 2 LogisticRegression fusion strictly on val split...[/bold cyan]")
    X_val, y_val, val_feat_stats = _collect_val_fusion_dataset(
        val_recs,
        predictor=predictor,
        rag_index=rag_index,
        window_size=s2.window_size,
        stride=s2.stride,
        wide_window_size=s2.wide_window_size,
        top_k=s2.top_k,
    )
    fusion = Stage2FusionScorer(C=1.0)
    fusion.fit(X_val, y_val, split_name="val")
    fusion_path = ROOT / "runs" / "stage2_cascade" / "fusion_model.json"
    fusion.save(fusion_path)

    # 3. Calibrate per-mode two-tier thresholds strictly on val split
    console.print("[bold cyan]Week 12.3: Calibrating per-mode 1% base-rate thresholds on val split...[/bold cyan]")
    verifier = Stage2CascadeVerifier(predictor=predictor, rag_index=rag_index, fusion=fusion, config=s2)
    val_labels = [r.label for r in val_recs]
    val_cal_by_mode: dict[str, dict[str, float]] = {}
    danger_thr_map: dict[str, float] = {}
    caution_thr_map: dict[str, float] = {}
    for mode in ("stage1_only", "stage1_plus_x80", "stage1_plus_rag", "full"):
        val_scores = [verifier.scan_conversation(r.dialogue, mode=mode).call_score for r in val_recs]
        cal = calibrate_two_tier_thresholds(
            val_labels,
            val_scores,
            target_prevalence=0.01,
            min_danger_precision=0.80,
            min_caution_recall=0.95,
            split_name="val",
        )
        val_cal_by_mode[mode] = cal
        danger_thr_map[mode] = cal["danger_threshold"]
        caution_thr_map[mode] = cal["caution_threshold"]

    # Apply calibrated full-mode two-tier thresholds onto verifier config for hysteresis evaluation
    s2_cal = s2.model_copy(
        update={
            "caution_threshold": caution_thr_map["full"],
            "danger_threshold": danger_thr_map["full"],
        }
    )
    verifier = Stage2CascadeVerifier(predictor=predictor, rag_index=rag_index, fusion=fusion, config=s2_cal)

    # 4. Run 4-mode cascade ablation on Clean Multi-Corpus Test, BothBosu Test, and 20% WER Test
    console.print("[bold cyan]Week 12.4: Running Stage 1 vs Stage 1+2 cascade ablation (1%-50% prevalence)...[/bold cyan]")
    out_root = ROOT / "results" / "week12_stage2_cascade"
    clean_ablation = run_cascade_ablation(
        verifier=verifier,
        test_records=test_recs,
        threshold_map=danger_thr_map,
        prevalences=DEFAULT_PREVALENCES,
        output_dir=out_root / "multi_corpus_clean",
        n_bootstrap=500,
        seed=cfg.seed,
    )
    bothbosu_ablation = run_cascade_ablation(
        verifier=verifier,
        test_records=bothbosu_test,
        threshold_map=danger_thr_map,
        prevalences=DEFAULT_PREVALENCES,
        output_dir=out_root / "bothbosu_clean",
        n_bootstrap=500,
        seed=cfg.seed,
    )
    noisy_test_recs = _make_noisy_records(test_recs, wer=0.20, seed=cfg.seed + 77)
    wer20_ablation = run_cascade_ablation(
        verifier=verifier,
        test_records=noisy_test_recs,
        threshold_map=danger_thr_map,
        prevalences=DEFAULT_PREVALENCES,
        output_dir=out_root / "multi_corpus_wer20",
        n_bootstrap=500,
        seed=cfg.seed,
    )

    rag_index.close()

    summary: dict[str, Any] = {
        "stage1_checkpoint": str(stage1_ckpt),
        "stage1_backend": backend,
        "stage2_config": s2_cal.model_dump(mode="json"),
        "rag_build_stats": build_stats,
        "leakage_check": {"val": val_leak, "test": test_leak},
        "val_fusion_stats": val_feat_stats,
        "val_calibration_by_mode": val_cal_by_mode,
        "ablation_multi_corpus_clean": clean_ablation,
        "ablation_bothbosu_clean": bothbosu_ablation,
        "ablation_multi_corpus_wer20": wer20_ablation,
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    console.print(f"[bold green]Week 12 Stage 2 verifier evaluation complete![/bold green] Saved to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()

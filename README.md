# VoiceGuard — `scam-mil`: Local Multiple Instance Learning (MIL) Scam-Window Detector

[![CI](https://github.com/NadavBarda/VoiceGuard/actions/workflows/ci.yml/badge.svg)](https://github.com/NadavBarda/VoiceGuard/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/NadavBarda/VoiceGuard)](https://github.com/NadavBarda/VoiceGuard/releases/tag/v1.0.0)

**Team:** Nadav Barda · Lihi Talyosef · Avishay Fridman

End-to-end local **Multiple Instance Learning (MIL)** framework that trains a Hugging Face encoder (`microsoft/deberta-v3-small`, configurable) using only **conversation-level** scam/not-scam labels, then discards the pooling layer to score live sliding windows of configurable size **`X` words** (PyTorch CUDA or ONNX CPU). Phase 2 extends the midterm BothBosu-only detector into a **multi-corpus, ASR-robust, two-stage cascade**:

- **Stage 1** — X=50 MIL window classifier, domain-balanced across [`BothBosu/scam-dialogue`](https://huggingface.co/datasets/BothBosu/scam-dialogue), `menaattia`, and `Fraud_Call` (raw + stitched), trained with synthetic ASR noise and exported to ONNX INT8 for CPU streaming.
- **Speech front-end** — local `faster-whisper base.en` (CPU INT8) in 3 s streaming chunks, benchmarked on real `wspr-ncsu/robocall` audio.
- **Stage 2** — borderline-only verifier: train-only embedded Qdrant RAG index over `BAAI/bge-small-en-v1.5` embeddings + a wide X=80 context window + a val-fitted fusion scorer.

## Final Headline Results

All numbers are read from the committed JSON artifacts in [`results/`](results/) — see [`docs/RESULTS_REPORT.md`](docs/RESULTS_REPORT.md), Part II, for the full analysis.

| Area | Metric | Result | Source |
| :--- | :--- | :---: | :--- |
| Phase 0 audit | Clean deduped X=50 BothBosu test (bag F1 / Needle WinAUC) | `1.000` / `0.974` | `phase0_audit_summary.json` |
| Phase 0 audit | 4-fold LOTO unseen-scam ROC-AUC (min across folds) | `0.994` (recall `0.925–1.000`) | `phase0_audit_summary.json` |
| Phase 0 audit | True 50-word (63-token) CPU latency, ONNX INT8 | `19.26 ms` mean / `21.07 ms` p95 (`4.2×` vs PyTorch CPU) | `phase0_audit_summary.json` |
| Phase 0 audit | BF16 (CUDA) vs INT8 (CPU) full-test logit parity | Pearson `r = 0.9900` over `3,351` windows | `phase0_audit_summary.json` |
| Weeks 9–10 | Fraud_Call stitched F1 @ source threshold, zero-shot → multi-corpus | `0.068 → 0.955` | `weeks9_10_summary.json` |
| Weeks 9–10 | Macro OOD ROC-AUC (4 corpora), zero-shot → multi-corpus | `0.822 → 0.995` | `weeks9_10_summary.json` |
| Week 11 | menaattia recall @ 20% WER, clean → ASR-augmented | `0.880 → 0.917` | `week11_asr_whisper_benchmark.json` |
| Week 11 | Real robocall recall (N=150, 31 campaigns) | `90.0%` @ thr 0.500 · `78.0%` @ thr 0.968 | `week11_asr_whisper_benchmark.json` |
| Week 11 | CPU streaming step (Whisper p95 + ONNX INT8) | `1,549.4 ms` per 3 s chunk (< `3,000 ms`) | `week11_asr_whisper_benchmark.json` |
| Week 12 | Stage 2 recall lift at unchanged FPR (bothbosu / multi / multi @20% WER) | `+8.1` / `+2.3` / `+2.8` pts | `week12_stage2_summary.json` |
| Week 12 | Precision @ 1% scam prevalence (midterm → final, clean / 20% WER) | `35.0% → 100.0%` / `83.7%` | `week12_stage2_summary.json` |
| Week 12 | Stage 2 escalation rate · p50 CPU latency per window | `4.2%` · `20.0 ms` | `week12_stage2_summary.json` |

**Honest trade-offs:** multi-corpus training costs BothBosu needle localization (WinAUC `0.974 → 0.932`); median time-to-alert on robocalls is `22.5 s` vs. the `20 s` goal; the strict val-calibrated threshold (`0.968`) trades `12` points of robocall recall for low FPR on text corpora.

## Installation

```bash
uv sync                          # core: training, eval, ONNX export
uv sync --extra phase2           # + faster-whisper, qdrant-client, sentence-transformers, jiwer
uv sync --extra viz              # + matplotlib / python-pptx for figures and decks
```

## Quickstart — Midterm (Stage 1, BothBosu)

```bash
# 1. Run all 109 offline unit & integration tests
uv run pytest -v

# 2. Train MIL detector on RTX GPU (default: X=50 words, stride=20, DeBERTa-v3-small, bf16)
uv run scam-mil train --config configs/default.yaml

# Override window size X or pooling strategy from CLI:
uv run scam-mil train --config configs/default.yaml \
  --set windowing.window_size=40 \
  --set windowing.stride=16 \
  --set model.pooling=topk

# 3. Run 3-tier evaluation (Bag metrics + Needle Localization + Faithfulness + report.html)
uv run scam-mil eval \
  --checkpoint runs/default_x50/best_window_model \
  --output-dir runs/default_x50/eval

# 4. Export standalone window classifier (pooling discarded) to ONNX FP32 + INT8
uv run scam-mil export-onnx --checkpoint runs/default_x50/best_window_model --quantize-int8

# 5. Run full-transcript scan or simulated live streaming inference
uv run scam-mil infer --checkpoint runs/default_x50/best_window_model --mode scan --sample-test-idx 0
uv run scam-mil infer --checkpoint runs/default_x50/best_window_model --backend onnx-int8 --mode stream --sample-test-idx 0 --words-per-sec 12

# 6. Save standalone single-file weights (.safetensors / .pt)
uv run scam-mil save-weights \
  --checkpoint runs/default_x50/best_window_model \
  --output models/scam_window_deberta_v3_small_x50.safetensors

# 7. Benchmark multiple window sizes X and write CSV/JSON/Markdown comparison reports
uv run scam-mil compare-windows \
  --checkpoint runs/default_x50/best_window_model \
  --window-sizes "15,25,35,50,65,80,100" \
  --output-dir results

# 8. Optional sweeps (pooling comparison or Leave-One-Scam-Type-Out generalization)
uv run scam-mil sweep --config configs/default.yaml --mode pooling
uv run scam-mil sweep --config configs/default.yaml --mode loto
```

## Quickstart — Phase 2 (Multi-Corpus, ASR, Stage 2 Cascade)

```bash
# 9. Zero-shot OOD evaluation of any Stage 1 checkpoint across bothbosu / menaattia /
#    fraud_call_raw / fraud_call_stitched (+ Window TF-IDF OOD baseline). Freezes the split manifest.
uv run scam-mil eval-ood \
  --checkpoint runs/baseline_x50_dedup/best_window_model \
  --manifest results/corpus_splits_manifest.json \
  --output-dir results/week9_ood_zeroshot

# 10. Domain-balanced multi-corpus MIL training (clean; add ASR noise with the _asr config)
uv run scam-mil train-multi --config configs/multi_corpus_x50.yaml
uv run scam-mil train-multi --config configs/multi_corpus_asr_x50.yaml

# 11. Synthetic 0/10/20% WER sweep + real wspr-ncsu/robocall Whisper benchmark
uv run scam-mil bench-asr \
  --checkpoint runs/multi_corpus_asr_x50/best_window_model \
  --backend onnx-int8 --whisper-model base.en --robocall-max 150 \
  --output-dir results/week11_asr_aug_model

# 12. Build the train-only embedded Qdrant RAG index (BAAI/bge-small-en-v1.5, zero val/test leakage)
uv run scam-mil build-rag \
  --checkpoint runs/multi_corpus_asr_x50/best_window_model \
  --qdrant-path runs/stage2_qdrant

# 13. Stage 1 vs Stage 1+2 cascade ablation across 1%–50% scam prevalence
uv run scam-mil eval-cascade \
  --checkpoint runs/multi_corpus_asr_x50/best_window_model \
  --qdrant-path runs/stage2_qdrant \
  --fusion-path runs/stage2_cascade/fusion_model.json \
  --output-dir results/week12_stage2_cascade
```

### Phase 2 Configs

| Config | Purpose |
| :--- | :--- |
| `configs/baseline_x50_dedup.yaml` | Phase 0 clean, train-deduplicated X=50 BothBosu baseline |
| `configs/multi_corpus_x50.yaml` | Week 10 domain-balanced multi-corpus Stage 1 (clean text) |
| `configs/multi_corpus_asr_x50.yaml` | Week 11 multi-corpus Stage 1 with 5–20% synthetic ASR noise |
| `configs/stage2_cascade.yaml` | Week 12 Stage 2 verifier (RAG top-k, borderline band, X=80, thresholds) |

### Reproducible End-to-End Pipelines

Each script reruns one phase and writes the verified summary JSON in `results/`:

| Script | Produces |
| :--- | :--- |
| `python scripts/run_phase0_audit.py` | `results/phase0_audit_summary.json` — deduped baseline, 50-word ONNX latency, BF16↔INT8 parity, 4-fold LOTO |
| `python scripts/run_weeks9_10_ood.py` | `results/weeks9_10_summary.json`, `results/week10_data_audit.json` — frozen splits, zero-shot OOD, multi-corpus training |
| `python scripts/run_week11_asr.py` | `results/week11_asr_whisper_benchmark.json` — WER sweep, Whisper robocall benchmark, ASR-augmented training |
| `python scripts/run_week12_stage2.py` | `results/week12_stage2_summary.json` — RAG build, leakage check, val fusion, cascade ablation |
| `python scripts/generate_final_charts.py` | `docs/figures/10–13_*.png` — Phase 2 figures from the JSONs above |

## Documentation, Presentations, Graphs & Results

- **[Final Presentation (`docs/VoiceGuard_Final_Presentation.html` / `.pptx`)](docs/VoiceGuard_Final_Presentation.html)** — Phase 2 final deck (`docs/VoiceGuard_Final_Presentation.pptx`); regenerate with `python scripts/generate_final_presentation.py`.
- **[Midterm Presentation (`docs/VoiceGuard_Midterm_Presentation.pptx` / `.html`)](docs/VoiceGuard_Midterm_Presentation.html)** — 16-slide midterm presentation (Scope Refinement, Literature Review, EDA, 3 Baselines, MIL Architecture, Results, Error Analysis, Self-Audit & Completion Plan). Regenerate with `python scripts/generate_midterm_presentation.py`.
- **[Results & Analysis Report (`docs/RESULTS_REPORT.md`)](docs/RESULTS_REPORT.md)** — Part I (midterm, figures `01–09`) and Part II (Phase 0 audit + Weeks 9–12, figures `10–13`).
- **[EDA & Baseline Benchmark (`results/eda_and_baselines.json`)](results/eda_and_baselines.json)** — Reproducible EDA + Keyword/TF-IDF/ASR-noise baseline suite (`python scripts/run_eda_and_baselines.py`).
- **[Window-Size Comparison Matrix (`results/window_size_comparison.md`)](results/window_size_comparison.md)** — Side-by-side comparison across `X = 15..100`, also in CSV and JSON.
- **[Engineering Process Log (`docs/PROCESS_AND_RESULTS.md`)](docs/PROCESS_AND_RESULTS.md)** — Full sub-task execution log and mid-training epoch tables.

## Pre-Trained `v1.0.0` Release Weights & Tokenizer Provenance

Trained binary weights (`*.safetensors`, `*.onnx`, 164–540 MB), the embedded Qdrant index (`runs/stage2_qdrant`), and downloaded robocall audio exceed GitHub's 100 MB file limit and are excluded via `.gitignore`.

Download the final Phase-2 **multi-corpus, ASR-hardened** checkpoint directly from **[GitHub Release `v1.0.0`](https://github.com/NadavBarda/VoiceGuard/releases/tag/v1.0.0)**:
- `scam_window_deberta_v3_small_multi_asr_x50_int8.onnx` (`163.7 MB`) — dynamic INT8 ONNX CPU window classifier (`18.9 ms` / 50-word window)
- `scam_window_deberta_v3_small_multi_asr_x50.safetensors` (`269.5 MB`) — standalone `bf16` PyTorch/SafeTensors weights
- `models/scam_window_deberta_v3_small_multi_asr_x50_config.json` & `models/stage2_fusion_model.json` — tracked directly in this repository

**Tokenizer provenance:** All `v1.0.0` weights use the **unmodified `microsoft/deberta-v3-small` tokenizer** (no custom added tokens). Place the downloaded `.onnx` file alongside `window_config.json` and load directly:

```python
import json
from pathlib import Path
from transformers import AutoTokenizer
from scam_mil.inference.predictor import OnnxWindowPredictor

tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-v3-small")
meta = json.loads(Path("models/scam_window_deberta_v3_small_multi_asr_x50_config.json").read_text())
predictor = OnnxWindowPredictor(
    "scam_window_deberta_v3_small_multi_asr_x50_int8.onnx",
    tokenizer=tokenizer,
    metadata=meta,
    providers=["CPUExecutionProvider"],
)
probs = predictor.predict_proba(["caller: Your social security number has been suspended..."])
```

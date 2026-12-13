# `scam-mil` — Local Multiple Instance Learning (MIL) Scam-Window Detector

End-to-end local **Multiple Instance Learning (MIL)** framework that trains a Hugging Face encoder (`microsoft/deberta-v3-small`, configurable) using only **conversation-level** scam/not-scam labels from [`BothBosu/scam-dialogue`](https://huggingface.co/datasets/BothBosu/scam-dialogue), then discards the pooling layer to score live sliding windows of configurable size **`X` words** (PyTorch CUDA or ONNX CPU).

## Quickstart

```bash
# 1. Run unit & integration tests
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

## Documentation, Presentation, Graphs & Results

- **[Midterm Presentation (`docs/VoiceGuard_Midterm_Presentation.pptx` / `.html`)](docs/VoiceGuard_Midterm_Presentation.html)** — 16-slide midterm presentation (Scope Refinement, Literature Review, EDA, 3 Baselines, MIL Architecture, Results, Error Analysis, Self-Audit & Completion Plan). Regenerate with `python scripts/generate_midterm_presentation.py`.
- **[EDA & Baseline Benchmark (`results/eda_and_baselines.json`)](results/eda_and_baselines.json)** — Reproducible EDA + Keyword/TF-IDF/ASR-noise baseline suite (`python scripts/run_eda_and_baselines.py`).
- **[Results & Analysis Report (`docs/RESULTS_REPORT.md`)](docs/RESULTS_REPORT.md)** — Full explanation and multi-panel graphs (`docs/figures/`): MIL training dynamics, 11-variant window-size comparison, per-scenario breakdown, anti-shortcut separation, score concentration, live streaming traces, and ONNX latency benchmarks.
- **[Window-Size Comparison Matrix (`results/window_size_comparison.md`)](results/window_size_comparison.md)** — Complete side-by-side comparison across `X = 15..100` (runtime resizing vs. dedicated `X=25` / `X=80` models), also available in CSV and JSON.
- **[Engineering Process Log (`docs/PROCESS_AND_RESULTS.md`)](docs/PROCESS_AND_RESULTS.md)** — Full sub-task execution log and mid-training epoch tables.

> **Note on Large Binary Weights**: Trained binary model weights (`*.safetensors`, `*.pt`, `*.onnx`, 164–270 MB) exceed GitHub's 100 MB file limit and are excluded via `.gitignore`. Run `uv run scam-mil train` and `uv run scam-mil save-weights` (or `export-onnx`) locally to regenerate them.

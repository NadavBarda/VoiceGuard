# Process Log & Final Results — Local MIL Scam-Window Detector (`scam-mil`)

Complete engineering record, mid-training metrics, 3-tier held-out evaluation results, ONNX benchmarks, and live streaming verification.

## Sub-Task Completion Summary

| Sub-Task | Scope | Status | Verification / Key Result |
| :--- | :--- | :--- | :--- |
| **ST1** | `uv` + Python 3.12 + CUDA PyTorch + `pyproject.toml` + YAML Configs | ✅ Done | `uv 0.13.9`, Python `3.12.16`, `torch 2.15.0+cu132`, `cuda=True`, `bf16=True` on RTX 3070 |
| **ST2** | Speaker Turn Preprocessing & Parameterized `X`-Word Windowing | ✅ Done | Spoken-word counting invariant to speaker tags, right-aligned tails, `±20%` jitter; `9/9` unit tests pass |
| **ST3** | Dataset Loader, Stratified/LOTO Splits & Turn-Boundary Stitching | ✅ Done | Stratified `1,088 / 192 / 320` splits + benign-in-benign controls; `3/3` unit tests pass |
| **ST4** | Standalone `WindowScamClassifier`, Pluggable MIL Pooling & Losses | ✅ Done | `lse` / `topk` / `max` / `noisy_or`, chunked forward, `fp32` master weights + `278 MB` `bf16` checkpoints; `5/5` unit tests pass |
| **ST5** | RTX 3070 `bf16` Trainer, Checkpointing & Sweep Runner | ✅ Done | 8 epochs completed, peak VRAM `5,914 MB`; Best Epoch 6 (`val_PR=1.0000`, `val_needle_winAUC=0.9832`, `top1=100%`, `ctrl_FPR=0.0000`) |
| **ST6** | 3-Tier Evaluation Suite (Bag, Needle Localization, Faithfulness, HTML/CLI Heatmaps) | ✅ Done | Held-out `test` (`X=50`): `ROC-AUC=1.0000`, `F1=0.9907`, `Raw ASR F1=0.9938`, `Needle WinAUC=0.9830`, `Top-1=99.33%`, `Ctrl FPR=0.31%` |
| **ST7** | ONNX Export (FP32 + INT8) & Numerical Parity / Latency Benchmark | ✅ Done | FP32 parity `4.77e-6` logit / `8.20e-8` prob; `163.7 MB` `model_int8.onnx` runs in **`9.24 ms/window` on CPU** with `1.0000` ROC-AUC / `0.9936` WinAUC |
| **ST8** | `StreamingScamDetector` (Rolling Buffer + Hysteresis) & Unified CLI | ✅ Done | Verified on real scam (`#0`), benign (`#200`, `p=0.003`), and mixed benign→scam→benign live stream (`0.0009 → 0.9999 → 0.0014`) |
| **ST9** | Full Unit Test Suite & End-to-End RTX 3070 Training / Eval / Demo Run | ✅ Done | Regression suite updated (`23` original + `4` midterm audit unit tests = `27` total) |

## Engineering Fixes Logged

1. **`transformers 5.24` Default FP16 Checkpoint Loading**: `AutoModel.from_pretrained("microsoft/deberta-v3-small")` loaded master weights in `float16`, overflowing on step 1 under `bf16` autocast. Fixed in `src/scam_mil/model/mil_model.py` by enforcing `dtype=torch.float32` master weights (`0` NaN gradients verified).
2. **Disk-Space Optimization**: Serialized encoder checkpoints in `bfloat16` (`548 MB → 278 MB`), unlinked stale shards before saving, and quantized `MatMul`/`Gemm`/`Gather` in `export-onnx --drop-fp32` (`539.5 MB → 163.7 MB` `model_int8.onnx`).

## ST5 — 8-Epoch Training Log (`runs/default_x50`)

| Epoch | Time (s) | Peak VRAM (MB) | Train Loss (Bag / Neg / Sparsity) | Val Bag PR-AUC | Val Raw-ASR PR-AUC | Val Needle Win ROC-AUC | Val Needle Top-1 Hit | Val Benign-Ctrl FPR | Composite | Best? |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 108.3 | 5,468.5 | `0.5951` (`0.4937` / `0.2680` / `0.420`) | `1.0000` | `1.0000` | `0.8740` | `96.0%` | `0.0009` | `0.9370` | ✅ |
| 2 | 106.8 | 5,215.8 | `0.1630` (`0.1328` / `0.0165` / `0.506`) | `1.0000` | `1.0000` | `0.9672` | `100.0%` | `0.0000` | `0.9836` | ✅ |
| 3 | 107.7 | 5,532.7 | `0.1149` (`0.0834` / `0.0053` / `0.598`) | `1.0000` | `1.0000` | `0.9597` | `100.0%` | `0.0000` | `0.9799` | — |
| 4 | 107.7 | 5,862.1 | `0.1189` (`0.0877` / `0.0082` / `0.574`) | `1.0000` | `1.0000` | `0.9726` | `100.0%` | `0.0000` | `0.9863` | ✅ |
| 5 | 158.3 | 5,475.9 | `0.0920` (`0.0623` / `0.0029` / `0.577`) | `1.0000` | `1.0000` | `0.9820` | `100.0%` | `0.0000` | `0.9910` | ✅ |
| **6** | **225.1** | **5,300.8** | **`0.0885` (`0.0584` / `0.0025` / `0.587`)** | **`1.0000`** | **`1.0000`** | **`0.9832`** | **`100.0%`** | **`0.0000`** | **`0.9916`** | **⭐** |
| 7 | 221.0 | 5,669.1 | `0.0630` (`0.0327` / `0.0016` / `0.596`) | `1.0000` | `1.0000` | `0.9797` | `100.0%` | `0.0000` | `0.9899` | — |
| 8 | 221.7 | 5,913.6 | `0.0709` (`0.0420` / `0.0011` / `0.571`) | `1.0000` | `1.0000` | `0.9799` | `100.0%` | `0.0000` | `0.9899` | — |

## ST6 — 3-Tier Held-Out `test` Evaluation

| Tier / Metric | `X = 50, stride = 20` (Trained) | `X = 35, stride = 14` (Zero-Retrain Override) |
| :--- | :---: | :---: |
| **Tier 1 — Test Bag ROC-AUC / PR-AUC** | `1.0000` / `1.0000` | `1.0000` / `1.0000` |
| **Tier 1 — Test Bag F1 (P / R)** | `0.9907` (`0.982` / `1.000`) | `0.9786` (`0.958` / `1.000`) |
| **Tier 1b — Raw ASR (No Tags) PR-AUC / F1** | `1.0000` / `0.9938` | `1.0000` / `0.9786` |
| **Tier 2a — Needle Window ROC-AUC / PR-AUC** | `0.9830` / `0.9614` | `0.9706` / `0.9313` |
| **Tier 2a — Needle Top-1 Hit Rate (Strong ≥35%)** | `99.33%` (`98.67%`) | `99.33%` (`98.67%`) |
| **Tier 2a — Mean Top-1 Overlap / IoU** | `89.04%` / `0.5771` | `92.25%` / `0.4351` |
| **Tier 2a — Benign Context / Control FPR** | `0.46%` / `0.31%` | `0.70%` / `0.42%` |
| **Tier 2b — Deletion Gap (Stitched)** | `+0.3881` | `+0.2774` |
| **Tier 3 — HTML Report** | `runs/default_x50/eval/report.html` | `runs/default_x50/eval_x35/report.html` |

## ST7 — ONNX Export, Parity & Latency Benchmarks

| Backend | Size | Single-Window Mean (ms) | Single-Window p95 (ms) | Batch-8 Mean (ms/win) | Parity / Accuracy |
| :--- | :---: | :---: | :---: | :---: | :--- |
| PyTorch CUDA (`bf16`, RTX 3070) | `278 MB` | `11.24` | `11.33` | `1.75` | Baseline (GPU) |
| PyTorch CPU (`fp32`) | `278 MB` | `40.64` | `40.83` | `13.75` | Exact baseline |
| ONNX CPU (`fp32`) | `539.5 MB` | `13.48` | `13.83` | `10.21` | `max logit diff = 4.77e-6`, `prob diff = 8.20e-8` |
| ONNX CPU (`int8`, saved) | `163.7 MB` | `9.24` | `9.55` | `8.57` | Held-out: Bag ROC-AUC `1.0000`, F1 `1.0000`, Needle WinAUC `0.9936`, Top-1 `100%`, Ctrl FPR `0.0000` |

## ST8 — Live Streaming Trace (`insurance+support`, Needle = Words `116–199`, `onnx-int8` CPU)

```text
win#00 [000-050] (benign) p=0.0008
win#01 [020-070] (benign) p=0.0009
win#02 [040-090] (benign) p=0.0009
win#03 [060-110] (benign) p=0.0009
win#04 [080-130] (NEEDLE) p=0.0023
win#05 [100-150] (NEEDLE) p=0.9988 <-- ALERT (high_spike (0.999 >= 0.60))
win#06 [120-170] (NEEDLE) p=0.9999
win#07 [140-190] (NEEDLE) p=0.9999
win#08 [160-210] (NEEDLE) p=0.9997 <-- ALERT (high_spike (1.000 >= 0.60))
win#09 [180-230] (NEEDLE) p=0.1045
win#10 [200-250] (benign) p=0.0014
win#11 [220-270] (benign) p=0.0071
win#12 [240-290] (benign) p=0.2963
win#13 [260-310] (benign) p=0.0081
win#14 [280-330] (benign) p=0.0022
win#15 [300-350] (benign) p=0.0032
win#16 [308-358] (benign) p=0.0037
```

## Standalone Model Weight Files (`models/`) & 11-Variant Window-Size Comparison

- Saved standalone weight files (`0.00e+00` reload parity):
  - `models/scam_window_deberta_v3_small_x50.safetensors` (`269.53 MB`) & `.pt` (`269.56 MB`) & `_int8.onnx` (`163.71 MB`)
  - `models/scam_window_deberta_v3_small_x25.safetensors` (`269.53 MB`, dedicated short-window)
  - `models/scam_window_deberta_v3_small_x80.safetensors` (`269.53 MB`, dedicated wide-window)
- Full comparison reports: `results/window_size_comparison.md`, `results/window_size_comparison.csv`, `results/window_size_comparison.json`.

| Variant | Mode | Train→Eval `X` | Stride | Avg Wins/Call | Bag F1 (FP/FN) | Raw-ASR F1 | Needle WinAUC | Top-1 Hit | Top-1 IoU | Benign Ctrl FPR | Deletion Gap | Mean Words→Alert | Single Win (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `x50_eval_x15` | runtime_override | `50→15` | `6` | 37.1 | `0.8815` (43/0) | `0.8767` | `0.9228` | `96.00%` | `0.193` | `1.86%` | `+0.0927` | `20.1w` | `9.54` |
| `x25_eval_x15` | runtime_override | `25→15` | `6` | 37.1 | `0.9639` (12/0) | `0.9846` | `0.8840` | `96.00%` | `0.192` | `0.33%` | `+0.1653` | `26.1w` | `9.94` |
| `x50_eval_x25` | runtime_override | `50→25` | `10` | 21.9 | `0.9524` (16/0) | `0.9496` | `0.9585` | `98.67%` | `0.323` | `0.86%` | `+0.1879` | `28.0w` | `9.71` |
| `x25_dedicated` | dedicated | `25→25` | `10` | 21.9 | `0.9846` (5/0) | `0.9938` | `0.9255` | `98.00%` | `0.323` | `0.27%` | `+0.2650` | `33.4w` | `9.39` |
| `x50_eval_x35` | runtime_override | `50→35` | `14` | 15.3 | `0.9786` (7/0) | `0.9786` | `0.9706` | `99.33%` | `0.435` | `0.42%` | `+0.2774` | `32.7w` | `10.11` |
| `x50_trained` | dedicated | `50→50` | `20` | 10.5 | `0.9907` (3/0) | `0.9938` | `0.9830` | `99.33%` | `0.577` | `0.31%` | `+0.3881` | `41.0w` | `9.57` |
| `x50_eval_x65` | runtime_override | `50→65` | `26` | 7.8 | `0.9938` (2/0) | `0.9938` | `0.9857` | `100.00%` | `0.676` | `0.17%` | `+0.4232` | `47.8w` | `10.34` |
| `x50_eval_x80` | runtime_override | `50→80` | `32` | 6.2 | `1.0000` (0/0) | `1.0000` | `0.9900` | `100.00%` | `0.717` | `0.11%` | `+0.4182` | `56.9w` | `10.01` |
| `x80_dedicated` | dedicated | `80→80` | `32` | 6.2 | `0.9969` (1/0) | `0.9969` | `0.9838` | `100.00%` | `0.709` | `0.42%` | `+0.3833` | `52.3w` | `10.04` |
| `x50_eval_x100` | runtime_override | `50→100` | `40` | 4.8 | `1.0000` (0/0) | `1.0000` | `0.9938` | `99.33%` | `0.659` | `0.00%` | `+0.3661` | `70.0w` | `10.19` |
| `x80_eval_x100` | runtime_override | `80→100` | `40` | 4.8 | `1.0000` (0/0) | `1.0000` | `0.9930` | `100.00%` | `0.664` | `0.00%` | `+0.3272` | `64.0w` | `10.45` |

### Key Takeaways
- **Ultra-short windows (`X=15–25`)**: Dedicated `X=25` cuts FPs by 3.2–3.6× (`16→5` at `X=25`, `43→12` at `X=15`) and drops Benign-Control FPR to `0.27%`.
- **Balanced-to-wide windows (`X=50–100`)**: The `X=50` checkpoint is the best universal model — evaluated at `X=80` it hits `1.0000` Bag F1 (`0 FP / 0 FN`), `0.9900` Needle WinAUC, `100%` Top-1 Hit, and `0.717` Top-1 IoU.

---

## Phase-2 Execution Log (Weeks 9–Final Roadmap)

Following the midterm review (`midSemester.pptx`, Slide 14), Phase 2 was executed using an Architect–Worker orchestration workflow on RTX 3070 (`bf16`, `torch 2.11.0+cu128`, Python `3.12.16`): parallel feature/test development across isolated worktrees paired with a serialized single-GPU experiment queue.

### Phase-2 Sub-Task Completion Summary

| Phase / Sub-Task | Scope | Status | Verification / Key Result |
| :--- | :--- | :--- | :--- |
| **P0** | Python 3.12 CUDA Bootstrap + Clean Deduped `X=50` Baseline + 50w ONNX Audit + 4-Fold LOTO | ✅ Done | Best Epoch 7 (`5,172 MB` VRAM): `BothBosu` Test Bag F1 `1.0000`, Needle WinAUC `0.9741`, Ctrl FPR `0.0000`. True 50w (63-token) CPU ONNX INT8 latency **`19.26 ms` mean / `21.07 ms` p95** (`4.2×` vs PyTorch CPU `80.44 ms`); BF16↔INT8 parity `r=0.9900` (`3,351` windows). LOTO unseen ROC-AUC `0.994–1.000` (recall `100%/100%/100%/92.5%`). |
| **W1-A** | Multi-Corpus Adapters (`BothBosu`, `menaattia`, `Fraud_Call`), Frozen Leak-Free Splits, Balanced Sampler & OOD Evaluator | ✅ Done | `corpora.py`, `multi_corpus.py`, `ood_eval.py`; `18/18` unit tests pass. Frozen splits: `train 8,014 / val 1,677 / test 1,805` (**0 overlaps** across all corpora). |
| **W1-B** | Whisper STT (`wspr-ncsu/robocall` + `faster-whisper`), Extended Variable-WER ASR Noise & ASR Evaluator | ✅ Done | `audio/robocall_loader.py`, `audio/whisper_pipeline.py`, `evaluation/asr_eval.py`, extended `data/asr_noise.py`; `44/44` unit tests pass. |
| **W1-C** | Stage 2 Lightweight Verifier (Embedded Qdrant + `BAAI/bge-small-en-v1.5` + `X=80` + Val Fusion) & Base-Rate Suite | ✅ Done | `verifier/rag_index.py`, `fusion.py`, `cascade.py`, `evaluation/base_rate.py`; `20/20` unit tests pass. Zero-Docker local Qdrant + strict `train`/`val` split guards. |
| **Wk 9–10** | Zero-Shot OOD Benchmark (+ Window TF-IDF) → Domain-Balanced Multi-Corpus MIL Fine-Tuning | ✅ Done | Zero-shot `BothBosu`-only collapsed on `Fraud_Call` (`0.543` ROC-AUC / `0.255` F1) and miscalibrated on `menaattia` (`0.694` F1@src). Week 10 multi-corpus lifted `menaattia` to **`1.000` F1**, `fraud_call_raw` to **`0.958` F1**, `fraud_call_stitched` to **`0.955` F1** (`BothBosu` Bag F1 `1.000`, Top-1 Hit `99.3%`, WinAUC `0.932`). |
| **Wk 11** | Real `wspr-ncsu/robocall` (`N=150`, 31 campaigns) Whisper STT + 0/10/20% WER Sweep + ASR-Aug Retraining | ✅ Done | CPU `faster-whisper base.en` 3s-chunk p95 `1,530.5 ms` + ONNX INT8 `18.9 ms` = **`1,549.4 ms`** (<3,000 ms real-time). OOD robocall recall `90.0%` @ `thr=0.500` (`78.0%` @ `thr=0.968`). ASR-aug lifted `menaattia` 20%-WER recall `0.880→0.917` (`0.0%` FPR) and cut `fraud_call` clean FPR `3.5×` (`0.96%→0.27%`). |
| **Wk 12** | Train-Only Qdrant RAG (`1,500` scam + `2,000` benign, `0` leakage) + Val Fusion + 1%–50% Prevalence Ablation | ✅ Done | Escalating `4.2%–5.9%` of windows lifted recall at **zero extra FPR**: `bothbosu` `+8.1` pts (`0.888→0.969`), `multi_corpus_clean` `+2.3` pts (`0.928→0.951`, **`100%` Prec@1%**), `multi_corpus_wer20` `+2.8` pts (`0.827→0.855`, **`83.7%` Prec@1%** vs. midterm `~35%`), CPU `20.0 ms` p50 / `30.5 ms` p95. |
| **Final** | Phase-2 Figures (`10–13`), Results Report Part II, 17-Slide Final Deck, CI Workflow & Release `v1.0.0` | ✅ Done | **`109/109` tests passing** (`27` midterm + `82` Phase-2), `ruff` clean, GitHub Actions CI active, PR #1 merged to `main`, trained `multi_corpus_asr_x50` ONNX INT8 (`163.7 MB`) + `.safetensors` (`269.5 MB`) + `stage2_fusion_model.json` published in GitHub Release `v1.0.0`. |

### Phase-2 Engineering Fixes Logged

1. **PyAV 19.1 / `faster-whisper 1.2.1` Audio Decode Incompatibility**: Direct `faster-whisper` `decode_audio` failed under `av==19.1.0` on Windows. Fixed in `src/scam_mil/audio/whisper_pipeline.py` by decoding `.wav` files via Python stdlib `wave` + NumPy resampling, reserving PyAV only as fallback for non-WAV formats.
2. **Whisper Streaming Tail-Latency Spikes**: Default temperature fallback caused 3-second chunk p95 spikes up to `16 s` on silent/noisy telephony slices. Switching chunked streaming to greedy decoding (`beam_size=1, temperature=0.0`) reduced CPU p95 to `1,530.5 ms`.
3. **`Fraud_Call_Detection` Delimiter & Noise Hygiene**: `main_dataset_fcd.txt` contained 189 space-separated (non-tab) rows, 393 degenerate `<5`-word rows, 350 exact duplicates, and 2 cross-label contradictions. Handled explicitly with full audit accounting in `results/week10_data_audit.json` (zero silent filtering).
4. **Circular Import on Sub-Config Mounting**: Mounting `MultiCorpusConfig` in `src/scam_mil/config.py` triggered a circular import through `data/__init__.py` → `data/dataset.py`. Resolved cleanly by gating `AppConfig` inside `if TYPE_CHECKING:` in `src/scam_mil/data/dataset.py`.
5. **Qdrant Client `1.21` API Compatibility**: `qdrant-client >= 1.12` removed `.search()`; `src/scam_mil/verifier/rag_index.py` uses `client.query_points(...)` in embedded local disk mode (zero Docker).

### Phase-2 Training Run Summary (RTX 3070, `bf16`, `X = 50`, `stride = 20`)

| Run | Config | Data Regime | Best Epoch | Val Macro PR-AUC | BothBosu Test Bag F1 | BothBosu Needle WinAUC | Artifact (`v1.0.0` / Local) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `baseline_x50_dedup` | `configs/baseline_x50_dedup.yaml` | Deduped `BothBosu` (`1,086` train) | 7 / 8 | `1.0000` | `1.0000` | `0.9741` | `runs/baseline_x50_dedup/best_window_model` |
| `multi_corpus_x50` | `configs/multi_corpus_x50.yaml` | Balanced 3-corpus (`8,014` train, clean) | 5 / 6 | `0.9979` | `1.0000` | `0.9316` | `runs/multi_corpus_x50/best_window_model` |
| **`multi_corpus_asr_x50`** | `configs/multi_corpus_asr_x50.yaml` | Balanced 3-corpus + 35% ASR noise (`5–20%` WER) | **3 / 6** | **`0.9957`** | **`1.0000`** | **`0.9339`** | **Published in GitHub Release [`v1.0.0`](https://github.com/NadavBarda/VoiceGuard/releases/tag/v1.0.0)** |

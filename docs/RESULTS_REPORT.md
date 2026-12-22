# Results & Analysis Report — Local MIL Scam-Window Detector (`scam-mil`)

> **Headline Result**: Trained strictly with **conversation-level** scam/not-scam labels on [`BothBosu/scam-dialogue`](https://huggingface.co/datasets/BothBosu/scam-dialogue) (`microsoft/deberta-v3-small`, Ampere `bf16` on RTX 3070), the standalone window classifier (MIL pooling discarded) achieves **`1.0000` Test Bag ROC-AUC**, **`0.9907–1.0000` Test Bag F1**, **`0.9830–0.9938` Needle-in-a-Haystack Window ROC-AUC**, **`99.3%–100%` Top-1 Scam Localization Hit Rate**, **`0.00%–0.31%` Benign-Control FPR**, and runs at **`9.24 ms/window` on CPU** via ONNX INT8 (`163.7 MB`).

---

## Executive Summary

Detecting scams in live phone conversations requires **pinpointing the exact `X`-word window** where coercive or fraudulent intent occurs, even though training datasets typically provide only **full-conversation labels** ($Y \in \{0, 1\}$) with no per-window annotations.

We solved this locally on an 8 GB RTX 3070 laptop GPU (with fast CPU ONNX fallback) using **Multiple Instance Learning (MIL)** over overlapping `X`-word sliding windows:

1. **Instance-Space MIL Formulation**: Each conversation bag $b$ is sliced into $N_b$ overlapping `X`-word windows. A standalone `WindowScamClassifier` (`DeBERTa-v3-small` + masked mean pooling + linear head) scores every window independently to produce logits $z_{b,1}, \dots, z_{b,N_b}$. During training, window logits are pooled via bag-size-normalized smooth **LogSumExp (LSE)** ($\tau = 3.0$):
   $$\hat{Z}_b = \frac{1}{\tau}\left(\log \sum_{i=1}^{N_b} e^{\tau z_{b,i}} - \log N_b\right)$$
   At inference and ONNX export, **the pooling layer is discarded completely** — the standalone `WindowScamClassifier` scores live `X`-word chunks directly.
2. **Anti-Collapse Composite Loss**:
   $$\mathcal{L}_b = \text{BCEWithLogits}(\hat{Z}_b, Y_b) + 0.30 \cdot \mathbf{1}[Y_b = 0] \cdot \frac{1}{N_b}\sum_{i=1}^{N_b}\text{BCEWithLogits}(z_{b,i}, 0) + 0.05 \cdot \mathbf{1}[Y_b = 1] \cdot \frac{1}{N_b}\sum_{i=1}^{N_b}\sigma(z_{b,i})$$
   - Strictly enforces the MIL negative-bag law ($Y=0 \implies \forall i, y_i = 0$) across every non-scam window.
   - Gently discourages positive-bag collapse so benign greetings (*"Hello, is this John?"*) inside scam calls stay near `0.0`.
3. **Anti-Shortcut Safeguards**:
   - **Speaker-Tag Dropout (`p = 0.35`)** with spoken-word counting invariant to `caller:`/`receiver:` prefixes ensures equal performance on diarized transcripts and raw un-diarized ASR streams.
   - **Window-Size Jitter (`±20%`)** enables zero-retraining runtime adjustment of `X`.
   - **Turn-Boundary Stitching + Matched Benign-in-Benign Controls**: Splicing scam turns into benign calls sharpens localization, while splicing benign turns into *other* benign calls (`label = 0`) prevents seam/topic-shift cheating.

---

## 1. MIL Training Dynamics & Convergence

![MIL Training Dynamics on RTX 3070](./figures/01_training_dynamics.png)

### Explanation

- **Panel A (MIL Loss Decomposition, `X = 50`, 8 Epochs)**:
  - **Negative-bag window BCE** (`green`) drops **248×** from `0.2680` (Epoch 1) → `0.0165` (Epoch 2) → `0.0011` (Epoch 8), crushing false-positive drift across benign dialogue turns.
  - **Bag BCE** (`light blue`) falls smoothly from `0.4937` → `0.0584` (Epoch 6), while **positive-bag mean probability** (`orange dashed`) stays calibrated near `0.57–0.59` rather than saturating to `1.0`.
  - Peak GPU VRAM remained comfortably below 8 GB (`5,216–5,914 MB` in native Ampere `bf16`).
- **Panel B (Why Bag-Only Early Stopping Fails in MIL)**:
  - Conversation-level `Val Bag PR-AUC` (`black dashed`) **already saturated at `1.0000` on Epoch 1**. Selecting checkpoints on bag PR-AUC alone would have stopped at Epoch 1 when window localization was only `0.8740`.
  - Using our composite metric (`0.5 * Val Bag PR-AUC + 0.5 * Val Needle Window ROC-AUC`) kept sharpening per-window localization from `0.8740` (Epoch 1) → **`0.9832` peak at Epoch 6** (`100%` Top-1 hit rate, `0.00%` benign-control FPR).
  - Across dedicated window sizes: `X=80` (`purple`, `~40s/epoch`, `3.9 GB` VRAM) converges fastest; `X=25` (`orange`, `~53s/epoch`, `4.9 GB` VRAM) plateaus lower in raw window AUC (`0.9332`) due to shorter per-window context.

---

## 2. Multi-Window-Size (`X`) Comparison: Runtime Resizing vs. Dedicated Training

We benchmarked **11 configurations** on the exact same held-out test suite (**320 HF `test` dialogues + 300 stitched needle calls**): 7 runtime overrides on the `X=50` model (`X = 15, 25, 35, 50, 65, 80, 100`), plus dedicated short-window (`X=25`) and wide-window (`X=80`) trained models.

![Multi-Window-Size Trade-Offs](./figures/02_window_size_tradeoffs.png)

### Complete 11-Variant Quantitative Matrix

| Variant | Mode | Train→Eval `X` | Stride | Avg Wins/Call | Bag F1 (FP/FN) | Raw-ASR F1 | Needle WinAUC | Top-1 Hit | Top-1 Overlap / IoU | Benign Ctrl FPR | Deletion Gap | Mean Words→Alert | Single Win (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `x50_eval_x15` | runtime | `50→15` | `6` | 37.1 | `0.8815` (43/0) | `0.8767` | `0.9228` | `96.00%` | `92.8%` / `0.193` | `1.86%` | `+0.0927` | **`20.1w`** | `9.54` |
| `x25_eval_x15` | runtime | `25→15` | `6` | 37.1 | `0.9639` (12/0) | `0.9846` | `0.8840` | `96.00%` | `93.3%` / `0.192` | `0.33%` | `+0.1653` | `26.1w` | `9.94` |
| `x50_eval_x25` | runtime | `50→25` | `10` | 21.9 | `0.9524` (16/0) | `0.9496` | `0.9585` | `98.67%` | `94.0%` / `0.323` | `0.86%` | `+0.1879` | `28.0w` | `9.71` |
| `x25_dedicated` | dedicated | `25→25` | `10` | 21.9 | **`0.9846` (5/0)** | **`0.9938`** | `0.9255` | `98.00%` | **`94.2%`** / `0.323` | **`0.27%`** | `+0.2650` | `33.4w` | `9.39` |
| `x50_eval_x35` | runtime | `50→35` | `14` | 15.3 | `0.9786` (7/0) | `0.9786` | `0.9706` | `99.33%` | `92.3%` / `0.435` | `0.42%` | `+0.2774` | `32.7w` | `10.11` |
| `x50_trained` | dedicated | `50→50` | `20` | 10.5 | `0.9907` (3/0) | `0.9938` | `0.9830` | `99.33%` | `89.0%` / `0.577` | `0.31%` | `+0.3881` | `41.0w` | `9.57` |
| `x50_eval_x65` | runtime | `50→65` | `26` | 7.8 | `0.9938` (2/0) | `0.9938` | `0.9857` | **`100.00%`** | `86.0%` / `0.676` | `0.17%` | **`+0.4232`** | `47.8w` | `10.34` |
| **`x50_eval_x80`** | **runtime** | **`50→80`** | **`32`** | **6.2** | **`1.0000` (0/0)** | **`1.0000`** | **`0.9900`** | **`100.00%`** | **`80.9%` / `0.717`** | **`0.11%`** | **`+0.4182`** | **`56.9w`** | **`10.01`** |
| `x80_dedicated` | dedicated | `80→80` | `32` | 6.2 | `0.9969` (1/0) | `0.9969` | `0.9838` | **`100.00%`** | `80.2%` / `0.709` | `0.42%` | `+0.3833` | `52.3w` | `10.04` |
| `x50_eval_x100` | runtime | `50→100` | `40` | 4.8 | **`1.0000` (0/0)** | **`1.0000`** | **`0.9938`** | `99.33%` | `69.6%` / `0.659` | **`0.00%`** | `+0.3661` | `70.0w` | `10.19` |
| `x80_eval_x100` | runtime | `80→100` | `40` | 4.8 | **`1.0000` (0/0)** | **`1.0000`** | `0.9930` | **`100.00%`** | `70.0%` / `0.664` | **`0.00%`** | `+0.3272` | `64.0w` | `10.45` |

### Key Analytical Findings

1. **Zero False Negatives (`FN = 0 / 160`) Across All 11 Variants**: Every error in the benchmark is a precision/FP trade-off.
2. **Dedicated Short-Window Training Cuts FPs by 3.2–3.6× Below `X = 35`**: Shrinking the `X=50` model to `X=25` or `X=15` leaves its `[40, 60]` training jitter band (`16` and `43` FPs). Training specifically at `X=25` cuts FPs to `5` (`X=25`, Bag F1 `0.9846`, Raw-ASR F1 `0.9938`) and `12` (`X=15`, Bag F1 `0.9639`) with `0.27%` benign-control FPR inside the Fast-Alert Zone (`< 35` words).
3. **`X = 50` Trained Model Evaluated at `X = 80` Beats Dedicated `X = 80`**: Tighter 50-word MIL training teaches sharper phrase-level scam discrimination; widening the window to `X=80` at inference yields **`1.0000` Bag F1 (`0 FP, 0 FN`)**, **`0.9900` WinAUC**, **`100%` Top-1 Hit**, **`0.717` Top-1 IoU**, and **`0.11%` control FPR**.
4. **Overlap vs. IoU**: Short windows (`X=25`) sit fully inside the 45–110 word scam pitch (`94.2%` overlap, `0.323` IoU). `X=80` matches the pitch width, maximizing IoU (`0.717`) before `X=100` begins spilling onto adjacent benign turns (`0.659` IoU).

### Selection Guide

| Deployment Priority | Recommended Weight File | Runtime `X` / `stride` | Key Characteristics |
| :--- | :--- | :---: | :--- |
| **Fastest Live Alerting** | `models/scam_window_deberta_v3_small_x25.safetensors` | `25` / `10` | ~33w alert lag, `98.5%` Bag F1, `0.27%` control FPR |
| **Balanced Real-Time CPU Stream** | `models/scam_window_deberta_v3_small_x50_int8.onnx` | `50` / `20` | `9.24 ms/win` CPU, ~41w lag, `99.1%` Bag F1, `0.9830` WinAUC |
| **Maximum Precision / Audit** | `models/scam_window_deberta_v3_small_x50.safetensors` | `80` / `32` | **`100.0%` Bag F1 (0 FP / 0 FN)**, `100%` Top-1 Hit, `0.717` IoU |

---

## 3. Per-Scenario Breakdown & Anti-Shortcut Localization Proof

![Per-Scenario Breakdown and Window Signal Separation](./figures/03_per_scenario_and_separation.png)

### Explanation

- **Panel A (All 8 Categories, `n = 40` each, `X = 50`)**: All 4 scam categories (`ssn`, `refund`, `support`, `reward`) hit `100.0%` recall (`mean p = 0.9999`), and `delivery`, `insurance`, `wrong` hit `100.0%` specificity (`0` FPs). Only `telemarketing` produced 3 borderline FPs (`92.5%`, median `0.0039`), which disappear completely at `X = 80`. Stripping speaker tags completely (`Raw ASR`) yielded **`1.0000` ROC-AUC / `0.9938` F1**.
- **Panel B (141× Signal-to-Control Separation Across 3,080 Windows)**: True scam needle windows average **`0.7854`**, benign context windows in those same calls average **`0.0074`** (`0.46%` FPR), and benign-in-benign spliced negative controls average **`0.0056`** (`0.31%` FPR) — proving zero topic-shift or splice-seam cheating.

---

## 4. Window Score Concentration Analysis (Top-k vs. Random Removal)

![Tier-2b Window Score Concentration Curves](./figures/04_deletion_faithfulness.png)

### Explanation

- **Panel A (Stitched Multi-Topic Calls, `n = 150`)**: Dropping the top-$k$ highest-scoring windows lowers the remaining max probability from **`0.943 → 0.090`** at $k=5$, compared to **`0.943 → 0.829`** for random removal (**`+0.3881` Concentration Gap**), confirming that high probabilities are sharply localized to the scam needle rather than spread across the call. *(Note: because `WindowScamClassifier` scores windows independently, dropping precomputed window scores measures score concentration; `compute_true_text_deletion_faithfulness` in `metrics.py` is available for causal text-span excision + re-inference.)*
- **Panel B (Unstitched Short Synthetic Calls, `n = 160`)**: Because short ~250-word synthetic scam calls contain 6–8 overlapping scam windows after the opening greeting, removing 5 windows still leaves genuine scam turns (`0.964`), highlighting why stitched needle evaluation is essential to evaluate MIL localization.

---

## 5. Live Streaming Verification (Pooling Discarded, ONNX INT8 CPU)

![Live Streaming Pulse Verification](./figures/05_live_streaming_pulse.png)

### Explanation

Running `StreamingScamDetector` on **`onnx-int8` CPU** (`9.24 ms/window`, hysteresis `high=0.60`, `low=0.44`, `consecutive=2`, `cooldown=2`):
- **Panel A (Mixed `insurance+support`, Ground-Truth Scam Words `116–199`)**: Stays at `0.0008–0.0009` during benign opening, spikes immediately to **`0.9988–0.9999`** strictly across the scam needle (with cooldown throttling alert spam), and drops straight back to **`0.0014`** afterward.
- **Panel B (Benign Insurance Call `#200`)**: Fires **0 alerts** (`max p = 0.006`). Even on Window `#08` where the receiver literally says *"...scam to get my personal information?"*, the model outputs **`p = 0.003`** — demonstrating behavioral intent understanding rather than naive keyword matching.

---

## 6. Deployment Efficiency: GPU vs. CPU ONNX Latency & Saved Weights

![Deployment Latency and Footprint](./figures/06_deployment_latency_footprint.png)

| Backend | Artifact Size | Single-Window Streaming (mean / p95) | Batch-8 Throughput (ms / win) | Parity / Accuracy |
| :--- | :---: | :---: | :---: | :--- |
| PyTorch GPU (`bf16`, RTX 3070) | `278 MB` | `11.24 ms` / `11.33 ms` | **`1.75 ms`** | Test ROC-AUC `1.0000`, F1 `0.9907`, WinAUC `0.9830` |
| PyTorch CPU (`fp32`) | `278 MB` | `40.64 ms` / `40.83 ms` | `13.75 ms` | Exact FP32 baseline |
| ONNX CPU (`fp32`) | `539.5 MB` | `13.48 ms` / `13.83 ms` | `10.21 ms` | `max logit diff = 4.77e-6`, `prob diff = 8.20e-8` |
| **ONNX CPU (`int8`)** | **`163.7 MB`** | **`9.24 ms` / `9.55 ms`*** | `8.57 ms` | **`4.4×` faster than PyTorch CPU**; Bag ROC-AUC `1.0000`, F1 `1.0000`, Needle WinAUC `0.9936`, Top-1 `100%` *(audit note below)* |

> **Midterm Audit Note on Latency & Parity**:
> 1. *Single-window CPU latency (`9.24 ms`)* in the initial export run measured `DEFAULT_PARITY_WINDOWS[0]` (11 spoken words, excluding Whisper STT). `export_onnx.py` has now been fixed (`build_length_matched_benchmark_windows`) to benchmark full `X`-word windows and log CPU specs on the next export run.
> 2. *ONNX INT8 vs. PyTorch BF16*: Re-verifying full-test logit parity between INT8 (`0.9936` WinAUC) and BF16 (`0.9830` WinAUC) is scheduled in Week 8.

### Saved Standalone Weight Files (`models/`)
- `models/scam_window_deberta_v3_small_x50.safetensors` (`269.53 MB`, `0.00e+00` reload parity)
- `models/scam_window_deberta_v3_small_x50.pt` (`269.56 MB`, `0.00e+00` reload parity)
- `models/scam_window_deberta_v3_small_x50_int8.onnx` (`163.71 MB`, CPU streaming)
- `models/scam_window_deberta_v3_small_x25.safetensors` (`269.53 MB`, dedicated short-window)
- `models/scam_window_deberta_v3_small_x80.safetensors` (`269.53 MB`, dedicated wide-window)

---

## 7. Limitations & Next Steps

1. **Synthetic Scenario Diversity**: `BothBosu/scam-dialogue` covers 4 synthetic scam categories and 4 benign categories. Use `uv run scam-mil sweep --config configs/default.yaml --mode loto` to benchmark zero-shot generalization on unseen scam types.
2. **Real ASR Noise**: Before deploying on noisy telephony ASR, consider adding lowercase/no-punctuation and word-error-rate perturbation augmentation.
3. **Interactive Transcript Heatmaps**: Open `runs/default_x50/eval/report.html` in a browser to explore word-level heatmaps and sparklines across individual test dialogues.
4. **Regenerating Figures**: Run `uv run --with matplotlib python scripts/generate_results_charts.py`.

---
---

# Part II — Phase-2 Results (Weeks 9–Final)

> **Phase-2 Headline**: After a Phase 0 audit that re-established an honest, deduplicated baseline (true 50-word CPU ONNX INT8 latency **`19.26 ms`**, BF16↔INT8 parity **`r = 0.9900`** over **`3,351`** windows), domain-balanced multi-corpus training lifted macro OOD ROC-AUC from **`0.822 → 0.995`** across four test corpora, ASR-augmented training held recall under 20% synthetic WER, a real Whisper pipeline ran on CPU at **`1,549.4 ms`** per 3 s chunk (p95 budget), and the Stage 2 verifier raised recall by **`+2.3`–`+8.1` points at zero extra FPR**, turning the midterm's **`~35%`** projected precision at 1% scam prevalence into **`100.0%`** (clean) / **`83.7%`** (20% WER) measured precision.
>
> Every number below is read from the verified artifacts in `results/` (`phase0_audit_summary.json`, `weeks9_10_summary.json`, `week9_ood_zeroshot/tfidf_ood_baseline.json`, `week11_asr_whisper_benchmark.json`, `week12_stage2_summary.json`). Figures `10–13` are regenerated by `python scripts/generate_final_charts.py`.

---

## 8. Phase 0 Audit — Clean Baseline, Unseen-Scam Generalization & Honest Latency

![Phase 0 Audit: LOTO and ONNX latency](./figures/10_loto_and_onnx_audit.png)

The midterm self-audit flagged three issues: one exact duplicate dialogue between train and test, an 11-word latency benchmark that under-stated per-window cost, and an unverified BF16↔INT8 parity claim. Phase 0 (`scripts/run_phase0_audit.py`, `configs/baseline_x50_dedup.yaml`) fixed all three before any Phase-2 work.

**Clean deduplicated X=50 baseline (BothBosu test, 320 calls):** bag ROC-AUC `1.000`, F1 `1.000` (0 FP / 0 FN), Needle WinAUC `0.974`, Top-1 hit `99.3%`, benign-control FPR `0.0%`. The ONNX INT8 export keeps bag ROC-AUC `1.000` with F1 `0.994` (2 FP / 160 benign) and Needle WinAUC `0.973`.

**Panel A — 4-fold Leave-One-Scam-Type-Out (LOTO).** Each fold trains without one scam type and evaluates on the 40 held-out scam calls plus all 160 benign test calls:

| Held-out type | ROC-AUC | Recall | Precision | F1 | FPR | Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ssn` | `1.000` | `1.000` | `0.930` | `0.964` | `1.9%` (3 FP) | `0.75` |
| `refund` | `1.000` | `1.000` | `0.889` | `0.941` | `3.1%` (5 FP) | `0.75` |
| `support` | `0.9995` | `1.000` | `0.930` | `0.964` | `1.9%` (3 FP) | `0.75` |
| `reward` | `0.994` | `0.925` (3 FN) | `1.000` | `0.961` | `0.0%` | `0.70` |

The detector ranks never-seen scam types almost perfectly (ROC-AUC ≥ `0.994`); the residual errors are threshold placement — a few benign FPs when the threshold is loose, three missed `reward` calls when it is tight. This is the first evidence that Stage 1 learns coercive *intent* rather than memorizing four scam scripts.

**Panel B — Verified 50-word (63-token) latency.** Benchmarking full-length windows replaced the midterm's 11-word figure (`9.24 ms`):

| Backend | Single window mean / p95 | Batch-8 (ms / window) |
| :--- | :---: | :---: |
| PyTorch CPU (FP32) | `80.4 ms` / `101.8 ms` | `35.7 ms` |
| ONNX CPU FP32 | `28.7 ms` / `30.7 ms` | `26.6 ms` |
| **ONNX CPU INT8** (`163.7 MB`) | **`19.3 ms` / `21.1 ms`** | `18.1 ms` |
| PyTorch CUDA BF16 (RTX 3070) | `26.3 ms` / `30.9 ms` | `3.4 ms` |

INT8 is `4.2×` faster than PyTorch CPU and still ~1,000× under a 20-second words-to-alert budget. Full-test parity between BF16 CUDA and INT8 CPU logits across `3,351` windows is **Pearson `r = 0.9900`** (mean |Δprob| `0.028`, p95 `0.193`). That is close, but not identical: a handful of windows near the decision boundary flip, which is why every Phase-2 deployment threshold is calibrated on the INT8 model itself.

---

## 9. Weeks 9–10 — Zero-Shot Domain Shift and Multi-Corpus MIL

![OOD zero-shot vs multi-corpus](./figures/11_ood_zeroshot_vs_multicorpus.png)

**Frozen multi-corpus splits** (`results/week10_data_audit.json`): BothBosu (1,278 kept), menaattia (4,000), Fraud_Call (5,898 after removing 393 short, 350 duplicate, and 2 label-conflicting calls) → `8,014` train / `1,677` val / `1,805` test, with **0** train/val/test overlap and the original 320-call BothBosu test frozen. `fraud_call_stitched` embeds Fraud_Call scam turns into longer benign context to test localization on short real-world messages.

**Panel A — Week 9 zero-shot.** The BothBosu-only MIL model transfers well to menaattia (ROC-AUC `0.989`) but collapses on Fraud_Call (raw `0.543`, near chance; stitched `0.755`). The Window TF-IDF baseline trained on the same BothBosu windows degrades too (menaattia `0.839`, fraud_call `0.727`); it is reported on the raw Fraud_Call split only. After Week 10 domain-balanced training (`configs/multi_corpus_x50.yaml`), all four corpora reach ROC-AUC ≥ `0.989`; macro ROC-AUC rises `0.822 → 0.995`.

**Panel B — F1 at the source threshold.** Ranking quality alone hides a calibration failure. Scored at the source threshold with no target re-calibration, Week 9 F1 is menaattia `0.694`, fraud_call_raw `0.255`, fraud_call_stitched `0.068`. Week 10 lifts these to **`1.000`**, **`0.958`**, and **`0.955`** at a single shared threshold (`0.50`). Even Week 9's oracle target-val calibration only reached `0.952` / `0.272` / `0.412`, which shows that the domain gap required training data, not just threshold tuning.

**Honest trade-off — BothBosu needle localization.** The multi-corpus model keeps BothBosu bag F1 and ROC-AUC at `1.000` with Top-1 hit `99.3%`, but Needle WinAUC falls **`0.974 → 0.932`** (window F1 `0.808 → 0.671`). Shared calibration across corpora softens per-window peaks on synthetic stitched calls (mean needle-window probability `0.674 → 0.506`). We accepted this cost because call-level detection on real-world Fraud_Call text went from unusable to `0.955+` F1.

---

## 10. Week 11 — ASR Robustness: Synthetic WER and Real Whisper Robocalls

![ASR WER sweep and Whisper latency budget](./figures/12_asr_wer_and_whisper_budget.png)

**Panel A — Synthetic WER sweep (0/10/20%).** The clean Week 10 model (thr `0.50`) and the ASR-augmented Week 11 model (`configs/multi_corpus_asr_x50.yaml`, 5–20% injected noise, val-calibrated thr `0.9684`) were scored on the same noisy test transcripts:

| Corpus | Model | F1 @ 0% → 20% WER | Recall @ 0% → 20% WER | FPR @ 20% |
| :--- | :--- | :---: | :---: | :---: |
| bothbosu | Clean W10 | `1.000 → 0.991` | `1.000 → 0.994` | `1.25%` |
| bothbosu | ASR-aug W11 | `1.000 → 0.997` | `1.000 → 0.994` | `0.0%` |
| menaattia | Clean W10 | `1.000 → 0.936` | `1.000 → 0.880` | `0.0%` |
| menaattia | ASR-aug W11 | `0.997 → 0.957` | `0.993 → 0.917` | `0.0%` |
| fraud_call | Clean W10 | `0.958 → 0.957` | `0.961 → 0.935` | `0.41%` |
| fraud_call | ASR-aug W11 | `0.963 → 0.957` | `0.941 → 0.935` | `0.41%` |

ASR augmentation matters most on menaattia, the corpus whose dialogue style is most sensitive to word errors (+3.7 recall points at 20% WER), and it removes the BothBosu FPs that noise created. On Fraud_Call both models converge at 20% WER. Note that the WER levels are *targets*; measured WER on menaattia is higher (`0.20` / `0.28`).

**Panel B — Real `wspr-ncsu/robocall` audio (N = 150, 31 campaigns).** Audio was transcribed with local `faster-whisper base.en` (mean WER `7.5%`, median `3.7%` vs. the dataset's Whisper-medium silver transcripts) and streamed in 3 s chunks:

- **CPU latency budget:** Whisper CPU INT8 chunk mean `709.6 ms`, p95 `1,530.5 ms`, plus ONNX INT8 Stage 1 `18.9 ms`, gives **`1,549.4 ms`** at p95 per 3 s of audio, under the `3,000 ms` real-time bar. On GPU (`int8_float16`), Whisper drops to `93.2 ms` p50.
- **OOD recall and threshold:** robocalls are entirely scam, so only recall is measurable. With the clean model at thr `0.500`, **`90.0%`** (135/150) are flagged. The ASR-augmented model at its strict val-calibrated thr `0.968` flags **`78.0%`** (117/150). The strict threshold was chosen for near-zero FPR on the text corpora, and the robocall set shows its cost: of the 33 calls the ASR-augmented model misses, 12 peak between `0.66` and `0.968` (borderline), and 14 stay below `0.10` (true misses). Without benign audio we cannot measure the FPR side of that trade on robocalls.
- **Time-to-alert:** median **`22.5 s`** (mean `23.7 s`, p90 `31.5 s`), which misses the `20 s` goal. The bottleneck is the 50-word window filling, not compute: median words-to-alert is `50`, so a slow-speaking robocall needs ~20 s of speech before the first full window exists. A shorter X=25 window (midterm §2) is the known lever, at the cost of more FPs.

---

## 11. Week 12 — Stage 2 Verifier & Base-Rate Precision

![Stage 2 cascade and base-rate precision](./figures/13_stage2_cascade_base_rate.png)

**Design (`configs/stage2_cascade.yaml`, `scripts/run_week12_stage2.py`).** Only windows that Stage 1 scores as borderline (`p ∈ [0.35, 0.85]`) escalate to Stage 2. There, an embedded Qdrant index of `BAAI/bge-small-en-v1.5` embeddings retrieves the top-5 nearest scam and benign templates, a wide X=80 window re-scores the surrounding context, and a fusion scorer fitted on validation only combines the signals. The index is built **from the train split only**: `1,500` scam templates (Stage 1 p ≥ 0.85; 4,879 low-confidence scam windows rejected) + `2,000` benign templates including `1,000` hard negatives. Exact-text overlap with val (`1,677` calls) and test (`1,805` calls) is **0**. Danger/caution thresholds are calibrated per mode on validation at a 1% prevalence target.

**Panel A — 4-mode ablation (recall at val-calibrated danger threshold):**

| Scenario | `stage1_only` | `+ X=80` | `+ RAG` | `full` | Lift | FPR (all modes) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `bothbosu_clean` (320 calls) | `0.887` | `0.900` | `0.969` | **`0.969`** | **+8.1 pts** | `0.00%` |
| `multi_corpus_clean` (1,805) | `0.928` | `0.931` | `0.951` | **`0.951`** | **+2.3 pts** | `0.00%` |
| `multi_corpus_wer20` (1,805) | `0.827` | `0.829` | `0.855` | **`0.855`** | **+2.8 pts** | `0.17%` |

RAG retrieval provides almost all of the lift; the X=80 context contributes `+0.2`–`+1.3` points; the fusion head matches RAG alone on recall. FPR does not move in any scenario: every recovered scam call is extra recall at no FPR cost. Escalation touches `4.2%` of windows (`5.9%` on BothBosu), and p50 per-window CPU latency stays at **`20.0 ms`** (p95 `30.5 ms`), so Stage 2 is effectively free on the streaming budget. (BothBosu lift is `0.96875 − 0.8875 = +8.1` points; rounding the table values first gives `+8.2`.)

**Panel B — Base-rate reality check.** The midterm warned that its X=50 model's call-level FPR of `1.88%` (3/160) would yield only **`~35.0%`** precision at a realistic 1% scam prevalence. The final cascade, measured with 500-sample bootstrap over test calls:

| Prevalence | Midterm Stage 1 (projected) | Final cascade, clean | Final cascade, 20% WER |
| :---: | :---: | :---: | :---: |
| 1% | `35.0%` | **`100.0%`** (CI `100–100`) | **`83.7%`** (CI `66.8–100`) |
| 2% | `52.1%` | `100.0%` | `91.2%` |
| 5% | `73.7%` | `100.0%` | `96.4%` |
| 50% | `98.2%` | `100.0%` | `99.8%` |

On clean transcripts the cascade produces **0 false alerts per 1,000 calls** at 1% prevalence (`9.5` true alerts). Under 20% WER it produces `1.66` false alerts per 1,000 calls. That residual is the honest gap left for Phase 3 (an LLM verifier or speaker-turn context). The wide CI at 20% WER reflects how few benign FPs (2 of 1,192 benign calls) determine precision at low prevalence.

---

## 12. Phase-2 Engineering Trade-Offs & Remaining Limitations

1. **Generalization vs. synthetic localization.** Multi-corpus training cost BothBosu Needle WinAUC `0.974 → 0.932` (Week 11 ASR-aug: `0.934`) in exchange for Fraud_Call F1 `0.068 → 0.955`. We chose cross-corpus robustness; a per-corpus calibration head could recover some of the loss.
2. **Threshold strictness vs. real-world recall.** The val-calibrated `0.968` threshold gives near-zero text-corpus FPR but drops robocall recall `90.0% → 78.0%` compared with `0.500`. Robocalls have no benign audio, so the right operating point for real calls is still unmeasured.
3. **Time-to-alert.** A median of `22.5 s` misses the `20 s` goal. It is window-fill bound (50 words), not compute bound (`1.55 s` per 3 s chunk at p95).
4. **Silver ASR references.** Robocall WER is measured against Whisper-medium transcripts, not human labels, and the synthetic WER sweep uses injected noise rather than real telephony errors.
5. **Base-rate precision under noise.** At 1% prevalence and 20% WER, precision is `83.7%` with a wide CI (`66.8–100%`), from 2 benign FPs out of 1,192. A larger benign test pool is needed to tighten this estimate.
6. **Regenerating Phase-2 figures:** `python scripts/generate_final_charts.py` (reads only `results/*.json`; no GPU or models required).

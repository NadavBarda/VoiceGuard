# Window-Size (`X`) Comparison Benchmark

Evaluated on the strictly held-out Hugging Face `BothBosu/scam-dialogue` `test` split (**320 dialogues**) + deterministic held-out needle-in-a-haystack benchmark (**150 scam-in-benign + 150 benign-in-benign controls**), backend: `pytorch`.

## Key Highlights

- **Best Window Localization (Needle Window ROC-AUC)**: `x50_eval_x100` (`X=100`, WinAUC=`0.9938`, Top-1 Hit=`99.33%`, Benign-Ctrl FPR=`0.00%`)
- **Best Conversation Classification (Test Bag F1)**: `x50_eval_x100` (`X=100`, Bag F1=`1.0000`, Raw ASR F1=`1.0000`, FP=`0`, FN=`0`)
- **Best Span Alignment (Mean Top-1 IoU)**: `x50_eval_x80` (`X=80`, IoU=`0.7172`, Overlap=`80.87%`)
- **Fastest Live Streaming Detection (Words After Scam Onset)**: `x50_eval_x15` (`X=15`, mean=`20.1` words, median=`17.0` words)

## Full Comparison Matrix

| Variant | Mode | Train→Eval `X` | Stride | Avg Wins/Call | Bag ROC-AUC | Bag F1 (FP/FN) | Raw-ASR F1 | Needle WinAUC | Needle Win PR-AUC | Top-1 Hit | Top-1 Overlap / IoU | Benign Context / Ctrl FPR | Deletion Gap | Mean Words→Alert | Single Win (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `x50_eval_x15` | runtime_override | `50→15` | `6` | 37.1 | `0.9995` | `0.8815` (43/0) | `0.8767` | `0.9228` | `0.8130` | `96.00%` | `92.84%` / `0.193` | `2.31%` / `1.86%` | `+0.0927` | `20.1w` | `9.54` |
| `x50_eval_x25` | runtime_override | `50→25` | `10` | 21.9 | `1.0000` | `0.9524` (16/0) | `0.9496` | `0.9585` | `0.8938` | `98.67%` | `94.03%` / `0.323` | `0.96%` / `0.86%` | `+0.1879` | `28.0w` | `9.71` |
| `x50_eval_x35` | runtime_override | `50→35` | `14` | 15.3 | `1.0000` | `0.9786` (7/0) | `0.9786` | `0.9706` | `0.9313` | `99.33%` | `92.25%` / `0.435` | `0.70%` / `0.42%` | `+0.2774` | `32.7w` | `10.11` |
| `x50_trained` | dedicated | `50→50` | `20` | 10.5 | `1.0000` | `0.9907` (3/0) | `0.9938` | `0.9830` | `0.9614` | `99.33%` | `89.04%` / `0.577` | `0.46%` / `0.31%` | `+0.3881` | `41.0w` | `9.57` |
| `x50_eval_x65` | runtime_override | `50→65` | `26` | 7.8 | `1.0000` | `0.9938` (2/0) | `0.9938` | `0.9857` | `0.9718` | `100.00%` | `86.04%` / `0.676` | `0.35%` / `0.17%` | `+0.4232` | `47.8w` | `10.34` |
| `x50_eval_x80` | runtime_override | `50→80` | `32` | 6.2 | `1.0000` | `1.0000` (0/0) | `1.0000` | `0.9900` | `0.9788` | `100.00%` | `80.87%` / `0.717` | `0.00%` / `0.11%` | `+0.4182` | `56.9w` | `10.01` |
| `x50_eval_x100` | runtime_override | `50→100` | `40` | 4.8 | `1.0000` | `1.0000` (0/0) | `1.0000` | `0.9938` | `0.9888` | `99.33%` | `69.57%` / `0.659` | `0.00%` / `0.00%` | `+0.3661` | `70.0w` | `10.19` |
| `x25_dedicated` | dedicated | `25→25` | `10` | 21.9 | `1.0000` | `0.9846` (5/0) | `0.9938` | `0.9255` | `0.8508` | `98.00%` | `94.24%` / `0.323` | `0.46%` / `0.27%` | `+0.2650` | `33.4w` | `9.39` |
| `x25_eval_x15` | runtime_override | `25→15` | `6` | 37.1 | `1.0000` | `0.9639` (12/0) | `0.9846` | `0.8840` | `0.7795` | `96.00%` | `93.29%` / `0.192` | `0.38%` / `0.33%` | `+0.1653` | `26.1w` | `9.94` |
| `x80_dedicated` | dedicated | `80→80` | `32` | 6.2 | `1.0000` | `0.9969` (1/0) | `0.9969` | `0.9838` | `0.9704` | `100.00%` | `80.24%` / `0.709` | `0.25%` / `0.42%` | `+0.3833` | `52.3w` | `10.04` |
| `x80_eval_x100` | runtime_override | `80→100` | `40` | 4.8 | `1.0000` | `1.0000` (0/0) | `1.0000` | `0.9930` | `0.9852` | `100.00%` | `70.04%` / `0.664` | `0.00%` / `0.00%` | `+0.3272` | `64.0w` | `10.45` |

## Practical Trade-Off Guide

- **Small windows (`X = 15–25`)**: Earliest live streaming alerts (fewer words after scam onset) and sharp pinpoint localization, at the cost of higher window-level false-positive sensitivity when a single benign turn contains suspicious-sounding phrasing without surrounding context.
- **Balanced sweet spot (`X = 35–50`)**: Strongest overall balance of high conversation F1, peak needle Window ROC-AUC, near-zero benign-control FPR, and responsive streaming detection (~30–45 words into a scam pitch).
- **Wide windows (`X = 65–100`)**: Lowest per-call compute (fewer windows/call) and highest IoU on long multi-turn scam pitches (45–110 words), with slightly slower time-to-first-alert and broader boundary spill onto adjacent benign turns.

### Companion Machine-Readable Files
- CSV: `results/window_size_comparison.csv`
- JSON: `results/window_size_comparison.json`

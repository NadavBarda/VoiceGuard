# Week 11 — ASR-Augmented Multi-Corpus Model Robustness

## Synthetic WER sweep

Threshold 0.968, window 50 words / stride 20, seed 42.

### bothbosu

| WER level | Empirical WER | Recall | FPR | ROC-AUC | PR-AUC | F1 | Precision | ΔRecall | ΔFPR |
|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 0.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| 0.10 | 0.112 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| 0.20 | 0.213 | 0.994 | 0.000 | 1.000 | 1.000 | 0.997 | 1.000 | -0.006 | 0.000 |

### menaattia

| WER level | Empirical WER | Recall | FPR | ROC-AUC | PR-AUC | F1 | Precision | ΔRecall | ΔFPR |
|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 0.000 | 0.993 | 0.000 | 1.000 | 1.000 | 0.997 | 1.000 | 0.000 | 0.000 |
| 0.10 | 0.200 | 0.950 | 0.000 | 1.000 | 1.000 | 0.974 | 1.000 | -0.043 | 0.000 |
| 0.20 | 0.283 | 0.917 | 0.000 | 0.998 | 0.998 | 0.957 | 1.000 | -0.077 | 0.000 |

### fraud_call

| WER level | Empirical WER | Recall | FPR | ROC-AUC | PR-AUC | F1 | Precision | ΔRecall | ΔFPR |
|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 0.000 | 0.941 | 0.003 | 0.987 | 0.982 | 0.963 | 0.986 | 0.000 | 0.000 |
| 0.10 | 0.137 | 0.954 | 0.007 | 0.988 | 0.983 | 0.961 | 0.967 | 0.013 | 0.004 |
| 0.20 | 0.229 | 0.935 | 0.004 | 0.984 | 0.979 | 0.957 | 0.979 | -0.007 | 0.001 |

## Real robocall audio (Whisper → detector)

- Samples: 150 across 31 campaigns (skipped 0); transcript sources: {'cached_whisper': 150}
- OOD robocall recall: **0.780** (117 alerted)
- Empirical WER vs reference: mean 0.075, median 0.037 (n=150). WER vs the dataset's Whisper-medium transcript (silver reference, not human labels).
- Full-file RTF: mean 0.032, p95 0.045

### End-to-end latency budget

| Component | Value |
|---|---|
| Whisper chunk (3.0 s) mean | 709.6 ms |
| Whisper chunk p95 | 1530.5 ms |
| Detector window | 18.9 ms (onnx_benchmark) |
| Total per step (p95) | 1549.4 ms |
| Real-time feasible | yes |
| Estimated time to alert (median) | 22.5 s |
| Target | ≤ 20.0 s → no |

Max-window score distribution: mean 0.859, p10 0.271, median 0.998, p90 0.999.

### Recall by campaign

| Campaign | Calls | Recall |
|---|---|---|
| cease-desist-letter-aka-management-inc | 5 | 1.000 |
| cease-desist-letter-bandwidth-inc | 5 | 0.200 |
| cease-desist-letter-centurylink-communications-llc | 5 | 1.000 |
| cease-desist-letter-cherry-voice-inc | 5 | 1.000 |
| cease-desist-letter-did-central-llc | 5 | 1.000 |
| cease-desist-letter-every1-telecom | 5 | 0.800 |
| cease-desist-letter-great-choice-telecom-llc | 5 | 1.000 |
| cease-desist-letter-hfa-services-llc-also-dba-call48 | 5 | 0.800 |
| cease-desist-letter-ibasis-inc | 5 | 0.800 |
| cease-desist-letter-identidad-advertising-development-llc | 5 | 0.600 |
| cease-desist-letter-idt-telecom-inc | 5 | 0.600 |
| cease-desist-letter-inbound-inc | 5 | 0.800 |
| cease-desist-letter-jumpsolinc | 5 | 0.400 |
| cease-desist-letter-matrix-telecom-llc | 5 | 0.800 |
| cease-desist-letter-one-eye-llc | 5 | 1.000 |
| cease-desist-letter-peerless-network-inc | 5 | 0.600 |
| cease-desist-letter-range-inc-also-dba-range-telecom | 5 | 0.800 |
| cease-desist-letter-telcast-network-llc | 5 | 0.800 |
| cease-desist-letter-telcentris-inc-also-dba-voxox | 5 | 0.600 |
| cease-desist-letter-telecall-communications-corp | 5 | 0.800 |
| cease-desist-letter-telecommunications-firm-llc | 5 | 1.000 |
| warning-letter-callvox-llc | 5 | 0.800 |
| warning-letter-global-net-holdings-inc | 5 | 1.000 |
| warning-letter-inteliquent-inc | 5 | 0.400 |
| warning-letter-rscom-ltd-0 | 5 | 0.600 |
| warning-letter-whisl-telecom-llc | 5 | 1.000 |
| cease-desist-letter-acrobat-communications-inc | 4 | 0.500 |
| cease-desist-letter-business-telecommunications-services-inc | 4 | 1.000 |
| cease-desist-letter-family-communication-inc | 4 | 1.000 |
| cease-desist-letter-tata-communications-america-inc | 4 | 0.750 |
| cease-desist-letter-telco-connection | 4 | 0.750 |

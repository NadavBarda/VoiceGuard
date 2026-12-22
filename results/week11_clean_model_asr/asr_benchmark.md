# Week 11 — Clean Week 10 Model ASR Robustness

## Synthetic WER sweep

Threshold 0.500, window 50 words / stride 20, seed 42.

### bothbosu

| WER level | Empirical WER | Recall | FPR | ROC-AUC | PR-AUC | F1 | Precision | ΔRecall | ΔFPR |
|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 0.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| 0.10 | 0.112 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| 0.20 | 0.213 | 0.994 | 0.013 | 0.999 | 0.999 | 0.991 | 0.988 | -0.006 | 0.013 |

### menaattia

| WER level | Empirical WER | Recall | FPR | ROC-AUC | PR-AUC | F1 | Precision | ΔRecall | ΔFPR |
|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 0.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| 0.10 | 0.200 | 0.917 | 0.003 | 0.999 | 0.999 | 0.955 | 0.996 | -0.083 | 0.003 |
| 0.20 | 0.283 | 0.880 | 0.000 | 0.998 | 0.998 | 0.936 | 1.000 | -0.120 | 0.000 |

### fraud_call

| WER level | Empirical WER | Recall | FPR | ROC-AUC | PR-AUC | F1 | Precision | ΔRecall | ΔFPR |
|---|---|---|---|---|---|---|---|---|---|
| 0.00 | 0.000 | 0.961 | 0.010 | 0.989 | 0.984 | 0.958 | 0.955 | 0.000 | 0.000 |
| 0.10 | 0.137 | 0.980 | 0.010 | 0.990 | 0.985 | 0.968 | 0.955 | 0.020 | 0.000 |
| 0.20 | 0.229 | 0.935 | 0.004 | 0.984 | 0.977 | 0.957 | 0.979 | -0.026 | -0.005 |

## Real robocall audio (Whisper → detector)

- Samples: 150 across 31 campaigns (skipped 0); transcript sources: {'cached_whisper': 150}
- OOD robocall recall: **0.900** (135 alerted)
- Empirical WER vs reference: mean 0.075, median 0.037 (n=150). WER vs the dataset's Whisper-medium transcript (silver reference, not human labels).
- Full-file RTF: mean 0.032, p95 0.045

### End-to-end latency budget

| Component | Value |
|---|---|
| Whisper chunk (3.0 s) mean | 709.6 ms |
| Whisper chunk p95 | 1530.5 ms |
| Detector window | 28.2 ms (measured_predictor) |
| Total per step (p95) | 1558.7 ms |
| Real-time feasible | yes |
| Estimated time to alert (median) | 22.6 s |
| Target | ≤ 20.0 s → no |

Max-window score distribution: mean 0.887, p10 0.504, median 0.999, p90 1.000.

### Recall by campaign

| Campaign | Calls | Recall |
|---|---|---|
| cease-desist-letter-aka-management-inc | 5 | 1.000 |
| cease-desist-letter-bandwidth-inc | 5 | 0.400 |
| cease-desist-letter-centurylink-communications-llc | 5 | 1.000 |
| cease-desist-letter-cherry-voice-inc | 5 | 1.000 |
| cease-desist-letter-did-central-llc | 5 | 1.000 |
| cease-desist-letter-every1-telecom | 5 | 1.000 |
| cease-desist-letter-great-choice-telecom-llc | 5 | 1.000 |
| cease-desist-letter-hfa-services-llc-also-dba-call48 | 5 | 1.000 |
| cease-desist-letter-ibasis-inc | 5 | 0.800 |
| cease-desist-letter-identidad-advertising-development-llc | 5 | 1.000 |
| cease-desist-letter-idt-telecom-inc | 5 | 0.800 |
| cease-desist-letter-inbound-inc | 5 | 0.800 |
| cease-desist-letter-jumpsolinc | 5 | 0.400 |
| cease-desist-letter-matrix-telecom-llc | 5 | 1.000 |
| cease-desist-letter-one-eye-llc | 5 | 1.000 |
| cease-desist-letter-peerless-network-inc | 5 | 1.000 |
| cease-desist-letter-range-inc-also-dba-range-telecom | 5 | 1.000 |
| cease-desist-letter-telcast-network-llc | 5 | 0.800 |
| cease-desist-letter-telcentris-inc-also-dba-voxox | 5 | 0.800 |
| cease-desist-letter-telecall-communications-corp | 5 | 1.000 |
| cease-desist-letter-telecommunications-firm-llc | 5 | 1.000 |
| warning-letter-callvox-llc | 5 | 0.800 |
| warning-letter-global-net-holdings-inc | 5 | 1.000 |
| warning-letter-inteliquent-inc | 5 | 0.600 |
| warning-letter-rscom-ltd-0 | 5 | 1.000 |
| warning-letter-whisl-telecom-llc | 5 | 1.000 |
| cease-desist-letter-acrobat-communications-inc | 4 | 0.750 |
| cease-desist-letter-business-telecommunications-services-inc | 4 | 1.000 |
| cease-desist-letter-family-communication-inc | 4 | 1.000 |
| cease-desist-letter-tata-communications-america-inc | 4 | 1.000 |
| cease-desist-letter-telco-connection | 4 | 1.000 |

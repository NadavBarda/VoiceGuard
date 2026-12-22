# Stage 2 Cascade Ablation (call level, base-rate adjusted)

Calls: 320 (scam: 160). Precision at prevalence pi uses Bayes' rule on measured TPR/FPR.

| Mode | Thr | Escalation | Recall | FPR | Prec@1% | Prec@2% | Prec@5% | Prec@50% | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| stage1_only | 0.974 | 0.0% | 0.887 | 0.0000 | 1.000 | 1.000 | 1.000 | 1.000 | 20.9 | 25.4 |
| stage1_plus_x80 | 0.974 | 5.9% | 0.900 | 0.0000 | 1.000 | 1.000 | 1.000 | 1.000 | 21.1 | 45.2 |
| stage1_plus_rag | 0.974 | 5.9% | 0.969 | 0.0000 | 1.000 | 1.000 | 1.000 | 1.000 | 20.9 | 57.3 |
| full | 0.971 | 5.9% | 0.969 | 0.0000 | 1.000 | 1.000 | 1.000 | 1.000 | 20.9 | 83.2 |

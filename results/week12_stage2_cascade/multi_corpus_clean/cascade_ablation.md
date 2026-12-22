# Stage 2 Cascade Ablation (call level, base-rate adjusted)

Calls: 1805 (scam: 613). Precision at prevalence pi uses Bayes' rule on measured TPR/FPR.

| Mode | Thr | Escalation | Recall | FPR | Prec@1% | Prec@2% | Prec@5% | Prec@50% | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| stage1_only | 0.974 | 0.0% | 0.928 | 0.0000 | 1.000 | 1.000 | 1.000 | 1.000 | 20.4 | 26.0 |
| stage1_plus_x80 | 0.974 | 4.2% | 0.931 | 0.0000 | 1.000 | 1.000 | 1.000 | 1.000 | 20.3 | 31.5 |
| stage1_plus_rag | 0.974 | 4.2% | 0.951 | 0.0000 | 1.000 | 1.000 | 1.000 | 1.000 | 20.2 | 28.2 |
| full | 0.971 | 4.2% | 0.951 | 0.0000 | 1.000 | 1.000 | 1.000 | 1.000 | 20.0 | 30.5 |

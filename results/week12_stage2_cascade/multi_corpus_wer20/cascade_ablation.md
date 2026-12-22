# Stage 2 Cascade Ablation (call level, base-rate adjusted)

Calls: 1805 (scam: 613). Precision at prevalence pi uses Bayes' rule on measured TPR/FPR.

| Mode | Thr | Escalation | Recall | FPR | Prec@1% | Prec@2% | Prec@5% | Prec@50% | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| stage1_only | 0.974 | 0.0% | 0.827 | 0.0017 | 0.833 | 0.910 | 0.963 | 0.998 | 15.5 | 17.3 |
| stage1_plus_x80 | 0.974 | 4.2% | 0.829 | 0.0017 | 0.833 | 0.910 | 0.963 | 0.998 | 15.4 | 17.6 |
| stage1_plus_rag | 0.974 | 4.2% | 0.855 | 0.0017 | 0.837 | 0.912 | 0.964 | 0.998 | 15.4 | 17.8 |
| full | 0.971 | 4.2% | 0.855 | 0.0017 | 0.837 | 0.912 | 0.964 | 0.998 | 15.4 | 18.4 |

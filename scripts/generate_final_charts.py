"""Generate the Phase-2 (Weeks 9-Final) publication figures 10-13 from verified result JSONs.

Every plotted number is read from the committed artifacts in ``results/``:

- ``results/phase0_audit_summary.json``            -> Figure 10 (LOTO + 50-word ONNX latency/parity)
- ``results/weeks9_10_summary.json``               -> Figure 11 (zero-shot vs. multi-corpus OOD)
- ``results/week9_ood_zeroshot/tfidf_ood_baseline.json``
- ``results/week11_asr_whisper_benchmark.json``    -> Figure 12 (WER sweep + Whisper latency budget)
- ``results/week12_stage2_summary.json``           -> Figure 13 (Stage 2 cascade + base-rate precision)

The only constant not stored in a Phase-2 JSON is the midterm Stage 1 call-level FPR
(3 FP / 160 benign test calls for the midterm ``x50_trained`` model, docs/RESULTS_REPORT.md section 2),
used to redraw the midterm base-rate curve for comparison.

Usage::

    python scripts/generate_final_charts.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "docs" / "figures"
DPI = 300

# Midterm Stage 1 (x50_trained): 3 FP / 160 benign test calls, recall 1.0 (RESULTS_REPORT section 2).
MIDTERM_CALL_FPR = 3.0 / 160.0
MIDTERM_RECALL = 1.0

# Colorblind-validated categorical slots, assigned in fixed order (blue, orange, aqua, yellow, violet).
C1, C2, C3, C4, C5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"
INK = "#0f172a"
INK_2 = "#475569"
GRID = "#e2e8f0"
CRITICAL = "#dc2626"

plt.rcParams.update(
    {
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linestyle": "--",
        "grid.alpha": 0.85,
        "axes.axisbelow": True,
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 10,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#cbd5e1",
        "legend.fontsize": 8.8,
    }
)

CALLOUT = {"boxstyle": "round,pad=0.45", "fc": "#ffffff", "ec": "#94a3b8", "lw": 0.9}


def _load(rel: str) -> dict[str, Any]:
    return json.loads((RESULTS / rel).read_text(encoding="utf-8"))


def _save(fig: plt.Figure, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / name
    fig.savefig(out, dpi=DPI, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def _bar_labels(ax: plt.Axes, bars: Any, fmt: str, *, size: float = 7.8, pad: float = 0.006) -> None:
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + pad, fmt.format(h), ha="center", va="bottom",
                fontsize=size, color=INK)


# --------------------------------------------------------------------------------------
# Figure 10 - Phase 0 audit: 4-fold LOTO + verified 50-word ONNX latency & parity
# --------------------------------------------------------------------------------------
def plot_10_loto_and_onnx_audit() -> Path:
    d = _load("phase0_audit_summary.json")
    folds = d["loto_audit"]
    names = [f["variant"].replace("holdout_", "") for f in folds]
    metrics = [("roc_auc", "ROC-AUC", C1), ("recall", "Recall", C2), ("f1", "F1", C3), ("fpr", "FPR", C4)]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0), gridspec_kw={"width_ratios": [1.0, 1.08]})

    # Panel A: LOTO
    ax = axes[0]
    x = np.arange(len(names))
    w = 0.19
    for i, (key, label, color) in enumerate(metrics):
        vals = [f["loto_unseen"][key] for f in folds]
        bars = ax.bar(x + (i - 1.5) * w, vals, w * 0.9, color=color, label=label, edgecolor="white", linewidth=1.0)
        if key in ("fpr", "recall"):
            for b, v in zip(bars, vals):
                if key == "fpr" or v < 0.99:
                    txt = f"{v * 100:.1f}%" if key == "fpr" else f"{v:.3f}"
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.012, txt, ha="center", va="bottom",
                            fontsize=7.8, color=INK, rotation=90 if key == "fpr" else 0)
    thr = [f["loto_unseen"]["threshold"] for f in folds]
    n_unseen = [f["loto_unseen"]["confusion_matrix"]["tp"] + f["loto_unseen"]["confusion_matrix"]["fn"] for f in folds]
    ax.set_xticks(x)
    ax.set_xticklabels([f"held-out\n'{n}'\n(n={k} scam, thr={t:.2f})" for n, k, t in zip(names, n_unseen, thr)],
                       fontsize=8.8)
    ax.set_ylim(0, 1.34)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Score on the unseen scam type + all benign test calls")
    ax.set_title("A. 4-Fold Leave-One-Scam-Type-Out (LOTO) Generalization")
    ax.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    worst = min(folds, key=lambda f: f["loto_unseen"]["recall"])
    ax.text(0.5, 0.875,
            f"Every unseen scam type keeps ROC-AUC >= {min(f['loto_unseen']['roc_auc'] for f in folds):.3f}.\n"
            f"Hardest fold: '{worst['variant'].replace('holdout_', '')}' recall "
            f"{worst['loto_unseen']['recall']:.3f}, FPR {worst['loto_unseen']['fpr'] * 100:.1f}%.",
            transform=ax.transAxes, fontsize=8.6, va="top", ha="center", bbox=CALLOUT)

    # Panel B: latency
    ax = axes[1]
    lat = d["onnx_export_50w"]["latency_benchmark"]
    backends = [
        ("pytorch_cpu", "PyTorch CPU (FP32)"),
        ("onnx_cpu_fp32", "ONNX CPU FP32"),
        ("onnx_cpu_int8", "ONNX CPU INT8"),
        ("pytorch_cuda_bf16", "PyTorch CUDA BF16\n(RTX 3070)"),
    ]
    y = np.arange(len(backends))[::-1]
    h = 0.36
    single = [lat[k]["single_window_mean_ms"] for k, _ in backends]
    p95 = [lat[k]["single_window_p95_ms"] for k, _ in backends]
    batch = [lat[k]["batch8_mean_ms_per_window"] for k, _ in backends]
    ax.barh(y + h / 2, single, h * 0.92, color=C1, label="Single window (mean; whisker = p95)", edgecolor="white",
            xerr=[np.zeros(len(single)), np.array(p95) - np.array(single)],
            error_kw={"ecolor": INK_2, "capsize": 3, "lw": 1.0})
    ax.barh(y - h / 2, batch, h * 0.92, color=C2, label="Batch-8 (ms per window)", edgecolor="white")
    for yi, s, p, b in zip(y, single, p95, batch):
        ax.text(p + 1.5, yi + h / 2, f"{s:.1f} ms  (p95 {p:.1f})", va="center", fontsize=8.6, color=INK)
        ax.text(b + 1.5, yi - h / 2, f"{b:.1f} ms", va="center", fontsize=8.6, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, lbl in backends], fontsize=9.2)
    ax.set_xlim(0, 150)
    tokens = lat["onnx_cpu_int8"]["benchmark_single_tokens"]
    words = lat["onnx_cpu_int8"]["benchmark_window_words"]
    ax.set_xlabel(f"Latency per window (ms) - true {words}-word / {tokens}-token windows")
    ax.set_title(f"B. Verified {words}-Word ({tokens}-Token) Inference Latency")
    ax.legend(loc="lower right")
    par = d["full_test_bf16_vs_int8_parity"]
    speed = lat["pytorch_cpu"]["single_window_mean_ms"] / lat["onnx_cpu_int8"]["single_window_mean_ms"]
    int8_mb = d["onnx_export_50w"]["int8_size_mb"]
    nd_bf16 = d["eval_pytorch"]["tier2_needle"]["window_roc_auc"]
    nd_int8 = d["eval_onnx_int8"]["tier2_needle"]["window_roc_auc"]
    ax.text(0.97, 0.50,
            f"BF16 (CUDA) vs INT8 (CPU) full-test parity\n"
            f"logit Pearson r = {par['logit_pearson_r']:.4f}  (N = {par['num_test_windows']:,} windows)\n"
            f"mean |dprob| = {par['mean_abs_prob_diff']:.3f}   Needle WinAUC {nd_bf16:.3f} vs {nd_int8:.3f}\n"
            f"INT8: {speed:.1f}x faster than PyTorch CPU, {int8_mb:.1f} MB",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.6, bbox=CALLOUT)

    fig.suptitle("Phase 0 Audit - Clean Deduplicated X=50 Baseline: Unseen-Scam Generalization & Honest CPU Latency",
                 fontsize=13.5, fontweight="bold", x=0.01, ha="left", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save(fig, "10_loto_and_onnx_audit.png")


# --------------------------------------------------------------------------------------
# Figure 11 - Week 9 zero-shot OOD vs. Week 10 domain-balanced multi-corpus MIL
# --------------------------------------------------------------------------------------
def plot_11_ood_zeroshot_vs_multicorpus() -> Path:
    s = _load("weeks9_10_summary.json")
    tfidf = _load("week9_ood_zeroshot/tfidf_ood_baseline.json")["per_corpus"]
    wk9 = s["week9_zeroshot_mil"]["corpora"]
    wk10 = s["week10_ood_eval"]["corpora"]
    corpora = ["bothbosu", "menaattia", "fraud_call_raw", "fraud_call_stitched"]
    # The TF-IDF baseline is scored on the raw Fraud_Call test split only (no stitched variant).
    tfidf_map = {"bothbosu": "bothbosu", "menaattia": "menaattia", "fraud_call_raw": "fraud_call"}

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

    ax = axes[0]
    x = np.arange(len(corpora))
    w = 0.26
    series = [
        ("Window TF-IDF (BothBosu-trained, OOD)", C4, [tfidf[tfidf_map[c]]["roc_auc"] if c in tfidf_map else np.nan
                                                        for c in corpora]),
        ("Week 9 Zero-Shot MIL (BothBosu-only)", C2, [wk9[c]["zero_shot"]["roc_auc"] for c in corpora]),
        ("Week 10 Multi-Corpus MIL (balanced)", C1, [wk10[c]["zero_shot"]["roc_auc"] for c in corpora]),
    ]
    for i, (label, color, vals) in enumerate(series):
        xs = x + (i - 1) * w
        bars = ax.bar(xs, np.nan_to_num(vals), w * 0.9, color=color, label=label, edgecolor="white", linewidth=1.0)
        for b, v in zip(bars, vals):
            if np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, 0.42, "TF-IDF\nn/a", ha="center", fontsize=8, color=INK_2)
            else:
                ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom",
                        fontsize=7.6, color=INK, rotation=90)
    ns = {c: wk10[c]["zero_shot"]["n"] for c in corpora}
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={ns[c]})" for c in corpora], fontsize=9)
    ax.set_ylim(0.4, 1.17)
    ax.set_ylabel("Call-level ROC-AUC (axis from 0.40; 0.50 = chance)")
    ax.set_title("A. Out-of-Distribution ROC-AUC per Corpus")
    ax.legend(loc="upper center", ncol=1, bbox_to_anchor=(0.5, 1.0), fontsize=8.4)

    # Panel B: F1 jump (dumbbell)
    ax = axes[1]
    order = ["fraud_call_stitched", "fraud_call_raw", "menaattia", "bothbosu"]
    y = np.arange(len(order))
    f9 = [wk9[c]["zero_shot"]["f1"] for c in order]
    f10 = [wk10[c]["zero_shot"]["f1"] for c in order]
    for yi, a, b in zip(y, f9, f10):
        ax.plot([a, b], [yi, yi], color="#94a3b8", lw=2.0, zorder=1)
    ax.scatter(f9, y, s=110, color=C2, edgecolor="white", linewidth=2, zorder=3,
               label=f"Week 9 Zero-Shot @ thr={s['week9_zeroshot_mil']['source_threshold']:.3f}")
    ax.scatter(f10, y, s=110, color=C1, edgecolor="white", linewidth=2, zorder=3,
               label=f"Week 10 Multi-Corpus @ thr={s['week10_ood_eval']['source_threshold']:.3f}")
    for yi, a, b in zip(y, f9, f10):
        if abs(b - a) < 0.02:
            ax.text(b, yi + 0.2, f"{a:.3f} -> {b:.3f}", ha="right", fontsize=8.6, color=INK)
        else:
            ax.text(a, yi + 0.2, f"{a:.3f}", ha="center", fontsize=8.6, color=INK)
            ax.text(b, yi + 0.2, f"{b:.3f}", ha="center", fontsize=8.6, color=INK, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=9.2)
    ax.set_ylim(-0.6, len(order) - 0.2)
    ax.set_xlim(-0.02, 1.08)
    ax.set_xlabel("Call-level F1 at the source (BothBosu-val) threshold - no target re-calibration")
    ax.set_title("B. F1 Jump: Week 9 Zero-Shot -> Week 10 Multi-Corpus")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=8.4)
    p0_needle = _load("phase0_audit_summary.json")["eval_pytorch"]["tier2_needle"]["window_roc_auc"]
    bb3 = s["week10_bothbosu_3tier"]
    ax.text(0.02, 0.97,
            "BothBosu non-regression (Tier 1 + Tier 2):\n"
            f"Bag F1 {bb3['tier1_bag']['f1']:.3f}, ROC-AUC {bb3['tier1_bag']['roc_auc']:.3f}\n"
            f"Needle WinAUC {p0_needle:.3f} -> {bb3['tier2_needle']['window_roc_auc']:.3f} "
            "(cost of\ncross-corpus calibration; Top-1 hit "
            f"{bb3['tier2_needle']['top1_hit_rate'] * 100:.1f}%)",
            transform=ax.transAxes, fontsize=8.4, va="top", bbox=CALLOUT)

    fig.suptitle("Weeks 9-10 - Zero-Shot Domain Shift Exposed, Then Closed by Domain-Balanced Multi-Corpus MIL",
                 fontsize=13.5, fontweight="bold", x=0.01, ha="left", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save(fig, "11_ood_zeroshot_vs_multicorpus.png")


# --------------------------------------------------------------------------------------
# Figure 12 - Week 11 synthetic WER sweep + real Whisper robocall latency budget
# --------------------------------------------------------------------------------------
def plot_12_asr_wer_and_whisper_budget() -> Path:
    d = _load("week11_asr_whisper_benchmark.json")
    clean = d["clean_week10_model"]
    aug = d["asr_aug_week11_model"]
    corpora = ["bothbosu", "menaattia", "fraud_call"]

    fig = plt.figure(figsize=(15.5, 10.5))
    gs = GridSpec(2, 3, figure=fig, height_ratios=[1.0, 1.05], hspace=0.42, wspace=0.18)

    for j, corpus in enumerate(corpora):
        ax = fig.add_subplot(gs[0, j])
        for model, color, name in ((clean, C2, "Clean Week 10"), (aug, C1, "ASR-Aug Week 11")):
            levels = model["wer_sweep"]["corpora"][corpus]["levels"]
            keys = sorted(levels)
            wer = [levels[k]["wer_level"] * 100 for k in keys]
            ax.plot(wer, [levels[k]["f1"] for k in keys], "o-", color=color, lw=2, ms=8, label=f"{name} F1",
                    markeredgecolor="white", markeredgewidth=1.5)
            ax.plot(wer, [levels[k]["recall"] for k in keys], "s--", color=color, lw=2, ms=8, alpha=0.8,
                    label=f"{name} Recall", markeredgecolor="white", markeredgewidth=1.5)
            last = levels[keys[-1]]
            if corpus == "menaattia":
                ax.text(21.0, last["recall"], f"R {last['recall']:.3f}", fontsize=8.2, color=INK, va="center")
        ax.set_xticks([0, 10, 20])
        ax.set_xticklabels(["0%", "10%", "20%"])
        ax.set_xlim(-1.5, 25.5)
        ax.set_ylim(0.85, 1.012)
        ax.set_xlabel("Injected synthetic WER")
        if j == 0:
            ax.set_ylabel("Call-level score (test split)")
            ax.set_title("A. Synthetic WER Degradation: bothbosu", fontsize=11)
        else:
            ax.set_title(corpus, fontsize=11)
        if j == 0:
            ax.legend(loc="lower left", fontsize=8.0)
    thr_c = clean["wer_sweep"]["config"]["threshold"]
    thr_a = aug["wer_sweep"]["config"]["threshold"]
    fig.text(0.125, 0.515,
             f"Clean model scored at thr={thr_c:.3f}; ASR-augmented model at its val-calibrated thr={thr_a:.4f}. "
             "Axes start at 0.85.", fontsize=8.4, color=INK_2)

    # Panel B: latency budget
    ax = fig.add_subplot(gs[1, :2])
    lb = aug["robocall_whisper"]["latency_budget"]
    cpu = d["whisper_streaming_benchmarks"]["cpu_int8_base_en"]
    det = lb["detector_window_ms"]
    rows = [("Mean 3 s chunk", lb["whisper_chunk_mean_ms"]), ("p95 3 s chunk (budgeted)", lb["whisper_chunk_p95_ms"])]
    budget_ms = lb["chunk_sec"] * 1000.0
    y = np.array([1.0, 0.0])
    for yi, (_lbl, wms) in zip(y, rows):
        ax.barh(yi, wms, 0.5, color=C1, edgecolor="white", label="faster-whisper base.en (CPU INT8)" if yi == 1 else None)
        ax.barh(yi, det, 0.5, left=wms, color=C2, edgecolor="white", label="ONNX INT8 Stage 1 (X=50)" if yi == 1 else None)
        ax.text(wms + det + 40, yi, f"{wms:.1f} + {det:.1f} = {wms + det:.1f} ms", va="center", fontsize=9.2,
                color=INK, fontweight="bold" if yi == 0 else "normal")
    ax.axvline(budget_ms, color=CRITICAL, lw=2, ls="--")
    ax.text(budget_ms - 30, 1.45, f"Real-time bar: {budget_ms:.0f} ms per {lb['chunk_sec']:.0f} s of audio",
            ha="right", fontsize=9, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.2)
    ax.set_ylim(-0.6, 1.75)
    ax.set_xlim(0, 3300)
    ax.set_xlabel("End-to-end CPU latency per streaming step (ms)")
    ax.set_title("B. Real wspr-ncsu/robocall: End-to-End CPU Streaming Budget")
    ax.text(0.01, 0.97, f"Whisper CPU benchmark: {cpu['num_chunks']} x {cpu['chunk_sec']:.0f} s chunks from "
            f"{cpu['num_files']} robocall files", transform=ax.transAxes, va="top", fontsize=8.4, color=INK_2)
    ax.legend(loc="lower right", fontsize=8.6)

    # Panel B callout: recall + threshold honesty
    axc = fig.add_subplot(gs[1, 2])
    axc.axis("off")
    rc, ra = clean["robocall_whisper"], aug["robocall_whisper"]
    txt = (
        f"Real robocalls: N = {ra['num_samples']}, {ra['num_campaigns']} campaigns\n"
        f"(all scam; recall only - no benign audio)\n\n"
        f"OOD recall vs. threshold\n"
        f"  thr = {rc['config']['threshold']:.3f}  ->  {rc['recall'] * 100:.1f}%  ({rc['num_alerted']}/{rc['num_samples']})\n"
        f"  thr = {ra['config']['threshold']:.3f}  ->  {ra['recall'] * 100:.1f}%  ({ra['num_alerted']}/{ra['num_samples']})\n"
        f"  (strict thr tuned for low FPR on text corpora)\n\n"
        f"Time-to-alert (strict thr)\n"
        f"  median {lb['estimated_words_to_alert_sec']:.1f} s  vs  {lb['alert_target_sec']:.0f} s goal  -> missed\n"
        f"  mean {lb['alert_sec_mean']:.1f} s, p90 {lb['alert_sec_p90']:.1f} s\n\n"
        f"Whisper WER vs silver ref: mean {ra['empirical_wer']['mean'] * 100:.1f}%,\n"
        f"median {ra['empirical_wer']['median'] * 100:.1f}%"
    )
    axc.text(0.0, 0.5, txt, transform=axc.transAxes, va="center", ha="left", fontsize=9.2, family="monospace",
             bbox={**CALLOUT, "pad": 0.7})
    axc.set_title("Honest OOD Recall & Alert Timing", fontsize=11)

    fig.suptitle("Week 11 - ASR Robustness: Synthetic 0-20% WER Sweep & Real Whisper Robocall Benchmark",
                 fontsize=13.5, fontweight="bold", x=0.01, ha="left", y=0.98)
    return _save(fig, "12_asr_wer_and_whisper_budget.png")


# --------------------------------------------------------------------------------------
# Figure 13 - Week 12 Stage 2 cascade ablation + base-rate precision
# --------------------------------------------------------------------------------------
def _precision(prev: np.ndarray, recall: float, fpr: float) -> np.ndarray:
    tp = prev * recall
    fp = (1.0 - prev) * fpr
    return np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1e-12), 1.0)


def plot_13_stage2_cascade_base_rate() -> Path:
    d = _load("week12_stage2_summary.json")
    modes = ["stage1_only", "stage1_plus_x80", "stage1_plus_rag", "full"]
    mode_lbl = ["Stage 1\nonly", "+ X=80\nwide window", "+ RAG\n(Qdrant/BGE)", "Full\n(RAG + X=80 + fusion)"]
    scen = [
        ("ablation_bothbosu_clean", "bothbosu_clean", C1, "o"),
        ("ablation_multi_corpus_clean", "multi_corpus_clean", C2, "s"),
        ("ablation_multi_corpus_wer20", "multi_corpus_wer20", C3, "D"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.3), gridspec_kw={"width_ratios": [1.0, 1.05]})

    ax = axes[0]
    x = np.arange(len(modes))
    for key, name, color, marker in scen:
        m = d[key]["modes"]
        rec = [m[k]["recall"] for k in modes]
        fprs = {m[k]["fpr"] for k in modes}
        fpr_txt = f"FPR {max(fprs) * 100:.2f}% all modes" if len(fprs) == 1 else "FPR varies"
        ax.plot(x, rec, marker=marker, color=color, lw=2, ms=9, markeredgecolor="white", markeredgewidth=1.5,
                label=f"{name} (n={d[key]['n_calls']}, {fpr_txt})")
        lift = rec[-1] - rec[0]
        ax.text(x[0] - 0.08, rec[0], f"{rec[0]:.3f}", ha="right", va="center", fontsize=8.6, color=INK)
        ax.text(x[-1] + 0.08, rec[-1], f"{rec[-1]:.3f}  (+{lift * 100:.1f} pts)", ha="left", va="center",
                fontsize=8.6, color=INK, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(mode_lbl, fontsize=9)
    ax.set_xlim(-0.75, 4.15)
    ax.set_ylim(0.80, 1.0)
    ax.set_ylabel("Call-level recall at val-calibrated danger threshold")
    ax.set_title("A. Stage 2 Ablation: Recall Lift at Zero Extra FPR")
    ax.legend(loc="lower right", fontsize=8.3)
    esc = d["ablation_multi_corpus_clean"]["modes"]["full"]["escalation_rate"]
    ax.text(0.02, 0.97, f"Only borderline windows (Stage 1 p in [{d['stage2_config']['borderline_low']:.2f}, "
            f"{d['stage2_config']['borderline_high']:.2f}]) escalate: {esc * 100:.1f}% of windows.\n"
            f"RAG index: train-only, {d['rag_build_stats']['n_scam_templates']:,} scam + "
            f"{d['rag_build_stats']['n_benign_templates']:,} benign templates; "
            f"val/test overlap = {d['leakage_check']['test']['n_overlap']}.",
            transform=ax.transAxes, va="top", fontsize=8.3, bbox=CALLOUT)

    # Panel B: base-rate precision
    ax = axes[1]
    prev = np.geomspace(0.01, 0.5, 200)
    mc = d["ablation_multi_corpus_clean"]["modes"]["full"]
    mw = d["ablation_multi_corpus_wer20"]["modes"]["full"]
    mid = _precision(prev, MIDTERM_RECALL, MIDTERM_CALL_FPR)
    ax.plot(prev * 100, mid * 100, color=C4, lw=2.2, ls="--",
            label=f"Midterm Stage 1 (X=50, call FPR {MIDTERM_CALL_FPR * 100:.2f}%)")
    ax.plot(prev * 100, _precision(prev, mc["recall"], mc["fpr"]) * 100, color=C2, lw=2.2,
            label=f"Final Stage 1+2 cascade - clean (FPR {mc['fpr'] * 100:.2f}%)")
    ax.plot(prev * 100, _precision(prev, mw["recall"], mw["fpr"]) * 100, color=C3, lw=2.2,
            label=f"Final Stage 1+2 cascade - 20% WER (FPR {mw['fpr'] * 100:.2f}%)")
    pts = [float(p) for p in d["ablation_multi_corpus_clean"]["prevalences"]]
    for m, color, marker in ((mc, C2, "s"), (mw, C3, "D")):
        pv = m["prevalence_metrics"]["prevalences"]
        vals = [pv[str(p)]["precision"] * 100 for p in pts]
        ax.scatter(np.array(pts) * 100, vals, color=color, marker=marker, s=60, edgecolor="white", linewidth=1.5,
                   zorder=4)
        lo, hi = (v * 100 for v in pv["0.01"]["precision_ci95"])
        ax.errorbar([1.0], [pv["0.01"]["precision"] * 100], yerr=[[pv["0.01"]["precision"] * 100 - lo],
                    [hi - pv["0.01"]["precision"] * 100]], color=INK_2, capsize=4, lw=1.2, zorder=3)
    mid1 = _precision(np.array([0.01]), MIDTERM_RECALL, MIDTERM_CALL_FPR)[0] * 100
    ax.scatter([1.0], [mid1], color=C4, marker="o", s=60, edgecolor="white", linewidth=1.5, zorder=4)
    p_c = mc["prevalence_metrics"]["prevalences"]["0.01"]["precision"] * 100
    p_w = mw["prevalence_metrics"]["prevalences"]["0.01"]["precision"] * 100
    ax.annotate(f"{mid1:.1f}% @ 1% prevalence", xy=(1.0, mid1), xytext=(1.25, mid1 - 6), fontsize=8.8, color=INK,
                arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 0.8})
    ax.annotate(f"{p_c:.1f}% (clean)", xy=(1.0, p_c), xytext=(1.25, p_c - 4.5), fontsize=8.8, color=INK,
                fontweight="bold", arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 0.8})
    ax.annotate(f"{p_w:.1f}% (20% WER, 95% CI shown)", xy=(1.0, p_w), xytext=(1.25, p_w - 8), fontsize=8.8,
                color=INK, fontweight="bold", arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 0.8})
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50])
    ax.set_xticklabels(["1%", "2%", "5%", "10%", "20%", "50%"])
    ax.set_xlim(0.85, 60)
    ax.set_ylim(20, 106)
    ax.set_xlabel("Scam prevalence among calls (log scale; 50% = benchmark balance, 1% = realistic)")
    ax.set_ylabel("Alert precision (%)")
    ax.set_title("B. Base-Rate Reality Check: Precision from 1% to 50% Prevalence")
    ax.legend(loc="lower right", fontsize=8.3)
    ax.text(0.97, 0.17,
            f"Full cascade, multi_corpus_clean:\nescalation rate {mc['escalation_rate'] * 100:.1f}%  |  "
            f"p50 CPU latency {mc['latency_ms_p50']:.1f} ms\np95 {mc['latency_ms_p95']:.1f} ms per window\n\n"
            "Markers = measured (bootstrap over test calls);\nlines = precision implied by measured recall & FPR.",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.4, bbox=CALLOUT)

    fig.suptitle("Week 12 - Stage 2 Verifier (Train-Only Qdrant RAG + X=80 Context + Val-Fitted Fusion)",
                 fontsize=13.5, fontweight="bold", x=0.01, ha="left", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save(fig, "13_stage2_cascade_base_rate.png")


def main() -> None:
    for fn in (
        plot_10_loto_and_onnx_audit,
        plot_11_ood_zeroshot_vs_multicorpus,
        plot_12_asr_wer_and_whisper_budget,
        plot_13_stage2_cascade_base_rate,
    ):
        out = fn()
        print(f"Generated {out.relative_to(ROOT)} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()

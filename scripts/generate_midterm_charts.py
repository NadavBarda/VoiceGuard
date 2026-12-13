"""Generate new midterm presentation charts: EDA, Baselines vs. MIL, and Error Analysis."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8fafc",
        "axes.edgecolor": "#cbd5e1",
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.alpha": 0.85,
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#cbd5e1",
    }
)


def plot_07_dataset_eda() -> Path:
    eda = json.loads((ROOT / "results/eda_and_baselines.json").read_text(encoding="utf-8"))["eda"]

    # Load exact per-dialogue spoken word lengths from cached parquet for distribution boxplots
    cache_dir = Path("/tmp/scam_dialogue_cache")
    rows = pq.read_table(cache_dir / "train.parquet").to_pylist() + pq.read_table(cache_dir / "test.parquet").to_pylist()
    import re
    tag_re = re.compile(r"(?i)\b(caller|receiver)\s*:\s*")
    by_type_len: dict[str, list[int]] = {}
    for r in rows:
        clean = tag_re.sub("", str(r["dialogue"]))
        n_w = len(clean.split())
        by_type_len.setdefault(str(r["type"]), []).append(n_w)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), dpi=200)

    # Panel A: Split & Scenario Balance (Stacked bar)
    ax = axes[0]
    types_order = ["ssn", "refund", "support", "reward", "insurance", "telemarketing", "delivery", "wrong"]
    labels_pretty = [
        "ssn (SCAM)", "refund (SCAM)", "support (SCAM)", "reward (SCAM)",
        "insurance (benign)", "telemarketing (benign)", "delivery (benign)", "wrong (benign)",
    ]
    y_pos = np.arange(len(types_order))
    tr_c = [eda["train_stats"]["type_counts"][t] for t in types_order]
    va_c = [eda["val_stats"]["type_counts"][t] for t in types_order]
    te_c = [eda["test_stats"]["type_counts"][t] for t in types_order]

    ax.barh(y_pos, tr_c, color="#1d4ed8", label="Train (1,088)")
    ax.barh(y_pos, va_c, left=tr_c, color="#0ea5e9", label="Val (192)")
    ax.barh(y_pos, te_c, left=np.array(tr_c) + np.array(va_c), color="#f59e0b", label="Test (320)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_pretty, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Dialogues per Scenario (Total = 1,600)")
    ax.set_title("A. Stratified Split & Class Balance")
    ax.set_xlim(0, 245)
    for i in range(len(types_order)):
        ax.text(205, i, "200", va="center", fontsize=8.5, fontweight="bold", color="#0f172a")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8.0, frameon=True)

    # Panel B: Spoken-Word Length Distributions (Exposing Length Bias!)
    ax = axes[1]
    data_box = [by_type_len[t] for t in types_order]
    bp = ax.boxplot(data_box, vert=False, patch_artist=True, widths=0.58, showfliers=False)
    for idx, patch in enumerate(bp["boxes"]):
        patch.set_facecolor("#fecaca" if idx < 4 else "#bbf7d0")
        patch.set_edgecolor("#dc2626" if idx < 4 else "#059669")
        patch.set_linewidth(1.3)
    for med in bp["medians"]:
        med.set_color("#0f172a")
        med.set_linewidth(1.8)
    ax.axvline(50, color="#1d4ed8", linestyle="--", lw=1.4, label="Window X=50")
    ax.set_yticks(np.arange(1, len(types_order) + 1))
    ax.set_yticklabels(types_order, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Spoken Words per Call (excl. speaker tags)")
    ax.set_title("B. Length Bias: Scam (280w) vs Benign (180w)")
    ax.set_xlim(25, 425)
    ax.annotate(
        "3.8x length gap!\n(ssn 294w vs wrong 77w)\n-> motivates fixed-X\n   sliding windows",
        xy=(92, 8), xytext=(225, 7.6),
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.2},
        fontsize=8.1, fontweight="bold", color="#065f46",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#ecfdf5", "ec": "#6ee7b7"},
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=1, fontsize=8.2)

    # Panel C: Top Discriminating N-Grams (Synthetic Template Bias!)
    ax = axes[2]
    scam_ng = eda["top_scam_ngrams"][:6]
    ben_ng = eda["top_benign_ngrams"][:6]
    combined = [(k, v) for k, v in scam_ng] + [(k, v) for k, v in reversed(ben_ng)]
    words = [k for k, _ in combined]
    vals = [v for _, v in combined]
    colors = ["#dc2626" if v > 0 else "#059669" for v in vals]
    y2 = np.arange(len(words))
    ax.barh(y2, vals, color=colors, alpha=0.88)
    ax.axvline(0, color="#334155", lw=1.0)
    ax.set_yticks(y2)
    ax.set_yticklabels(words, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("TF-IDF LogReg Weight (+Scam / -Benign)")
    ax.set_title("C. Lexical & Synthetic Template Cues")
    ax.set_xlim(-2.8, 3.85)
    ax.annotate(
        "Llama-3 artifacts:\n'xyz', 'john' -> benign;\n1 exact train/test dup,\n13 near-dups (>0.80)",
        xy=(-1.35, 7), xytext=(0.45, 7.6),
        arrowprops={"arrowstyle": "->", "color": "#b45309", "lw": 1.2},
        fontsize=8.0, fontweight="bold", color="#92400e",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#fffbeb", "ec": "#fcd34d"},
    )

    fig.suptitle(
        "Exploratory Data Analysis: BothBosu/scam-dialogue (1,600 Llama-3-70B Synthetic Calls)",
        fontsize=13.5, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    out = FIG_DIR / "07_dataset_eda.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_08_baseline_vs_mil() -> Path:
    base = json.loads((ROOT / "results/eda_and_baselines.json").read_text(encoding="utf-8"))["baselines"]
    mil_rows = json.loads((ROOT / "results/window_size_comparison.json").read_text(encoding="utf-8"))
    mil_x50 = next(r for r in mil_rows if r["label"] == "x50_trained")

    models = [
        "Keyword / Regex\nHeuristic",
        "TF-IDF Full-Call\n(on 50w Windows)",
        "TF-IDF Naive\nWeak-Label Win",
        "MIL DeBERTa-v3\n(Ours, X=50)",
    ]

    bag_f1 = [
        base["keyword_heuristic"]["test_bag"]["f1"],
        base["tfidf_fullcall_on_50w_windows"]["test_bag"]["f1"],
        base["tfidf_naive_weak_window"]["test_bag"]["f1"],
        mil_x50["test_bag_f1"],
    ]
    win_auc = [
        base["keyword_heuristic"]["needle"]["window_roc_auc"],
        base["tfidf_fullcall_on_50w_windows"]["needle"]["window_roc_auc"],
        base["tfidf_naive_weak_window"]["needle"]["window_roc_auc"],
        mil_x50["needle_win_roc_auc"],
    ]
    stitched_rec = [
        base["keyword_heuristic"]["needle"]["stitched_recall"],
        base["tfidf_fullcall_on_50w_windows"]["needle"]["stitched_recall"],
        base["tfidf_naive_weak_window"]["needle"]["stitched_recall"],
        mil_x50["stitched_recall"],
    ]
    top1_hit = [
        base["keyword_heuristic"]["needle"]["top1_hit_rate"],
        base["tfidf_fullcall_on_50w_windows"]["needle"]["top1_hit_rate"],
        base["tfidf_naive_weak_window"]["needle"]["top1_hit_rate"],
        mil_x50["needle_top1_hit"],
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=200)

    # Panel A: Grouped Bar Across 4 Core Metrics
    ax = axes[0]
    x = np.arange(len(models))
    w = 0.20
    b1 = ax.bar(x - 1.5 * w, bag_f1, w, label="Test Bag F1", color="#1d4ed8")
    b2 = ax.bar(x - 0.5 * w, win_auc, w, label="Needle Win ROC-AUC", color="#059669")
    b3 = ax.bar(x + 0.5 * w, stitched_rec, w, label="Stitched Stream Recall", color="#d97706")
    b4 = ax.bar(x + 1.5 * w, top1_hit, w, label="Top-1 Hit Rate", color="#7c3aed")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9)
    ax.set_ylim(0.40, 1.12)
    ax.set_ylabel("Score (Held-Out Test + Stitched Benchmark)")
    ax.set_title("A. Baselines vs. MIL on Exact Same Splits (X=50)")
    ax.legend(loc="lower right", fontsize=8.3, ncol=2)

    # Panel B: Signal-to-Control Calibration (Mean Needle Prob vs Mean Benign-Control Prob + SNR)
    ax = axes[1]
    needle_p = [
        base["keyword_heuristic"]["needle"]["mean_needle_prob"],
        base["tfidf_fullcall_on_50w_windows"]["needle"]["mean_needle_prob"],
        base["tfidf_naive_weak_window"]["needle"]["mean_needle_prob"],
        0.7854,  # Verified from RESULTS_REPORT.md & Figure 3B
    ]
    ctrl_p = [
        base["keyword_heuristic"]["needle"]["mean_ctrl_prob"],
        base["tfidf_fullcall_on_50w_windows"]["needle"]["mean_ctrl_prob"],
        base["tfidf_naive_weak_window"]["needle"]["mean_ctrl_prob"],
        0.0056,  # Verified from RESULTS_REPORT.md & Figure 3B
    ]
    snrs = [n / max(c, 1e-6) for n, c in zip(needle_p, ctrl_p)]

    w2 = 0.34
    r1 = ax.bar(x - w2 / 2, needle_p, w2, label="Mean Scam Needle Prob", color="#dc2626", alpha=0.88)
    r2 = ax.bar(x + w2 / 2, ctrl_p, w2, label="Mean Benign-Control Prob (Lower = Safer)", color="#0ea5e9", alpha=0.90)

    for i, (bar_n, bar_c, snr) in enumerate(zip(r1, r2, snrs)):
        ax.text(bar_n.get_x() + bar_n.get_width() / 2, bar_n.get_height() + 0.015, f"{needle_p[i]:.3f}", ha="center", fontsize=8.2, fontweight="bold", color="#991b1b")
        ax.text(bar_c.get_x() + bar_c.get_width() / 2, bar_c.get_height() + 0.015, f"{ctrl_p[i]:.4f}" if ctrl_p[i] < 0.01 else f"{ctrl_p[i]:.3f}", ha="center", fontsize=8.2, fontweight="bold", color="#0369a1")
        y_badge = max(needle_p[i], ctrl_p[i]) + 0.095
        ax.text(
            x[i], y_badge, f"SNR: {snr:.1f}x" if snr < 50 else f"SNR: {snr:.0f}x!",
            ha="center", fontsize=8.8, fontweight="bold",
            color="#065f46" if snr > 50 else "#475569",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#ecfdf5" if snr > 50 else "#f1f5f9", "ec": "#059669" if snr > 50 else "#94a3b8"},
        )

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Mean Window Probability")
    ax.set_title("B. Benign Noise Suppression & Signal-to-Control Ratio")
    ax.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(
        "Baseline Comparison (Exact Same 320 Test Calls + 300 Stitched Needle Calls, X=50)",
        fontsize=13.5, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "08_baseline_vs_mil.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_09_error_analysis_and_risks() -> Path:
    rows = json.loads((ROOT / "results/window_size_comparison.json").read_text(encoding="utf-8"))
    x50 = sorted([r for r in rows if r["trained_x"] == 50], key=lambda r: r["eval_x"])
    xs = [r["eval_x"] for r in x50]

    benign_fpr = [r["test_bag_fpr"] * 100.0 for r in x50]
    early_fp = [r["early_pre_scam_alert_rate"] * 100.0 for r in x50]
    needle_miss = [(1.0 - r["stitched_recall"]) * 100.0 for r in x50]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0), dpi=200)

    # Panel A: Real Error Trade-Off Hidden Behind "0 Unstitched FN"
    ax = axes[0]
    ax.plot(xs, benign_fpr, "o-", lw=2.3, color="#dc2626", label="Unstitched Benign Call FPR (%)")
    ax.plot(xs, early_fp, "s--", lw=2.0, color="#d97706", label="Early Pre-Scam Alert Rate (%)")
    ax.plot(xs, needle_miss, "d-", lw=2.4, color="#7c3aed", label="Stitched Needle Miss Rate (1 - Recall, %)")

    # Highlight X=50 operating point
    ax.axvline(50, color="#059669", linestyle=":", lw=1.6, alpha=0.85)
    ax.annotate(
        "Balanced X=50:\n1.9% benign FPR\n2.0% early alert\n6.0% needle miss",
        xy=(50, 6.0), xytext=(22, 13.5),
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.3},
        fontsize=8.4, fontweight="bold", color="#065f46",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#ecfdf5", "ec": "#6ee7b7"},
    )
    ax.annotate(
        "Wide X=80-100 dilutes\nshort needles: 11.3-12.7%\nmissed in stitched calls!",
        xy=(100, 12.67), xytext=(56, 15.8),
        arrowprops={"arrowstyle": "->", "color": "#7c3aed", "lw": 1.3},
        fontsize=8.3, fontweight="bold", color="#5b21b6",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#f5f3ff", "ec": "#c4b5fd"},
    )
    ax.set_title("A. Real Failure Trade-Offs Across Window Size X (X=50 Ckpt)")
    ax.set_xlabel("Evaluation Window Size X (words)")
    ax.set_ylabel("Error Rate (%)  (Lower = Better)")
    ax.set_xticks(xs)
    ax.set_ylim(-1.0, 31.0)
    ax.legend(loc="upper right", fontsize=8.3)

    # Panel B: Base-Rate Reality Check (Analytical Precision at Low Scam Prevalence)
    ax = axes[1]
    prevalences = np.array([50.0, 20.0, 10.0, 5.0, 2.0, 1.0])
    # Precision = (prev * R) / (prev * R + (1 - prev) * FPR)
    def _prec(prev_pct: np.ndarray, fpr: float, rec: float) -> np.ndarray:
        p = prev_pct / 100.0
        return (p * rec) / (p * rec + (1.0 - p) * fpr) * 100.0

    # Measured call-level FPRs:
    # X=50 single-pass call FPR = 3/160 = 1.875% (recall 1.00)
    # X=25 dedicated call FPR = 5/160 = 3.125% (recall 1.00)
    # Hypothetical Stage-1 + Stage-2/3 cascade target (e.g., 10x FP reduction -> 0.19% FPR)
    p_x25 = _prec(prevalences, 0.03125, 1.0)
    p_x50 = _prec(prevalences, 0.01875, 1.0)
    p_x65 = _prec(prevalences, 0.0125, 1.0)
    p_cascade = _prec(prevalences, 0.0019, 0.96)

    x_idx = np.arange(len(prevalences))
    ax.plot(x_idx, p_x25, "s--", lw=2.0, color="#ea580c", label="Stage 1 Alone: X=25 (3.1% call FPR)")
    ax.plot(x_idx, p_x50, "o-", lw=2.3, color="#1d4ed8", label="Stage 1 Alone: X=50 (1.9% call FPR)")
    ax.plot(x_idx, p_x65, "^-", lw=2.0, color="#0ea5e9", label="Stage 1 Alone: X=65 (1.3% call FPR)")
    ax.plot(x_idx, p_cascade, "d-", lw=2.4, color="#059669", label="Target Stage 1->2/3 Cascade (0.2% FPR)")

    ax.annotate(
        "At 1% real-world scam rate,\n1.9% FPR -> only 35% precision!\nJustifies Stage 2/3 RAG+LLM filter.",
        xy=(5, p_x50[-1]), xytext=(2.05, 42),
        arrowprops={"arrowstyle": "->", "color": "#1d4ed8", "lw": 1.3},
        fontsize=8.3, fontweight="bold", color="#1e3a8a",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#eff6ff", "ec": "#93c5fd"},
    )
    ax.set_xticks(x_idx)
    ax.set_xticklabels([f"{int(p)}%" for p in prevalences])
    ax.set_xlabel("Real-World Scam Call Prevalence (50% = Dataset, 1% = Realistic)")
    ax.set_ylabel("Alert Precision (%)")
    ax.set_title("B. Base-Rate Deployment Risk (Why Cascade Is Needed)")
    ax.set_ylim(10, 105)
    ax.legend(loc="lower left", fontsize=8.1)

    fig.suptitle(
        "Quantitative Error Analysis & Deployment Risk Projection",
        fontsize=13.5, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "09_error_analysis_and_risks.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    for fn in (plot_07_dataset_eda, plot_08_baseline_vs_mil, plot_09_error_analysis_and_risks):
        p = fn()
        print(f"Generated {p}")


if __name__ == "__main__":
    main()

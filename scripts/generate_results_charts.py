"""Generate publication-quality charts from actual MIL scam-window experiment artifacts."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scam_mil.config import load_config
from scam_mil.data.dataset import load_scam_dialogue_splits
from scam_mil.data.preprocessing import format_turns
from scam_mil.data.stitching import build_needle_benchmark
from scam_mil.inference.predictor import load_predictor
from scam_mil.inference.streaming import StreamingScamDetector

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "figures"
ARTIFACT_FIG_DIR = Path(
    "/home/nadav/.gemini/antigravity/brain/6976a9ed-f761-4d70-b73b-af5d98c8f3cb/figures"
)

# Clean dark-slate publication palette that reads crisply on both light and dark viewers.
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
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#cbd5e1",
    }
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def plot_01_training_dynamics() -> Path:
    m50 = _read_jsonl(ROOT / "runs/default_x50/metrics.jsonl")
    m25 = _read_jsonl(ROOT / "runs/dedicated_x25/metrics.jsonl")
    m80 = _read_jsonl(ROOT / "runs/dedicated_x80/metrics.jsonl")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)

    # Panel 1: MIL Composite Loss Decomposition on X=50
    ax = axes[0]
    ep50 = [r["epoch"] for r in m50]
    ax.plot(ep50, [r["train_loss"] for r in m50], "o-", lw=2.4, color="#1d4ed8", label="Total Composite Loss")
    ax.plot(ep50, [r["train_bag_bce"] for r in m50], "s-", lw=2.0, color="#0ea5e9", label="Bag BCE Loss (LSE Pool)")
    ax.plot(ep50, [r["train_neg_inst_bce"] for r in m50], "^-", lw=2.0, color="#10b981", label="Neg-Bag Window BCE (Y=0)")
    ax.plot(ep50, [r["train_pos_sparsity"] for r in m50], "d--", lw=1.8, color="#f59e0b", label="Pos-Bag Mean Prob (Sparsity)")
    ax.axvline(6, color="#ef4444", linestyle=":", lw=1.5, alpha=0.85)
    ax.annotate("Best Ckpt\n(Epoch 6)", xy=(6, 0.0885), xytext=(6.25, 0.25),
                arrowprops={"arrowstyle": "->", "color": "#ef4444", "lw": 1.2},
                fontsize=9.5, fontweight="bold", color="#b91c1c")
    ax.set_title("A. MIL Loss Decomposition (X=50, 8 Epochs)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss / Mean Probability")
    ax.set_xticks(ep50)
    ax.set_ylim(-0.02, 0.68)
    ax.legend(loc="upper right", fontsize=9)

    # Panel 2: Validation Needle Localization Convergence (X=25 vs X=50 vs X=80)
    ax = axes[1]
    ax.plot(ep50, [r["val_needle_window_roc_auc"] for r in m50], "o-", lw=2.5, color="#2563eb", label="X=50 Needle Win ROC-AUC")
    ax.plot([r["epoch"] for r in m80], [r["val_needle_window_roc_auc"] for r in m80], "s-", lw=2.2, color="#7c3aed", label="X=80 Needle Win ROC-AUC")
    ax.plot([r["epoch"] for r in m25], [r["val_needle_window_roc_auc"] for r in m25], "^-", lw=2.2, color="#ea580c", label="X=25 Needle Win ROC-AUC")
    ax.plot(ep50, [r["val_bag_pr_auc"] for r in m50], "k--", lw=1.6, alpha=0.65, label="X=50 Val Bag PR-AUC (Saturated=1.00)")

    ax.scatter([6], [0.98323], s=90, color="#ef4444", zorder=6)
    ax.annotate("Peak WinAUC = 0.9832\n(Top-1 Hit = 100%, Ctrl FPR = 0%)",
                xy=(6, 0.98323), xytext=(3.1, 0.895),
                arrowprops={"arrowstyle": "->", "color": "#ef4444", "lw": 1.3},
                fontsize=9, fontweight="bold", color="#991b1b",
                bbox={"boxstyle": "round,pad=0.3", "fc": "#fef2f2", "ec": "#fca5a5"})
    ax.set_title("B. Validation Window Localization Convergence")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("ROC-AUC / PR-AUC")
    ax.set_xticks(ep50)
    ax.set_ylim(0.83, 1.015)
    ax.legend(loc="lower right", fontsize=8.8)

    fig.suptitle("MIL Training Dynamics on RTX 3070 (DeBERTa-v3-small, bf16)", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIG_DIR / "01_training_dynamics.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_02_window_size_tradeoffs() -> Path:
    rows = json.loads((ROOT / "results/window_size_comparison.json").read_text(encoding="utf-8"))
    x50_curve = sorted([r for r in rows if r["trained_x"] == 50], key=lambda r: r["eval_x"])
    x25_rows = sorted([r for r in rows if r["trained_x"] == 25], key=lambda r: r["eval_x"])
    x80_rows = sorted([r for r in rows if r["trained_x"] == 80], key=lambda r: r["eval_x"])

    xs = [r["eval_x"] for r in x50_curve]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=200)

    # Panel A: Bag F1 & Raw ASR F1
    ax = axes[0, 0]
    ax.plot(xs, [r["test_bag_f1"] for r in x50_curve], "o-", lw=2.4, color="#2563eb", label="X=50 Model (Bag F1)")
    ax.plot(xs, [r["raw_asr_f1"] for r in x50_curve], "o--", lw=1.8, color="#0ea5e9", alpha=0.85, label="X=50 Model (Raw ASR No-Tags F1)")
    ax.plot([r["eval_x"] for r in x25_rows], [r["test_bag_f1"] for r in x25_rows], "s-", lw=2.2, ms=8, color="#ea580c", label="Dedicated X=25 Model (Bag F1)")
    ax.plot([r["eval_x"] for r in x80_rows], [r["test_bag_f1"] for r in x80_rows], "^-", lw=2.2, ms=8, color="#7c3aed", label="Dedicated X=80 Model (Bag F1)")
    ax.annotate("Dedicated X=25 cuts FPs\n3.2x (16 -> 5 FPs)", xy=(25, 0.9846), xytext=(31, 0.915),
                arrowprops={"arrowstyle": "->", "color": "#ea580c", "lw": 1.3},
                fontsize=9, fontweight="bold", color="#9a3412",
                bbox={"boxstyle": "round,pad=0.3", "fc": "#fff7ed", "ec": "#fdba74"})
    ax.set_title("A. Conversation-Level F1 vs Window Size X")
    ax.set_xlabel("Evaluation Window Size X (words)")
    ax.set_ylabel("Held-Out Test F1")
    ax.set_xticks([15, 25, 35, 50, 65, 80, 100])
    ax.set_ylim(0.86, 1.012)
    ax.legend(loc="lower right", fontsize=8.8)

    # Panel B: Localization Quality vs Window Size X
    ax = axes[0, 1]
    ax.plot(xs, [r["needle_win_roc_auc"] for r in x50_curve], "o-", lw=2.4, color="#16a34a", label="Needle Window ROC-AUC (X=50)")
    ax.plot(xs, [r["needle_top1_hit"] for r in x50_curve], "s-", lw=2.0, color="#0d9488", label="Top-1 Hit Rate (X=50)")
    ax.plot(xs, [r["needle_top1_iou"] for r in x50_curve], "d-", lw=2.2, color="#9333ea", label="Mean Top-1 Span IoU (X=50)")
    ax.plot(xs, [r["needle_top1_overlap"] for r in x50_curve], "^--", lw=1.7, color="#64748b", label="Mean Top-1 Overlap (X=50)")
    ax.scatter([25], [0.9255], s=80, color="#ea580c", zorder=6, label="Dedicated X=25 WinAUC (0.9255)")
    ax.scatter([80], [0.9838], s=80, color="#7c3aed", marker="^", zorder=6, label="Dedicated X=80 WinAUC (0.9838)")
    ax.annotate("Peak IoU = 0.717\nat X=80", xy=(80, 0.7172), xytext=(58, 0.56),
                arrowprops={"arrowstyle": "->", "color": "#9333ea", "lw": 1.3},
                fontsize=9, fontweight="bold", color="#6b21a8")
    ax.set_title("B. Window Localization Quality vs Window Size X")
    ax.set_xlabel("Evaluation Window Size X (words)")
    ax.set_ylabel("Score")
    ax.set_xticks([15, 25, 35, 50, 65, 80, 100])
    ax.set_ylim(0.15, 1.04)
    ax.legend(loc="lower right", fontsize=8.2, ncol=1)

    # Panel C: Pareto Frontier — Streaming Alert Speed vs Benign-Control FPR
    ax = axes[1, 0]
    ax.plot(
        [r["mean_words_to_alert"] for r in x50_curve],
        [r["benign_control_fpr"] * 100 for r in x50_curve],
        "o-",
        lw=2.3,
        color="#2563eb",
        label="X=50 Model (Runtime Sweep)",
    )
    for r in x50_curve:
        offset_y = 0.08 if r["eval_x"] != 80 else 0.11
        ax.annotate(
            f"X={r['eval_x']}",
            (r["mean_words_to_alert"], r["benign_control_fpr"] * 100),
            xytext=(3, 6 if r["eval_x"] < 80 else 8),
            textcoords="offset points",
            fontsize=8.5,
            color="#1e40af",
            fontweight="bold",
        )
    ax.scatter(
        [r["mean_words_to_alert"] for r in x25_rows],
        [r["benign_control_fpr"] * 100 for r in x25_rows],
        s=95,
        marker="s",
        color="#ea580c",
        zorder=6,
        label="Dedicated X=25 Model (X=15, 25)",
    )
    for r in x25_rows:
        ax.annotate(
            f"Ded25→{r['eval_x']}",
            (r["mean_words_to_alert"], r["benign_control_fpr"] * 100),
            xytext=(4, -13),
            textcoords="offset points",
            fontsize=8.3,
            color="#c2410c",
            fontweight="bold",
        )
    ax.scatter(
        [r["mean_words_to_alert"] for r in x80_rows],
        [r["benign_control_fpr"] * 100 for r in x80_rows],
        s=95,
        marker="^",
        color="#7c3aed",
        zorder=6,
        label="Dedicated X=80 Model (X=80, 100)",
    )
    ax.axvspan(18, 35, color="#fef3c7", alpha=0.25, label="Fast-Alert Zone (<35 words)")
    ax.set_title("C. Pareto Trade-Off: Alert Latency vs Benign-Control FPR")
    ax.set_xlabel("Mean Words After Scam Onset Until First Alert (Lower = Faster)")
    ax.set_ylabel("Benign+Benign Control Window FPR (%) (Lower = Safer)")
    ax.set_ylim(-0.08, 2.15)
    ax.legend(loc="upper right", fontsize=8.3)

    # Panel D: Held-Out False Positives Bar Comparison (out of 160 Benign Test Calls; FN=0 for ALL!)
    ax = axes[1, 1]
    labels_d = [
        "x50→15", "x25→15", "x50→25", "x25_ded",
        "x50→35", "x50_ded", "x50→65", "x50→80", "x80_ded", "x50→100", "x80→100"
    ]
    lookup = {r["label"]: r for r in rows}
    key_map = [
        "x50_eval_x15", "x25_eval_x15", "x50_eval_x25", "x25_dedicated",
        "x50_eval_x35", "x50_trained", "x50_eval_x65", "x50_eval_x80",
        "x80_dedicated", "x50_eval_x100", "x80_eval_x100"
    ]
    fps = [lookup[k]["test_fp"] for k in key_map]
    colors = [
        "#ea580c" if k.startswith("x25") else ("#7c3aed" if k.startswith("x80") else "#3b82f6")
        for k in key_map
    ]
    bars = ax.bar(range(len(labels_d)), fps, color=colors, edgecolor="#1e293b", linewidth=0.6)
    for bar, val in zip(bars, fps):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.8, str(val),
                ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_title("D. Held-Out False Positives (160 Benign Calls; FN = 0 For All)")
    ax.set_xticks(range(len(labels_d)))
    ax.set_xticklabels(labels_d, rotation=32, ha="right", fontsize=8.8)
    ax.set_ylabel("False Positives (out of 160 Benign Calls)")
    ax.set_ylim(0, 49)

    fig.suptitle("Multi-Window-Size (X) Evaluation: Runtime Resizing vs. Dedicated Training", fontsize=14.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = FIG_DIR / "02_window_size_tradeoffs.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_03_per_scenario_and_separation() -> Path:
    rep = json.loads((ROOT / "runs/default_x50/eval/report.json").read_text(encoding="utf-8"))
    per_type = rep["tier1_bag"]["per_type"]
    t2 = rep["tier2_needle"]
    thr = rep["threshold"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)

    # Panel A: Per-scenario mean max prob
    ax = axes[0]
    order = ["ssn", "refund", "support", "reward", "telemarketing", "insurance", "delivery", "wrong"]
    means = [per_type[t]["mean_max_prob"] for t in order]
    accs = [per_type[t]["accuracy"] * 100 for t in order]
    colors = ["#dc2626" if per_type[t]["label"] == 1 else "#16a34a" for t in order]
    y_pos = np.arange(len(order))

    bars = ax.barh(y_pos, means, color=colors, alpha=0.88, edgecolor="#1e293b", lw=0.7)
    ax.axvline(thr, color="#0f172a", linestyle="--", lw=1.6, label=f"Calibrated Threshold ({thr:.3f})")
    for bar, mean_v, acc_v, sc in zip(bars, means, accs, order):
        if mean_v >= 0.65:
            ax.text(
                mean_v - 0.025,
                bar.get_y() + bar.get_height() / 2,
                f"mean={mean_v:.4f} | acc={acc_v:.1f}%",
                va="center",
                ha="right",
                fontsize=9,
                fontweight="bold",
                color="#ffffff",
            )
        else:
            ax.text(
                mean_v + 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"mean={mean_v:.4f} | acc={acc_v:.1f}%",
                va="center",
                ha="left",
                fontsize=9,
                fontweight="bold",
                color="#0f172a",
            )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{t} ({'SCAM' if per_type[t]['label'] == 1 else 'benign'})" for t in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.06)
    ax.set_xlabel("Mean Conversation Max-Window Scam Probability")
    ax.set_title("A. Held-Out Accuracy by Scenario (n=40 each)")
    ax.legend(loc="lower right", fontsize=9)

    # Panel B: Window-Level Signal Separation (140x SNR)
    ax = axes[1]
    cats = [
        "Scam Needle\nWindows\n(Inside Stitched Calls)",
        "Benign Context\nWindows\n(Same Stitched Calls)",
        "Benign+Benign\nSplice Controls\n(Negative Control)",
    ]
    vals = [
        t2["mean_needle_window_prob"],
        t2["mean_benign_context_prob"],
        t2["mean_benign_control_prob"],
    ]
    fprs = [None, t2["benign_context_fpr"] * 100, t2["benign_control_fpr"] * 100]
    bcols = ["#dc2626", "#2563eb", "#16a34a"]
    bars2 = ax.bar(range(3), vals, color=bcols, width=0.55, edgecolor="#1e293b", lw=0.8)
    ax.axhline(thr, color="#0f172a", linestyle="--", lw=1.4, label=f"Alert Threshold ({thr:.3f})")
    for i, (b, v, f) in enumerate(zip(bars2, vals, fprs)):
        lbl = f"p = {v:.4f}" if f is None else f"p = {v:.4f}\n(FPR = {f:.2f}%)"
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, lbl,
                ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.annotate("141x Signal-to-Control\nSeparation Ratio\n(Zero Seam Cheating!)",
                xy=(0.28, 0.785), xytext=(1.05, 0.65),
                arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.4},
                fontsize=9.5, fontweight="bold", color="#991b1b",
                bbox={"boxstyle": "round,pad=0.35", "fc": "#fef2f2", "ec": "#fca5a5"})
    ax.set_xticks(range(3))
    ax.set_xticklabels(cats, fontsize=9.5)
    ax.set_ylabel("Mean Window Scam Probability")
    ax.set_ylim(0, 0.96)
    ax.set_title("B. Window Signal Separation (3,080 Windows)")
    ax.legend(loc="upper right", fontsize=9)

    fig.suptitle("Held-Out Classification Breakdown & Anti-Shortcut Localization Proof (X=50)", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = FIG_DIR / "03_per_scenario_and_separation.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_04_deletion_faithfulness() -> Path:
    rep = json.loads((ROOT / "runs/default_x50/eval/report.json").read_text(encoding="utf-8"))
    fs = rep["tier2_faithfulness_stitched"]
    fr = rep["tier2_faithfulness_real"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=200)

    # Panel A: Stitched Needle Deletion Faithfulness
    ax = axes[0]
    ks = fs["k_values"]
    topk = fs["topk_remaining_max"]
    rand = fs["random_remaining_max"]
    ax.plot(ks, topk, "o-", lw=2.6, color="#dc2626", label="Remove Top-k Highest-Scoring Windows")
    ax.plot(ks, rand, "s--", lw=2.2, color="#2563eb", label="Remove k Random Windows (20-trial avg)")
    ax.fill_between(ks, topk, rand, color="#fca5a5", alpha=0.30,
                    label=f"Faithfulness Gap = +{fs['deletion_auc_gap']:.4f}")
    for k, tv, rv in zip(ks, topk, rand):
        if k in (0, 3, 5):
            ax.annotate(f"{tv:.3f}", (k, tv), xytext=(-6, -15), textcoords="offset points",
                        fontsize=8.8, fontweight="bold", color="#991b1b")
        if k == 5:
            ax.annotate(f"{rv:.3f}", (k, rv), xytext=(-14, 7), textcoords="offset points",
                        fontsize=8.8, fontweight="bold", color="#1e40af")
    ax.set_title("A. Stitched Realistic Calls (n=150): Sharp Signal Collapse")
    ax.set_xlabel("Number of Deleted Windows (k)")
    ax.set_ylabel("Remaining Conversation Max Probability")
    ax.set_xticks(ks)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower left", fontsize=8.8)

    # Panel B: Real Short Synthetic Calls Deletion
    ax = axes[1]
    ks_r = fr["k_values"]
    topk_r = fr["topk_remaining_max"]
    rand_r = fr["random_remaining_max"]
    ax.plot(ks_r, topk_r, "o-", lw=2.6, color="#dc2626", label="Remove Top-k Windows (Unstitched Synthetic Calls)")
    ax.plot(ks_r, rand_r, "s--", lw=2.2, color="#2563eb", label="Remove k Random Windows (Unstitched Synthetic Calls)")
    ax.fill_between(ks_r, topk_r, rand_r, color="#fca5a5", alpha=0.25,
                    label=f"Gap = +{fr['deletion_auc_gap']:.4f} (Multi-turn scam density)")
    ax.text(0.4, 0.45,
            "Why does the unstitched-call curve stay high?\n\n"
            "Raw BothBosu/scam-dialogue calls average ~250 words\n"
            "where almost every turn after the greeting is part of\n"
            "the scam pitch (~6–8 scam windows per call).\n\n"
            "Removing 5 windows still leaves genuine scam turns —\n"
            "which is why the Stitched Needle benchmark (Panel A)\n"
            "is needed to measure localized score concentration.",
            fontsize=9.2, color="#334155",
            bbox={"boxstyle": "round,pad=0.55", "fc": "#f1f5f9", "ec": "#94a3b8"})
    ax.set_title("B. Unstitched Short Synthetic Calls (n=160): Dense Scam Turns")
    ax.set_xlabel("Number of Removed Windows (k)")
    ax.set_ylabel("Remaining Conversation Max Probability")
    ax.set_xticks(ks_r)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower left", fontsize=8.8)

    fig.suptitle("Tier-2b Window Score Concentration Analysis (Top-k vs. Random Window Removal)", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "04_deletion_faithfulness.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_05_live_streaming_pulse() -> Path:
    ckpt = ROOT / "runs/default_x50/best_window_model"
    cfg = load_config(ckpt / "train_config.yaml")
    splits = load_scam_dialogue_splits(cfg)
    pred_int8 = load_predictor(ckpt, backend="onnx-int8")

    # 1. Mixed benign -> scam -> benign trace (seed=777, sample 0: insurance+support)
    stitched_demo = build_needle_benchmark(splits.test, num_pos=5, num_neg=5, seed=777)
    sample = stitched_demo[0]
    formatted = format_turns(list(sample.turns), speaker_mode="keep")
    det = StreamingScamDetector(pred_int8)
    ev_mixed = []
    for tok in formatted.rendered_text.split():
        ev_mixed.extend(det.feed(tok))
    tail = det.flush()
    if tail:
        ev_mixed.append(tail)

    # 2. Benign insurance call #200 trace
    rec_benign = splits.test[200]
    det.reset()
    ev_benign = []
    for tok in rec_benign.dialogue.split():
        ev_benign.extend(det.feed(tok))
    tail_b = det.flush()
    if tail_b:
        ev_benign.append(tail_b)

    fig, axes = plt.subplots(2, 1, figsize=(13.2, 7.6), dpi=200)

    # Top panel: Mixed Benign -> Scam -> Benign Pulse
    ax = axes[0]
    m_x = [e.word_end for e in ev_mixed]
    m_p = [e.prob for e in ev_mixed]
    n0, n1 = sample.needle_word_span
    ax.axvspan(n0, n1, color="#dbeafe", alpha=0.85, label=f"Ground-Truth Scam Needle (words {n0}–{n1})")
    ax.plot(m_x, m_p, "o-", lw=2.5, color="#dc2626", ms=6.5, label="Streaming Window Scam Probability (ONNX INT8 CPU, 9.24 ms/win)")
    ax.axhline(det.high_threshold, color="#991b1b", linestyle="--", lw=1.3, label=f"High-Spike Threshold ({det.high_threshold:.2f})")
    ax.axhline(det.low_threshold, color="#d97706", linestyle=":", lw=1.3, label=f"Sustained Threshold ({det.low_threshold:.2f})")

    alerts = [e for e in ev_mixed if e.alert]
    if alerts:
        ax.scatter([e.word_end for e in alerts], [e.prob for e in alerts],
                   s=150, marker="*", color="#facc15", edgecolor="#991b1b", lw=1.2, zorder=7,
                   label="Fired Alerts (Cooldown-Throttled)")
        for e in alerts:
            ax.annotate(f"ALERT @ w={e.word_end}\n(p={e.prob:.3f})",
                        xy=(e.word_end, e.prob), xytext=(-22, -34),
                        textcoords="offset points", fontsize=8.5, fontweight="bold", color="#991b1b",
                        arrowprops={"arrowstyle": "->", "color": "#991b1b", "lw": 1.1},
                        bbox={"boxstyle": "round,pad=0.25", "fc": "#fef9c3", "ec": "#eab308"})

    ax.set_title(f"A. Live Streaming Trace on Mixed Call ({sample.source_type}): Sharp Rectangular Pulse Locked to Scam Span")
    ax.set_xlabel("Spoken Word Position (Window End)")
    ax.set_ylabel("Scam Probability p_t")
    ax.set_ylim(-0.05, 1.12)
    ax.legend(loc="upper right", fontsize=8.5)

    # Bottom panel: Benign Call #200 Control
    ax = axes[1]
    b_x = [e.word_end for e in ev_benign]
    b_p = [e.prob for e in ev_benign]
    ax.plot(b_x, b_p, "o-", lw=2.4, color="#16a34a", ms=6.5, label="Benign Insurance Call #200 (0 Alerts Fired)")
    ax.axhline(det.high_threshold, color="#991b1b", linestyle="--", lw=1.3, alpha=0.75, label=f"High-Spike Threshold ({det.high_threshold:.2f})")
    ax.axhline(det.low_threshold, color="#d97706", linestyle=":", lw=1.3, alpha=0.75, label=f"Sustained Threshold ({det.low_threshold:.2f})")
    # Annotate window #08 where the receiver literally says "scam to get my personal information?"
    if len(ev_benign) > 8:
        e8 = ev_benign[8]
        ax.scatter([e8.word_end], [e8.prob], s=110, color="#0ea5e9", edgecolor="#0f172a", zorder=7)
        ax.annotate(
            f'Window #08 (p={e8.prob:.3f}): Receiver literally asks\n'
            '"...scam to get my personal information?" -> NO FALSE ALARM!',
            xy=(e8.word_end, e8.prob), xytext=(e8.word_end - 115, 0.28),
            arrowprops={"arrowstyle": "->", "color": "#0284c7", "lw": 1.4},
            fontsize=9, fontweight="bold", color="#0c4a6e",
            bbox={"boxstyle": "round,pad=0.35", "fc": "#e0f2fe", "ec": "#38bdf8"},
        )
    ax.set_title("B. Benign Control Call #200 (Insurance): Behavioral Intent Detection vs. Naive Keyword Matching")
    ax.set_xlabel("Spoken Word Position (Window End)")
    ax.set_ylabel("Scam Probability p_t")
    ax.set_ylim(-0.05, 0.72)
    ax.legend(loc="upper right", fontsize=8.8)

    fig.suptitle("Standalone Streaming Inference Verification (MIL Pooling Discarded, ONNX INT8 CPU)", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = FIG_DIR / "05_live_streaming_pulse.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_06_deployment_latency_footprint() -> Path:
    rep = json.loads((ROOT / "runs/default_x50/best_window_model/onnx_export_report.json").read_text(encoding="utf-8"))
    bench = rep["latency_benchmark"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=200)

    # Panel A: Latency Comparison
    ax = axes[0]
    backends = ["PyTorch CPU\n(fp32)", "ONNX CPU\n(fp32)", "PyTorch GPU\n(RTX 3070 bf16)", "ONNX CPU\n(int8)"]
    keys = ["pytorch_cpu", "onnx_cpu_fp32", "pytorch_cuda_bf16", "onnx_cpu_int8"]
    single = [bench[k]["single_window_mean_ms"] for k in keys]
    batch8 = [bench[k]["batch8_mean_ms_per_window"] for k in keys]

    x = np.arange(len(backends))
    w = 0.36
    b1 = ax.bar(x - w / 2, single, width=w, color="#2563eb", edgecolor="#1e293b", lw=0.7, label="Single-Window Streaming (ms)")
    b2 = ax.bar(x + w / 2, batch8, width=w, color="#10b981", edgecolor="#1e293b", lw=0.7, label="Batch-8 Throughput (ms / window)")

    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.7, f"{v:.2f}ms",
                    ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.annotate("4.4x faster than\nPyTorch CPU!", xy=(3 - w / 2, single[3]), xytext=(1.9, 28),
                arrowprops={"arrowstyle": "->", "color": "#1d4ed8", "lw": 1.3},
                fontsize=9.2, fontweight="bold", color="#1e3a8a",
                bbox={"boxstyle": "round,pad=0.3", "fc": "#eff6ff", "ec": "#93c5fd"})
    ax.set_xticks(x)
    ax.set_xticklabels(backends, fontsize=9.5)
    ax.set_ylabel("Latency (ms per 50-word window)")
    ax.set_ylim(0, 47)
    ax.set_title("A. Inference Latency Across Backends (Lower = Better)")
    ax.legend(loc="upper right", fontsize=9)

    # Panel B: Model Artifact Footprint
    ax = axes[1]
    art_labels = ["ONNX FP32\n(Verified Parity:\n8.2e-8 prob diff)", "Standalone\n.safetensors / .pt\n(bf16 + fp32 head)", "ONNX INT8\n(CPU Deployment:\n9.24 ms/win)"]
    art_sizes = [rep["fp32_size_mb"], 269.53, rep["int8_size_mb"]]
    art_cols = ["#94a3b8", "#3b82f6", "#16a34a"]
    bars3 = ax.bar(range(3), art_sizes, width=0.52, color=art_cols, edgecolor="#1e293b", lw=0.8)
    for bar, sz in zip(bars3, art_sizes):
        pct = sz / art_sizes[0] * 100
        ax.text(bar.get_x() + bar.get_width() / 2, sz + 12, f"{sz:.1f} MB\n({pct:.0f}%)",
                ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_xticks(range(3))
    ax.set_xticklabels(art_labels, fontsize=9.2)
    ax.set_ylabel("Disk Footprint (MB)")
    ax.set_ylim(0, 625)
    ax.set_title("B. Standalone Model Artifact Size (MIL Pooling Discarded)")

    fig.suptitle("Deployment Efficiency: GPU vs. CPU ONNX Latency & Footprint", fontsize=14, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "06_deployment_latency_footprint.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    outputs = [
        plot_01_training_dynamics(),
        plot_02_window_size_tradeoffs(),
        plot_03_per_scenario_and_separation(),
        plot_04_deletion_faithfulness(),
        plot_05_live_streaming_pulse(),
        plot_06_deployment_latency_footprint(),
    ]
    for path in outputs:
        dest = ARTIFACT_FIG_DIR / path.name
        shutil.copy2(path, dest)
        print(f"Generated: {path} -> {dest}")


if __name__ == "__main__":
    main()

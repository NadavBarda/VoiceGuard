"""Word-level score projection, Rich CLI heatmaps, and self-contained HTML reports."""

from __future__ import annotations

import html
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from scam_mil.data.preprocessing import FormattedDialogue
from scam_mil.data.windowing import Window
from scam_mil.evaluation.metrics import DialoguePrediction


def project_window_scores_to_words(
    formatted: FormattedDialogue,
    windows: Sequence[Window],
    window_probs: Sequence[float],
    agg: Literal["max", "mean"] = "max",
) -> list[float]:
    """Project overlapping window scam probabilities onto each spoken word."""
    n_words = formatted.num_words
    if n_words == 0:
        return []
    buckets: list[list[float]] = [[] for _ in range(n_words)]
    for win, prob in zip(windows, window_probs):
        for w_idx in range(max(0, win.word_start), min(n_words, win.word_end)):
            buckets[w_idx].append(float(prob))

    result: list[float] = []
    for scores in buckets:
        if not scores:
            result.append(0.0)
        elif agg == "mean":
            result.append(sum(scores) / len(scores))
        else:
            result.append(max(scores))
    return result


def _cli_style_for_score(score: float, threshold: float) -> str:
    if score >= max(threshold, 0.75):
        return "bold white on red"
    if score >= threshold:
        return "bold red"
    if score >= threshold * 0.65:
        return "yellow"
    return "green"


def render_cli_heatmap(
    prediction: DialoguePrediction,
    threshold: float = 0.50,
    top_k_windows: int = 3,
    console: Console | None = None,
) -> None:
    """Print color-coded word-level transcript heatmap and top spiking windows in terminal."""
    out = console or Console()
    word_scores = project_window_scores_to_words(
        prediction.formatted,
        prediction.windows,
        prediction.window_probs,
        agg="max",
    )

    styled = Text()
    prev_turn = None
    for idx, (sw, score) in enumerate(zip(prediction.formatted.words, word_scores)):
        if idx > 0:
            styled.append(" ")
        if prediction.formatted.include_tags and sw.speaker is not None and sw.turn_idx != prev_turn:
            styled.append(f"{sw.speaker}: ", style="bold cyan")
        styled.append(sw.word, style=_cli_style_for_score(score, threshold))
        prev_turn = sw.turn_idx

    verdict = "SCAM" if prediction.max_prob >= threshold else "NOT SCAM"
    verdict_style = "bold red" if verdict == "SCAM" else "bold green"
    title = (
        f"Dialogue #{prediction.idx} | Type: {prediction.type} | "
        f"Truth: {'SCAM' if prediction.label == 1 else 'BENIGN'} | "
        f"Pred: [{verdict_style}]{verdict}[/{verdict_style}] (max p={prediction.max_prob:.3f})"
    )
    out.print(Panel(styled, title=title, border_style="blue"))

    ranked = sorted(
        zip(prediction.windows, prediction.window_probs),
        key=lambda pair: pair[1],
        reverse=True,
    )[:top_k_windows]
    table = Table(title="Top Spiking Windows", show_lines=True)
    table.add_column("Rank", justify="right", width=4)
    table.add_column("Words", justify="center", width=11)
    table.add_column("Prob", justify="right", width=7)
    table.add_column("Window Text")
    for rank, (win, prob) in enumerate(ranked, start=1):
        prob_style = "bold red" if prob >= threshold else "green"
        table.add_row(
            str(rank),
            f"{win.word_start}-{win.word_end}",
            f"[{prob_style}]{prob:.3f}[/{prob_style}]",
            win.text,
        )
    out.print(table)


def _html_bg_color(prob: float) -> str:
    p = max(0.0, min(1.0, prob))
    if p < 0.30:
        alpha = 0.08 + (p / 0.30) * 0.10
        return f"rgba(34, 197, 94, {alpha:.2f})"
    if p < 0.60:
        alpha = 0.22 + ((p - 0.30) / 0.30) * 0.26
        return f"rgba(245, 158, 11, {alpha:.2f})"
    alpha = 0.32 + ((p - 0.60) / 0.40) * 0.48
    return f"rgba(239, 68, 68, {alpha:.2f})"


def _svg_sparkline(probs: Sequence[float], threshold: float) -> str:
    if not probs:
        return ""
    width, height, pad = 260, 48, 4
    n = len(probs)
    points = []
    for i, p in enumerate(probs):
        x = pad + (i / max(1, n - 1)) * (width - 2 * pad)
        y = height - pad - max(0.0, min(1.0, p)) * (height - 2 * pad)
        points.append(f"{x:.1f},{y:.1f}")
    thr_y = height - pad - max(0.0, min(1.0, threshold)) * (height - 2 * pad)
    return (
        f'<svg class="spark" viewBox="0 0 {width} {height}" width="{width}" height="{height}">'
        f'<line x1="{pad}" y1="{thr_y:.1f}" x2="{width - pad}" y2="{thr_y:.1f}" '
        f'stroke="#94a3b8" stroke-dasharray="3,3" stroke-width="1"/>'
        f'<polyline fill="none" stroke="#ef4444" stroke-width="2" points="{" ".join(points)}"/>'
        f"</svg>"
    )


def _svg_faithfulness_chart(faithfulness: dict[str, Any]) -> str:
    ks = faithfulness.get("k_values", [])
    topk = faithfulness.get("topk_remaining_max", [])
    rand = faithfulness.get("random_remaining_max", [])
    if not ks or not topk:
        return "<p>No faithfulness data available.</p>"

    w, h, ml, mr, mt, mb = 480, 210, 44, 18, 16, 32
    pw, ph = w - ml - mr, h - mt - mb
    max_k = max(1, max(ks))

    def to_xy(k: int, val: float) -> tuple[float, float]:
        x = ml + (k / max_k) * pw
        y = mt + (1.0 - max(0.0, min(1.0, val))) * ph
        return x, y

    topk_pts = " ".join(f"{to_xy(k, v)[0]:.1f},{to_xy(k, v)[1]:.1f}" for k, v in zip(ks, topk))
    rand_pts = " ".join(f"{to_xy(k, v)[0]:.1f},{to_xy(k, v)[1]:.1f}" for k, v in zip(ks, rand))

    grid_lines = []
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        _, y = to_xy(0, tick)
        grid_lines.append(
            f'<line x1="{ml}" y1="{y:.1f}" x2="{w - mr}" y2="{y:.1f}" stroke="#334155" stroke-width="0.7"/>'
            f'<text x="{ml - 6}" y="{y + 4:.1f}" fill="#94a3b8" font-size="10" text-anchor="end">{tick:.2f}</text>'
        )
    x_labels = []
    for k in ks:
        x, _ = to_xy(k, 0.0)
        x_labels.append(
            f'<text x="{x:.1f}" y="{h - 10}" fill="#94a3b8" font-size="10" text-anchor="middle">k={k}</text>'
        )

    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px">'
        + "".join(grid_lines)
        + "".join(x_labels)
        + f'<polyline fill="none" stroke="#60a5fa" stroke-width="2.5" stroke-dasharray="5,4" points="{rand_pts}"/>'
        + f'<polyline fill="none" stroke="#f87171" stroke-width="2.5" points="{topk_pts}"/>'
        + f'<text x="{ml + 10}" y="{mt + 14}" fill="#f87171" font-size="11">■ Delete Top-k Windows</text>'
        + f'<text x="{ml + 160}" y="{mt + 14}" fill="#60a5fa" font-size="11">--- Delete Random Windows</text>'
        + "</svg>"
    )


def _render_dialogue_card(
    pred: DialoguePrediction,
    category: str,
    threshold: float,
) -> str:
    word_scores = project_window_scores_to_words(
        pred.formatted,
        pred.windows,
        pred.window_probs,
        agg="max",
    )
    needle = pred.needle_word_span
    spans_html: list[str] = []
    prev_turn = None
    for idx, (sw, score) in enumerate(zip(pred.formatted.words, word_scores)):
        if pred.formatted.include_tags and sw.speaker is not None and sw.turn_idx != prev_turn:
            spans_html.append(f'<span class="spk">{html.escape(sw.speaker)}:</span> ')
        in_needle = needle is not None and needle[0] <= idx < needle[1]
        cls = "w needle" if in_needle else "w"
        spans_html.append(
            f'<span class="{cls}" style="background:{_html_bg_color(score)}" '
            f'title="word #{idx} | max window p={score:.3f}">{html.escape(sw.word)}</span> '
        )
        prev_turn = sw.turn_idx

    best_idx = max(range(len(pred.window_probs)), key=lambda i: pred.window_probs[i]) if pred.window_probs else 0
    best_win = pred.windows[best_idx] if pred.windows else None
    best_prob = pred.window_probs[best_idx] if pred.window_probs else 0.0
    best_snippet = html.escape(best_win.text) if best_win else ""
    best_span_txt = f"words {best_win.word_start}-{best_win.word_end}" if best_win else ""
    needle_badge = (
        f'<span class="badge needle-b">Ground-Truth Needle: words {needle[0]}-{needle[1]}</span>'
        if needle is not None
        else ""
    )

    verdict_cls = "scam" if pred.max_prob >= threshold else "benign"
    truth_txt = "SCAM" if pred.label == 1 else "BENIGN"
    pred_txt = "SCAM" if pred.max_prob >= threshold else "BENIGN"
    spark = _svg_sparkline(pred.window_probs, threshold)

    return (
        f'<div class="card" data-cat="{category}">'
        f'<div class="card-head">'
        f'<div><strong>#{pred.idx}</strong> <span class="badge">{html.escape(pred.type)}</span> '
        f'<span class="badge">Truth: {truth_txt}</span> '
        f'<span class="badge {verdict_cls}">Pred: {pred_txt} (max={pred.max_prob:.3f})</span> '
        f"{needle_badge}</div>"
        f"<div>{spark}</div>"
        f"</div>"
        f'<div class="transcript">{"".join(spans_html)}</div>'
        f'<div class="peak"><strong>Peak Window ({best_span_txt}, p={best_prob:.3f}):</strong> {best_snippet}</div>'
        f"</div>"
    )


def generate_html_report(
    summary: dict[str, Any],
    real_predictions: Sequence[DialoguePrediction],
    stitched_predictions: Sequence[DialoguePrediction],
    output_path: str | Path,
    threshold: float = 0.50,
    max_cards_per_group: int = 12,
) -> Path:
    """Write a self-contained interactive HTML evaluation and heatmap report."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    t1 = summary.get("tier1_bag", {})
    t2n = summary.get("tier2_needle", {})
    t2f_real = summary.get("tier2_faithfulness_real", {})
    t2f_stitched = summary.get("tier2_faithfulness_stitched", {})

    def fmt(val: Any) -> str:
        if val is None or (isinstance(val, float) and (val != val)):
            return "N/A"
        if isinstance(val, float):
            return f"{val:.4f}"
        return str(val)

    per_type_rows = []
    for sc_type, stats in sorted(t1.get("per_type", {}).items()):
        per_type_rows.append(
            f"<tr><td>{html.escape(sc_type)}</td>"
            f"<td>{'Scam (1)' if stats['label'] == 1 else 'Benign (0)'}</td>"
            f"<td>{stats['count']}</td>"
            f"<td>{stats['accuracy']:.4f}</td>"
            f"<td>{stats['mean_max_prob']:.4f}</td>"
            f"<td>{stats['median_max_prob']:.4f}</td></tr>"
        )

    scam_tp = [p for p in real_predictions if p.label == 1 and p.max_prob >= threshold]
    benign_tn = [p for p in real_predictions if p.label == 0 and p.max_prob < threshold]
    errors = [p for p in real_predictions if (p.max_prob >= threshold) != (p.label == 1)]
    stitched_pos = [p for p in stitched_predictions if p.label == 1]
    stitched_neg = [p for p in stitched_predictions if p.label == 0]

    cards: list[str] = []
    for p in sorted(scam_tp, key=lambda x: x.max_prob, reverse=True)[:max_cards_per_group]:
        cards.append(_render_dialogue_card(p, "scam_tp", threshold))
    for p in sorted(benign_tn, key=lambda x: x.max_prob)[:max_cards_per_group]:
        cards.append(_render_dialogue_card(p, "benign_tn", threshold))
    for p in errors[:max_cards_per_group]:
        cards.append(_render_dialogue_card(p, "errors", threshold))
    for p in stitched_pos[:max_cards_per_group]:
        cards.append(_render_dialogue_card(p, "stitched_pos", threshold))
    for p in stitched_neg[: max(4, max_cards_per_group // 2)]:
        cards.append(_render_dialogue_card(p, "stitched_neg", threshold))

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>MIL Scam-Window Detector — Evaluation & Heatmap Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; line-height: 1.5; }}
  h1, h2, h3 {{ color: #f8fafc; margin-top: 0; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 12px; margin-bottom: 24px; }}
  .kpi {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; }}
  .kpi .lbl {{ font-size: 12px; color: #94a3b8; text-transform: uppercase; letter-spacing: .04em; }}
  .kpi .val {{ font-size: 24px; font-weight: 700; color: #38bdf8; margin-top: 4px; }}
  .row2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; margin-bottom: 24px; }}
  .panel {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #334155; text-align: left; }}
  th {{ color: #94a3b8; font-weight: 600; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }}
  .tab {{ background: #1e293b; color: #cbd5e1; border: 1px solid #475569; border-radius: 8px; padding: 7px 14px; cursor: pointer; font-size: 13px; }}
  .tab.active {{ background: #2563eb; border-color: #3b82f6; color: #fff; font-weight: 600; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; margin-bottom: 14px; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin-bottom: 10px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; background: #334155; color: #e2e8f0; margin-right: 4px; }}
  .badge.scam {{ background: #991b1b; color: #fecaca; }}
  .badge.benign {{ background: #166534; color: #bbf7d0; }}
  .badge.needle-b {{ background: #1d4ed8; color: #dbeafe; }}
  .transcript {{ background: #0b1220; border-radius: 8px; padding: 12px; font-size: 14px; line-height: 1.85; }}
  .spk {{ color: #38bdf8; font-weight: 700; }}
  .w {{ padding: 1px 3px; border-radius: 4px; display: inline-block; }}
  .w.needle {{ border-bottom: 2.5px solid #38bdf8; }}
  .peak {{ margin-top: 10px; font-size: 13px; color: #cbd5e1; background: #0f172a; padding: 8px 10px; border-left: 3px solid #ef4444; border-radius: 4px; }}
  .legend {{ font-size: 12px; color: #94a3b8; margin-bottom: 12px; }}
</style>
</head>
<body>
<h1>MIL Scam-Window Detector — 3-Tier Evaluation Report</h1>
<p class="legend">
  Threshold = <strong>{threshold:.4f}</strong> |
  Colors: <span class="w" style="background:rgba(34,197,94,0.16)">Benign (&lt;0.30)</span>
  <span class="w" style="background:rgba(245,158,11,0.38)">Borderline (0.30–0.60)</span>
  <span class="w" style="background:rgba(239,68,68,0.65)">Scam Signal (&gt;0.60)</span>
  | <span class="w needle">Blue underline</span> = ground-truth stitched scam needle span.
</p>

<div class="grid">
  <div class="kpi"><div class="lbl">Test Bag ROC-AUC</div><div class="val">{fmt(t1.get("roc_auc"))}</div></div>
  <div class="kpi"><div class="lbl">Test Bag PR-AUC</div><div class="val">{fmt(t1.get("pr_auc"))}</div></div>
  <div class="kpi"><div class="lbl">Test Bag F1</div><div class="val">{fmt(t1.get("f1"))}</div></div>
  <div class="kpi"><div class="lbl">Needle Window ROC-AUC</div><div class="val">{fmt(t2n.get("window_roc_auc"))}</div></div>
  <div class="kpi"><div class="lbl">Needle Top-1 Hit Rate</div><div class="val">{fmt(t2n.get("top1_hit_rate"))}</div></div>
  <div class="kpi"><div class="lbl">Benign Control FPR</div><div class="val">{fmt(t2n.get("benign_control_fpr"))}</div></div>
  <div class="kpi"><div class="lbl">Deletion Gap (Stitched)</div><div class="val">{fmt(t2f_stitched.get("deletion_auc_gap"))}</div></div>
  <div class="kpi"><div class="lbl">Deletion Gap (Real)</div><div class="val">{fmt(t2f_real.get("deletion_auc_gap"))}</div></div>
</div>

<div class="row2">
  <div class="panel">
    <h3>Tier 1 — Per-Scenario Test Breakdown</h3>
    <table>
      <thead><tr><th>Type</th><th>Class</th><th>Count</th><th>Accuracy</th><th>Mean Max p</th><th>Median Max p</th></tr></thead>
      <tbody>{"".join(per_type_rows)}</tbody>
    </table>
  </div>
  <div class="panel">
    <h3>Tier 2b — Deletion Faithfulness (Stitched Calls)</h3>
    {_svg_faithfulness_chart(t2f_stitched)}
    <p class="legend">Removing top-k highest-scoring windows should drop remaining bag score sharply faster than removing k random windows.</p>
  </div>
</div>

<h2>Tier 3 — Word-Level Scam Heatmaps</h2>
<div class="tabs">
  <button class="tab active" onclick="filterCards('stitched_pos', this)">Stitched Needles ({len(stitched_pos)})</button>
  <button class="tab" onclick="filterCards('scam_tp', this)">Test Scam TP ({len(scam_tp)})</button>
  <button class="tab" onclick="filterCards('benign_tn', this)">Test Benign TN ({len(benign_tn)})</button>
  <button class="tab" onclick="filterCards('errors', this)">Test Errors ({len(errors)})</button>
  <button class="tab" onclick="filterCards('stitched_neg', this)">Benign+Benign Controls ({len(stitched_neg)})</button>
  <button class="tab" onclick="filterCards('all', this)">All</button>
</div>

<div id="cards">{"".join(cards)}</div>

<script>
function filterCards(cat, btn) {{
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  document.querySelectorAll('.card').forEach(el => {{
    el.style.display = (cat === 'all' || el.dataset.cat === cat) ? 'block' : 'none';
  }});
}}
filterCards('stitched_pos', document.querySelector('.tab.active'));
</script>
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")

    # Also write machine-readable summary alongside report.
    summary_path = out.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out

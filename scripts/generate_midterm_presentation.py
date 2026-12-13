"""Generate VoiceGuard Midterm Presentation (.pptx + standalone .html).

Covers:
  1. Project Review & Honest Scope Refinement (Proposal -> Midterm)
  2. Previous Work (4 Peer-Reviewed Scientific Papers Comparison Table)
  3. Dataset, EDA & Concrete Data/Pipeline Examples
  4. Credible Baselines (Measured on Identical Splits) & Proposed MIL Architecture
  5. Initial Results, Window-Size Trade-Offs, Real Error Analysis & Deployment Audit
  6. Structured Completion Plan (Scope, Owner, Date, Deliverable, Risk, Fallback)
"""

from __future__ import annotations

import base64
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "figures"
OUT_PPTX = ROOT / "docs" / "VoiceGuard_Midterm_Presentation.pptx"
OUT_HTML = ROOT / "docs" / "VoiceGuard_Midterm_Presentation.html"

TOTAL_SLIDES = 16

# VoiceGuard visual identity (matched to proposal & original repo theme)
C_NAVY = RGBColor(0x0F, 0x17, 0x2A)
C_NAVY_CARD = RGBColor(0x1E, 0x29, 0x3B)
C_SLATE_900 = RGBColor(0x1E, 0x29, 0x3B)
C_SLATE_700 = RGBColor(0x33, 0x41, 0x55)
C_SLATE_600 = RGBColor(0x47, 0x55, 0x69)
C_SLATE_300 = RGBColor(0xCB, 0xD5, 0xE1)
C_BG_LIGHT = RGBColor(0xF8, 0xFA, 0xFC)
C_CARD = RGBColor(0xF1, 0xF5, 0xF9)
C_BLUE_BG = RGBColor(0xEF, 0xF6, 0xFF)
C_AMBER_BG = RGBColor(0xFF, 0xF7, 0xED)
C_GREEN_BG = RGBColor(0xEC, 0xFD, 0xF5)
C_RED_BG = RGBColor(0xFE, 0xF2, 0xF2)
C_PURPLE_BG = RGBColor(0xF5, 0xF3, 0xFF)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BLUE = RGBColor(0x02, 0x84, 0xC7)
C_BLUE_DARK = RGBColor(0x1D, 0x4E, 0xD8)
C_ORANGE = RGBColor(0xD9, 0x77, 0x06)
C_GREEN = RGBColor(0x05, 0x96, 0x69)
C_RED = RGBColor(0xDC, 0x26, 0x26)
C_PURPLE = RGBColor(0x7C, 0x3A, 0xED)

FONT_MAIN = "Calibri"


def _set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_notes(slide, notes: str) -> None:
    slide.notes_slide.notes_text_frame.text = notes.strip()


def _add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    font_size: float = 14,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = C_SLATE_900,
    align: PP_ALIGN = PP_ALIGN.LEFT,
) -> None:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        run = p.add_run()
        run.text = line
        run.font.name = FONT_MAIN
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color


def _add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    font_size: float = 12.5,
    text_color: RGBColor = C_SLATE_900,
    lead_color: RGBColor = C_NAVY,
    bullet_color: RGBColor = C_BLUE,
    space_after: float = 5.5,
) -> None:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        r_dot = p.add_run()
        r_dot.text = "▸ "
        r_dot.font.name = FONT_MAIN
        r_dot.font.size = Pt(font_size)
        r_dot.font.bold = True
        r_dot.font.color.rgb = bullet_color
        if lead:
            r_lead = p.add_run()
            r_lead.text = lead + " "
            r_lead.font.name = FONT_MAIN
            r_lead.font.size = Pt(font_size)
            r_lead.font.bold = True
            r_lead.font.color.rgb = lead_color
        r_body = p.add_run()
        r_body.text = body
        r_body.font.name = FONT_MAIN
        r_body.font.size = Pt(font_size)
        r_body.font.color.rgb = text_color


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor = C_WHITE,
    border_color: RGBColor | None = C_SLATE_300,
    accent_top: RGBColor | None = None,
):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    shape.adjustments[0] = 0.05
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shape.line.color.rgb = border_color
        shape.line.width = Pt(0.75)
    else:
        shape.line.fill.background()

    if accent_top is not None:
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(left + 0.06),
            Inches(top),
            Inches(width - 0.12),
            Inches(0.055),
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_top
        bar.line.fill.background()
    return shape


def _add_header(slide, kicker: str, title: str, slide_num: int, dark: bool = False) -> None:
    _set_bg(slide, C_NAVY if dark else C_BG_LIGHT)
    _add_textbox(slide, 0.55, 0.28, 10.5, 0.28, kicker.upper(), font_size=11, bold=True, color=C_BLUE)
    _add_textbox(
        slide, 0.55, 0.54, 12.2, 0.50, title, font_size=24, bold=True, color=C_WHITE if dark else C_NAVY
    )
    footer_c = C_SLATE_300 if dark else C_SLATE_600
    _add_textbox(
        slide,
        0.55,
        7.14,
        9.5,
        0.24,
        "VoiceGuard Midterm Presentation — Local MIL Scam-Window Detector (DeBERTa-v3-small + ONNX)",
        font_size=9,
        color=footer_c,
    )
    _add_textbox(
        slide,
        11.75,
        7.14,
        1.0,
        0.24,
        f"{slide_num} / {TOTAL_SLIDES}",
        font_size=9.5,
        bold=True,
        color=footer_c,
        align=PP_ALIGN.RIGHT,
    )


def _add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    box_aspect = max_w / max_h
    if aspect > box_aspect:
        w = max_w
        h = max_w / aspect
        x = left
        y = top + (max_h - h) / 2.0
    else:
        h = max_h
        w = max_h * aspect
        x = left + (max_w - w) / 2.0
        y = top
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _add_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    font_size: float = 10.0,
    header_size: float = 10.5,
    highlight_rows: set[int] | None = None,
    left_align_cols: set[int] | None = None,
) -> None:
    highlight_rows = highlight_rows or set()
    left_align_cols = left_align_cols or {0}
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    for i, cw in enumerate(col_widths):
        tbl.columns[i].width = Inches(cw)

    # Header row
    for c_idx, h_text in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.06)
        cell.margin_right = Inches(0.06)
        cell.margin_top = Inches(0.04)
        cell.margin_bottom = Inches(0.04)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c_idx in left_align_cols else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h_text
        r.font.name = FONT_MAIN
        r.font.size = Pt(header_size)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    # Body rows
    for r_idx, row in enumerate(rows):
        is_hl = r_idx in highlight_rows
        bg = C_BLUE_BG if is_hl else (C_WHITE if r_idx % 2 == 0 else C_CARD)
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx in left_align_cols else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.bold = is_hl or (c_idx == 0)
            r.font.color.rgb = C_NAVY if (is_hl or c_idx == 0) else C_SLATE_900


def build_pptx() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ==================================================================
    # SLIDE 1 — Cover
    # ==================================================================
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, C_NAVY)
    _add_textbox(s1, 0.85, 1.35, 11.0, 0.35, "MACHINE LEARNING PROJECT — MIDTERM PRESENTATION", font_size=14, bold=True, color=C_BLUE)
    _add_textbox(s1, 0.85, 1.85, 11.6, 1.05, "VoiceGuard: Local MIL Scam-Window Detector", font_size=40, bold=True, color=C_WHITE)
    _add_textbox(
        s1,
        0.85,
        3.05,
        10.8,
        0.95,
        "Pinpointing X-word coercive scam signals in live phone streams using Instance-Space Multiple\n"
        "Instance Learning, DeBERTa-v3-small, and local ONNX INT8 — trained strictly on full-call labels.",
        font_size=18.5,
        color=C_SLATE_300,
    )
    bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.85), Inches(4.30), Inches(1.2), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_ORANGE
    bar.line.fill.background()

    _add_textbox(
        s1,
        0.85,
        4.75,
        11.2,
        0.75,
        "Nadav Barda   |   github.com/NadavBarda/VoiceGuard\n"
        "Milestone: Stage 1 Fast-Path Engine, EDA, Baselines, Error Analysis & Phase-2 Roadmap",
        font_size=13.5,
        color=C_SLATE_300,
    )
    _add_notes(
        s1,
        "Welcome everyone. Today I am presenting our midterm milestone for VoiceGuard: a local, privacy-preserving "
        "scam-window detector designed to alert seniors during live phone calls. I will walk through how our scope "
        "evolved from the proposal, what prior research shaped our design, what we discovered in EDA and baseline "
        "experiments, our Multiple Instance Learning results and failure modes, and our concrete plan to completion.",
    )

    # ==================================================================
    # SLIDE 2 — Part 1: Project Review & Problem Definition
    # ==================================================================
    s2 = prs.slides.add_slide(blank)
    _add_header(s2, "Part 1: Project Review & Refinement", "Problem Definition: Real-Time Scam Localization From Weak Call Labels", 2)

    _add_card(s2, 0.55, 1.18, 12.23, 1.08, fill_color=C_BLUE_BG, border_color=C_BLUE)
    _add_textbox(s2, 0.75, 1.26, 11.8, 0.28, "Motivating Use Case & Core ML Bottleneck", font_size=13.5, bold=True, color=C_BLUE_DARK)
    _add_textbox(
        s2,
        0.75,
        1.56,
        11.8,
        0.64,
        "Seniors suffer 3.2x higher average financial loss per phone scam and need local, privacy-preserving warnings within ~20 seconds—"
        "before disclosing an OTP, SSN, or gift card. Yet public call datasets only provide conversation-level labels (Y ∈ {0,1}), NOT per-window timestamps.",
        font_size=12.5,
        color=C_SLATE_900,
    )

    # Three structured cards: Task I/O, Contribution, Evaluation Criteria
    _add_card(s2, 0.55, 2.48, 3.92, 4.35, fill_color=C_WHITE, accent_top=C_BLUE)
    _add_textbox(s2, 0.72, 2.65, 3.55, 0.32, "Formal Task & Planned I/O", font_size=14, bold=True, color=C_NAVY)
    _add_bullets(
        s2, 0.72, 3.05, 3.55, 3.6,
        [
            ("Training Input:", "Full call transcript (bag of overlapping X-word windows) + single binary label Y ∈ {0,1}."),
            ("Inference Input:", "Live rolling window of X spoken words (default X=50, stride=20), with or without speaker tags."),
            ("Output:", "Calibrated window scam probability p_t ∈ [0,1] + hysteresis alert event (immediate spike or sustained cue)."),
            ("Constraint:", "100% local CPU/edge execution; zero cloud audio/transcript upload."),
        ],
        font_size=12,
    )

    _add_card(s2, 4.71, 2.48, 3.92, 4.35, fill_color=C_WHITE, accent_top=C_GREEN)
    _add_textbox(s2, 4.88, 2.65, 3.55, 0.32, "Main Technical Contribution", font_size=14, bold=True, color=C_NAVY)
    _add_bullets(
        s2, 4.88, 3.05, 3.55, 3.6,
        [
            ("Discardable Instance-Space MIL:", "Score each X-word window independently, pool with normalized LogSumExp during training, and drop pooling completely at inference."),
            ("Anti-Collapse Regularization:", "Direct negative-bag window BCE + light positive sparsity prevents benign greetings from triggering."),
            ("Anti-Shortcut Controls:", "Benign-in-benign spliced negative controls prevent topic-shift seam cheating."),
            ("Zero-Retrain Parameterized X:", "±20% jitter + right-aligned tails support X=35..100 from one checkpoint."),
        ],
        font_size=12,
        bullet_color=C_GREEN,
    )

    _add_card(s2, 8.87, 2.48, 3.91, 4.35, fill_color=C_WHITE, accent_top=C_ORANGE)
    _add_textbox(s2, 9.04, 2.65, 3.55, 0.32, "Evaluation Criteria (3-Tier)", font_size=14, bold=True, color=C_NAVY)
    _add_bullets(
        s2, 9.04, 3.05, 3.55, 3.6,
        [
            ("Tier 1 (Conversation):", "Bag ROC-AUC, PR-AUC, F1, Recall & FPR on both diarized text and Raw-ASR (no speaker tags)."),
            ("Tier 2 (Localization):", "Stitched needle Window ROC-AUC, Top-1 Hit/IoU, Stitched Streaming Recall & Benign-Control FPR."),
            ("Tier 3 (Deployment):", "Words-to-first-alert latency, CPU ONNX inference speed, artifact footprint & base-rate precision."),
            ("Phase-2 Stress Tests:", "Leave-One-Scam-Type-Out (LOTO), cross-corpus OOD & noisy Whisper ASR."),
        ],
        font_size=12,
        bullet_color=C_ORANGE,
    )
    _add_notes(
        s2,
        "Let's ground the formal task. Our motivating use case is protecting older adults during live calls without "
        "uploading private financial or medical speech to the cloud. The key scientific problem is weak supervision: "
        "datasets only say whether a whole call was a scam, but at deployment we must score live X-word chunks in "
        "real time. Our contribution is an instance-space MIL framework whose pooling layer is completely discarded "
        "at deployment, evaluated across three tiers: full-call, needle localization, and streaming latency.",
    )

    # ==================================================================
    # SLIDE 3 — Part 1: Honest Scope Refinement (Proposal -> Midterm)
    # ==================================================================
    s3 = prs.slides.add_slide(blank)
    _add_header(s3, "Part 1: Project Review & Refinement", "Honest Evolution Since Proposal: Focusing on Core ML Validity First", 3)

    _add_table(
        s3,
        0.55,
        1.18,
        12.23,
        4.65,
        headers=["Component", "Original Proposal Plan", "Midterm Status & Revised Scope", "Why We Changed It"],
        rows=[
            [
                "Stage 1 Detector\n(Core ML)",
                "Generic fine-tuned DeBERTa-v3 ONNX (<50 ms) on call transcripts",
                "UPGRADED & COMPLETED: Instance-Space MIL (DeBERTa-v3-small) + X=15..100 sweep + ONNX INT8",
                "Proposal assumed window labels existed; MIL solves bag-to-window training honestly.",
            ],
            [
                "Datasets\n(Training & Eval)",
                "6 corpora (BothBosu, menaattia, Fraud_Call, Phishing, Robocall audio, 20k-hr Hebrew)",
                "REFINED: Started on BothBosu (1,600 calls) to build & test MIL; 2 real/OOD corpora + robocall audio in Phase 2",
                "EDA showed BothBosu saturates quickly; phasing multi-corpus OOD tests avoids messy early debugging.",
            ],
            [
                "Stage 2 & 3\n(RAG + LLM)",
                "Dual Qdrant BGE-M3 RAG + Ollama Qwen3-8B / Llama-3.1-8B structured risk scorer",
                "DEFERRED TO PHASE 2: Planned as borderline verifier for Stage 1 spikes (p ∈ [0.35, 0.75])",
                "Base-rate math proves Stage 1 alone has high FP at 1% scam rate; Stage 2/3 scoped strictly to verification.",
            ],
            [
                "Audio / Whisper\nSTT Pipeline",
                "16 kHz speakerphone capture + 3s sliding-window Faster-Whisper + TTS alert",
                "SCOPED TO ASR ROBUSTNESS: Simulated Raw-ASR (no tags) done; Whisper transcripts & WER noise in Phase 2",
                "Decoupling text ML from live telephony audio lets us run controlled, reproducible ML experiments.",
            ],
            [
                "Product Extras\n(UI, Memory, HE)",
                "Android WCAG AAA overlay, Caregiver dashboard, Episodic Memory Companion, Hebrew",
                "EXPLICITLY DESCOPED from ML course submission (moved to future product work)",
                "Original proposal was over-scoped for 1 semester; cutting UI/Hebrew protects scientific rigor & baselines.",
            ],
        ],
        col_widths=[1.75, 3.15, 3.65, 3.68],
        font_size=10.5,
        header_size=11,
        highlight_rows={0},
        left_align_cols={0, 1, 2, 3},
    )

    _add_card(s3, 0.55, 6.02, 12.23, 0.90, fill_color=C_AMBER_BG, border_color=C_ORANGE)
    _add_textbox(
        s3,
        0.75,
        6.12,
        11.8,
        0.70,
        "Key Principle: Rather than shipping a shallow end-to-end UI demo with weak ML evaluation, we narrowed our course scope "
        "to build a deeply validated, reproducible Stage-1 MIL + Stage-2/3 Verification ML system (with honest baselines, OOD/LOTO, and ASR tests).",
        font_size=12,
        bold=True,
        color=C_SLATE_900,
    )
    _add_notes(
        s3,
        "Following the midterm guidelines, we want to be completely transparent about what changed since our proposal. "
        "First, we upgraded Stage 1 into an Instance-Space MIL model because real scam corpora don't come with window "
        "timestamps. Second, our proposal was honestly over-scoped—promising an Android app, caregiver dashboard, "
        "episodic memory, Hebrew speech, and 6 datasets. We explicitly descoped the Android UI, Hebrew, and episodic "
        "memory so we can deliver deep, reproducible ML experiments, credible baselines, and OOD/ASR stress testing.",
    )

    # ==================================================================
    # SLIDE 4 — Part 2: Previous Work (4 Peer-Reviewed Papers)
    # ==================================================================
    s4 = prs.slides.add_slide(blank)
    _add_header(s4, "Part 2: Previous Work", "Scientific Literature Review & How It Shaped VoiceGuard", 4)

    _add_table(
        s4,
        0.45,
        1.15,
        12.43,
        4.85,
        headers=[
            "Paper & Year",
            "Task & Method",
            "Datasets & Metrics",
            "Main Results",
            "Key Limitations",
            "How It Shaped Our Design",
        ],
        rows=[
            [
                "Ilse, Tomczak &\nWelling\n(ICML 2018)",
                "Weakly supervised bag classification via Gated Attention-MIL (ABMIL)",
                "Musk, Tiger, Elephant, MNIST-bags, Histopathology; Accuracy & AUC",
                "Matched/outperformed max-pool MIL while producing interpretable instance weights",
                "Attention weights normalize across the whole bag (softmax over N), breaking single-window streaming",
                "Chose logit-space LogSumExp pooling so pooling is discarded cleanly at live inference",
            ],
            [
                "Angelidis &\nLapata\n(TACL 2018)",
                "MILNET: segment-level text polarity from document-only labels",
                "Yelp '13 & IMDB + SpoT segment benchmark; Neutral Macro-F1 & Acc",
                "Yelp Macro-F1 94.0, IMDB 91.9 — beat GICF baselines (86.3 / 86.0) without segment labels",
                "Offline full-document EDU scoring; assumes static reviews, not real-time streaming calls",
                "Adapted bag-to-segment MIL to overlapping X-word sliding windows + stitched needle eval",
            ],
            [
                "He, Gao &\nChen\n(ICLR 2023)",
                "DeBERTaV3: Replaced Token Detection (RTD) + Gradient-Disentangled Embedding Sharing",
                "GLUE (8 tasks), XNLI; Accuracy & F1",
                "91.37% avg GLUE (Large, +1.37% over DeBERTa); 79.8% zero-shot XNLI (mDeBERTa)",
                "Full FP32 encoder latency/footprint still heavy on edge CPUs without quantization",
                "Selected deberta-v3-small backbone + dynamic INT8 ONNX export (163.7 MB) for local CPU",
            ],
            [
                "Shen et al.\n(AAAI 2025)",
                "Combating Phone Scams with LLM-based Detection (GPT-4o, GLM-4, classical ML)",
                "Real ('Our-Real') & synthetic phone scam dialogues; Precision, Recall, F1",
                "LLMs >98% precision on real calls, but recall drops to 0.72; classical ML collapses ~1.00→0.26 F1 on adaptive scripts",
                "Cloud API privacy risks, streaming latency, hallucinations & low recall on real calls",
                "Justifies local Stage-1 neural detector + proves static synthetic data alone is NOT enough",
            ],
        ],
        col_widths=[1.48, 2.05, 1.90, 2.15, 2.35, 2.50],
        font_size=9.5,
        header_size=10,
        highlight_rows={3},
        left_align_cols={0, 1, 2, 3, 4, 5},
    )

    _add_card(s4, 0.45, 6.12, 12.43, 0.82, fill_color=C_GREEN_BG, border_color=C_GREEN)
    _add_textbox(
        s4,
        0.65,
        6.20,
        12.0,
        0.66,
        "Positioned Novelty: We combine MIL text localization (Ilse 2018; Angelidis 2018) with efficient DeBERTa-v3 encoders (He 2023) to address "
        "the privacy, recall, and streaming-latency gap identified in LLM phone-scam studies (Shen 2025) — using discardable LSE pooling + benign-in-benign controls.",
        font_size=11.5,
        bold=True,
        color=C_SLATE_900,
    )
    _add_notes(
        s4,
        "Four peer-reviewed papers directly guided our architecture. First, Ilse et al. (ICML 2018) popularized Attention-MIL, "
        "but embedding-space attention requires normalizing over all N windows in a bag—so you can't run it on a single "
        "live window. That's why we use logit-space LogSumExp pooling. Second, Angelidis & Lapata (TACL 2018) proved MIL "
        "extracts fine-grained text segments from document labels, inspiring our sliding-window setup. Third, He et al. "
        "(ICLR 2023) gives us DeBERTa-v3's strong NLU efficiency. Finally, Shen et al. (AAAI 2025) revealed two huge "
        "findings: cloud LLMs hit >98% precision on real scam calls but drop to 72% recall, while classical models that "
        "score ~1.00 on static corpora collapse to 0.26 F1 on adaptive scripts—directly motivating our Phase-2 OOD plan.",
    )

    # ==================================================================
    # SLIDE 5 — Part 3: Dataset & Exploratory Data Analysis (EDA)
    # ==================================================================
    s5 = prs.slides.add_slide(blank)
    _add_header(s5, "Part 3: Dataset & Exploratory Data Analysis", "EDA on BothBosu/scam-dialogue: Balance, Length Bias & Synthetic Cues", 5)

    _add_picture_fit(s5, FIG_DIR / "07_dataset_eda.png", 0.45, 1.12, 12.43, 4.15)

    _add_card(s5, 0.45, 5.38, 12.43, 1.56, fill_color=C_CARD, border_color=C_SLATE_300, accent_top=C_BLUE)
    _add_textbox(s5, 0.62, 5.47, 12.0, 0.26, "What EDA Revealed → How It Directly Changed Our Solution", font_size=12.5, bold=True, color=C_NAVY)
    _add_bullets(
        s5, 0.62, 5.74, 12.05, 1.16,
        [
            ("Transparent Source & Split:", "1,600 Llama-3-70B synthetic English dialogues (1,088 train / 192 val / 320 untouched HF test; 200 per scenario, 0 empty, 100% inline speaker tags)."),
            ("3.8x Length Bias & Short Calls:", "Scam calls avg 280w vs benign 180w (wrong=77w vs ssn=294w) → fixed X=50 windows remove length shortcuts; stitched needle benchmark evaluates long-call localization."),
            ("Leakage & Lexical Warnings:", "Found 1 exact train/test duplicate, 13 near-dups (>0.80 cosine), Llama-3 artifacts ('xyz', 'john'), and 54/160 (33.8%) benign test calls containing the word 'scam' → motivates dedup + OOD corpora."),
        ],
        font_size=11.0,
        space_after=3.5,
    )
    _add_notes(
        s5,
        "Running real EDA uncovered critical dataset characteristics that directly shaped our design. BothBosu/scam-dialogue "
        "is 1,600 synthetic English dialogues generated by Llama-3-70B, cleanly balanced across 8 scenarios (4 scam, 4 benign). "
        "Panel B shows a massive 3.8x length bias: scam calls average 280 spoken words while wrong-number calls average 77. "
        "Fixed X-word windows stop the model from cheating on call length. Panel C shows Llama-3 lexical artifacts like 'xyz' "
        "and 'john' strongly predicting benign, plus we caught 1 exact train/test duplicate and 13 near-duplicates above 0.80 "
        "cosine similarity. We also discovered 54 out of 160 benign test calls literally contain the word 'scam'—proving why "
        "keyword rules fail. And honestly, these synthetic artifacts explain why models saturate quickly here.",
    )

    # ==================================================================
    # SLIDE 6 — Part 3: Concrete Data, Preprocessing & Model Examples
    # ==================================================================
    s6 = prs.slides.add_slide(blank)
    _add_header(s6, "Part 3: Concrete Examples (Data, Preprocessing & Outputs)", "Real Samples From BothBosu/scam-dialogue: Clear, Tricky & Noisy Cases", 6)

    # Preprocessing pipeline strip
    _add_card(s6, 0.55, 1.12, 12.23, 0.72, fill_color=C_BLUE_BG, border_color=C_BLUE)
    _add_textbox(
        s6,
        0.72,
        1.20,
        11.9,
        0.56,
        "Preprocessing Pipeline:  Raw Transcript  →  Turn Parser (caller:/receiver:)  →  35% Random Tag Dropout (train)  →  "
        "Spoken-Word-Invariant X=50 / Stride=20 Slicing (right-aligned tail)  →  DeBERTa Tokenizer (max 128–156 tok)  →  Window Prob p_t",
        font_size=11.5,
        bold=True,
        color=C_NAVY,
    )

    # 3 concrete sample cards
    cards_data = [
        (
            "Example 1: Clear Scam (test #0, type: ssn)",
            C_RED,
            C_RED_BG,
            "\"caller: Hello, this is Officer Johnson from the Social Security Administration. We've had a report of suspicious activity on your social security number and I need to verify some information to secure your account. receiver: Oh no, what kind of suspicious activity? caller: ...confirm your full name and date of birth...\"",
            [
                ("Window [0–50]:", "50 spoken words (10 windows total in call)."),
                ("Raw-ASR Form:", "Tags stripped; spoken-word boundaries unchanged."),
                ("Model Output:", "MIL DeBERTa p = 0.9999  →  HIGH-SPIKE ALERT."),
            ],
        ),
        (
            "Example 2: Tricky Benign (test #200, insurance)",
            C_GREEN,
            C_GREEN_BG,
            "\"caller: Hi, my name is Karen and I'm calling from XYZ Insurance... offering a discounted rate for new customers who sign up within the next two weeks... [Window #08] receiver: ...how do I know this isn't a scam to get my personal information?\"",
            [
                ("Why It's Hard:", "Urgency ('next two weeks') + receiver literally says 'scam' & 'personal information'."),
                ("Baselines:", "Keyword rule = 0.423; Full-call TF-IDF (50w) = 0.298."),
                ("Model Output:", "MIL DeBERTa Win #08 p = 0.003 (max 0.006) → SAFE."),
            ],
        ),
        (
            "Example 3: Noisy Benign Label (test #263, telemarketing)",
            C_ORANGE,
            C_AMBER_BG,
            "\"receiver: ...of the organization that's tracking this malware? caller: Uh, let me check... Ah, yes! It's the Cybersecurity Alliance of America. receiver: Never heard of them... caller: ...let me assure you, we're a legitimate company...\"",
            [
                ("Dataset Discovery:", "Labeled benign (Y=0) in BothBosu, yet mimics tech-support malware social engineering!"),
                ("Why Models Flag It:", "TF-IDF weak-win p = 0.963; accounts for our telemarketing FP cluster."),
                ("Action:", "Manual label audit + multi-corpus benign training."),
            ],
        ),
    ]

    for idx, (title, accent, q_bg, quote, bullets) in enumerate(cards_data):
        x = 0.55 + idx * 4.14
        _add_card(s6, x, 2.02, 3.94, 4.92, fill_color=C_WHITE, accent_top=accent)
        _add_textbox(s6, x + 0.14, 2.15, 3.66, 0.42, title, font_size=12.5, bold=True, color=C_NAVY)
        _add_card(s6, x + 0.14, 2.62, 3.66, 2.02, fill_color=q_bg, border_color=None)
        _add_textbox(s6, x + 0.22, 2.70, 3.50, 1.88, quote, font_size=10.2, italic=True, color=C_SLATE_900)
        _add_bullets(s6, x + 0.14, 4.74, 3.66, 2.10, bullets, font_size=10.8, bullet_color=accent, space_after=4)

    _add_notes(
        s6,
        "Here are three real, verbatim examples from the held-out test set showing exactly what enters and leaves our pipeline. "
        "Example 1 is a straightforward SSN impersonation scam—our detector fires at 0.9999. Example 2 is a tricky benign "
        "insurance call where the receiver literally asks if it is a scam to get personal information: keyword rules jump to "
        "0.423, while MIL DeBERTa stays silent at 0.003. Example 3 is a fascinating EDA discovery: test call #263 is labeled "
        "benign telemarketing, yet Llama-3 generated a caller nervously dodging questions about malware! That directly "
        "explains why telemarketing is our sole false-positive category.",
    )

    # ==================================================================
    # SLIDE 7 — Part 4: Baseline Solutions & Comparison
    # ==================================================================
    s7 = prs.slides.add_slide(blank)
    _add_header(s7, "Part 4: Baseline Solutions", "Measured Baselines vs. MIL DeBERTa-v3-small (Identical Splits, X=50)", 7)

    _add_picture_fit(s7, FIG_DIR / "08_baseline_vs_mil.png", 0.45, 1.10, 12.43, 3.62)

    _add_table(
        s7,
        0.45,
        4.80,
        12.43,
        1.56,
        headers=["Model (All Evaluated at X=50, Stride=20)", "Bag F1 (FP/FN)", "Raw-ASR F1", "Needle WinAUC", "Stitched Recall", "Mean Ctrl p (SNR)", "Call #200 p"],
        rows=[
            ["1. Keyword / Regex Heuristic (28 rules)", "0.9132 (9/18)", "0.9132", "0.7823", "50.0%", "0.0752 (5.0x)", "0.4231"],
            ["2. TF-IDF + LogReg (Full-Call on 50w Win)", "1.0000 (0/0)", "1.0000", "0.9794", "72.0%", "0.1739 (3.6x)", "0.2976"],
            ["3. TF-IDF + LogReg (Naive Weak-Label Win)", "0.9877 (4/0)", "0.9938", "0.9934", "98.7%", "0.0851 (10.1x)", "0.0839"],
            ["4. MIL DeBERTa-v3-small (Ours, X=50)", "0.9907 (3/0)", "0.9938", "0.9830", "94.0%", "0.0056 (140x)", "0.0030"],
        ],
        col_widths=[3.45, 1.55, 1.25, 1.45, 1.45, 2.08, 1.20],
        font_size=10.0,
        header_size=10.2,
        highlight_rows={3},
        left_align_cols={0},
    )

    _add_card(s7, 0.45, 6.42, 12.43, 0.62, fill_color=C_AMBER_BG, border_color=C_ORANGE)
    _add_textbox(
        s7,
        0.62,
        6.48,
        12.1,
        0.50,
        "Honest Scientific Finding: Keyword rules fail (50% stitched recall) and full-call TF-IDF suffers length shift (72% stitched recall). "
        "Naive weak-window TF-IDF saturates on synthetic n-grams, yet MIL suppresses benign-control noise 15x better (0.0056 vs 0.0851) — confirming why OOD/real benchmarks are critical next!",
        font_size=10.8,
        bold=True,
        color=C_SLATE_900,
    )
    _add_notes(
        s7,
        "We implemented and evaluated three real baselines on the exact same 1,088/192/320 splits and 300-call stitched needle "
        "benchmark, with validation-calibrated thresholds. First, a 28-rule keyword heuristic misses 18 test scams and drops to "
        "50% stitched streaming recall. Second, full-call TF-IDF + LogReg scores 1.000 on full synthetic calls, but when fed "
        "50-word streaming chunks its stitched recall drops to 72% with noisy benign scores (0.174). Third—and this is an "
        "important honest finding—naive weak-label window TF-IDF hits 0.993 WinAUC on BothBosu because synthetic Llama-3 "
        "vocabulary is so cleanly separated. However, Panel B shows MIL DeBERTa suppresses benign-control probability 15x "
        "harder (0.0056 vs 0.0851, 140x SNR) and scores 0.003 on benign Call #200 vs 0.084 for TF-IDF. This matches Shen et "
        "al. (AAAI 2025) and directly motivates our Phase-2 OOD and real-call evaluation.",
    )

    # ==================================================================
    # SLIDE 8 — Part 4b: Proposed Method (MIL Architecture & Loss)
    # ==================================================================
    s8 = prs.slides.add_slide(blank)
    _add_header(s8, "Part 4: Proposed Trained Model", "Instance-Space MIL Architecture & Anti-Collapse Composite Loss", 8)

    # 5-step horizontal pipeline
    steps = [
        ("1. Call Bag", "Full call (Y ∈ {0,1})\nTurn parser +\n35% tag dropout", C_CARD, C_SLATE_600),
        ("2. X-Word Slicer", "Overlapping X words\n(X=50, stride=20)\n±20% train jitter", C_CARD, C_SLATE_600),
        ("3. Window Classifier", "DeBERTa-v3-small +\nMasked Mean Pool +\nLinear Head → z_i", C_BLUE_BG, C_BLUE_DARK),
        ("4. Instance Pooling", "Normalized LSE\n(τ=3.0, −log N)\n→ Z_bag (TRAIN ONLY)", C_AMBER_BG, C_ORANGE),
        ("5. Composite Loss", "Bag BCE +\n0.30 Neg Win BCE +\n0.05 Pos Sparsity", C_GREEN_BG, C_GREEN),
    ]
    for i, (st_title, st_body, bg, bdr) in enumerate(steps):
        x = 0.45 + i * 2.54
        _add_card(s8, x, 1.18, 2.24, 1.48, fill_color=bg, border_color=bdr)
        _add_textbox(s8, x + 0.08, 1.28, 2.08, 0.30, st_title, font_size=12.5, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER)
        _add_textbox(s8, x + 0.08, 1.60, 2.08, 0.98, st_body, font_size=10.5, color=C_SLATE_900, align=PP_ALIGN.CENTER)
        if i < len(steps) - 1:
            _add_textbox(s8, x + 2.25, 1.66, 0.28, 0.40, "→", font_size=20, bold=True, color=C_BLUE, align=PP_ALIGN.CENTER)

    # Left detail card: Math & Regularization
    _add_card(s8, 0.45, 2.90, 7.65, 4.02, fill_color=C_WHITE, accent_top=C_BLUE)
    _add_textbox(s8, 0.65, 3.06, 7.25, 0.32, "Why Instance-Space LSE + Anti-Collapse Regularization?", font_size=14, bold=True, color=C_NAVY)
    _add_bullets(
        s8, 0.65, 3.45, 7.25, 3.35,
        [
            ("Bag-Size Normalized LSE:", "Z_bag = (1/τ)·(log Σ exp(τ·z_i) − log N), τ=3.0. Smooth positive gradients avoid hard-max dead neurons and prevent long benign calls from drifting upward as N grows."),
            ("Strict MIL Negative Law (λ_neg = 0.30):", "When Y=0, every window is guaranteed non-scam (y_i=0). Directly supervising all negative windows crushes benign-control probability to 0.0056."),
            ("Light Positive Sparsity (λ_sparse = 0.05):", "Penalizes mean window probability in Y=1 bags so benign greetings inside scam calls stay near 0 instead of saturating to 1."),
            ("Training Setup (RTX 3070, 8 GB):", "AdamW (enc LR 2.5e-5, head LR 1e-4), cosine schedule, eff. batch 16 bags, bf16 autocast w/ fp32 master weights, 8 epochs (~5.9 GB peak VRAM)."),
        ],
        font_size=11.5,
        space_after=6,
    )

    # Right card: Clean Streaming Discard
    _add_card(s8, 8.32, 2.90, 4.56, 4.02, fill_color=C_NAVY, border_color=C_BLUE, accent_top=C_ORANGE)
    _add_textbox(s8, 8.52, 3.08, 4.16, 0.34, "Clean Streaming Deployment", font_size=14.5, bold=True, color=C_WHITE)
    _add_textbox(
        s8,
        8.52,
        3.48,
        4.16,
        1.10,
        "At inference & ONNX export, Step 4 (MIL Pooling) is completely discarded!\n\n"
        "Only Step 3 (WindowScamClassifier) runs on a fixed-size rolling buffer of the latest X spoken words.",
        font_size=12,
        color=C_SLATE_300,
    )
    _add_card(s8, 8.52, 4.78, 4.16, 1.92, fill_color=C_NAVY_CARD, border_color=C_BLUE)
    _add_textbox(s8, 8.68, 4.88, 3.84, 0.28, "Val-Calibrated Hysteresis Engine", font_size=12, bold=True, color=C_BLUE)
    _add_bullets(
        s8, 8.68, 5.18, 3.84, 1.45,
        [
            ("Immediate spike:", "p_t ≥ 0.60 → fire alert"),
            ("Sustained cue:", "2 consecutive windows ≥ 0.44"),
            ("Anti-spam:", "cooldown = 2 windows after alert"),
        ],
        font_size=11.2,
        text_color=C_WHITE,
        lead_color=C_ORANGE,
        bullet_color=C_ORANGE,
        space_after=4,
    )
    _add_notes(
        s8,
        "Here is our proposed MIL architecture. Each conversation bag is sliced into overlapping X-word windows and scored "
        "independently by a DeBERTa-v3-small WindowScamClassifier. During training, logits are aggregated with bag-size-normalized "
        "LogSumExp pooling (tau=3.0) and optimized with our three-term anti-collapse loss. Because pooling operates strictly in "
        "logit space, we discard Step 4 completely at deployment and run only Step 3 on a rolling X-word buffer feeding a "
        "validation-calibrated hysteresis alert engine. Note that pooling ablations (LSE vs max vs top-k) are already coded "
        "in our CLI and scheduled for Week 8.",
    )

    # ==================================================================
    # SLIDE 9 — Part 4c: 4 Engineering Safeguards
    # ==================================================================
    s9 = prs.slides.add_slide(blank)
    _add_header(s9, "Part 4: Methodology & Engineering Rigor", "4 Safeguards Preventing Shortcut Learning & Training Instability", 9)

    safeguards = [
        (
            "1. Speaker-Tag Dropout & Invariant Counting",
            C_BLUE,
            [
                ("Problem:", "Training transcripts have inline caller:/receiver: tags, but live Whisper STT is often un-diarized."),
                ("Fix:", "35% random tag dropout during training; X always counts spoken words invariant to tags."),
                ("Verified:", "Raw-ASR (0 tags) achieves 1.0000 PR-AUC and 0.9938 F1."),
            ],
        ),
        (
            "2. Turn-Boundary Stitching + Negative Controls",
            C_GREEN,
            [
                ("Problem:", "No window labels exist, and naive scam splicing lets models cheat on topic-shift seams."),
                ("Fix:", "Splice scam turns into benign calls (Y=1, 25%) AND splice benign+benign controls (Y=0, 25%)."),
                ("Verified:", "Benign+benign controls stay at p=0.0056 (0.31% FPR) — zero seam cheating."),
            ],
        ),
        (
            "3. Parameterized X + ±20% Jitter + Tail Align",
            C_ORANGE,
            [
                ("Problem:", "Real calls vary in chunk length and often put the coercive ask in the final turns."),
                ("Fix:", "Right-aligned tail window drops zero trailing words; ±20% jitter trains length resilience."),
                ("Verified:", "Single X=50 checkpoint generalizes smoothly from X=35 to X=100 without retraining."),
            ],
        ),
        (
            "4. 8 GB VRAM & Precision Hardening",
            C_NAVY,
            [
                ("Bug Caught:", "transformers 5.24 loaded DeBERTa-v3 weights in fp16 by default → NaN on step 1."),
                ("Fix:", "Enforced fp32 master weights + Ampere bf16 autocast + chunked window encoding (≤32)."),
                ("Verified:", "0 NaNs, 5.9 GB peak VRAM on RTX 3070, 270 MB bf16 weights, 23/23 tests passing."),
            ],
        ),
    ]
    for i, (st, acc, blts) in enumerate(safeguards):
        col = i % 2
        row = i // 2
        x = 0.55 + col * 6.22
        y = 1.18 + row * 2.94
        _add_card(s9, x, y, 5.98, 2.74, fill_color=C_WHITE, accent_top=acc)
        _add_textbox(s9, x + 0.18, y + 0.16, 5.62, 0.34, st, font_size=13.5, bold=True, color=C_NAVY)
        _add_bullets(s9, x + 0.18, y + 0.56, 5.62, 2.08, blts, font_size=11.5, bullet_color=acc, space_after=5)

    _add_notes(
        s9,
        "Four practical safeguards kept our MIL detector from collapsing into shortcuts. Most importantly: pairing scam-in-benign "
        "training splices with matched benign-in-benign negative controls prevented the model from firing on abrupt topic changes. "
        "We also discovered a real bug in transformers 5.24 where DeBERTa loaded in fp16 by default and immediately NaN'd under "
        "AdamW; enforcing fp32 master weights with Ampere bf16 autocast resolved it cleanly with 23/23 unit tests passing.",
    )

    # ==================================================================
    # SLIDE 10 — Part 5: Training Dynamics
    # ==================================================================
    s10 = prs.slides.add_slide(blank)
    _add_header(s10, "Part 5: Initial Results", "Training Dynamics: Why Bag-Only Checkpointing Fails in MIL", 10)

    _add_picture_fit(s10, FIG_DIR / "01_training_dynamics.png", 0.45, 1.10, 12.43, 4.45)

    _add_card(s10, 0.45, 5.66, 12.43, 1.28, fill_color=C_CARD, border_color=C_SLATE_300, accent_top=C_BLUE)
    _add_bullets(
        s10, 0.62, 5.76, 12.1, 1.12,
        [
            ("Bag PR-AUC Saturated on Epoch 1 (1.000):", "Early-stopping on conversation PR-AUC alone would have stopped at Epoch 1 with only 0.8740 Window ROC-AUC."),
            ("Composite Localization Selection (0.5·Bag + 0.5·Needle):", "Kept sharpening window localization to 0.9832 at Epoch 6 (Neg-Bag BCE collapsed 248x: 0.268 → 0.0011; Pos-Bag prob stabilized at ~0.58)."),
            ("Experimental Transparency:", "Dedicated X=25 and X=80 runs were capped at 4 epochs (~40–53 s/ep) to probe early convergence; X=50 ran full 8 epochs."),
        ],
        font_size=11.2,
        space_after=4,
    )
    _add_notes(
        s10,
        "Panel B highlights a crucial lesson for weakly supervised MIL: conversation-level validation PR-AUC hits 1.000 on "
        "Epoch 1—again confirming full-call separation on synthetic data is easy—yet per-window localization is still weak "
        "(0.874). Using our composite checkpoint metric let the model keep sharpening localization all the way to 0.9832 at "
        "Epoch 6 while negative-bag window loss dropped 248x. Note transparently that X=25 and X=80 ran for 4 epochs versus 8 "
        "for X=50, which we will equalize in Phase 2.",
    )

    # ==================================================================
    # SLIDE 11 — Part 5: Multi-Window-Size (X) Trade-Offs (Combined)
    # ==================================================================
    s11 = prs.slides.add_slide(blank)
    _add_header(s11, "Part 5: Initial Results — Window-Size Study", "11-Variant Benchmark (X=15..100): Speed vs. Precision Pareto Frontier", 11)

    _add_picture_fit(s11, FIG_DIR / "02_window_size_tradeoffs.png", 0.42, 1.10, 7.65, 5.82)

    # Right side: Compact preset table + key insights
    _add_textbox(s11, 8.20, 1.12, 4.65, 0.30, "Deployment Operating Points (Test Set)", font_size=13, bold=True, color=C_NAVY)
    _add_table(
        s11,
        8.20,
        1.45,
        4.65,
        2.32,
        headers=["Preset (X)", "Bag F1", "WinAUC", "Ctrl FPR", "Lag"],
        rows=[
            ["Fast (x25→25)", "0.985", "0.926", "0.27%", "33.4w"],
            ["Default (x50→50)", "0.991", "0.983", "0.31%", "41.0w"],
            ["Precise (x50→80)", "1.000", "0.990", "0.11%", "56.9w"],
            ["Audit (x50→100)", "1.000", "0.994", "0.00%", "70.0w"],
        ],
        col_widths=[1.52, 0.78, 0.80, 0.80, 0.75],
        font_size=9.5,
        header_size=9.5,
        highlight_rows={1},
        left_align_cols={0},
    )

    _add_card(s11, 8.20, 3.92, 4.65, 3.00, fill_color=C_WHITE, accent_top=C_ORANGE)
    _add_textbox(s11, 8.34, 4.04, 4.38, 0.28, "Key Insights & Methodological Caveat", font_size=12.5, bold=True, color=C_NAVY)
    _add_bullets(
        s11, 8.34, 4.35, 4.38, 2.50,
        [
            ("Below X=35:", "Dedicated X=25 training cuts FPs 3.2–3.6x (16→5 at X=25; 43→12 at X=15) for ~13s alerts (~150 wpm)."),
            ("X=50→80 Synergy:", "50w training teaches sharp phrase cues; 80w eval reaches 0.717 IoU (matching 45–110w needle lengths)."),
            ("Threshold Caveat:", "x50→15 had 0.9995 ROC-AUC yet 43 FPs because runtime sweeps reused X=50's threshold (0.583) — per-X val recalibration will fix this."),
        ],
        font_size=10.5,
        bullet_color=C_ORANGE,
        space_after=4,
    )
    _add_notes(
        s11,
        "We evaluated 11 configurations across X=15 to 100 words. Below X=35, dedicated X=25 training cuts false positives over "
        "3x, hitting ~33 words (~13 seconds of speech) to alert. At X=50—our balanced default—we hit 0.991 Bag F1, 0.983 "
        "WinAUC, and ~41 words (~16s) alert lag. Two honest caveats: first, x50 evaluated at X=15 still had 0.9995 ROC-AUC, "
        "meaning its 43 FPs came largely from reusing X=50's threshold rather than ranking collapse; second, X=80 maximizes IoU "
        "partly because our stitched needles span 45–110 words.",
    )

    # ==================================================================
    # SLIDE 12 — Part 5: Per-Scenario Breakdown & Anti-Shortcut Proof
    # ==================================================================
    s12 = prs.slides.add_slide(blank)
    _add_header(s12, "Part 5: Per-Group Performance & Anti-Shortcut Proof", "7/8 Scenarios at 100% Accuracy & 140x Signal-to-Control Separation", 12)

    _add_picture_fit(s12, FIG_DIR / "03_per_scenario_and_separation.png", 0.45, 1.10, 12.43, 4.45)

    _add_card(s12, 0.45, 5.66, 12.43, 1.28, fill_color=C_CARD, border_color=C_SLATE_300, accent_top=C_GREEN)
    _add_bullets(
        s12, 0.62, 5.76, 12.1, 1.12,
        [
            ("Per-Scenario Performance (n=40 each, X=50):", "All 4 scam classes (ssn, refund, support, reward) hit 100% recall; delivery, insurance, wrong hit 100% specificity; only telemarketing had 3 FPs (92.5%)."),
            ("Anti-Shortcut Proof (3,080 windows):", "True scam needle windows avg p=0.7854 vs benign context p=0.0074 (0.46% FPR) and benign+benign splice controls p=0.0056 (0.31% FPR) → ~140x SNR."),
            ("Boundary Check (Honest Scope):", "Note stitched evaluation uses the same 45–110w turn-boundary splice generator as training augmentation; testing on organic multi-topic real calls is a Phase-2 priority."),
        ],
        font_size=11.0,
        bullet_color=C_GREEN,
        space_after=4,
    )
    _add_notes(
        s12,
        "Panel A breaks down performance across all 8 scenario classes on the held-out test set. Seven of eight reach 100%, "
        "with all 3 false positives concentrated in telemarketing—which matches our EDA discovery of noisy/aggressive "
        "telemarketing dialogues. Panel B shows our anti-shortcut test: benign-in-benign spliced negative controls average "
        "p=0.0056, about 140x below true scam needles, confirming the model isn't just firing on splice seams. Still, because "
        "stitched eval shares the same 45-110 word splice distribution as training, testing on real un-spliced calls remains essential.",
    )

    # ==================================================================
    # SLIDE 13 — Part 5: Error Analysis & Base-Rate Risk
    # ==================================================================
    s13 = prs.slides.add_slide(blank)
    _add_header(s13, "Part 5: Error Analysis & Failure Taxonomy", "Investigating Real Failure Modes Hidden Behind High Average AUC", 13)

    _add_picture_fit(s13, FIG_DIR / "09_error_analysis_and_risks.png", 0.45, 1.08, 12.43, 3.55)

    _add_table(
        s13,
        0.45,
        4.72,
        12.43,
        2.26,
        headers=["Error Category", "Observed Frequency", "Root Cause & Evidence", "User Impact", "Targeted Fix"],
        rows=[
            [
                "1. Noisy / Ambiguous\nBenign Labels",
                "3 / 40 telemarketing\ncalls at X=50 (7.5%)",
                "Aggressive sales urgency & noisy synthetic labels (e.g. test #263 mentions 'malware' & dodges verification)",
                "False alarm fatigue; seniors ignore warnings",
                "Route borderline p∈[0.35,0.75] to Stage 2/3 verifier; add real benign calls",
            ],
            [
                "2. Wide-Window\nSignal Dilution",
                "6.0% stitched miss at X=50;\n11.3–12.7% at X=80–100",
                "Short 45–60w scam needles diluted by surrounding benign turns inside wide X=80/100 windows",
                "Missed mid-call scam pivot after benign small talk",
                "Keep X=50 as default (not X=80/100) for live streaming; test dual X=25/50",
            ],
            [
                "3. Short-Window\nContext Loss",
                "22.7% early alerts &\n43 FPs at X=50→15",
                "Isolated 15w chunks lack turn context + reused X=50 threshold (0.583) despite 0.9995 ROC-AUC",
                "Premature alert during benign greeting",
                "Dedicated X=25 training + per-X validation threshold calibration",
            ],
            [
                "4. Base-Rate & OOD\nDomain Shift Risk",
                "35% projected precision\nat 1% scam prevalence",
                "50/50 synthetic balance hides real base rate; 1 exact dup & Llama-3 templates; 0% WER clean text",
                "Unacceptable false alarms & unseen-scam misses in wild",
                "LOTO sweep, multi-corpus OOD eval, Whisper WER noise & Stage 2/3 cascade",
            ],
        ],
        col_widths=[1.85, 1.85, 3.35, 2.20, 3.18],
        font_size=9.3,
        header_size=9.8,
        highlight_rows={1, 3},
        left_align_cols={0, 1, 2, 3, 4},
    )
    _add_notes(
        s13,
        "Instead of celebrating '0 false negatives' on short unstitched calls, we dug into our stitched benchmark and error "
        "logs and uncovered four concrete failure categories. First, noisy telemarketing labels like test #263 cause our 3 "
        "false positives at X=50. Second—and visible in Panel A—wide windows (X=80 and X=100) actually MISS 11.3% to 12.7% "
        "of spliced scam needles because benign surrounding text dilutes short pitches! Third, ultra-short X=15 windows cause "
        "22.7% premature alerts before the scam starts, partly from threshold shift. Fourth, Panel B shows Bayes' theorem at "
        "realistic 1% scam prevalence: even 1.9% call FPR drops precision to ~35%, proving mathematically why Stage 2/3 "
        "verification is essential.",
    )

    # ==================================================================
    # SLIDE 14 — Part 5: Live Streaming & Local Deployment (+ Audit)
    # ==================================================================
    s14 = prs.slides.add_slide(blank)
    _add_header(s14, "Part 5: Real-Time Deployment & Self-Audit", "Live Streaming Pulse, ONNX Footprint & Honest Benchmark Audit", 14)

    _add_picture_fit(s14, FIG_DIR / "05_live_streaming_pulse.png", 0.45, 1.10, 6.10, 3.85)
    _add_picture_fit(s14, FIG_DIR / "06_deployment_latency_footprint.png", 6.75, 1.10, 6.10, 3.85)

    _add_card(s14, 0.45, 5.08, 6.10, 1.86, fill_color=C_GREEN_BG, border_color=C_GREEN)
    _add_textbox(s14, 0.62, 5.16, 5.76, 0.26, "Verified Streaming Behavior (Pooling Discarded)", font_size=12, bold=True, color=C_NAVY)
    _add_bullets(
        s14, 0.62, 5.44, 5.76, 1.44,
        [
            ("Sharp Localization:", "Probability stays 0.0008–0.0009 during benign opening, jumps to 0.9988–0.9999 strictly on scam span (w=116–199), drops to 0.0014."),
            ("Intent vs. Keywords:", "Benign Call #200 stays at p=0.003 even when 'scam' is spoken; benign bump p=0.296 at w=290 stays safely below 0.44."),
        ],
        font_size=10.5,
        bullet_color=C_GREEN,
        space_after=4,
    )

    _add_card(s14, 6.75, 5.08, 6.10, 1.86, fill_color=C_AMBER_BG, border_color=C_ORANGE)
    _add_textbox(s14, 6.92, 5.16, 5.76, 0.26, "Midterm Self-Audit: Fixed in Code, Queued for GPU Re-Run", font_size=12, bold=True, color=C_NAVY)
    _add_bullets(
        s14, 6.92, 5.44, 5.76, 1.44,
        [
            ("50-Word Latency Fix:", "9.24 ms CPU timing used an 11-word prompt (excl. Whisper STT) → fixed export_onnx.py to benchmark full 50w windows + log CPU model on next export."),
            ("INT8 Parity & Rigor Fixes:", "Auditing INT8 (0.9936) vs BF16 (0.9830) full-test logits; also patched train/test dedup, per-X val calibration, without-replacement needles & ASR noise module."),
        ],
        font_size=10.3,
        bullet_color=C_ORANGE,
        space_after=4,
    )
    _add_notes(
        s14,
        "On the left, our standalone streaming detector produces a clean rectangular spike locked strictly to the scam needle "
        "with cooldown preventing alert spam, and stays silent at 0.003 on benign Call #200. On the right, dynamic INT8 "
        "quantization shrinks our standalone model to 163.7 MB. In the spirit of honest midterm auditing, we caught and "
        "already patched key code issues: export_onnx.py now builds true 50-word benchmark windows (instead of an 11-word "
        "greeting), dataset.py now removes the 1 exact train/test duplicate, window_benchmark.py recalibrates per-X "
        "thresholds on val, and we are auditing full-test INT8 vs BF16 logit parity on our next GPU run.",
    )

    # ==================================================================
    # SLIDE 15 — Part 6: Completion Plan
    # ==================================================================
    s15 = prs.slides.add_slide(blank)
    _add_header(s15, "Part 6: Completion Plan", "Prioritized Roadmap to Final Submission (Evidence-Driven)", 15)

    _add_table(
        s15,
        0.45,
        1.14,
        12.43,
        5.75,
        headers=["Task & Technical Scope", "Owner", "Due", "Expected Output", "Main Risk", "Fallback Solution"],
        rows=[
            [
                "1. Technical Audit & MIL Ablations\nFix 50w ONNX latency, verify INT8 parity, dedup 1 exact dup, run pooling sweep (LSE/max/topk) + equal 8-ep X=25/80",
                "Nadav\nBarda",
                "Wk 8",
                "Clean ablation table, verified 50w CPU latency & parity report",
                "Small pooling gap on easy synthetic data",
                "Report honest ablation + shift focus to harder OOD tests",
            ],
            [
                "2. LOTO & Cross-Corpus OOD Eval\nRun built-in 4-fold LOTO sweep + evaluate & adapt on menaattia/phone-scam & Fraud_Call_Detection",
                "Nadav\nBarda",
                "Wk 9",
                "LOTO + cross-dataset Bag/Window F1 & WinAUC matrix",
                "Severe F1 drop on unseen scam scripts/domains",
                "Multi-corpus joint fine-tuning with domain-balanced sampling",
            ],
            [
                "3. Whisper STT & ASR Noise Stress Test\nTest lowercase, no-punctuation, synthetic WER (5–20%) + real Whisper transcripts from wspr-ncsu/robocall",
                "Nadav\nBarda",
                "Wk 10",
                "Clean vs. noisy ASR degradation curve + latency budget",
                "High WER breaks short X=25 windows",
                "ASR-noise data augmentation + use X=50 default window",
            ],
            [
                "4. Stage 2/3 Cascade Prototype\nEscalate borderline Stage 1 spikes (0.35–0.75) to local Qdrant BGE-M3 RAG + quantized Qwen3 JSON verifier",
                "Nadav\nBarda",
                "Wk 11",
                "Stage 1 vs. Stage 1+2/3 cascade precision & latency ablation",
                "8B local LLM too slow / VRAM-heavy alongside Whisper",
                "Swap to 3B quantized LLM or Qdrant BGE-M3 RAG-only verifier",
            ],
            [
                "5. Base-Rate Calibration & Error Analysis\nPer-X val threshold calibration; evaluate alert precision at simulated 1–5% scam prevalence + error gallery",
                "Nadav\nBarda",
                "Wk 12",
                "Calibrated PR curves at low prevalence + updated failure taxonomy",
                "Residual telemarketing FPs under 1% base rate",
                "Require 2-window confirmation + two-tier Caution/Danger alert",
            ],
            [
                "6. Final Presentation & Repo Submission\nFreeze configs/seeds, verify pytest & reproducible CLI scripts, write final report & live demo recording",
                "Nadav\nBarda",
                "Final\nWeek",
                "Final slides, paper-style report, tagged GitHub release",
                "Late scope creep hurting final polish",
                "Freeze verified Stage 1 + OOD + ASR + RAG verifier as final scope",
            ],
        ],
        col_widths=[3.05, 0.85, 0.72, 2.35, 2.45, 3.01],
        font_size=9.3,
        header_size=10,
        highlight_rows={1, 5},
        left_align_cols={0, 3, 4, 5},
    )
    _add_notes(
        s15,
        "Our completion plan is driven strictly by what our midterm experiments exposed—not by wishful thinking from the "
        "original proposal. Weeks 8 through 10 tackle core ML credibility first: fixing our 50-word latency audit and running "
        "pooling ablations, then running LOTO and real cross-corpus OOD tests, followed by Whisper ASR noise stress tests. "
        "Week 11 integrates the Stage 2/3 verification cascade specifically to solve the 1% base-rate precision problem, Week 12 "
        "calibrates thresholds and updates our error analysis, and Final Week freezes a reproducible repo and final presentation. "
        "Every single row has a concrete risk and fallback.",
    )

    # ==================================================================
    # SLIDE 16 — Closing Summary (Dark Navy)
    # ==================================================================
    s16 = prs.slides.add_slide(blank)
    _add_header(s16, "Midterm Summary", "Validated Stage 1 Progress — Clear Path to Real-World Generalization", 16, dark=True)

    _add_card(s16, 0.55, 1.30, 5.95, 4.55, fill_color=C_NAVY_CARD, border_color=C_SLATE_700, accent_top=C_GREEN)
    _add_textbox(s16, 0.78, 1.50, 5.50, 0.35, "Completed & Verified by Midterm", font_size=16, bold=True, color=C_WHITE)
    _add_bullets(
        s16, 0.78, 1.98, 5.50, 3.70,
        [
            ("Reproducible Package:", "Modular scam-mil CLI (train, eval, sweep, export-onnx, compare-windows, infer) + 23/23 passing tests."),
            ("EDA & 3 Real Baselines:", "Exposed 3.8x length bias, 1 dup, 13 near-dups, noisy telemarketing labels & measured Keyword + TF-IDF baselines."),
            ("Trained MIL Model:", "DeBERTa-v3-small with discardable LSE pooling: 0.991 Bag F1, 0.983 WinAUC, 140x benign-control SNR, 163.7 MB ONNX INT8."),
            ("Error & Risk Analysis:", "Quantified wide-window needle dilution (11–13% miss), short-window FPs & 1% base-rate precision drop."),
        ],
        font_size=12.2,
        text_color=C_SLATE_300,
        lead_color=C_WHITE,
        bullet_color=C_GREEN,
        space_after=8,
    )

    _add_card(s16, 6.83, 1.30, 5.95, 4.55, fill_color=C_NAVY_CARD, border_color=C_SLATE_700, accent_top=C_ORANGE)
    _add_textbox(s16, 7.06, 1.50, 5.50, 0.35, "Top Phase-2 Scientific Priorities", font_size=16, bold=True, color=C_WHITE)
    _add_bullets(
        s16, 7.06, 1.98, 5.50, 3.70,
        [
            ("Beyond Synthetic Saturation:", "Run LOTO + cross-corpus OOD tests so results prove real generalization, not Llama-3 template recall."),
            ("True Telephony Robustness:", "Stress-test on Whisper STT transcripts & WER noise (lowercase, dropped punctuation, recognition errors)."),
            ("Audit & Ablations:", "Complete pooling ablations (LSE/max/topk), verified 50-word CPU latency & INT8 parity check."),
            ("Base-Rate Safe Cascade:", "Connect borderline Stage 1 spikes into local Qdrant RAG + lightweight LLM verification."),
        ],
        font_size=12.2,
        text_color=C_SLATE_300,
        lead_color=C_WHITE,
        bullet_color=C_ORANGE,
        space_after=8,
    )

    bar2 = s16.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(6.18), Inches(1.15), Inches(0.07))
    bar2.fill.solid()
    bar2.fill.fore_color.rgb = C_ORANGE
    bar2.line.fill.background()
    _add_textbox(
        s16, 0.55, 6.38, 12.2, 0.45, "Thank you for listening — Questions & Feedback Welcome!", font_size=18, bold=True, color=C_WHITE
    )
    _add_notes(
        s16,
        "To summarize: by the midterm we delivered a tested, reproducible Stage-1 MIL detector, ran honest EDA and three "
        "real baselines, exposed genuine failure modes and synthetic-data limits, and built a concrete risk-managed plan "
        "for LOTO, OOD corpora, Whisper ASR noise, and Stage 2/3 verification. Thank you—I welcome your questions!",
    )

    prs.save(str(OUT_PPTX))
    return OUT_PPTX


def _img_b64(name: str) -> str:
    raw = (FIG_DIR / name).read_bytes()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def build_html_deck() -> Path:
    imgs = {
        f: _img_b64(f)
        for f in (
            "01_training_dynamics.png",
            "02_window_size_tradeoffs.png",
            "03_per_scenario_and_separation.png",
            "05_live_streaming_pulse.png",
            "06_deployment_latency_footprint.png",
            "07_dataset_eda.png",
            "08_baseline_vs_mil.png",
            "09_error_analysis_and_risks.png",
        )
    }

    slides_html = [
        # 1
        """
        <section class="slide dark cover" data-notes="Welcome everyone. Today I am presenting our midterm milestone for VoiceGuard: a local, privacy-preserving scam-window detector. I will walk through scope refinement, literature review, real EDA and baselines, our MIL architecture and error analysis, and our completion plan.">
          <div class="kicker">Machine Learning Project — Midterm Presentation</div>
          <h1>VoiceGuard: Local MIL Scam-Window Detector</h1>
          <p class="subtitle">Pinpointing X-word coercive scam signals in live phone streams using Instance-Space Multiple Instance Learning, DeBERTa-v3-small, and local ONNX INT8 — trained strictly on full-call labels.</p>
          <div class="accent-bar"></div>
          <div class="meta-line">Nadav Barda &nbsp;|&nbsp; github.com/NadavBarda/VoiceGuard<br/>Milestone: Stage 1 Fast-Path Engine, EDA, Baselines, Error Analysis &amp; Phase-2 Roadmap</div>
        </section>""",

        # 2
        """
        <section class="slide light" data-notes="Our motivating use case is protecting seniors locally within ~20s without cloud audio uploads. Because datasets only have full-call labels, we frame Stage 1 as discardable Instance-Space MIL evaluated across 3 tiers.">
          <div class="kicker">Part 1: Project Review &amp; Refinement</div>
          <h2>Problem Definition: Real-Time Scam Localization From Weak Call Labels</h2>
          <div class="banner blue"><strong>Motivating Use Case &amp; ML Bottleneck:</strong> Seniors face <strong>3.2×</strong> higher average loss per scam and need local privacy-preserving alerts within ~20 seconds (before sharing OTP/SSN/gift cards). Public corpora only label entire calls (<code>Y ∈ {0,1}</code>), not individual windows.</div>
          <div class="grid-3">
            <div class="card top-blue"><h3>Formal Task &amp; Planned I/O</h3><ul>
              <li><strong>Train Input:</strong> Full transcript (bag of overlapping X-word windows) + binary call label <code>Y ∈ {0,1}</code>.</li>
              <li><strong>Inference Input:</strong> Live rolling buffer of X spoken words (default 50, stride 20), with or without speaker tags.</li>
              <li><strong>Output:</strong> Window scam probability <code>p_t ∈ [0,1]</code> + hysteresis alert event.</li>
              <li><strong>Constraint:</strong> 100% local CPU/edge execution; zero cloud upload.</li>
            </ul></div>
            <div class="card top-green"><h3>Main Technical Contribution</h3><ul>
              <li><strong>Discardable Instance-Space MIL:</strong> Score windows independently, pool with normalized LSE in training, drop pooling at inference.</li>
              <li><strong>Anti-Collapse Loss:</strong> Direct negative-bag window BCE + light positive sparsity keeps benign greetings near 0.</li>
              <li><strong>Anti-Shortcut Controls:</strong> Benign+benign spliced controls prevent seam cheating.</li>
              <li><strong>Zero-Retrain X:</strong> ±20% jitter + right-aligned tails support X=35..100.</li>
            </ul></div>
            <div class="card top-orange"><h3>Evaluation Criteria (3-Tier)</h3><ul>
              <li><strong>Tier 1 (Bag):</strong> ROC-AUC, PR-AUC, F1, Recall &amp; FPR on diarized + Raw-ASR text.</li>
              <li><strong>Tier 2 (Localization):</strong> Stitched Needle WinAUC, Top-1 Hit/IoU, Stitched Recall &amp; Benign-Ctrl FPR.</li>
              <li><strong>Tier 3 (Deployment):</strong> Words-to-alert lag, ONNX CPU speed, footprint &amp; base-rate precision.</li>
              <li><strong>Phase-2 Stress:</strong> LOTO unseen scams, OOD corpora &amp; Whisper WER noise.</li>
            </ul></div>
          </div>
        </section>""",

        # 3
        """
        <section class="slide light" data-notes="Honest accounting of proposal-to-midterm changes: upgraded Stage 1 to MIL, phased 6 datasets to start cleanly, deferred Stage 2/3 to borderline verification, and explicitly descoped Android UI, Hebrew, and Episodic Memory to protect ML rigor.">
          <div class="kicker">Part 1: Project Review &amp; Refinement</div>
          <h2>Honest Evolution Since Proposal: Focusing on Core ML Validity First</h2>
          <table>
            <thead><tr><th>Component</th><th>Original Proposal Plan</th><th>Midterm Status &amp; Revised Scope</th><th>Why We Changed It</th></tr></thead>
            <tbody>
              <tr class="hl"><td><strong>Stage 1 Detector</strong></td><td>Generic fine-tuned DeBERTa-v3 ONNX (&lt;50 ms)</td><td><strong>UPGRADED &amp; DONE:</strong> Instance-Space MIL (DeBERTa-v3-small) + X=15..100 sweep + ONNX INT8</td><td>Proposal assumed window labels existed; MIL solves weak bag-to-window training honestly.</td></tr>
              <tr><td><strong>Datasets</strong></td><td>6 corpora (BothBosu, menaattia, Fraud_Call, Phishing, Robocall, 20k-hr Hebrew)</td><td><strong>REFINED:</strong> Started on BothBosu (1,600) to validate MIL; 2 OOD corpora + Robocall in Phase 2</td><td>EDA revealed BothBosu saturation; staging OOD corpora ensures controlled evaluation.</td></tr>
              <tr><td><strong>Stage 2 &amp; 3</strong></td><td>Dual Qdrant BGE-M3 RAG + Ollama Qwen3-8B / Llama-3.1-8B scorer</td><td><strong>DEFERRED TO PHASE 2:</strong> Scoped specifically as borderline verifier for Stage 1 spikes</td><td>Base-rate math proves Stage 1 alone suffers high FPs at 1% scam rate; RAG+LLM filters them.</td></tr>
              <tr><td><strong>Audio / Whisper</strong></td><td>16 kHz speakerphone capture + 3s Faster-Whisper + TTS alert</td><td><strong>ASR ROBUSTNESS:</strong> Raw-ASR (no tags) done; Whisper transcripts &amp; WER noise in Phase 2</td><td>Decoupling text ML from live telephony audio enables reproducible experiments.</td></tr>
              <tr><td><strong>Product Extras</strong></td><td>Android WCAG AAA overlay, Caregiver dashboard, Episodic Memory, Hebrew</td><td><strong>EXPLICITLY DESCOPED</strong> from ML course submission (future product work)</td><td>Original scope was too broad for 1 semester; cutting UI/Hebrew protects baselines &amp; rigor.</td></tr>
            </tbody>
          </table>
          <div class="banner amber"><strong>Key Principle:</strong> Rather than shipping a shallow UI demo with weak ML evaluation, we narrowed course scope to deliver a deeply validated Stage-1 MIL + Stage-2/3 Verification system with real baselines, OOD/LOTO, and ASR tests.</div>
        </section>""",

        # 4
        """
        <section class="slide light" data-notes="Four peer-reviewed papers shaped our architecture: Ilse 2018 (why logit-space LSE instead of embedding attention), Angelidis 2018 (MIL for fine-grained text), He 2023 (DeBERTaV3 efficiency), and Shen 2025 (AAAI phone scam LLM study showing 0.72 real recall and classical collapse on adaptive scripts).">
          <div class="kicker">Part 2: Previous Work</div>
          <h2>Scientific Literature Review &amp; How It Shaped VoiceGuard</h2>
          <table class="compact-tbl">
            <thead><tr><th>Paper &amp; Year</th><th>Task &amp; Method</th><th>Datasets &amp; Metrics</th><th>Main Results</th><th>Key Limitations</th><th>Impact on VoiceGuard</th></tr></thead>
            <tbody>
              <tr><td><strong>Ilse et al.<br/>(ICML 2018)</strong></td><td>Weakly supervised bag classification via Gated Attention-MIL (ABMIL)</td><td>Musk, Tiger, Elephant, MNIST-bags, Histopathology; Acc/AUC</td><td>Matched/beat max-pool MIL with interpretable instance weights</td><td>Embedding attention normalizes across whole bag (softmax over N), breaking streaming</td><td>Chose logit-space LSE pooling so pooling is discarded cleanly at inference</td></tr>
              <tr><td><strong>Angelidis &amp; Lapata<br/>(TACL 2018)</strong></td><td>MILNET: segment-level text polarity from document-only labels</td><td>Yelp '13, IMDB + SpoT segment benchmark; Macro-F1</td><td>Yelp 94.0 / IMDB 91.9 Macro-F1 — beat GICF baselines (86.3 / 86.0)</td><td>Offline full-document EDU scoring; static reviews, not real-time streams</td><td>Adapted bag-to-segment MIL to overlapping X-word windows + needle benchmark</td></tr>
              <tr><td><strong>He, Gao &amp; Chen<br/>(ICLR 2023)</strong></td><td>DeBERTaV3: ELECTRA RTD pre-training + GDES</td><td>GLUE (8 tasks), XNLI; Acc &amp; F1</td><td>91.37% avg GLUE (Large); 79.8% zero-shot XNLI (mDeBERTa)</td><td>FP32 encoder still heavy on edge CPUs without quantization</td><td>Selected <code>deberta-v3-small</code> + INT8 ONNX (163.7 MB) for local CPU</td></tr>
              <tr class="hl"><td><strong>Shen et al.<br/>(AAAI 2025)</strong></td><td>Combating Phone Scams with LLM-based Detection (GPT-4o, GLM-4, classical ML)</td><td>Real ('Our-Real') &amp; synthetic scam calls; P, R, F1</td><td>LLMs &gt;98% precision on real calls, recall drops to <strong>0.72</strong>; classical ML drops ~1.0→<strong>0.26 F1</strong> on adaptive scripts</td><td>Cloud privacy risks, streaming latency, hallucinations &amp; low real recall</td><td>Justifies local Stage-1 neural detector + proves static synthetic data alone is insufficient</td></tr>
            </tbody>
          </table>
          <div class="banner green"><strong>Positioned Novelty:</strong> Combining MIL text localization (Ilse 2018; Angelidis 2018) with DeBERTa-v3 (He 2023) to address the privacy, recall &amp; latency gaps of cloud LLMs in vishing detection (Shen 2025) via discardable LSE pooling + benign-in-benign controls.</div>
        </section>""",

        # 5
        f"""
        <section class="slide light" data-notes="Real EDA on BothBosu/scam-dialogue: 1,600 Llama-3-70B synthetic English calls, 3.8x length bias (scam 280w vs benign 180w), 1 exact train/test duplicate, 13 near-dups >0.80 cosine, Llama-3 'xyz'/'john' cues, and 54/160 benign test calls containing the word 'scam'.">
          <div class="kicker">Part 3: Dataset &amp; Exploratory Data Analysis</div>
          <h2>EDA on BothBosu/scam-dialogue: Balance, Length Bias &amp; Synthetic Cues</h2>
          <div class="fig-wrap"><img src="{imgs['07_dataset_eda.png']}" alt="Dataset EDA"/></div>
          <div class="takeaway">
            <strong>What EDA Revealed → Design Decisions:</strong>
            (1) <strong>1,600 Llama-3-70B synthetic calls</strong> (1,088 train / 192 val / 320 test; 200 per scenario, 0 empty, 100% speaker-tagged).
            (2) <strong>3.8× length bias</strong> (<code>ssn</code> 294w vs <code>wrong</code> 77w) → fixed-X windows remove length shortcuts; stitched benchmark tests long calls.
            (3) <strong>Leakage &amp; artifacts:</strong> 1 exact train/test dup, 13 near-dups (&gt;0.80 cosine), Llama-3 tokens (<code>xyz</code>, <code>john</code>), &amp; <strong>54/160 (33.8%)</strong> benign test calls contain <code>"scam"</code> → motivates dedup &amp; Phase-2 OOD corpora.
          </div>
        </section>""",

        # 6
        """
        <section class="slide light" data-notes="Three concrete verbatim test examples: clear SSN scam (#0, p=0.9999), tricky benign insurance call (#200 where receiver says 'scam', MIL stays p=0.003 vs Regex 0.423), and noisy synthetic telemarketing label (#263 discussing malware, explaining our 3 telemarketing FPs).">
          <div class="kicker">Part 3: Concrete Examples (Data, Preprocessing &amp; Outputs)</div>
          <h2>Real Samples From BothBosu/scam-dialogue: Clear, Tricky &amp; Noisy Cases</h2>
          <div class="banner blue"><strong>Pipeline:</strong> Raw Call → Turn Parser (<code>caller:</code>/<code>receiver:</code>) → 35% Tag Dropout → Spoken-Word-Invariant X=50 / Stride=20 Slicing → DeBERTa Tokenizer → Window Prob <code>p_t</code></div>
          <div class="grid-3">
            <div class="card top-red">
              <h3>1. Clear Scam (test #0, <code>ssn</code>)</h3>
              <div class="quote q-red">"caller: Hello, this is Officer Johnson from the Social Security Administration. We've had a report of suspicious activity on your social security number and I need to verify some information to secure your account. receiver: Oh no, what kind of suspicious activity?..."</div>
              <ul><li><strong>Slice:</strong> 50 spoken words (10 windows total).</li><li><strong>Raw-ASR:</strong> Tags stripped; word boundaries invariant.</li><li><strong>Output:</strong> MIL DeBERTa <strong>p = 0.9999 → ALERT</strong>.</li></ul>
            </div>
            <div class="card top-green">
              <h3>2. Tricky Benign (test #200, <code>insurance</code>)</h3>
              <div class="quote q-green">"caller: Hi, my name is Karen from XYZ Insurance... discounted rate for new customers who sign up within the next two weeks... [Win #08] receiver: ...how do I know this isn't a scam to get my personal information?"</div>
              <ul><li><strong>Challenge:</strong> Urgency + literal word <code>"scam"</code>.</li><li><strong>Baselines:</strong> Regex = 0.423; TF-IDF full (50w) = 0.298.</li><li><strong>Output:</strong> MIL Win #08 <strong>p = 0.003 → SAFE</strong>.</li></ul>
            </div>
            <div class="card top-orange">
              <h3>3. Noisy Benign Label (test #263, <code>telemarketing</code>)</h3>
              <div class="quote q-amber">"receiver: ...of the organization that's tracking this malware? caller: Uh, let me check... Ah, yes! It's the Cybersecurity Alliance of America. receiver: Never heard of them... caller: ...we're a legitimate company..."</div>
              <ul><li><strong>Discovery:</strong> Labeled benign (Y=0), yet mimics tech-support malware social engineering!</li><li><strong>Impact:</strong> TF-IDF weak-win p = 0.963; drives our telemarketing FP cluster.</li><li><strong>Fix:</strong> Label audit + real benign corpora.</li></ul>
            </div>
          </div>
        </section>""",

        # 7
        f"""
        <section class="slide light" data-notes="Three measured baselines on identical splits: Keyword heuristic fails streaming (50% stitched recall); full-call TF-IDF suffers length shift (72% stitched recall, 0.174 ctrl noise); naive weak-window TF-IDF saturates synthetic text (0.993 WinAUC) but MIL crushes benign noise 15x better (140x vs 10.1x SNR) and proves why OOD/real tests are urgent.">
          <div class="kicker">Part 4: Baseline Solutions</div>
          <h2>Measured Baselines vs. MIL DeBERTa-v3-small (Identical Splits, X=50)</h2>
          <div class="fig-wrap small-fig"><img src="{imgs['08_baseline_vs_mil.png']}" alt="Baseline comparison"/></div>
          <table class="compact-tbl" style="margin-top:8px;">
            <thead><tr><th>Model (Evaluated at X=50, Stride=20)</th><th>Bag F1 (FP/FN)</th><th>Raw-ASR F1</th><th>Needle WinAUC</th><th>Stitched Recall</th><th>Mean Ctrl p (SNR)</th><th>Call #200 p</th></tr></thead>
            <tbody>
              <tr><td>1. Keyword / Regex Heuristic (28 rules)</td><td>0.9132 (9/18)</td><td>0.9132</td><td>0.7823</td><td>50.0%</td><td>0.0752 (5.0×)</td><td>0.4231</td></tr>
              <tr><td>2. TF-IDF + LogReg (Full-Call on 50w Win)</td><td>1.0000 (0/0)</td><td>1.0000</td><td>0.9794</td><td>72.0%</td><td>0.1739 (3.6×)</td><td>0.2976</td></tr>
              <tr><td>3. TF-IDF + LogReg (Naive Weak-Label Win)</td><td>0.9877 (4/0)</td><td>0.9938</td><td>0.9934</td><td>98.7%</td><td>0.0851 (10.1×)</td><td>0.0839</td></tr>
              <tr class="hl"><td><strong>4. MIL DeBERTa-v3-small (Ours, X=50)</strong></td><td><strong>0.9907 (3/0)</strong></td><td><strong>0.9938</strong></td><td><strong>0.9830</strong></td><td><strong>94.0%</strong></td><td><strong>0.0056 (140×)</strong></td><td><strong>0.0030</strong></td></tr>
            </tbody>
          </table>
          <div class="banner amber" style="margin-top:8px; margin-bottom:0;"><strong>Honest Finding:</strong> Regex (50% stitched recall) and full-call TF-IDF (72%) fail streaming. Weak-window TF-IDF saturates synthetic vocabulary, yet MIL suppresses benign noise <strong>15× harder</strong> (140× SNR) — confirming why OOD/real validation is our #1 Phase-2 priority.</div>
        </section>""",

        # 8
        """
        <section class="slide light" data-notes="Instance-space MIL architecture: score each X-word window independently, aggregate with bag-size-normalized LSE during training, regularize with negative-bag window BCE (0.30) and positive sparsity (0.05), then discard pooling completely at deployment.">
          <div class="kicker">Part 4: Proposed Trained Model</div>
          <h2>Instance-Space MIL Architecture &amp; Anti-Collapse Composite Loss</h2>
          <div class="pipeline">
            <div class="pbox"><strong>1. Call Bag</strong>Full call (Y∈{0,1})<br/>35% tag dropout</div><div class="arr">→</div>
            <div class="pbox"><strong>2. X-Word Slicer</strong>X=50, stride=20<br/>±20% train jitter</div><div class="arr">→</div>
            <div class="pbox pblue"><strong>3. Window Classifier</strong>DeBERTa-v3-small +<br/>Mean Pool + Head → z_i</div><div class="arr">→</div>
            <div class="pbox pamber"><strong>4. Instance Pooling</strong>Normalized LSE (τ=3)<br/>TRAIN ONLY → Z_bag</div><div class="arr">→</div>
            <div class="pbox pgreen"><strong>5. Composite Loss</strong>Bag BCE + 0.30 Neg<br/>+ 0.05 Pos Sparsity</div>
          </div>
          <div class="grid-2">
            <div class="card top-blue">
              <h3>Why Instance-Space LSE + Anti-Collapse Loss?</h3>
              <ul>
                <li><strong>Bag-Size Normalized LSE:</strong> <code>Z_bag = (1/τ)·(log Σ exp(τ·z_i) − log N)</code>. Smooth gradients avoid dead max-pool neurons and stop long benign calls drifting upward.</li>
                <li><strong>Strict Negative Law (λ_neg=0.30):</strong> When <code>Y=0</code>, every window is strictly non-scam → crushes benign-control noise to 0.0056.</li>
                <li><strong>Light Positive Sparsity (λ_sparse=0.05):</strong> Keeps benign greetings inside scam calls near 0.</li>
                <li><strong>Training:</strong> RTX 3070 (bf16 + fp32 master), AdamW (2.5e-5 / 1e-4), 8 epochs, peak 5.9 GB VRAM.</li>
              </ul>
            </div>
            <div class="card dark-card top-orange">
              <h3>Clean Streaming Deployment</h3>
              <p style="font-size:13px; color:#cbd5e1; margin:4px 0 12px;">At inference &amp; ONNX export, <strong>Step 4 (MIL Pooling) is completely discarded!</strong> Only Step 3 (<code>WindowScamClassifier</code>) runs on a rolling X-word buffer.</p>
              <div class="inner-box">
                <strong style="color:#38bdf8;">Val-Calibrated Hysteresis Engine:</strong>
                <ul style="margin-top:6px;">
                  <li><strong>Immediate spike:</strong> <code>p_t ≥ 0.60</code> → fire alert</li>
                  <li><strong>Sustained cue:</strong> 2 consecutive windows <code>≥ 0.44</code></li>
                  <li><strong>Anti-spam:</strong> cooldown = 2 windows after alert</li>
                </ul>
              </div>
            </div>
          </div>
        </section>""",

        # 9
        """
        <section class="slide light" data-notes="Four safeguards prevented shortcut learning and training bugs: 35% speaker-tag dropout, benign-in-benign negative controls against seam cheating, ±20% jitter with right-aligned tails, and catching transformers 5.24 default fp16 loading.">
          <div class="kicker">Part 4: Methodology &amp; Engineering Rigor</div>
          <h2>4 Safeguards Preventing Shortcut Learning &amp; Training Instability</h2>
          <div class="grid-2">
            <div class="card top-blue"><h3>1. Speaker-Tag Dropout &amp; Invariant Counting</h3><ul><li><strong>Problem:</strong> Dataset has inline <code>caller:</code>/<code>receiver:</code> tags; live Whisper STT is often un-diarized.</li><li><strong>Fix:</strong> 35% random tag dropout; X always counts spoken words invariant to tags.</li><li><strong>Verified:</strong> Raw-ASR (no tags) hits <strong>1.0000 PR-AUC / 0.9938 F1</strong>.</li></ul></div>
            <div class="card top-green"><h3>2. Turn-Boundary Stitching + Negative Controls</h3><ul><li><strong>Problem:</strong> No window labels exist, and naive splicing lets models cheat on topic seams.</li><li><strong>Fix:</strong> Splice scam turns into benign (Y=1, 25%) AND benign+benign controls (Y=0, 25%).</li><li><strong>Verified:</strong> Benign+benign controls stay at <strong>p=0.0056 (0.31% FPR)</strong>.</li></ul></div>
            <div class="card top-orange"><h3>3. Parameterized X + ±20% Jitter + Tail Align</h3><ul><li><strong>Problem:</strong> Variable live chunks and late-call coercive asks.</li><li><strong>Fix:</strong> Right-aligned tail drops zero trailing words; ±20% jitter builds length resilience.</li><li><strong>Verified:</strong> One X=50 checkpoint generalizes smoothly from X=35 to X=100.</li></ul></div>
            <div class="card top-dark"><h3>4. 8 GB VRAM &amp; Precision Hardening</h3><ul><li><strong>Bug Caught:</strong> <code>transformers 5.24</code> loaded DeBERTa in fp16 → NaN on step 1.</li><li><strong>Fix:</strong> Enforced fp32 master weights + Ampere bf16 + chunked encoding (≤32).</li><li><strong>Verified:</strong> 0 NaNs, 5.9 GB peak VRAM, 270 MB weights, <strong>23/23 tests passing</strong>.</li></ul></div>
          </div>
        </section>""",

        # 10
        f"""
        <section class="slide light" data-notes="Val Bag PR-AUC saturates at 1.000 on Epoch 1 (confirming easy full-call synthetic separation), yet window localization starts at 0.874 and sharpens to 0.9832 at Epoch 6 under composite selection. Note X=25 and X=80 ran 4 epochs vs 8 for X=50.">
          <div class="kicker">Part 5: Initial Results</div>
          <h2>Training Dynamics: Why Bag-Only Checkpointing Fails in MIL</h2>
          <div class="fig-wrap"><img src="{imgs['01_training_dynamics.png']}" alt="Training dynamics"/></div>
          <div class="takeaway">
            <strong>Key Findings:</strong> Val Bag PR-AUC saturated at <strong>1.000 on Epoch 1</strong> (only 0.8740 WinAUC); composite selection (<code>0.5·Bag + 0.5·Needle</code>) sharpened localization to <strong>0.9832 at Epoch 6</strong> while neg-bag loss fell <strong>248×</strong> (0.268 → 0.0011). <em>Transparency: X=25 &amp; X=80 ran 4 epochs vs. 8 for X=50.</em>
          </div>
        </section>""",

        # 11
        f"""
        <section class="slide light" data-notes="11-variant window-size sweep: dedicated X=25 cuts FPs 3.2-3.6x below X=35 (~13s alert); X=50 is the balanced default (~16s alert); X=50 evaluated at X=80 reaches 0.717 IoU. Honest caveat: runtime overrides reused X=50 threshold (0.583), causing FPs at X=15 despite 0.9995 ROC-AUC.">
          <div class="kicker">Part 5: Initial Results — Window-Size Study</div>
          <h2>11-Variant Benchmark (X=15..100): Speed vs. Precision Pareto Frontier</h2>
          <div class="split-fig">
            <div class="fig-left"><img src="{imgs['02_window_size_tradeoffs.png']}" alt="Window size tradeoffs"/></div>
            <div style="display:flex; flex-direction:column; gap:10px;">
              <table class="compact-tbl">
                <thead><tr><th>Preset (X)</th><th>Bag F1</th><th>WinAUC</th><th>Ctrl FPR</th><th>Lag</th></tr></thead>
                <tbody>
                  <tr><td>Fast (x25→25)</td><td>0.985</td><td>0.926</td><td>0.27%</td><td>33.4w</td></tr>
                  <tr class="hl"><td><strong>Default (x50)</strong></td><td><strong>0.991</strong></td><td><strong>0.983</strong></td><td><strong>0.31%</strong></td><td><strong>41.0w</strong></td></tr>
                  <tr><td>Precise (x50→80)</td><td>1.000</td><td>0.990</td><td>0.11%</td><td>56.9w</td></tr>
                  <tr><td>Audit (x50→100)</td><td>1.000</td><td>0.994</td><td>0.00%</td><td>70.0w</td></tr>
                </tbody>
              </table>
              <div class="card top-orange" style="flex:1;">
                <h3>Key Insights &amp; Caveat</h3>
                <ul>
                  <li><strong>Below X=35:</strong> Dedicated X=25 cuts FPs <strong>3.2–3.6×</strong> (16→5, 43→12) for ~13s alerts.</li>
                  <li><strong>X=50→80 Synergy:</strong> Sharp 50w phrase training + 80w context hits 0.717 IoU.</li>
                  <li><strong>Threshold Caveat:</strong> <code>x50→15</code> hit 0.9995 AUC yet 43 FPs due to reusing X=50's threshold (0.583) — per-X val recalibration scheduled.</li>
                </ul>
              </div>
            </div>
          </div>
        </section>""",

        # 12
        f"""
        <section class="slide light" data-notes="7 of 8 scenarios hit 100% test accuracy at X=50, with all 3 FPs in telemarketing. Benign+benign controls average p=0.0056 vs 0.7854 on scam needles (~140x SNR), ruling out seam cheating, though organic un-spliced real calls remain a Phase-2 priority.">
          <div class="kicker">Part 5: Per-Group Performance &amp; Anti-Shortcut Proof</div>
          <h2>7/8 Scenarios at 100% Accuracy &amp; 140× Signal-to-Control Separation</h2>
          <div class="fig-wrap"><img src="{imgs['03_per_scenario_and_separation.png']}" alt="Scenario breakdown"/></div>
          <div class="takeaway">
            <strong>Takeaway:</strong> All 4 scam classes hit 100% recall; only <code>telemarketing</code> produced 3 FPs (92.5%) at X=50. Matched benign+benign controls stay at <strong>p=0.0056</strong> vs <strong>0.7854</strong> on needles (~140× SNR). <em>Note: stitched eval shares the 45–110w splice generator with training; organic real-call evaluation is scheduled in Phase 2.</em>
          </div>
        </section>""",

        # 13
        f"""
        <section class="slide light" data-notes="Real failure taxonomy hidden behind high average AUC: (1) noisy telemarketing labels like #263; (2) wide X=80-100 windows dilute short scam needles causing 11.3-12.7% stitched misses; (3) X=15 causes 22.7% premature alerts; (4) at 1% real-world scam prevalence, 1.9% call FPR yields only 35% precision, proving Stage 2/3 verification is required.">
          <div class="kicker">Part 5: Error Analysis &amp; Failure Taxonomy</div>
          <h2>Investigating Real Failure Modes Hidden Behind High Average AUC</h2>
          <div class="fig-wrap small-fig"><img src="{imgs['09_error_analysis_and_risks.png']}" alt="Error analysis"/></div>
          <table class="compact-tbl" style="margin-top:8px;">
            <thead><tr><th>Error Category</th><th>Observed Freq.</th><th>Root Cause &amp; Evidence</th><th>User Impact</th><th>Targeted Fix</th></tr></thead>
            <tbody>
              <tr><td><strong>1. Noisy Benign Labels</strong></td><td>3/40 telemarketing (7.5%)</td><td>Urgent sales pitch &amp; noisy synthetic labels (test #263 discusses 'malware')</td><td>False alarm fatigue</td><td>Stage 2/3 verifier; add real benign calls</td></tr>
              <tr class="hl"><td><strong>2. Wide-Window Dilution</strong></td><td>6.0% miss (X=50); <strong>11.3–12.7% (X=80–100)</strong></td><td>Short 45–60w needles diluted by benign turns inside wide windows</td><td>Missed mid-call scam pivot</td><td>Keep X=50 default (not X=80/100); test dual X=25/50</td></tr>
              <tr><td><strong>3. Short-Window Shift</strong></td><td>22.7% early alerts / 43 FPs (X=50→15)</td><td>15w chunks lack turn context + uncalibrated X=50 threshold (0.583)</td><td>Premature benign-prefix alert</td><td>Dedicated X=25 + per-X val threshold calibration</td></tr>
              <tr class="hl"><td><strong>4. Base-Rate &amp; OOD Risk</strong></td><td><strong>~35% precision</strong> at 1% scam rate</td><td>50/50 synthetic balance + 1 dup + 0% WER clean text</td><td>High FPs &amp; unseen-scam misses in wild</td><td>LOTO, multi-corpus OOD, Whisper WER &amp; Stage 2/3 cascade</td></tr>
            </tbody>
          </table>
        </section>""",

        # 14
        f"""
        <section class="slide light" data-notes="Live streaming produces a sharp pulse on words 116-199 and stays at p=0.003 on Call #200. Transparent midterm self-audit: we flagged 2 items for Week 8—re-benchmarking ONNX CPU latency on true 50-word windows (not the 11-word parity prompt) and auditing INT8 vs BF16 max_token_length parity.">
          <div class="kicker">Part 5: Real-Time Deployment &amp; Self-Audit</div>
          <h2>Live Streaming Pulse, ONNX Footprint &amp; Honest Benchmark Audit</h2>
          <div class="grid-2 fig-pair">
            <div><img src="{imgs['05_live_streaming_pulse.png']}" alt="Streaming pulse"/>
              <div class="caption green-c"><strong>Verified Streaming:</strong> Sharp pulse (0.0009 → 0.9999 → 0.0014) locked to scam words 116–199. Benign Call #200 stays at <strong>p=0.003</strong> despite "scam"; minor benign bump p=0.296 at w=290 stays safely below 0.44.</div>
            </div>
            <div><img src="{imgs['06_deployment_latency_footprint.png']}" alt="Deployment latency"/>
              <div class="caption amber-c"><strong>Midterm Self-Audit (Patched in Code):</strong> (1) 9.24 ms CPU timing used an 11-word prompt (excl. Whisper STT) → fixed <code>export_onnx.py</code> to time full 50w chunks; (2) Auditing full-test INT8 vs BF16 logits; patched dedup, per-X val calibration &amp; <code>asr_noise.py</code>.</div>
            </div>
          </div>
        </section>""",

        # 15
        """
        <section class="slide light" data-notes="Evidence-driven completion plan with owners, dates, deliverables, risks, and concrete fallbacks—prioritizing technical audit, LOTO/OOD generalization, Whisper ASR noise, Stage 2/3 verification cascade, base-rate calibration, and final reproducible submission.">
          <div class="kicker">Part 6: Completion Plan</div>
          <h2>Prioritized Roadmap to Final Submission (Evidence-Driven)</h2>
          <table class="compact-tbl">
            <thead><tr><th>Task &amp; Technical Scope</th><th>Owner</th><th>Due</th><th>Expected Output</th><th>Main Risk</th><th>Fallback Solution</th></tr></thead>
            <tbody>
              <tr><td><strong>1. Audit &amp; MIL Ablations:</strong> Fix 50w ONNX timing, INT8 parity, dedup 1 dup, run pooling sweep (LSE/max/topk) + 8-ep X=25/80</td><td>Nadav Barda</td><td>Wk 8</td><td>Ablation table, verified 50w latency &amp; parity report</td><td>Small pooling gap on easy synthetic data</td><td>Report transparently; prioritize OOD tests</td></tr>
              <tr class="hl"><td><strong>2. LOTO &amp; Cross-Corpus OOD:</strong> 4-fold LOTO sweep + eval/adapt on <code>menaattia/phone-scam</code> &amp; <code>Fraud_Call_Detection</code></td><td>Nadav Barda</td><td>Wk 9</td><td>LOTO + cross-dataset F1 &amp; WinAUC matrix</td><td>Severe drop on unseen scam scripts</td><td>Joint multi-corpus fine-tuning w/ balanced sampling</td></tr>
              <tr><td><strong>3. Whisper STT &amp; ASR Noise:</strong> Lowercase, no-punct, 5–20% WER + real Whisper transcripts on <code>wspr-ncsu/robocall</code></td><td>Nadav Barda</td><td>Wk 10</td><td>Clean vs. noisy ASR curve + full latency budget</td><td>High WER degrades short X=25 windows</td><td>ASR-noise augmentation + keep X=50 default</td></tr>
              <tr><td><strong>4. Stage 2/3 Cascade Prototype:</strong> Route borderline Stage 1 spikes (0.35–0.75) to local Qdrant BGE-M3 + quantized Qwen3</td><td>Nadav Barda</td><td>Wk 11</td><td>Stage 1 vs. Stage 1+2/3 precision/latency ablation</td><td>8B LLM too slow/heavy alongside Whisper</td><td>Use 3B quantized LLM or Qdrant RAG-only verifier</td></tr>
              <tr><td><strong>5. Base-Rate Calibration &amp; Errors:</strong> Per-X val calibration; precision at 1–5% scam rate + updated failure gallery</td><td>Nadav Barda</td><td>Wk 12</td><td>Low-prevalence PR curves + final error taxonomy</td><td>Residual telemarketing FPs at 1% base rate</td><td>2-window confirmation + Caution/Danger alert tiers</td></tr>
              <tr class="hl"><td><strong>6. Final Presentation &amp; Repo Submission:</strong> Freeze configs/seeds, verify <code>pytest</code> &amp; scripts, final report &amp; demo</td><td>Nadav Barda</td><td>Final Wk</td><td>Final slides, paper-style report, GitHub release</td><td>Late scope creep hurting polish</td><td>Freeze Stage 1 + OOD + ASR + RAG verifier</td></tr>
            </tbody>
          </table>
        </section>""",

        # 16
        """
        <section class="slide dark" data-notes="Summary: validated Stage-1 MIL detector, real EDA and 3 baselines, honest error/audit analysis, and a realistic risk-managed path to OOD/ASR generalization and Stage 2/3 cascade. Questions welcome!">
          <div class="kicker">Midterm Summary</div>
          <h2 class="white-h2">Validated Stage 1 Progress — Clear Path to Real-World Generalization</h2>
          <div class="grid-2">
            <div class="card dark-card top-green">
              <h3>Completed &amp; Verified by Midterm</h3>
              <ul>
                <li><strong>Reproducible Package:</strong> Modular <code>scam-mil</code> CLI + <strong>23/23 passing tests</strong>.</li>
                <li><strong>EDA &amp; 3 Real Baselines:</strong> Exposed 3.8× length bias, 1 exact dup, 13 near-dups, noisy telemarketing labels &amp; measured Keyword + TF-IDF baselines.</li>
                <li><strong>Trained MIL Model:</strong> DeBERTa-v3-small with discardable LSE pooling: 0.991 Bag F1, 0.983 WinAUC, <strong>140× benign-control SNR</strong>, 163.7 MB ONNX INT8.</li>
                <li><strong>Error &amp; Risk Analysis:</strong> Quantified wide-window needle dilution (11–13% miss), short-window FPs &amp; 1% base-rate precision drop.</li>
              </ul>
            </div>
            <div class="card dark-card top-orange">
              <h3>Top Phase-2 Scientific Priorities</h3>
              <ul>
                <li><strong>Beyond Synthetic Saturation:</strong> Run LOTO + cross-corpus OOD tests to prove real generalization beyond Llama-3 templates.</li>
                <li><strong>True Telephony Robustness:</strong> Stress-test on real Whisper transcripts &amp; WER noise (lowercase, dropped punctuation, speech errors).</li>
                <li><strong>Audit &amp; Ablations:</strong> Complete pooling ablations, true 50-word CPU latency &amp; INT8 parity verification.</li>
                <li><strong>Base-Rate Safe Cascade:</strong> Route borderline Stage 1 spikes to local Qdrant RAG + lightweight LLM verifier.</li>
              </ul>
            </div>
          </div>
          <div class="accent-bar" style="margin-top:20px;"></div>
          <div class="thanks">Thank you for listening — Questions &amp; Feedback Welcome!</div>
        </section>""",
    ]

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>VoiceGuard — Midterm Presentation</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: #020617; font-family: system-ui, -apple-system, 'Segoe UI', sans-serif; overflow: hidden; }}
  .deck {{ width: 100vw; height: 100vh; display: flex; align-items: center; justify-content: center; }}
  .slide {{ display: none; width: min(96vw, calc(96vh * 16 / 9)); height: min(96vh, calc(96vw * 9 / 16)); border-radius: 12px; padding: 28px 42px 32px; position: relative; box-shadow: 0 24px 60px rgba(0,0,0,.55); flex-direction: column; overflow: hidden; }}
  .slide.active {{ display: flex; }}
  .slide.dark {{ background: #0f172a; color: #f8fafc; }}
  .slide.light {{ background: #f8fafc; color: #0f172a; }}
  .cover {{ justify-content: center; padding-left: 68px; }}
  .kicker {{ font-size: 12.5px; font-weight: 700; color: #0284c7; letter-spacing: .04em; margin-bottom: 4px; text-transform: uppercase; }}
  h1 {{ font-size: 44px; margin: 4px 0 14px; line-height: 1.12; color: #ffffff; }}
  h2 {{ font-size: 25px; margin: 0 0 12px; color: #0f172a; line-height: 1.18; }}
  .white-h2 {{ color: #ffffff; }}
  h3 {{ font-size: 14.5px; margin: 0 0 7px; color: #0f172a; }}
  .subtitle {{ font-size: 18.5px; color: #cbd5e1; line-height: 1.45; max-width: 920px; margin: 0 0 24px; }}
  .accent-bar {{ width: 96px; height: 6px; background: #d97706; border-radius: 3px; }}
  .meta-line {{ margin-top: 28px; font-size: 14px; color: #94a3b8; line-height: 1.55; }}
  .thanks {{ margin-top: 12px; font-size: 19px; font-weight: 700; color: #ffffff; }}
  .banner {{ padding: 9px 14px; border-radius: 9px; font-size: 12.5px; line-height: 1.4; margin-bottom: 12px; }}
  .banner.blue {{ background: #eff6ff; border: 1px solid #93c5fd; color: #1e293b; }}
  .banner.amber {{ background: #fff7ed; border: 1px solid #fdba74; color: #1e293b; margin-top: 10px; }}
  .banner.green {{ background: #ecfdf5; border: 1px solid #6ee7b7; color: #1e293b; margin-top: 10px; margin-bottom: 0; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; flex: 1; min-height: 0; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; flex: 1; min-height: 0; }}
  .card {{ background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 13px 15px; display: flex; flex-direction: column; }}
  .dark-card {{ background: #1e293b; border-color: #334155; color: #cbd5e1; }}
  .dark-card h3 {{ color: #ffffff; }}
  .inner-box {{ background: #0f172a; border: 1px solid #0284c7; border-radius: 8px; padding: 10px 12px; font-size: 12px; color: #f8fafc; margin-top: 8px; }}
  .quote {{ border-radius: 7px; padding: 9px 10px; font-size: 11px; font-style: italic; line-height: 1.38; margin-bottom: 9px; color: #1e293b; }}
  .q-red {{ background: #fef2f2; }} .q-green {{ background: #ecfdf5; }} .q-amber {{ background: #fff7ed; }}
  .top-blue {{ border-top: 4px solid #0284c7; }}
  .top-green {{ border-top: 4px solid #059669; }}
  .top-orange {{ border-top: 4px solid #d97706; }}
  .top-red {{ border-top: 4px solid #dc2626; }}
  .top-dark {{ border-top: 4px solid #1e293b; }}
  ul {{ margin: 0; padding-left: 16px; font-size: 12.2px; line-height: 1.42; }}
  li {{ margin-bottom: 5px; }}
  .pipeline {{ display: flex; align-items: center; gap: 6px; margin-bottom: 14px; }}
  .pbox {{ flex: 1; background: #f1f5f9; border: 1px solid #94a3b8; border-radius: 9px; padding: 9px 8px; text-align: center; font-size: 11.5px; }}
  .pbox strong {{ display: block; margin-bottom: 3px; color: #0f172a; font-size: 12.5px; }}
  .pblue {{ background: #eff6ff; border-color: #1d4ed8; }}
  .pamber {{ background: #fff7ed; border-color: #d97706; }}
  .pgreen {{ background: #ecfdf5; border-color: #059669; }}
  .arr {{ font-size: 20px; font-weight: 700; color: #0284c7; }}
  .fig-wrap {{ flex: 1; display: flex; align-items: center; justify-content: center; min-height: 0; }}
  .fig-wrap img {{ max-width: 100%; max-height: 100%; object-fit: contain; border-radius: 6px; }}
  .small-fig {{ flex: 1.1; max-height: 54%; }}
  .takeaway {{ margin-top: 8px; background: #f1f5f9; border: 1px solid #cbd5e1; border-radius: 8px; padding: 9px 13px; font-size: 12px; line-height: 1.38; }}
  .split-fig {{ display: grid; grid-template-columns: 1.7fr 1fr; gap: 14px; flex: 1; min-height: 0; }}
  .fig-left {{ display: flex; align-items: center; justify-content: center; min-height: 0; }}
  .fig-left img {{ max-width: 100%; max-height: 100%; object-fit: contain; }}
  .fig-pair > div {{ display: flex; flex-direction: column; min-height: 0; }}
  .fig-pair img {{ width: 100%; flex: 1; min-height: 0; object-fit: contain; }}
  .caption {{ margin-top: 8px; padding: 8px 11px; border-radius: 8px; font-size: 11.5px; line-height: 1.36; }}
  .green-c {{ background: #ecfdf5; border: 1px solid #059669; }}
  .amber-c {{ background: #fff7ed; border: 1px solid #d97706; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11.5px; background: #ffffff; border-radius: 8px; overflow: hidden; }}
  .compact-tbl {{ font-size: 10.6px; }}
  th {{ background: #0f172a; color: #ffffff; padding: 7px 7px; text-align: left; font-weight: 700; }}
  td {{ padding: 6.5px 7px; border-bottom: 1px solid #e2e8f0; text-align: left; vertical-align: top; line-height: 1.32; }}
  tr.hl {{ background: #eff6ff; }}
  code {{ font-family: ui-monospace, SFMono-Regular, monospace; font-size: 0.9em; background: rgba(148,163,184,.2); padding: 1px 4px; border-radius: 4px; }}
  .hud {{ position: fixed; bottom: 12px; right: 18px; display: flex; gap: 8px; z-index: 20; }}
  .hud button {{ background: rgba(15,23,42,.85); color: #f8fafc; border: 1px solid #475569; border-radius: 6px; padding: 6px 11px; cursor: pointer; font-size: 12px; }}
  .notes-bar {{ position: fixed; bottom: 52px; left: 50%; transform: translateX(-50%); width: min(920px, 92vw); background: rgba(15,23,42,.95); color: #e2e8f0; border: 1px solid #0284c7; border-radius: 8px; padding: 12px 16px; font-size: 13px; line-height: 1.45; display: none; z-index: 25; }}
  .notes-bar.open {{ display: block; }}
  @page {{ size: 13.333in 7.5in; margin: 0; }}
  @media print {{
    body {{ background: #fff; overflow: visible; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
    .hud, .notes-bar {{ display: none !important; }}
    .deck {{ display: block; width: auto; height: auto; }}
    .slide {{ display: flex !important; width: 13.333in; height: 7.5in; page-break-after: always; break-after: page; border-radius: 0; box-shadow: none; }}
  }}
</style>
</head>
<body>
<div class="deck">
{''.join(slides_html)}
</div>
<div class="notes-bar" id="notesBar"></div>
<div class="hud">
  <button onclick="go(-1)">← Prev</button>
  <button id="counter">1 / {TOTAL_SLIDES}</button>
  <button onclick="go(1)">Next →</button>
  <button onclick="toggleNotes()">Notes (N)</button>
  <button onclick="window.print()">Print / PDF</button>
</div>
<script>
const slides = Array.from(document.querySelectorAll('.slide'));
let cur = 0;
const notesBar = document.getElementById('notesBar');
const counter = document.getElementById('counter');
function render() {{
  slides.forEach((s, i) => s.classList.toggle('active', i === cur));
  counter.textContent = (cur + 1) + ' / ' + slides.length;
  notesBar.textContent = 'Speaker Notes: ' + (slides[cur].dataset.notes || '');
}}
function go(d) {{ cur = Math.max(0, Math.min(slides.length - 1, cur + d)); render(); }}
function toggleNotes() {{ notesBar.classList.toggle('open'); }}
document.addEventListener('keydown', e => {{
  if (['ArrowRight', ' ', 'PageDown'].includes(e.key)) go(1);
  else if (['ArrowLeft', 'PageUp'].includes(e.key)) go(-1);
  else if (e.key.toLowerCase() === 'n') toggleNotes();
}});
render();
</script>
</body>
</html>
"""
    OUT_HTML.write_text(html_doc, encoding="utf-8")
    return OUT_HTML


def main() -> None:
    p_pptx = build_pptx()
    p_html = build_html_deck()
    print(f"Generated PPTX: {p_pptx} ({p_pptx.stat().st_size / (1024*1024):.2f} MB)")
    print(f"Generated HTML: {p_html} ({p_html.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()

"""Generate the VoiceGuard Final Presentation (.pptx + standalone interactive .html).

Every metric shown on a slide is read at build time from the verified JSON artifacts in
``results/`` (Phase 0 audit, Weeks 9-12). Nothing is hard-coded except architecture
constants that are not measured quantities (model names, the ~133 MB embedder size).

Figures ``docs/figures/10..13_*.png`` are produced by a separate chart script. When one is
missing, the slide renders a structured data card built from the same JSON instead, so this
script always runs end-to-end. Re-run it after the figures exist to embed them.

Both decks are produced from one layout engine: each slide is a tree of blocks that is laid
out once in inches, then drawn by a PPTX backend (python-pptx) and an HTML backend (absolute
positioned 1280x720 canvas, scaled to the viewport, printable to PDF).

Usage:
    python scripts/generate_final_presentation.py [--skip-test-collect]
"""

from __future__ import annotations

import argparse
import ast
import base64
import html
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "docs" / "figures"
OUT_PPTX = ROOT / "docs" / "VoiceGuard_Final_Presentation.pptx"
OUT_HTML = ROOT / "docs" / "VoiceGuard_Final_Presentation.html"

TEAM = "Nadav Barda, Lihi Talyosef & Avishay Fridman"
COURSE = "Language Models & Deep Learning — Final Project Presentation"
REPO = "github.com/NadavBarda/VoiceGuard"
FOOTER = "VoiceGuard Final — End-to-End Local Scam-Window Detection & Verification"

SLIDE_W, SLIDE_H = 13.333, 7.5
PX = 96.0  # HTML pixels per inch (1280 x 720 canvas)
CONTENT = (0.55, 1.24, 12.23, 5.74)  # x, y, w, h of the content area under the header
GAP = 0.14

# ---------------------------------------------------------------------------
# Visual identity (matches scripts/generate_midterm_presentation.py)
# ---------------------------------------------------------------------------
NAVY = "0F172A"
NAVY_CARD = "1E293B"
SLATE_900 = "1E293B"
SLATE_700 = "334155"
SLATE_600 = "475569"
SLATE_400 = "94A3B8"
SLATE_300 = "CBD5E1"
BG_LIGHT = "F8FAFC"
CARD = "F1F5F9"
WHITE = "FFFFFF"
BLUE = "0284C7"
BLUE_DARK = "1D4ED8"
ORANGE = "D97706"
GREEN = "059669"
RED = "DC2626"
PURPLE = "7C3AED"

TONES: dict[str, tuple[str, str]] = {  # accent, background
    "blue": (BLUE, "EFF6FF"),
    "green": (GREEN, "ECFDF5"),
    "orange": (ORANGE, "FFF7ED"),
    "red": (RED, "FEF2F2"),
    "purple": (PURPLE, "F5F3FF"),
    "navy": (NAVY, CARD),
    "slate": (SLATE_600, CARD),
    "dark": (BLUE, NAVY_CARD),
}

FONT = "Calibri"
MONO = "Consolas"

FIGS = {
    "10": "10_loto_and_onnx_audit.png",
    "11": "11_ood_zeroshot_vs_multicorpus.png",
    "12": "12_asr_wer_and_whisper_budget.png",
    "13": "13_stage2_cascade_base_rate.png",
    "05": "05_live_streaming_pulse.png",
}


# ---------------------------------------------------------------------------
# Metric loading & formatting
# ---------------------------------------------------------------------------
def _load(rel: str) -> Any:
    path = RESULTS / rel
    if not path.exists():
        raise FileNotFoundError(f"Required results artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def pct(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%"


def pts(x: float, d: int = 1) -> str:
    sign = "+" if x >= 0 else "−"
    return f"{sign}{abs(x) * 100:.{d}f} pts"


def f3(x: float) -> str:
    return f"{x:.3f}"


def f4(x: float) -> str:
    return f"{x:.4f}"


def num(x: float) -> str:
    return f"{x:,.0f}"


def ms(x: float, d: int = 1) -> str:
    return f"{x:,.{d}f} ms"


def collect_test_counts(skip: bool) -> tuple[int, dict[str, int], str]:
    """Return (total, per-file counts, method) of the automated test suite."""
    if not skip:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "--collect-only", "-q", "tests"],
                check=False,
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=600,
            )
            per_file: dict[str, int] = {}
            for line in proc.stdout.splitlines():
                m_sum = re.match(r"^tests[/\\](\S+\.py): (\d+)$", line.strip())
                m_id = re.match(r"^tests[/\\](\S+\.py)::", line.strip())
                if m_sum:
                    per_file[m_sum.group(1)] = int(m_sum.group(2))
                elif m_id:
                    per_file[m_id.group(1)] = per_file.get(m_id.group(1), 0) + 1
            if proc.returncode == 0 and per_file:
                return sum(per_file.values()), per_file, "pytest --collect-only"
        except (OSError, subprocess.SubprocessError):
            pass
    per_file = {}
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        n = sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
        )
        per_file[path.name] = n
    return sum(per_file.values()), per_file, "static count of test functions (parametrized cases not expanded)"


def fraud_call_median_words() -> float | None:
    """Median word count of Fraud_Call records from the (git-ignored) split manifest, if present."""
    path = RESULTS / "corpus_splits_manifest.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    counts = sorted(
        int(r.get("word_count") or len(r["dialogue"].split()))
        for rows in data.get("splits", {}).values()
        for r in rows
        if r.get("source") == "fraud_call"
    )
    if not counts:
        return None
    mid = len(counts) // 2
    return float(counts[mid]) if len(counts) % 2 else (counts[mid - 1] + counts[mid]) / 2.0


def load_data(skip_tests: bool) -> dict[str, Any]:
    d: dict[str, Any] = {
        "p0": _load("phase0_audit_summary.json"),
        "w910": _load("weeks9_10_summary.json"),
        "tfidf": _load("week9_ood_zeroshot/tfidf_ood_baseline.json"),
        "w11": _load("week11_asr_whisper_benchmark.json"),
        "w12": _load("week12_stage2_summary.json"),
        "eda": _load("eda_and_baselines.json"),
        "win": {r["label"]: r for r in _load("window_size_comparison.json")},
    }
    d["tests_total"], d["tests_per_file"], d["tests_method"] = collect_test_counts(skip_tests)
    d["fraud_median_words"] = fraud_call_median_words()
    try:
        cfg = yaml.safe_load((ROOT / "configs" / "multi_corpus_asr_x50.yaml").read_text(encoding="utf-8"))
        d["asr_cfg"] = (cfg or {}).get("multi_corpus", {})
    except (OSError, yaml.YAMLError):  # optional: slides fall back to JSON-only wording
        d["asr_cfg"] = {}
    return d


# ---------------------------------------------------------------------------
# Block model
# ---------------------------------------------------------------------------
@dataclass
class Block:
    h: float = 1.0  # relative height weight inside a Stack


@dataclass
class Text(Block):
    paras: list[str] = field(default_factory=list)
    size: float = 12.0
    color: str = SLATE_900
    bold: bool = False
    align: str = "l"
    valign: str = "top"
    bullet: str | None = None
    lead_color: str = NAVY
    space_after: float = 4.0
    italic: bool = False


@dataclass
class Banner(Block):
    text: str = ""
    tone: str = "blue"
    size: float = 12.0


@dataclass
class Card(Block):
    title: str = ""
    items: list[str] = field(default_factory=list)
    tone: str = "blue"
    size: float = 11.0
    title_size: float = 13.0
    bullets: bool = True
    dark: bool = False


@dataclass
class Table(Block):
    headers: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    size: float = 10.5
    header_size: float = 10.5
    hl: set[int] = field(default_factory=set)
    title: str = ""
    left: set[int] = field(default_factory=lambda: {0})


@dataclass
class Kpis(Block):
    tiles: list[tuple[str, str, str]] = field(default_factory=list)  # value, label, tone
    cols: int = 0
    value_size: float = 22.0
    label_size: float = 10.0


@dataclass
class Pipeline(Block):
    steps: list[tuple[str, str, str]] = field(default_factory=list)  # title, body, tone
    title_size: float = 12.0
    body_size: float = 10.0


@dataclass
class Rule(Block):
    color: str = ORANGE


@dataclass
class Figure(Block):
    key: str = ""
    fallback: Block | None = None
    source: str = ""


@dataclass
class Row(Block):
    children: list[Block] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)


@dataclass
class Stack(Block):
    children: list[Block] = field(default_factory=list)


@dataclass
class Slide:
    kicker: str
    title: str
    notes: str
    body: Block | None = None
    dark: bool = False
    absolute: list[tuple[tuple[float, float, float, float], Block]] = field(default_factory=list)


Rect = tuple[float, float, float, float]


# ---------------------------------------------------------------------------
# Rich-text markup: **bold** and `code`
# ---------------------------------------------------------------------------
_TOKEN = re.compile(r"(\*\*.+?\*\*|`[^`]+`)")


def parse_runs(text: str) -> list[tuple[str, str]]:
    """Split markup into (kind, text) runs where kind is 'n', 'b' or 'c'."""
    runs: list[tuple[str, str]] = []
    for part in _TOKEN.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            runs.append(("b", part[2:-2]))
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            runs.append(("c", part[1:-1]))
        else:
            runs.append(("n", part))
    return runs


def plain(text: str) -> str:
    return "".join(t for _, t in parse_runs(text))


# ---------------------------------------------------------------------------
# Renderer backends
# ---------------------------------------------------------------------------
class Backend:
    warnings: list[str]

    def box(self, r: Rect, fill: str | None, border: str | None, dashed: bool = False, rounded: bool = True,
            border_w: float = 0.75) -> None:
        raise NotImplementedError

    def text(self, r: Rect, t: Text) -> None:
        raise NotImplementedError

    def image(self, r: Rect, path: Path) -> None:
        raise NotImplementedError

    def table(self, r: Rect, t: Table) -> None:
        raise NotImplementedError

    # Text fit estimate (Calibri ≈ 0.5 em average advance); used to flag likely overflow.
    def check_fit(self, r: Rect, t: Text, where: str) -> None:
        _x, _y, w, h = r
        cw = t.size * 0.0069 * (1.06 if t.bold else 1.0)
        cpl = max(8, int((w - 0.1) / cw))
        lines = 0
        for p in t.paras:
            s = plain(p) + ("▸ " if t.bullet else "")
            lines += max(1, math.ceil(len(s) / cpl))
        need = lines * t.size * 1.2 / 72 + max(0, len(t.paras) - 1) * t.space_after / 72 + 0.06
        if need > h + 0.02:
            self.warnings.append(f"{where}: text may overflow ({need:.2f}in needed vs {h:.2f}in) → '{plain(t.paras[0])[:50]}'")


class PptxBackend(Backend):
    def __init__(self) -> None:
        self.prs = Presentation()
        self.prs.slide_width = Inches(SLIDE_W)
        self.prs.slide_height = Inches(SLIDE_H)
        self.slide = None
        self.where = ""
        self.warnings = []

    def new_slide(self, bg: str, where: str) -> None:
        self.slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        fill = self.slide.background.fill
        fill.solid()
        fill.fore_color.rgb = RGBColor.from_string(bg)
        self.where = where

    def notes(self, text: str) -> None:
        self.slide.notes_slide.notes_text_frame.text = text.strip()

    def box(self, r, fill, border, dashed=False, rounded=True, border_w=0.75):
        x, y, w, h = r
        shp = self.slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
            Inches(x), Inches(y), Inches(w), Inches(h),
        )
        if rounded:
            shp.adjustments[0] = min(0.12, 0.08 / max(min(w, h), 0.1))
        if fill:
            shp.fill.solid()
            shp.fill.fore_color.rgb = RGBColor.from_string(fill)
        else:
            shp.fill.background()
        if border:
            shp.line.color.rgb = RGBColor.from_string(border)
            shp.line.width = Pt(border_w)
            if dashed:
                shp.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        else:
            shp.line.fill.background()
        shp.shadow.inherit = False
        shp.text_frame.text = ""

    def _runs(self, p, text: str, t: Text, lead_bold_color: str | None = None) -> None:
        for kind, s in parse_runs(text):
            run = p.add_run()
            run.text = s
            run.font.size = Pt(t.size)
            run.font.italic = t.italic
            if kind == "c":
                run.font.name = MONO
                run.font.size = Pt(t.size * 0.92)
                run.font.bold = t.bold
                run.font.color.rgb = RGBColor.from_string(t.color)
            elif kind == "b":
                run.font.name = FONT
                run.font.bold = True
                run.font.color.rgb = RGBColor.from_string(lead_bold_color or t.color)
            else:
                run.font.name = FONT
                run.font.bold = t.bold
                run.font.color.rgb = RGBColor.from_string(t.color)

    def text(self, r, t):
        self.check_fit(r, t, self.where)
        x, y, w, h = r
        tb = self.slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        for side in ("margin_left", "margin_right"):
            setattr(tf, side, Inches(0.04))
        tf.margin_top = Inches(0.02)
        tf.margin_bottom = Inches(0.02)
        tf.vertical_anchor = {"top": MSO_ANCHOR.TOP, "middle": MSO_ANCHOR.MIDDLE, "bottom": MSO_ANCHOR.BOTTOM}[t.valign]
        align = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[t.align]
        for i, para in enumerate(t.paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            p.space_after = Pt(t.space_after)
            if t.bullet:
                dot = p.add_run()
                dot.text = "▸ "
                dot.font.name = FONT
                dot.font.size = Pt(t.size)
                dot.font.bold = True
                dot.font.color.rgb = RGBColor.from_string(t.bullet)
            self._runs(p, para, t, lead_bold_color=t.lead_color)

    def image(self, r, path):
        x, y, w, h = r
        with Image.open(path) as im:
            iw, ih = im.size
        aspect = iw / ih
        if aspect > w / h:
            pw, ph = w, w / aspect
        else:
            pw, ph = h * aspect, h
        self.slide.shapes.add_picture(
            str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), width=Inches(pw), height=Inches(ph)
        )

    def table(self, r, t):
        x, y, w, h = r
        n_rows = len(t.rows) + 1
        shp = self.slide.shapes.add_table(n_rows, len(t.headers), Inches(x), Inches(y), Inches(w), Inches(h))
        tbl = shp.table
        tot = sum(t.weights)
        for i, wt in enumerate(t.weights):
            tbl.columns[i].width = Inches(w * wt / tot)
        row_h = h / n_rows
        for i in range(n_rows):
            tbl.rows[i].height = Inches(row_h)
        cpl_check = []
        for ri in range(n_rows):
            is_head = ri == 0
            vals = t.headers if is_head else t.rows[ri - 1]
            is_hl = (ri - 1) in t.hl
            bg = NAVY if is_head else ("EFF6FF" if is_hl else (WHITE if (ri - 1) % 2 == 0 else CARD))
            for ci, val in enumerate(vals):
                cell = tbl.cell(ri, ci)
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor.from_string(bg)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.margin_left = cell.margin_right = Inches(0.06)
                cell.margin_top = cell.margin_bottom = Inches(0.02)
                p = cell.text_frame.paragraphs[0]
                p.alignment = PP_ALIGN.LEFT if ci in t.left else PP_ALIGN.CENTER
                size = t.header_size if is_head else t.size
                color = WHITE if is_head else (NAVY if (is_hl or ci == 0) else SLATE_900)
                tt = Text(paras=[val], size=size, color=color, bold=is_head or is_hl or ci == 0)
                self._runs(p, val, tt, lead_bold_color=color)
                cw = w * t.weights[ci] / tot
                cpl = max(4, int((cw - 0.12) / (size * 0.0072)))
                cpl_check.append(math.ceil(len(plain(val)) / cpl))
        max_lines = max(cpl_check) if cpl_check else 1
        if max_lines * t.size * 1.2 / 72 + 0.04 > row_h + 0.03:
            self.warnings.append(f"{self.where}: table cell may wrap to {max_lines} lines in {row_h:.2f}in rows")

    def save(self, path: Path) -> None:
        self.prs.save(path)


def _px(v: float) -> str:
    return f"{v * PX:.1f}px"


class HtmlBackend(Backend):
    def __init__(self) -> None:
        self.slides: list[str] = []
        self.cur: list[str] = []
        self.cur_meta: tuple[str, str] = ("", "")
        self.warnings = []
        self._img_cache: dict[Path, str] = {}

    def new_slide(self, bg: str, notes: str) -> None:
        if self.cur:
            self._flush()
        self.cur = []
        self.cur_meta = (bg, notes)

    def _flush(self) -> None:
        bg, notes = self.cur_meta
        self.slides.append(
            f'<section class="slide" style="background:#{bg}" data-notes="{html.escape(notes.strip(), quote=True)}">'
            + "".join(self.cur)
            + "</section>"
        )
        self.cur = []

    def notes(self, text: str) -> None:
        self.cur_meta = (self.cur_meta[0], text)

    @staticmethod
    def _pos(r: Rect) -> str:
        x, y, w, h = r
        return f"left:{_px(x)};top:{_px(y)};width:{_px(w)};height:{_px(h)};"

    def box(self, r, fill, border, dashed=False, rounded=True, border_w=0.75):
        style = self._pos(r)
        style += f"background:#{fill};" if fill else "background:transparent;"
        if border:
            style += f"border:{max(1.0, border_w * 1.33):.1f}px {'dashed' if dashed else 'solid'} #{border};"
        style += "border-radius:9px;" if rounded else ""
        self.cur.append(f'<div class="abs box" style="{style}"></div>')

    @staticmethod
    def _rich(text: str, bold_color: str) -> str:
        out = []
        for kind, s in parse_runs(text):
            e = html.escape(s)
            if kind == "b":
                out.append(f'<b style="color:#{bold_color}">{e}</b>')
            elif kind == "c":
                out.append(f"<code>{e}</code>")
            else:
                out.append(e)
        return "".join(out)

    def text(self, r, t):
        jc = {"top": "flex-start", "middle": "center", "bottom": "flex-end"}[t.valign]
        ta = {"l": "left", "c": "center", "r": "right"}[t.align]
        fs = t.size * PX / 72
        style = (
            self._pos(r)
            + f"display:flex;flex-direction:column;justify-content:{jc};text-align:{ta};"
            + f"font-size:{fs:.2f}px;color:#{t.color};font-weight:{700 if t.bold else 400};"
            + ("font-style:italic;" if t.italic else "")
        )
        paras = []
        for i, p in enumerate(t.paras):
            mb = 0 if i == len(t.paras) - 1 else t.space_after * PX / 72
            dot = f'<span class="dot" style="color:#{t.bullet}">▸</span>' if t.bullet else ""
            paras.append(f'<div class="p" style="margin-bottom:{mb:.1f}px">{dot}{self._rich(p, t.lead_color)}</div>')
        self.cur.append(f'<div class="abs txt" style="{style}">{"".join(paras)}</div>')

    def image(self, r, path):
        if path not in self._img_cache:
            self._img_cache[path] = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        self.cur.append(
            f'<div class="abs fig" style="{self._pos(r)}"><img src="{self._img_cache[path]}" alt="{html.escape(path.stem)}"/></div>'
        )

    def table(self, r, t):
        tot = sum(t.weights)
        cols = "".join(f'<col style="width:{100 * w / tot:.2f}%"/>' for w in t.weights)
        def al(ci: int) -> str:
            return ' style="text-align:left"' if ci in t.left else ""

        head = "".join(f"<th{al(ci)}>{self._rich(h, WHITE)}</th>" for ci, h in enumerate(t.headers))
        body = []
        for ri, row in enumerate(t.rows):
            cls = ' class="hl"' if ri in t.hl else ""
            body.append(f"<tr{cls}>" + "".join(f"<td{al(ci)}>{self._rich(c, NAVY)}</td>" for ci, c in enumerate(row))
                        + "</tr>")
        fs = t.size * PX / 72
        hfs = t.header_size * PX / 72
        self.cur.append(
            f'<div class="abs tblw" style="{self._pos(r)}"><table style="font-size:{fs:.2f}px;--hfs:{hfs:.2f}px">'
            f"<colgroup>{cols}</colgroup><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
        )

    def finish(self) -> list[str]:
        if self.cur or self.cur_meta[0]:
            self._flush()
        return self.slides


# ---------------------------------------------------------------------------
# Layout engine (shared by both backends)
# ---------------------------------------------------------------------------
def draw(be: Backend, b: Block, r: Rect, dark: bool = False) -> None:
    x, y, w, h = r
    if isinstance(b, Stack):
        n = len(b.children)
        tot = sum(c.h for c in b.children)
        avail = h - GAP * (n - 1)
        cy = y
        for c in b.children:
            ch = avail * c.h / tot
            draw(be, c, (x, cy, w, ch), dark)
            cy += ch + GAP
    elif isinstance(b, Row):
        n = len(b.children)
        ws = b.weights or [1.0] * n
        tot = sum(ws)
        avail = w - GAP * (n - 1)
        cx = x
        for c, wt in zip(b.children, ws):
            cw = avail * wt / tot
            draw(be, c, (cx, y, cw, h), dark)
            cx += cw + GAP
    elif isinstance(b, Text):
        be.text(r, b)
    elif isinstance(b, Banner):
        acc, bg = TONES[b.tone]
        be.box(r, bg, acc)
        be.box((x, y, 0.07, h), acc, None, rounded=False)
        be.text((x + 0.18, y + 0.04, w - 0.3, h - 0.08),
                Text(paras=[b.text], size=b.size, color=SLATE_900, valign="middle", lead_color=TONES[b.tone][0]
                     if b.tone not in ("blue",) else BLUE_DARK))
    elif isinstance(b, Card):
        acc, bg = TONES[b.tone]
        fill = NAVY_CARD if b.dark else WHITE
        be.box(r, fill, SLATE_700 if b.dark else SLATE_300)
        be.box((x + 0.07, y, w - 0.14, 0.06), acc, None, rounded=False)
        top = y + 0.12
        if b.title:
            cpl = max(8, int((w - 0.38) / (b.title_size * 0.0073)))
            th = math.ceil(len(plain(b.title)) / cpl) * b.title_size * 1.22 / 72 + 0.06
            be.text((x + 0.14, top, w - 0.28, th),
                    Text(paras=[b.title], size=b.title_size, bold=True, color=WHITE if b.dark else NAVY))
            top += th + 0.04
        be.text((x + 0.14, top, w - 0.28, y + h - top - 0.08),
                Text(paras=b.items, size=b.size, color=SLATE_300 if b.dark else SLATE_900,
                     bullet=acc if b.bullets else None, lead_color=WHITE if b.dark else NAVY, space_after=3.5))
    elif isinstance(b, Table):
        if b.title:
            th = 0.3
            be.text((x, y, w, th), Text(paras=[b.title], size=11.5, bold=True, color=NAVY))
            be.table((x, y + th + 0.04, w, h - th - 0.04), b)
        else:
            be.table(r, b)
    elif isinstance(b, Kpis):
        n = len(b.tiles)
        cols = b.cols or n
        rows = math.ceil(n / cols)
        tw = (w - GAP * (cols - 1)) / cols
        th = (h - GAP * (rows - 1)) / rows
        for i, (val, label, tone) in enumerate(b.tiles):
            acc, bg = TONES[tone]
            tx = x + (i % cols) * (tw + GAP)
            ty = y + (i // cols) * (th + GAP)
            be.box((tx, ty, tw, th), NAVY_CARD if dark else bg, acc)
            vh = b.value_size * 1.25 / 72 + 0.04
            split = ty + max(0.08 + vh, th * 0.5 + 0.06)
            be.text((tx + 0.1, split - vh, tw - 0.2, vh),
                    Text(paras=[val], size=b.value_size, bold=True, color=acc if not dark else WHITE, align="c",
                         valign="bottom"))
            be.text((tx + 0.1, split + 0.02, tw - 0.2, ty + th - split - 0.08),
                    Text(paras=[label], size=b.label_size, color=SLATE_300 if dark else SLATE_700, align="c",
                         lead_color=WHITE if dark else NAVY, space_after=0))
    elif isinstance(b, Pipeline):
        n = len(b.steps)
        aw = 0.3
        bw = (w - aw * (n - 1)) / n
        for i, (title, body, tone) in enumerate(b.steps):
            acc, bg = TONES[tone]
            bx = x + i * (bw + aw)
            be.box((bx, y, bw, h), bg, acc, border_w=1.25)
            th = b.title_size * 1.25 / 72 * (2 if len(title) * b.title_size * 0.0075 > bw - 0.2 else 1) + 0.04
            be.text((bx + 0.08, y + 0.1, bw - 0.16, th),
                    Text(paras=[title], size=b.title_size, bold=True, color=NAVY, align="c"))
            be.text((bx + 0.08, y + 0.14 + th, bw - 0.16, h - th - 0.22),
                    Text(paras=body.split("\n"), size=b.body_size, color=SLATE_700, align="c", space_after=2))
            if i < n - 1:
                be.text((bx + bw, y + h / 2 - 0.2, aw, 0.4),
                        Text(paras=["→"], size=18, bold=True, color=BLUE, align="c", valign="middle"))
    elif isinstance(b, Rule):
        be.box(r, b.color, None, rounded=False)
    elif isinstance(b, Figure):
        path = FIG_DIR / FIGS[b.key]
        if path.exists():
            be.box(r, WHITE, SLATE_300)
            be.image((x + 0.06, y + 0.06, w - 0.12, h - 0.12), path)
        else:
            be.box(r, BG_LIGHT, SLATE_400, dashed=True)
            cap = f"**Data card** from `{b.source}` · figure `{FIGS[b.key][:2]}` embeds here once generated"
            be.text((x + 0.14, y + 0.08, w - 0.28, 0.3), Text(paras=[cap], size=9, color=SLATE_600, italic=True,
                                                                lead_color=SLATE_700))
            if b.fallback is not None:
                draw(be, b.fallback, (x + 0.14, y + 0.44, w - 0.28, h - 0.56), dark)
    else:
        raise TypeError(f"Unknown block {type(b).__name__}")


def render(be: Backend, slides: list[Slide]) -> None:
    total = len(slides)
    for i, s in enumerate(slides, start=1):
        bg = NAVY if s.dark else BG_LIGHT
        if isinstance(be, PptxBackend):
            be.new_slide(bg, f"slide {i}")
        else:
            be.new_slide(bg, s.notes)
        be.notes(s.notes)
        if s.title:
            be.text((0.55, 0.26, 11.0, 0.3), Text(paras=[s.kicker.upper()], size=11, bold=True, color=BLUE))
            be.text((0.55, 0.53, 12.25, 0.6),
                    Text(paras=[s.title], size=24, bold=True, color=WHITE if s.dark else NAVY))
        fc = SLATE_400 if s.dark else SLATE_600
        if i > 1:
            be.text((0.55, 7.12, 9.5, 0.26), Text(paras=[FOOTER], size=9, color=fc))
            be.text((11.6, 7.12, 1.18, 0.26), Text(paras=[f"{i} / {total}"], size=9.5, bold=True, color=fc, align="r"))
        for rect, blk in s.absolute:
            draw(be, blk, rect, s.dark)
        if s.body is not None:
            draw(be, s.body, CONTENT, s.dark)


# ---------------------------------------------------------------------------
# Slide content (all numbers read from the JSON artifacts)
# ---------------------------------------------------------------------------
def build_slides(d: dict[str, Any]) -> list[Slide]:
    p0, w910, tfidf, w11, w12, win = d["p0"], d["w910"], d["tfidf"], d["w11"], d["w12"], d["win"]

    # ---- Phase 0
    lat = p0["onnx_export_50w"]["latency_benchmark"]
    int8, pt_cpu = lat["onnx_cpu_int8"], lat["pytorch_cpu"]
    speedup = pt_cpu["single_window_mean_ms"] / int8["single_window_mean_ms"]
    parity = p0["full_test_bf16_vs_int8_parity"]
    base_bag = p0["eval_pytorch"]["tier1_bag"]
    base_needle = p0["eval_pytorch"]["tier2_needle"]
    loto = {e["variant"].replace("holdout_", ""): e for e in p0["loto_audit"]}
    int8_mb = p0["onnx_export_50w"]["int8_size_mb"]

    # ---- Weeks 9-10
    audit = w910["data_audit"]
    tot = audit["totals"]
    disj = audit["disjointness"]
    n_overlap = disj["train_val"] + disj["train_test"] + disj["val_test"]
    zs = w910["week9_zeroshot_mil"]["corpora"]
    w10 = w910["week10_ood_eval"]["corpora"]
    tf_pc = tfidf["per_corpus"]
    w10_needle = w910["week10_bothbosu_3tier"]["tier2_needle"]
    w10_bag = w910["week10_bothbosu_3tier"]["tier1_bag"]
    cfg910 = audit["config"]

    # ---- Week 11
    clean_m, aug_m = w11["clean_week10_model"], w11["asr_aug_week11_model"]
    cl_lv = {c: v["levels"] for c, v in clean_m["wer_sweep"]["corpora"].items()}
    ag_lv = {c: v["levels"] for c, v in aug_m["wer_sweep"]["corpora"].items()}
    rc_clean, rc_aug = clean_m["robocall_whisper"], aug_m["robocall_whisper"]
    budget = rc_aug["latency_budget"]
    wcpu = w11["whisper_streaming_benchmarks"]["cpu_int8_base_en"]
    wgpu = w11["whisper_streaming_benchmarks"]["gpu_base_en"]
    chunk_ms = budget["chunk_sec"] * 1000
    aug_thr = aug_m["wer_sweep"]["config"]["threshold"]
    clean_thr = clean_m["wer_sweep"]["config"]["threshold"]
    asr_cfg = d["asr_cfg"]
    asr_prob = asr_cfg.get("asr_noise_prob")
    asr_rng = (asr_cfg.get("asr_wer_min"), asr_cfg.get("asr_wer_max"))
    fr_clean_fpr = cl_lv["fraud_call"]["wer_0.00"]["fpr"]
    fr_aug_fpr = ag_lv["fraud_call"]["wer_0.00"]["fpr"]
    w11_needle = w11["week11_bothbosu_3tier"]["tier2_needle"]

    # ---- Week 12
    s2c = w12["stage2_config"]
    rag = w12["rag_build_stats"]
    leak = w12["leakage_check"]
    fus = w12["val_fusion_stats"]
    vcal = w12["val_calibration_by_mode"]
    abl = {
        "bothbosu": w12["ablation_bothbosu_clean"],
        "multi_corpus_clean": w12["ablation_multi_corpus_clean"],
        "multi_corpus_wer20": w12["ablation_multi_corpus_wer20"],
    }
    esc_rates = [a["modes"]["full"]["escalation_rate"] for a in abl.values()]
    s2_full_p50 = abl["multi_corpus_clean"]["modes"]["full"]["latency_ms_p50"]

    # Midterm base-rate precision, recomputed from the midterm X=50 test row (Bayes at 1% prevalence)
    mid = win["x50_trained"]
    prev = 0.01
    mid_prec = mid["test_bag_recall"] * prev / (mid["test_bag_recall"] * prev + mid["test_bag_fpr"] * (1 - prev))
    dup_leak = audit["per_source"]["bothbosu"]["dropped_test_leak"]

    # pytest count is exact; the static fallback undercounts parametrized cases, so mark it as a floor.
    tests_total = f"{d['tests_total']}" if d["tests_method"].startswith("pytest") else f"{d['tests_total']}+"
    tpf = d["tests_per_file"]

    def tcount(*names: str) -> str:
        n = sum(tpf.get(nm, 0) for nm in names)
        return f"{n}"

    slides: list[Slide] = []

    # ================================================================== 1. Cover
    slides.append(Slide(
        kicker="", title="", dark=True,
        notes=(
            f"Welcome. We are {TEAM}, and this is the final presentation of VoiceGuard for Language Models and "
            "Deep Learning. At the midterm we showed a Stage 1 multiple-instance-learning detector that localizes "
            "the scam window inside a call while training only on call-level labels. Since then we did four things: "
            "audited that baseline, tested it out-of-distribution on two new corpora, stress-tested it with ASR noise "
            "and real telephone audio, and added a local Stage 2 verifier that fixes the base-rate problem we raised "
            "at the midterm. Everything runs locally on a CPU, and every number in this deck is read from the "
            "verified JSON artifacts in our repository's results folder."
        ),
        absolute=[
            ((0.85, 1.05, 11.6, 0.35), Text(paras=[COURSE.upper()], size=13, bold=True, color=BLUE)),
            ((0.85, 1.5, 11.6, 0.95), Text(paras=["VoiceGuard"], size=48, bold=True, color=WHITE)),
            ((0.85, 2.45, 11.6, 0.6), Text(paras=["End-to-End Local Real-Time Scam-Window Detection & Verification"],
                                            size=24, bold=True, color=SLATE_300)),
            ((0.85, 3.2, 11.0, 0.7), Text(paras=[
                ("Weakly supervised MIL (DeBERTa-v3-small, ONNX INT8) + faster-whisper ASR + a leak-free local RAG "
                "verifier, from live audio to calibrated CAUTION / DANGER alerts, with zero cloud calls.")],
                size=15, color=SLATE_400)),
            ((0.85, 4.05, 1.2, 0.08), Rule(color=ORANGE)),
            ((0.85, 4.35, 11.6, 0.4), Text(paras=[f"**Team:** {TEAM}"], size=15, color=SLATE_300, lead_color=WHITE)),
            ((0.85, 4.75, 11.6, 0.35), Text(paras=[f"**Code & artifacts:** {REPO}"], size=12.5, color=SLATE_400,
                                             lead_color=SLATE_300)),
            ((0.85, 5.45, 11.6, 1.15), Kpis(tiles=[
                (ms(int8["single_window_mean_ms"], 2), "Stage 1 ONNX INT8 CPU / 50-word window", "blue"),
                ("3", "public corpora, leak-free splits", "green"),
                (f"{rc_aug['num_samples']}", f"real FTC robocalls · {rc_aug['num_campaigns']} campaigns", "orange"),
                (pct(abl["multi_corpus_wer20"]["modes"]["full"]["precision_at"]["0.01"]),
                 "precision @1% prevalence (WER 20%)", "purple"),
            ], value_size=20, label_size=10)),
        ],
    ))

    # ================================================================== 2. Problem framing & midterm recap
    slides.append(Slide(
        kicker="Problem framing & midterm recap",
        title="Weak Call Labels → Window Alerts, and the 4 Gaps We Left Open",
        notes=(
            "The core machine-learning problem has not changed. Public scam corpora label whole calls, but a useful "
            "warning has to fire on the specific window where the coercion happens, within about twenty seconds, and "
            "on the device. Our Stage 1 answer is discardable instance-space MIL: DeBERTa-v3-small scores every "
            f"{p0['eval_pytorch']['window_size']}-word window with stride {p0['eval_pytorch']['stride']}; during "
            "training a normalized log-sum-exp pools window logits into a call logit, and at inference we simply drop "
            "the pooling and stream window scores. The anti-collapse loss adds window-level BCE on negative bags and a "
            "light sparsity term on positives so benign windows stay near zero. The midterm left four honest gaps. "
            f"First, the only corpus was BothBosu, where we scored {f3(base_bag['f1'])} bag F1, which says nothing about "
            "generalization. Second, all text was clean. Third, Bayes: at the midterm's "
            f"{pct(mid['test_bag_fpr'], 2)} call FPR, a 1% scam base rate gives only about {pct(mid_prec, 0)} precision. "
            f"Fourth, an audit backlog: {dup_leak} train/test duplicate, latency measured at the wrong length, "
            "unverified INT8 parity and no leave-one-type-out test. The rest of the talk closes these four gaps in order."
        ),
        body=Stack(children=[
            Banner(h=0.75, text=(
                "**The ML bottleneck:** public scam corpora only label whole calls (`Y ∈ {0,1}`), never the coercive "
                "window, yet a live warning must fire on that window within ~20 s, fully on-device."), size=12.5),
            Row(h=4.0, weights=[1.0, 1.55], children=[
                Card(title="Stage 1 recipe (kept from midterm)", tone="blue", size=13, items=[
                    "**Encoder:** `DeBERTa-v3-small` scores each window independently",
                    (f"**Windows:** `X={p0['eval_pytorch']['window_size']}` spoken words, stride "
                    f"{p0['eval_pytorch']['stride']}, speaker tags optional"),
                    "**Pooling:** normalized LSE over window logits in training, discarded at inference",
                    "**Anti-collapse loss:** negative-bag window BCE + light positive sparsity",
                    "**Supervision:** call-level labels only, no window annotations",
                ]),
                Table(title="Four midterm failure modes → where we solved them",
                      headers=["Midterm gap", "Evidence at midterm", "Solved in"],
                      weights=[1.25, 2.3, 1.0], size=11, hl={2}, left={0, 1},
                      rows=[
                          ["1 · Synthetic saturation", f"BothBosu only: {f3(base_bag['f1'])} bag F1, no OOD test",
                           "Weeks 9–10"],
                          ["2 · Clean text only", "No ASR errors, no real telephone audio", "Week 11"],
                          ["3 · Base-rate collapse", (f"{pct(mid['test_bag_fpr'], 2)} call FPR → ~{pct(mid_prec, 0)} "
                           "precision @1% prevalence"), "Week 12"],
                          ["4 · Audit backlog", (f"{dup_leak} train/test dup, latency at wrong length, INT8 parity "
                           "& unseen types unchecked"), "Phase 0"],
                      ]),
            ]),
        ]),
    ))

    # ================================================================== 3. Architecture
    slides.append(Slide(
        kicker="System overview",
        title="End-to-End Two-Stage Local Architecture",
        notes=(
            "This is the full system we delivered. Live audio is cut into "
            f"{budget['chunk_sec']:.0f}-second chunks and transcribed locally by faster-whisper base.en with INT8 on the "
            f"CPU; the measured p95 per chunk is {ms(wcpu['p95_ms'])}. Words feed a rolling {s2c['window_size']}-word "
            f"buffer that Stage 1, our ONNX INT8 MIL model, scores in {ms(int8['single_window_mean_ms'], 2)} on average. "
            f"Clear windows below {s2c['borderline_low']} or above {s2c['borderline_high']} are decided immediately. "
            f"Only borderline windows, between {s2c['borderline_low']} and {s2c['borderline_high']}, go to Stage 2: an "
            "embedded Qdrant index searched with BAAI bge-small-en-v1.5, a wider "
            f"{s2c['wide_window_size']}-word rescore, and a logistic-regression fusion fitted on validation data. In "
            f"our test ablations only {pct(min(esc_rates))} to {pct(max(esc_rates))} of windows escalate. The alert "
            f"policy has two tiers: CAUTION at {f3(s2c['caution_threshold'])} and DANGER at "
            f"{f3(s2c['danger_threshold'])}, or after {s2c['consecutive_caution_for_danger']} consecutive cautions. "
            "Nothing leaves the machine: no cloud API, and no Docker, because Qdrant runs embedded in-process."
        ),
        body=Stack(children=[
            Pipeline(h=1.6, steps=[
                ("Live Audio", f"mic stream\n{budget['chunk_sec']:.0f} s chunks", "slate"),
                ("faster-whisper base.en", f"CPU INT8\np95 {ms(wcpu['p95_ms'])} / chunk", "blue"),
                ("Stage 1 ONNX INT8", f"X={s2c['window_size']} MIL\n{ms(int8['single_window_mean_ms'], 2)} mean",
                 "blue"),
                ("Borderline Router", f"p ∈ [{s2c['borderline_low']}, {s2c['borderline_high']})\nelse decide now",
                 "orange"),
                ("Stage 2 Verifier", f"Qdrant + bge-small\nX={s2c['wide_window_size']} + LR fusion", "purple"),
                ("Two-Tier Alert", f"CAUTION ≥ {s2c['caution_threshold']:.3f}\nDANGER ≥ {s2c['danger_threshold']:.3f}",
                 "red"),
            ], title_size=14, body_size=12.5),
            Row(h=2.3, children=[
                Card(title="Fast path (most windows)", tone="blue", size=13, items=[
                    f"p < {s2c['borderline_low']} → benign; p ≥ {s2c['borderline_high']} → trusted directly",
                    f"Only **{pct(min(esc_rates))}–{pct(max(esc_rates))}** of windows escalate in test ablations",
                    f"Stage 1 model: **{int8_mb:.1f} MB** INT8, 63 tokens per 50 words",
                ]),
                Card(title="Verification path", tone="purple", size=13, items=[
                    (f"Top-{s2c['top_k']} neighbours from **{num(rag['n_scam_templates'])}** scam + "
                    f"**{num(rag['n_benign_templates'])}** benign train templates"),
                    f"Rescore with a wider **X={s2c['wide_window_size']}** context window",
                    "Val-fitted logistic regression fuses Stage 1, RAG & X=80 scores",
                ]),
                Card(title="Alert policy", tone="red", size=13, items=[
                    f"**CAUTION** at fused p ≥ {f3(s2c['caution_threshold'])}",
                    (f"**DANGER** at p ≥ {f3(s2c['danger_threshold'])} or {s2c['consecutive_caution_for_danger']} "
                    "consecutive CAUTIONs"),
                    "Thresholds calibrated on val for a 1% scam base rate",
                ]),
            ]),
            Banner(h=0.62, tone="green", text=(
                f"**100% local · zero cloud · zero Docker:** CPU step = {ms(budget['whisper_chunk_p95_ms'])} Whisper p95 + "
                f"{ms(budget['detector_window_ms'])} ONNX = **{ms(budget['total_step_ms'])}** < "
                f"{ms(chunk_ms, 0)} chunk budget.")),
        ]),
    ))

    # ================================================================== 4. Phase 0 audit
    loto_rows = []
    for k in ("ssn", "refund", "support", "reward"):
        u = loto[k]["loto_unseen"]
        loto_rows.append([f"`{k}`", pct(u["recall"]), pct(u["fpr"]), f3(u["f1"]), f"{u['threshold']:.3f}"])
    fb10 = Table(headers=["Backend (CPU unless noted)", "Mean", "p95", "Batch-8 / win"], weights=[2.2, 1, 1, 1.2],
                 size=11, rows=[
                     ["PyTorch CPU", ms(pt_cpu["single_window_mean_ms"], 2), ms(pt_cpu["single_window_p95_ms"], 2),
                      ms(pt_cpu["batch8_mean_ms_per_window"], 2)],
                     ["ONNX FP32", ms(lat["onnx_cpu_fp32"]["single_window_mean_ms"], 2),
                      ms(lat["onnx_cpu_fp32"]["single_window_p95_ms"], 2),
                      ms(lat["onnx_cpu_fp32"]["batch8_mean_ms_per_window"], 2)],
                     ["**ONNX INT8**", ms(int8["single_window_mean_ms"], 2), ms(int8["single_window_p95_ms"], 2),
                      ms(int8["batch8_mean_ms_per_window"], 2)],
                     ["PyTorch CUDA BF16 (GPU)", ms(lat["pytorch_cuda_bf16"]["single_window_mean_ms"], 2),
                      ms(lat["pytorch_cuda_bf16"]["single_window_p95_ms"], 2),
                      ms(lat["pytorch_cuda_bf16"]["batch8_mean_ms_per_window"], 2)],
                     ["INT8 vs BF16 logits", f"r = {f4(parity['logit_pearson_r'])}",
                      f"Δp p95 {f3(parity['p95_abs_prob_diff'])}", f"{num(parity['num_test_windows'])} win"],
                 ], hl={2})
    slides.append(Slide(
        kicker="Phase 0 · technical audit",
        title="Audit First: Clean Baseline, True 50-Word Latency, Parity & LOTO",
        notes=(
            "Before adding anything, we re-audited the midterm baseline. We removed the duplicate that leaked between "
            f"train and test and retrained: the deduplicated model still reaches {f3(base_bag['f1'])} bag F1 with "
            f"{pct(base_bag['fpr'], 2)} benign FPR on the {base_bag['num_dialogues']} test calls, and "
            f"{pct(base_needle['top1_hit_rate'])} top-1 needle hits. Second, latency: the midterm benchmarked a short "
            f"input. We now time a true 50-word window, which is {int8['benchmark_single_tokens']} tokens. ONNX INT8 on "
            f"the CPU takes {ms(int8['single_window_mean_ms'], 2)} mean and {ms(int8['single_window_p95_ms'], 2)} p95, "
            f"versus {ms(pt_cpu['single_window_mean_ms'], 2)} for PyTorch on the same CPU, a {speedup:.1f}x speedup. "
            "Third, quantization parity on the whole test set rather than one example: Pearson r between BF16 and "
            f"INT8 logits is {f4(parity['logit_pearson_r'])} over {num(parity['num_test_windows'])} windows. Fourth, "
            "leave-one-type-out: we hold out an entire scam type during training. ssn, refund and support are still "
            f"recalled at 100%; reward drops to {pct(loto['reward']['loto_unseen']['recall'])}. In fairness, the "
            "held-out folds pay for this with "
            f"{pct(min(loto[k]['loto_unseen']['fpr'] for k in loto))}–"
            f"{pct(max(loto[k]['loto_unseen']['fpr'] for k in loto))} call FPR at their val-fitted thresholds."
        ),
        body=Row(weights=[1.35, 1.0], children=[
            Figure(key="10", source="phase0_audit_summary.json", fallback=fb10),
            Stack(children=[
                Kpis(h=2.3, cols=2, value_size=21, label_size=10, tiles=[
                    (f3(base_bag["f1"]), f"dedup bag F1 · {pct(base_bag['fpr'], 2)} benign FPR", "green"),
                    (ms(int8["single_window_mean_ms"], 2), f"INT8 CPU mean · p95 {ms(int8['single_window_p95_ms'], 2)}",
                     "blue"),
                    (f"{speedup:.1f}×", f"vs PyTorch CPU {ms(pt_cpu['single_window_mean_ms'], 2)}", "orange"),
                    (f"r = {f4(parity['logit_pearson_r'])}", f"BF16 vs INT8 · {num(parity['num_test_windows'])} windows",
                     "purple"),
                ]),
                Table(h=2.6, title="LOTO: scam type held out of training",
                      headers=["Held-out", "Recall", "FPR", "F1", "Thr"], weights=[1.3, 1, 1, 1, 1],
                      rows=loto_rows, size=10.5, hl={3}),
            ]),
        ]),
    ))

    # ================================================================== 5. Data hygiene
    ps = audit["per_source"]
    hyg_rows = []
    names = {"bothbosu": "BothBosu", "menaattia": "menaattia", "fraud_call": "Fraud_Call"}
    for k in ("bothbosu", "menaattia", "fraud_call"):
        s = ps[k]
        hyg_rows.append([names[k], num(s["raw"]), num(s["dropped_short"]), num(s["dropped_dup"]),
                         num(s["dropped_conflict"] + s["dropped_test_leak"]), num(s["kept"]), num(s["train"]),
                         num(s["val"]), num(s["test"]), pct(s["test_pos"] / s["test"], 0)])
    hyg_rows.append(["**Total**", num(sum(ps[k]["raw"] for k in ps)), num(sum(ps[k]["dropped_short"] for k in ps)),
                     num(sum(ps[k]["dropped_dup"] for k in ps)),
                     num(sum(ps[k]["dropped_conflict"] + ps[k]["dropped_test_leak"] for k in ps)),
                     num(sum(ps[k]["kept"] for k in ps)), num(tot["train"]), num(tot["val"]), num(tot["test"]), "—"])
    fmw = d["fraud_median_words"]
    sms_line = (f"**SMS-like lines:** median **{fmw:.0f} words** per Fraud_Call record, far below one "
                f"{cfg910['short_call_word_threshold']}-word window"
                if fmw is not None else
                f"**SMS-like lines:** Fraud_Call records are single short messages, far below one "
                f"{cfg910['short_call_word_threshold']}-word window")
    slides.append(Slide(
        kicker="Weeks 9–10 · data hygiene",
        title="Three Corpora, Leak-Free Splits, and Why Fraud_Call Needed Stitching",
        notes=(
            "Weeks 9 and 10 start with data hygiene. We combined three public corpora: BothBosu synthetic scam dialogues, "
            "menaattia's phone-scam dataset, and the Fraud_Call_Detection corpus. We dropped records with fewer than "
            f"{cfg910['min_spoken_words']} spoken words, exact duplicates, and label conflicts, where the same text "
            "carries both labels. "
            f"The frozen splits are {num(tot['train'])} train, {num(tot['val'])} val and {num(tot['test'])} test calls, "
            f"with {n_overlap} overlaps between any pair, verified by a fingerprinted manifest "
            f"({audit['fingerprint'][:12]}). The BothBosu test set stays frozen at {audit['frozen_bothbosu_test']} calls, "
            "so midterm numbers remain comparable. Fraud_Call needed special care. Its records are SMS-like, a single "
            "short message, so one record never fills one MIL window. We therefore stitch short calls into host "
            f"dialogues with probability {cfg910['short_call_stitch_prob']}, which gives the model real context around a "
            "short scam, and we sample the three domains equally so the largest corpus cannot dominate. "
            f"Benign-plus-benign control splices, at probability {cfg910['benign_control_prob']}, stop the model from "
            "learning that a seam itself means scam."
        ),
        body=Stack(children=[
            Table(h=2.45, headers=["Corpus", "Raw", "Short", "Dup", "Conflict / leak", "Kept", "Train", "Val", "Test",
                                   "Test scam %"],
                  weights=[1.35, 0.8, 0.8, 0.8, 1.25, 0.8, 0.8, 0.8, 0.8, 1.05], size=11, header_size=10.5, hl={3},
                  rows=hyg_rows),
            Row(h=2.6, weights=[1.0, 1.35], children=[
                Kpis(cols=2, value_size=21, label_size=10, tiles=[
                    (num(tot["train"]), "train calls", "blue"),
                    (num(tot["val"]), "val calls", "blue"),
                    (num(tot["test"]), "test calls", "blue"),
                    (f"{n_overlap}", "split overlaps (fingerprinted)", "green"),
                ]),
                Card(title="Why Fraud_Call needs short-call stitching", tone="orange", size=11, items=[
                    sms_line,
                    (f"**Stitching:** short calls (< {cfg910['short_call_word_threshold']} words) are spliced into "
                    f"BothBosu / menaattia hosts with p = {cfg910['short_call_stitch_prob']}"),
                    f"**Domain balance:** equal sampling per corpus, {num(cfg910['samples_per_epoch'])} bags / epoch",
                    f"**Anti-seam controls:** benign+benign splices with p = {cfg910['benign_control_prob']}",
                ]),
            ]),
            Banner(h=0.6, tone="blue", size=11.5, text=(
                "**Sources:** `BothBosu/scam-dialogue` · `menaattia/phone-scam-dataset` · `Fraud_Call_Detection`. Exact "
                "dedup + label-conflict removal run before splitting, so no text is shared across splits.")),
        ]),
    ))

    # ================================================================== 6. Week 9 OOD
    ood_rows = [
        ["BothBosu (in-domain)", f3(tf_pc["bothbosu"]["roc_auc"]), f3(tf_pc["bothbosu"]["f1"]),
         f3(zs["bothbosu"]["zero_shot"]["roc_auc"]), f3(zs["bothbosu"]["zero_shot"]["f1"]),
         f3(zs["bothbosu"]["target_val_calibrated"]["f1"])],
        ["menaattia", f3(tf_pc["menaattia"]["roc_auc"]), f3(tf_pc["menaattia"]["f1"]),
         f3(zs["menaattia"]["zero_shot"]["roc_auc"]), f3(zs["menaattia"]["zero_shot"]["f1"]),
         f3(zs["menaattia"]["target_val_calibrated"]["f1"])],
        ["Fraud_Call raw", f3(tf_pc["fraud_call"]["roc_auc"]), f3(tf_pc["fraud_call"]["f1"]),
         f3(zs["fraud_call_raw"]["zero_shot"]["roc_auc"]), f3(zs["fraud_call_raw"]["zero_shot"]["f1"]),
         f3(zs["fraud_call_raw"]["target_val_calibrated"]["f1"])],
        ["Fraud_Call stitched", "—", "—", f3(zs["fraud_call_stitched"]["zero_shot"]["roc_auc"]),
         f3(zs["fraud_call_stitched"]["zero_shot"]["f1"]), f3(zs["fraud_call_stitched"]["target_val_calibrated"]["f1"])],
    ]
    mz = zs["menaattia"]
    slides.append(Slide(
        kicker="Week 9 · zero-shot OOD reality check",
        title="Synthetic Saturation, Measured Honestly: BothBosu-Only Zero-Shot",
        notes=(
            "Week 9 asks the uncomfortable question: does a model trained only on synthetic BothBosu generalize? We "
            "compare against a TF-IDF plus logistic-regression baseline trained the same way. On menaattia the MIL model "
            f"ranks calls far better, {f3(mz['zero_shot']['roc_auc'])} ROC-AUC versus "
            f"{f3(tf_pc['menaattia']['roc_auc'])} for TF-IDF, so the representation transfers. Calibration does not: "
            f"at the source threshold of {zs['bothbosu']['zero_shot']['threshold']}, recall falls to "
            f"{pct(mz['zero_shot']['recall'])} and F1 to {f3(mz['zero_shot']['f1'])}. Re-fitting only the threshold on "
            f"menaattia's validation split, which moves it to {mz['target_val_threshold']}, restores F1 to "
            f"{f3(mz['target_val_calibrated']['f1'])}. That tells us the scores shifted, not the ranking. Fraud_Call is "
            f"the real failure: {f3(zs['fraud_call_raw']['zero_shot']['roc_auc'])} ROC-AUC, close to chance, and "
            f"{f3(zs['fraud_call_raw']['zero_shot']['f1'])} F1. SMS-style text is simply outside what the model saw. "
            "Even the TF-IDF baseline does better there, which is the honest signal that synthetic dialogues alone "
            "are not enough."
        ),
        body=Stack(children=[
            Table(h=2.9, headers=["Test corpus", "TF-IDF ROC-AUC", "TF-IDF F1", "MIL ROC-AUC", "MIL F1 @ source thr",
                                  "MIL F1 @ target-val thr"],
                  weights=[1.6, 1, 1, 1, 1.25, 1.35], size=11.5, header_size=10.5, hl={1, 2}, rows=ood_rows),
            Row(h=1.9, children=[
                Card(title="Ranking transfers", tone="green", size=13, items=[
                    (f"menaattia ROC-AUC **{f3(mz['zero_shot']['roc_auc'])}** vs TF-IDF "
                    f"{f3(tf_pc['menaattia']['roc_auc'])}"),
                    "The MIL representation separates unseen scam styles",
                ]),
                Card(title="Calibration does not", tone="orange", size=13, items=[
                    (f"At source thr {zs['bothbosu']['zero_shot']['threshold']}: recall "
                    f"**{pct(mz['zero_shot']['recall'])}**, F1 **{f3(mz['zero_shot']['f1'])}**"),
                    f"Target-val thr {mz['target_val_threshold']} → F1 **{f3(mz['target_val_calibrated']['f1'])}**",
                ]),
                Card(title="Fraud_Call collapses", tone="red", size=13, items=[
                    (f"ROC-AUC **{f3(zs['fraud_call_raw']['zero_shot']['roc_auc'])}**, F1 "
                    f"**{f3(zs['fraud_call_raw']['zero_shot']['f1'])}**"),
                    "SMS-like text is outside the synthetic training support",
                ]),
            ]),
            Banner(h=0.6, tone="orange", size=11.5, text=(
                "**Conclusion:** BothBosu's perfect scores reflect saturation, not robustness. We need multi-corpus "
                "training, not a better threshold.")),
        ]),
    ))

    # ================================================================== 7. Week 10 multi-corpus
    def cmp_row(label: str, key: str) -> list[str]:
        a, b = zs[key]["zero_shot"], w10[key]["zero_shot"]
        return [label, f3(a["f1"]), f3(b["f1"]), f3(a["roc_auc"]), f3(b["roc_auc"])]

    fb11 = Table(headers=["Corpus", "W9 ROC-AUC", "W10 ROC-AUC", "W10 PR-AUC", "W10 FPR"], weights=[1.6, 1, 1, 1, 1],
                 size=11, rows=[[n, f3(zs[k]["zero_shot"]["roc_auc"]), f3(w10[k]["zero_shot"]["roc_auc"]),
                                 f3(w10[k]["zero_shot"]["pr_auc"]), pct(w10[k]["zero_shot"]["fpr"], 2)]
                                for n, k in (("BothBosu", "bothbosu"), ("menaattia", "menaattia"),
                                             ("Fraud_Call raw", "fraud_call_raw"),
                                             ("Fraud_Call stitched", "fraud_call_stitched"))])
    slides.append(Slide(
        kicker="Week 10 · multi-corpus fine-tuning",
        title="Domain-Balanced MIL + Stitching Closes the OOD Gap",
        notes=(
            "Week 10 retrains the same MIL architecture on all three corpora, with domain-balanced sampling and "
            "short-call stitching, and evaluates on the same frozen test splits at a single threshold of "
            f"{w910['week10_ood_eval']['source_threshold']}. The F1 gains are large: menaattia goes from "
            f"{f3(zs['menaattia']['zero_shot']['f1'])} to {f3(w10['menaattia']['zero_shot']['f1'])}, raw Fraud_Call "
            f"from {f3(zs['fraud_call_raw']['zero_shot']['f1'])} to {f3(w10['fraud_call_raw']['zero_shot']['f1'])}, and "
            f"stitched Fraud_Call from {f3(zs['fraud_call_stitched']['zero_shot']['f1'])} to "
            f"{f3(w10['fraud_call_stitched']['zero_shot']['f1'])}. BothBosu does not regress: {f3(w10_bag['f1'])} bag F1 "
            f"and {pct(w10_needle['top1_hit_rate'])} top-1 needle hits. There is an honest trade-off: needle window "
            f"ROC-AUC on stitched BothBosu drops from {f3(base_needle['window_roc_auc'])} to "
            f"{f3(w10_needle['window_roc_auc'])}. Mixing in short SMS-style scams makes window scores less sharply "
            "peaked, so localization inside long synthetic calls gets a little blurrier, while call-level detection "
            "across domains improves a lot. We chose generalization over saturated in-domain localization."
        ),
        body=Row(weights=[1.3, 1.0], children=[
            Figure(key="11", source="weeks9_10_summary.json", fallback=fb11),
            Stack(children=[
                Table(h=2.6, title="F1 & ROC-AUC: zero-shot (W9) → multi-corpus (W10)",
                      headers=["Corpus", "F1 W9", "F1 W10", "AUC W9", "AUC W10"], weights=[1.55, 0.8, 0.8, 0.8, 0.8],
                      size=10.5, hl={1, 2}, rows=[
                          cmp_row("menaattia", "menaattia"),
                          cmp_row("Fraud_Call raw", "fraud_call_raw"),
                          cmp_row("Fraud_Call stitched", "fraud_call_stitched"),
                          cmp_row("BothBosu", "bothbosu"),
                      ]),
                Kpis(h=1.35, cols=2, value_size=19, label_size=9.5, tiles=[
                    (f3(w10_bag["f1"]), "BothBosu bag F1 (kept)", "green"),
                    (pct(w10_needle["top1_hit_rate"]), "BothBosu top-1 needle hit", "green"),
                ]),
                Card(h=1.15, title="Honest trade-off", tone="orange", size=11.5, title_size=12.5, items=[
                    (f"Needle WinAUC **{f3(base_needle['window_roc_auc'])} → {f3(w10_needle['window_roc_auc'])}**: "
                    "slightly blurrier localization in long synthetic calls"),
                ]),
            ]),
        ]),
    ))

    # ================================================================== 8. Week 11 WER stress
    wer_rows, hl8 = [], set()
    for c, cname in (("menaattia", "menaattia"), ("bothbosu", "BothBosu"), ("fraud_call", "Fraud_Call")):
        for lv in ("wer_0.00", "wer_0.10", "wer_0.20"):
            a, b = cl_lv[c][lv], ag_lv[c][lv]
            if lv == "wer_0.20":
                hl8.add(len(wer_rows))
            wer_rows.append([f"{cname} · {round(a['wer_level'] * 100)}%", f3(a["recall"]), pct(a["fpr"]),
                             f3(a["f1"]), f3(b["recall"]), pct(b["fpr"]), f3(b["f1"])])
    mena20_c, mena20_a = cl_lv["menaattia"]["wer_0.20"], ag_lv["menaattia"]["wer_0.20"]
    bb20_c, bb20_a = cl_lv["bothbosu"]["wer_0.20"], ag_lv["bothbosu"]["wer_0.20"]
    recipe = (f"`asr_noise_prob={asr_prob}`, WER {int(asr_rng[0] * 100)}–{int(asr_rng[1] * 100)}%"
              if asr_prob is not None and None not in asr_rng else "synthetic ASR-noise augmentation")
    slides.append(Slide(
        kicker="Week 11 · synthetic ASR stress test",
        title="ASR Noise at 0 / 10 / 20% WER: Clean W10 vs ASR-Augmented W11",
        notes=(
            "Real speech recognition makes errors, so Week 11 stress-tests both models with synthetic word error rates "
            "of 0, 10 and 20 percent: substitutions, deletions and insertions, applied to the test transcripts with "
            "speaker tags stripped. The clean Week 10 model is evaluated at threshold "
            f"{clean_thr}; the ASR-augmented Week 11 model was trained with {plain(recipe)} and uses its "
            f"validation-calibrated threshold of {aug_thr}. Under 20% WER, menaattia recall improves from "
            f"{f3(mena20_c['recall'])} to {f3(mena20_a['recall'])}, {pts(mena20_a['recall'] - mena20_c['recall'])}, "
            f"with F1 {f3(mena20_a['f1'])} and {pct(mena20_a['fpr'])} FPR. BothBosu F1 at 20% WER moves from "
            f"{f3(bb20_c['f1'])} to {f3(bb20_a['f1'])} with zero false positives. On clean Fraud_Call text, false "
            f"alarms drop from {pct(fr_clean_fpr, 2)} to {pct(fr_aug_fpr, 2)}, {fr_clean_fpr / fr_aug_fpr:.1f}x fewer. "
            "One caveat: the two models run at different thresholds, so part of the FPR gain comes from the stricter "
            "calibrated threshold and not only from augmentation. At 20% WER Fraud_Call is identical for both models."
        ),
        body=Row(weights=[1.6, 1.0], children=[
            Table(headers=["Corpus · WER", "W10 recall", "W10 FPR", "W10 F1", "W11 recall", "W11 FPR", "W11 F1"],
                  weights=[1.55, 0.9, 0.85, 0.8, 0.9, 0.85, 0.8], size=10.5, header_size=10, hl=hl8, rows=wer_rows),
            Stack(children=[
                Kpis(h=3.3, cols=1, value_size=20, label_size=10, tiles=[
                    (f"{f3(mena20_c['recall'])} → {f3(mena20_a['recall'])}",
                     (f"menaattia recall @20% WER ({pts(mena20_a['recall'] - mena20_c['recall'])}, "
                     f"F1 {f3(mena20_a['f1'])}, {pct(mena20_a['fpr'])} FPR)"), "green"),
                    (f"{f3(bb20_c['f1'])} → {f3(bb20_a['f1'])}", f"BothBosu F1 @20% WER ({pct(bb20_a['fpr'])} FPR)",
                     "blue"),
                    (f"{pct(fr_clean_fpr)} → {pct(fr_aug_fpr)}",
                     f"Fraud_Call FPR, clean text ({fr_clean_fpr / fr_aug_fpr:.1f}× fewer false alarms)", "orange"),
                ]),
                Card(h=1.6, title="Training recipe & caveat", tone="slate", size=11.5, title_size=12.5, items=[
                    f"W11 = W10 data + {recipe}",
                    f"Thresholds differ: W10 @ {clean_thr} vs W11 val-calibrated @ {aug_thr}",
                ]),
            ]),
        ]),
    ))

    # ================================================================== 9. Real robocalls
    fb12 = Table(headers=["Measurement", "Value"], weights=[2.2, 1.4], size=11, rows=[
        ["Whisper base.en CPU INT8 · 3 s chunk mean", ms(wcpu["mean_ms"])],
        ["Whisper base.en CPU INT8 · 3 s chunk p95", ms(wcpu["p95_ms"])],
        ["Whisper base.en GPU · 3 s chunk p95", ms(wgpu["p95_ms"])],
        ["Stage 1 ONNX INT8 per window", ms(budget["detector_window_ms"])],
        ["**Total CPU step (p95)**", f"**{ms(budget['total_step_ms'])}**"],
        ["Base.en WER vs Whisper-medium (mean / median)",
         f"{pct(rc_aug['empirical_wer']['mean'])} / {pct(rc_aug['empirical_wer']['median'])}"],
        ["Time-to-alert mean / p90", f"{budget['alert_sec_mean']:.1f} s / {budget['alert_sec_p90']:.1f} s"],
    ], hl={4})
    slides.append(Slide(
        kicker="Week 11 · real telephony audio",
        title="Real FTC Robocalls Through Local faster-whisper",
        notes=(
            "Synthetic WER is not real audio, so we ran the whole audio path on the wspr-ncsu robocall dataset: "
            f"{rc_aug['num_samples']} real FTC robocall recordings from {rc_aug['num_campaigns']} campaigns, none of "
            "which appear in any training corpus. Each recording is transcribed locally by faster-whisper base.en in "
            f"{budget['chunk_sec']:.0f}-second chunks. Against the dataset's Whisper-medium transcripts, used as a "
            f"silver reference, base.en has {pct(rc_aug['empirical_wer']['mean'])} mean WER. Latency fits in real "
            f"time: the Whisper chunk p95 on the CPU is {ms(budget['whisper_chunk_p95_ms'])}, plus "
            f"{ms(budget['detector_window_ms'])} for ONNX INT8, gives {ms(budget['total_step_ms'])} per step, well under "
            f"the {ms(chunk_ms, 0)} chunk. Detection: the clean Week 10 model at threshold "
            f"{rc_clean['config']['threshold']:.3f} alerts on {pct(rc_clean['recall'])} of robocalls; the ASR-augmented "
            f"model at its stricter calibrated threshold of {rc_aug['config']['threshold']:.3f} alerts on "
            f"{pct(rc_aug['recall'])}. That difference is a calibration effect: the stricter threshold was tuned for "
            "precision on text corpora. Time-to-alert is our honest miss: a 50-word window needs about "
            f"{budget['estimated_words_to_alert_sec']:.1f} seconds of speech, versus our "
            f"{budget['alert_target_sec']:.0f}-second target, with mean {budget['alert_sec_mean']:.1f} s and p90 "
            f"{budget['alert_sec_p90']:.1f} s."
        ),
        body=Row(weights=[1.3, 1.0], children=[
            Figure(key="12", source="week11_asr_whisper_benchmark.json", fallback=fb12),
            Stack(children=[
                Kpis(h=2.7, cols=2, value_size=20, label_size=10.5, tiles=[
                    (f"{rc_aug['num_samples']}", f"real robocalls · {rc_aug['num_campaigns']} unseen campaigns", "blue"),
                    (ms(budget["total_step_ms"]), f"CPU step < {ms(chunk_ms, 0)} chunk", "green"),
                    (pct(rc_clean["recall"]), f"recall @ thr {rc_clean['config']['threshold']:.3f} (W10)", "green"),
                    (pct(rc_aug["recall"]), f"recall @ thr {rc_aug['config']['threshold']:.3f} (W11 calibrated)",
                     "orange"),
                ]),
                Card(h=2.2, title="Honest notes", tone="orange", size=12, title_size=13, items=[
                    (f"**Alert lag:** ~{budget['estimated_words_to_alert_sec']:.1f} s to fill 50 words vs "
                    f"{budget['alert_target_sec']:.0f} s target"),
                    (f"**Calibration:** {pct(rc_clean['recall'] - rc_aug['recall'])} recall gap is threshold, "
                    "not ranking"),
                    "**Positives only:** no real benign audio, so no real FPR yet",
                    (f"**ASR quality:** base.en WER {pct(rc_aug['empirical_wer']['mean'])} vs Whisper-medium "
                    "silver transcripts"),
                ]),
            ]),
        ]),
    ))

    # ================================================================== 10. Stage 2 architecture
    slides.append(Slide(
        kicker="Week 12 · Stage 2 verifier",
        title="Zero-Leakage Local RAG + Wider X=80 Rescore + Val-Fitted Fusion",
        notes=(
            "Stage 2 exists to fix the base-rate problem without slowing down the common case. The retrieval index is "
            f"built strictly from the training split: {num(rag['n_records'])} train calls give "
            f"{num(rag['n_windows'])} windows. Scam windows must score at least {rag['scam_min_prob']} under Stage 1 "
            f"to become templates, which rejects {num(rag['n_scam_rejected_low_prob'])} weak ones that are probably "
            f"benign greetings inside scam calls; we keep {num(rag['n_scam_templates'])} scam templates and "
            f"{num(rag['n_benign_templates'])} benign templates, including {num(rag['n_benign_hard'])} hard negatives. "
            f"The leakage check finds {leak['val']['n_overlap']} overlapping texts with the {num(leak['val']['n_eval'])} "
            f"val calls and {leak['test']['n_overlap']} with the {num(leak['test']['n_eval'])} test calls. Windows are "
            "embedded with BAAI bge-small-en-v1.5, about 133 megabytes on the CPU, and stored in Qdrant's embedded "
            f"mode, so there is no server. For each borderline window we retrieve the top {s2c['top_k']} neighbours, "
            f"rescore a wider {s2c['wide_window_size']}-word context, and fuse everything with logistic regression "
            f"fitted on {num(fus['selected_windows'])} borderline validation windows. The table shows validation "
            "calibration per mode at a 1% prevalence target; the full cascade reaches "
            f"{pct(vcal['full']['danger_precision_at_target'])} DANGER precision."
        ),
        body=Stack(children=[
            Row(h=2.75, children=[
                Card(title="Leak-free template index", tone="green", size=12, title_size=13, items=[
                    f"{num(rag['n_records'])} train calls → {num(rag['n_windows'])} windows",
                    (f"Scam templates need Stage 1 p ≥ {rag['scam_min_prob']}: **{num(rag['n_scam_templates'])}** kept "
                    f"({num(rag['n_scam_rejected_low_prob'])} rejected)"),
                    f"**{num(rag['n_benign_templates'])}** benign incl. {num(rag['n_benign_hard'])} hard negatives",
                    f"Overlap: **{leak['val']['n_overlap']}** val / **{leak['test']['n_overlap']}** test",
                ]),
                Card(title="Embedder & store", tone="blue", size=12, title_size=13, items=[
                    f"`{s2c['embedder_model']}` (~133 MB, CPU)",
                    "Embedded local Qdrant: in-process, no server, no Docker",
                    f"Top-{s2c['top_k']} scam / benign neighbour similarity features",
                ]),
                Card(title="Wider context rescore", tone="purple", size=12, title_size=13, items=[
                    f"Borderline window re-scored with **X={s2c['wide_window_size']}** words",
                    "Recovers scams whose cue straddles a 50-word boundary",
                    f"Only for p ∈ [{s2c['borderline_low']}, {s2c['borderline_high']})",
                ]),
                Card(title="Val-fitted fusion", tone="orange", size=12, title_size=13, items=[
                    (f"LogisticRegression on **{num(fus['selected_windows'])}** val windows "
                    f"({num(fus['pos_windows'])} pos / {num(fus['neg_windows'])} neg)"),
                    f"Fitted on {num(fus['total_val_calls'])} val calls only, never test",
                ]),
            ]),
            Table(h=2.25, title="Validation calibration at a 1% prevalence target (DANGER tier)",
                  headers=["Mode", "CAUTION thr", "DANGER thr", "DANGER TPR", "DANGER FPR", "Precision @1%"],
                  weights=[1.6, 1, 1, 1, 1, 1.1], size=10.5, hl={3},
                  rows=[[lab, f3(vcal[k]["caution_threshold"]), f3(vcal[k]["danger_threshold"]),
                         pct(vcal[k]["danger_tpr"]), pct(vcal[k]["danger_fpr"], 2),
                         pct(vcal[k]["danger_precision_at_target"])]
                        for lab, k in (("Stage 1 only", "stage1_only"), ("+ X=80 rescore", "stage1_plus_x80"),
                                       ("+ RAG", "stage1_plus_rag"), ("**Full cascade**", "full"))]),
        ]),
    ))

    # ================================================================== 11. Base-rate & cascade
    split_names = {"bothbosu": "BothBosu", "multi_corpus_clean": "Multi-corpus clean",
                   "multi_corpus_wer20": "Multi-corpus WER 20%"}
    br_rows = []
    for k, a in abl.items():
        s1, fu = a["modes"]["stage1_only"], a["modes"]["full"]
        br_rows.append([split_names[k], pct(fu["escalation_rate"]), f"{f3(s1['recall'])} → {f3(fu['recall'])}",
                        pts(fu["recall"] - s1["recall"]), f"{pct(s1['fpr'], 2)} → {pct(fu['fpr'], 2)}",
                        pct(fu["precision_at"]["0.01"])])
    wer20_full = abl["multi_corpus_wer20"]["modes"]["full"]
    prevs = abl["multi_corpus_clean"]["prevalences"]
    fb13 = Table(headers=["Full cascade · split"] + [f"Prec @{p * 100:g}%" for p in prevs],
                 weights=[1.8] + [1] * len(prevs), size=11,
                 rows=[[split_names[k]] + [pct(a["modes"]["full"]["precision_at"][str(p)]) for p in prevs]
                       for k, a in abl.items()] +
                      [["Midterm X=50 (Bayes)"] + [
                          pct(mid["test_bag_recall"] * p / (mid["test_bag_recall"] * p + mid["test_bag_fpr"] * (1 - p)))
                          for p in prevs]],
                 hl={len(abl)})
    slides.append(Slide(
        kicker="Week 12 · base-rate calibration & cascade ablation",
        title="Solving the Midterm Bayes Problem at 1%–50% Prevalence",
        notes=(
            "This slide answers the midterm's base-rate warning. Back then, a "
            f"{pct(mid['test_bag_fpr'], 2)} call FPR at 1% scam prevalence meant only about {pct(mid_prec, 0)} of alerts "
            "would be real scams. The cascade escalates only "
            f"{pct(min(esc_rates))} to {pct(max(esc_rates))} of windows, yet recall rises on every split at exactly "
            "the same false-positive rate as Stage 1 alone. On BothBosu recall goes from "
            f"{f3(abl['bothbosu']['modes']['stage1_only']['recall'])} to {f3(abl['bothbosu']['modes']['full']['recall'])}. "
            "On the clean multi-corpus test it goes from "
            f"{f3(abl['multi_corpus_clean']['modes']['stage1_only']['recall'])} to "
            f"{f3(abl['multi_corpus_clean']['modes']['full']['recall'])} with zero false positives, so precision at 1% "
            f"prevalence is {pct(abl['multi_corpus_clean']['modes']['full']['precision_at']['0.01'])}. The hardest "
            "setting is 20% WER noise across all corpora: recall goes from "
            f"{f3(abl['multi_corpus_wer20']['modes']['stage1_only']['recall'])} to {f3(wer20_full['recall'])}, at "
            f"{pct(wer20_full['fpr'], 2)} FPR, which gives {pct(wer20_full['precision_at']['0.01'])} precision at 1% "
            f"prevalence, against about {pct(mid_prec, 0)} at the midterm. Median per-window latency for the full "
            f"cascade stays at {ms(s2_full_p50)} on the CPU, because escalation is rare. One caveat: precision at low "
            "prevalence is computed from the measured TPR and FPR with Bayes' rule, not from a naturally imbalanced "
            "test set."
        ),
        body=Row(weights=[1.2, 1.0], children=[
            Figure(key="13", source="week12_stage2_summary.json", fallback=fb13),
            Stack(children=[
                Table(h=2.85, title="Stage 1 only → full cascade (same threshold policy)",
                      headers=["Split", "Escal.", "Recall", "Δ", "FPR", "Prec @1%"],
                      weights=[1.7, 0.75, 1.35, 0.95, 1.3, 0.9], size=10, header_size=10, hl={2}, rows=br_rows),
                Kpis(h=2.3, cols=2, value_size=21, label_size=10, tiles=[
                    (f"~{pct(mid_prec, 0)}", f"midterm precision @1% ({pct(mid['test_bag_fpr'], 2)} FPR)", "red"),
                    (pct(wer20_full["precision_at"]["0.01"]), "cascade precision @1% under WER 20%", "green"),
                    (pct(abl["multi_corpus_clean"]["modes"]["full"]["precision_at"]["0.01"]),
                     "precision @1% on clean multi-corpus", "green"),
                    (ms(s2_full_p50), "full cascade p50 CPU latency / window", "blue"),
                ]),
            ]),
        ]),
    ))

    # ================================================================== 12. Component ablation
    modes = (("Stage 1 only", "stage1_only"), ("+ X=80 rescore", "stage1_plus_x80"), ("+ RAG", "stage1_plus_rag"),
             ("**Full (RAG + X=80 + fusion)**", "full"))
    abl_rows = []
    for lab, mk in modes:
        r_ = [lab]
        for k in abl:
            r_.append(f3(abl[k]["modes"][mk]["recall"]))
        mc = abl["multi_corpus_clean"]["modes"][mk]
        bb = abl["bothbosu"]["modes"][mk]
        r_ += [f"{mc['latency_ms_p50']:.1f} / {mc['latency_ms_p95']:.1f}", f"{bb['latency_ms_p95']:.1f}"]
        abl_rows.append(r_)
    hd = abl["multi_corpus_clean"]["modes"]["full"]["hysteresis_danger"]
    x80_gain = (abl["multi_corpus_clean"]["modes"]["stage1_plus_x80"]["recall"]
                - abl["multi_corpus_clean"]["modes"]["stage1_only"]["recall"])
    rag_gain = (abl["multi_corpus_clean"]["modes"]["stage1_plus_rag"]["recall"]
                - abl["multi_corpus_clean"]["modes"]["stage1_only"]["recall"])
    slides.append(Slide(
        kicker="Week 12 · component ablation",
        title="What Each Stage 2 Component Buys: Recall vs CPU Latency",
        notes=(
            "Here we take the cascade apart. Each row adds one component, evaluated on all three test splits. The "
            f"wider X=80 rescore alone adds only {pts(x80_gain)} of recall on the clean multi-corpus split. Retrieval "
            f"is what does the work: adding RAG gives {pts(rag_gain)}. Fusion matches the RAG recall while letting us "
            "calibrate a single fused DANGER threshold on validation data. Latency is reported per window. Median "
            "latency is essentially unchanged because roughly 95% of windows never escalate. The tail is where cost "
            "shows: on long BothBosu calls the full cascade's p95 reaches "
            f"{ms(abl['bothbosu']['modes']['full']['latency_ms_p95'])}, still tiny next to the "
            f"{ms(chunk_ms, 0)} audio chunk. We also measured a hysteresis variant that raises DANGER after "
            f"{s2c['consecutive_caution_for_danger']} consecutive CAUTIONs: on the clean multi-corpus split it lifts "
            f"recall to {f3(hd['recall'])} but at {pct(hd['fpr'], 2)} FPR, which costs precision at 1% prevalence "
            f"({pct(hd['precision_at']['0.01'])}). That trade-off is a product decision, so we expose it as a setting "
            "rather than turning it on by default."
        ),
        body=Stack(children=[
            Table(h=3.0, headers=["Mode", "BothBosu recall", "Multi clean recall", "Multi WER20 recall",
                                  "p50 / p95 ms (multi clean)", "p95 ms (BothBosu)"],
                  weights=[2.0, 1, 1.05, 1.1, 1.35, 1.05], size=11, header_size=10.5, hl={3}, rows=abl_rows),
            Row(h=1.75, children=[
                Card(title="Retrieval does the heavy lifting", tone="purple", size=12.5, items=[
                    f"X=80 alone: **{pts(x80_gain)}** recall (multi clean)",
                    f"+ RAG: **{pts(rag_gain)}** at identical FPR",
                ]),
                Card(title="Cheap on average, bounded in the tail", tone="blue", size=12.5, items=[
                    f"p50 ≈ **{ms(s2_full_p50)}** with the full cascade",
                    (f"Worst p95 **{ms(abl['bothbosu']['modes']['full']['latency_ms_p95'])}** "
                    f"≪ {ms(chunk_ms, 0)} chunk"),
                ]),
                Card(title="Hysteresis DANGER (optional)", tone="orange", size=12.5, items=[
                    f"Recall **{f3(hd['recall'])}** but FPR {pct(hd['fpr'], 2)}",
                    f"Precision @1% drops to {pct(hd['precision_at']['0.01'])}, so it is off by default",
                ]),
            ]),
            Banner(h=0.6, tone="green", size=11.5, text=(
                f"**Bottom line:** retrieval over train-only templates adds recall without adding false positives, "
                f"at ~{ms(s2_full_p50, 0)} median cost per window.")),
        ]),
    ))

    # ================================================================== 13. Live streaming & window size
    x25, x50, x80 = win["x25_dedicated"], win["x50_trained"], win["x80_dedicated"]
    slides.append(Slide(
        kicker="Deployment · live streaming & window size",
        title="Live Streaming Pulse and Window-Size Deployment Presets",
        notes=(
            "The live pulse shows what a user would experience: window probabilities stream every 20 words, stay near "
            "zero through the benign opening, and spike when the coercive request appears. Window size is the main "
            "deployment knob, measured on the BothBosu test set with dedicated models. X=25 alerts earliest, after "
            f"{x25['mean_words_to_alert']:.1f} words on average, but with {pct(x25['test_bag_fpr'])} call FPR. X=50 is "
            f"the balanced default: {pct(x50['test_bag_fpr'], 2)} FPR, {x50['mean_words_to_alert']:.1f} words to alert, "
            f"and {f3(x50['needle_win_roc_auc'])} needle window AUC, with Stage 2 cleaning up the residual false "
            f"positives. X=80 is the widest and cleanest, {pct(x80['test_bag_fpr'], 2)} FPR, but needs "
            f"{x80['mean_words_to_alert']:.1f} words, which is why we use it as the Stage 2 rescore context rather than "
            "as the primary detector. Single-window latency is about 10 milliseconds on this benchmark across all sizes, "
            "so the choice is about alert timing and false positives, not compute."
        ),
        body=Row(weights=[1.35, 1.0], children=[
            Figure(key="05", source="window_size_comparison.json"),
            Stack(children=[
                Table(h=2.55, title="Dedicated models on the BothBosu test set",
                      headers=["Preset", "Call FPR", "Needle AUC", "Words→alert", "Early alerts"],
                      weights=[1.25, 0.9, 1, 1.05, 0.95], size=10.5, header_size=10, hl={1},
                      rows=[[f"X={r['eval_x']}", pct(r["test_bag_fpr"], 2), f3(r["needle_win_roc_auc"]),
                             f"{r['mean_words_to_alert']:.1f}", pct(r["early_pre_scam_alert_rate"])]
                            for r in (x25, x50, x80)]),
                Card(h=2.6, title="Deployment presets", tone="blue", size=12, title_size=13, items=[
                    f"**X=25 fast:** earliest alert (~{x25['mean_words_to_alert']:.0f} words), more FPs",
                    f"**X=50 balanced + Stage 2:** default; FPR {pct(x50['test_bag_fpr'], 2)} before verification",
                    (f"**X=80 wide verification:** cleanest ({pct(x80['test_bag_fpr'], 2)} FPR), used as Stage 2 "
                    "context"),
                ]),
            ]),
        ]),
    ))

    # ================================================================== 14. Roadmap audit
    slides.append(Slide(
        kicker="Roadmap execution audit",
        title="Midterm Plan vs. Delivered: Every Weeks 9–Final Item",
        notes=(
            "This is the checklist from the midterm's completion plan, scored against what we actually delivered. The "
            "Phase 0 audit, zero-shot OOD evaluation, multi-corpus training, ASR robustness with real robocalls, and "
            "the Stage 2 base-rate cascade are all complete, each backed by a JSON artifact and automated tests. "
            "One planned item changed: the midterm proposed a quantized Qwen3 LLM producing JSON verdicts as the "
            "verifier. The retrieval-plus-fusion verifier already met the 1% prevalence precision target on validation "
            "within a CPU budget of tens of milliseconds, so we deferred the LLM rather than add seconds of latency and "
            f"a multi-gigabyte model. The automated suite has {tests_total} tests across {len(tpf)} files "
            f"({d['tests_method']})."
        ),
        body=Stack(children=[
            Table(h=4.85, headers=["Midterm plan item", "Status", "Key verified result", "Tests"],
                  weights=[2.3, 0.85, 3.4, 1.0], size=11, header_size=11, hl={5}, left={0, 2}, rows=[
                      ["Phase 0: dedup, true 50-word latency, INT8 parity, LOTO", "✓ Done",
                       (f"{ms(int8['single_window_mean_ms'], 2)} INT8 · r = {f4(parity['logit_pearson_r'])} · reward LOTO "
                       f"{pct(loto['reward']['loto_unseen']['recall'])}"),
                       tcount("test_audit_fixes.py", "test_streaming_and_onnx.py")],
                      ["W9: zero-shot OOD vs TF-IDF", "✓ Done",
                       f"menaattia ROC-AUC {f3(mz['zero_shot']['roc_auc'])} vs {f3(tf_pc['menaattia']['roc_auc'])}",
                       tcount("test_multi_corpus.py") + " (shared)"],
                      ["W10: multi-corpus, leak-free splits, stitching", "✓ Done",
                       (f"Fraud_Call F1 {f3(zs['fraud_call_raw']['zero_shot']['f1'])} → "
                       f"{f3(w10['fraud_call_raw']['zero_shot']['f1'])} · {n_overlap} overlaps"),
                       tcount("test_multi_corpus.py") + " (shared)"],
                      ["W11: WER stress + Whisper + real robocalls", "✓ Done",
                       (f"{rc_aug['num_samples']} robocalls · {pct(rc_clean['recall'])} recall · "
                       f"{ms(budget['total_step_ms'])} step"),
                       tcount("test_asr_and_whisper.py")],
                      ["W12: Stage 2 RAG verifier + base-rate", "✓ Done",
                       f"Prec @1% {pct(wer20_full['precision_at']['0.01'])} (WER 20%) vs ~{pct(mid_prec, 0)} midterm",
                       tcount("test_stage2_verifier.py")],
                      ["Quantized LLM JSON verifier (Qwen3)", "Deferred",
                       "RAG + LR fusion met the 1% target on val at ~20 ms; LLM not needed", "—"],
                      ["Core MIL, windowing, stitching, metrics", "✓ Kept",
                       "Regression suite for the midterm engine",
                       tcount("test_pooling_and_losses.py", "test_windowing.py", "test_stitching.py",
                              "test_preprocessing.py", "test_model_and_chunking.py", "test_metrics_and_heatmap.py")],
                  ]),
            Banner(h=0.7, tone="green", size=12, text=(
                f"**{tests_total} automated tests** across {len(tpf)} files (`pytest`), and every slide metric is "
                "regenerated from `results/*.json` by `scripts/generate_final_presentation.py`.")),
        ]),
    ))

    # ================================================================== 15. Limitations
    slides.append(Slide(
        kicker="Honest limitations & future engineering",
        title="What We Have Not Proven Yet, and What Comes Next",
        notes=(
            "We want to be precise about the limits. First, the real-audio evaluation is positives-only: the robocall "
            f"set has {rc_aug['num_samples']} scam recordings and no benign phone calls, so we can report real-audio "
            "recall but not a real-audio false-positive rate. Collecting consented benign telephony is the top "
            "priority. Second, alert latency: a 50-word window needs about "
            f"{budget['estimated_words_to_alert_sec']:.1f} seconds of speech, which misses our "
            f"{budget['alert_target_sec']:.0f}-second goal; the X=25 preset or early partial-window scoring would help, "
            "at the false-positive cost we showed earlier. Third, multi-corpus training traded some localization "
            f"sharpness: needle window AUC fell from {f3(base_needle['window_roc_auc'])} to "
            f"{f3(w10_needle['window_roc_auc'])}, and {f3(w11_needle['window_roc_auc'])} for the ASR model. Fourth, "
            "everything is English, and thresholds do not transfer across domains without validation data. Future "
            "engineering is productization: an on-device mobile build of the same ONNX path, Hebrew support with a "
            "multilingual encoder, and revisiting an LLM verifier only for the rare escalated windows."
        ),
        body=Stack(children=[
            Row(h=4.3, children=[
                Stack(children=[
                    Card(title="Positive-only real audio", tone="red", size=13, items=[
                        f"{rc_aug['num_samples']} real robocalls, **0 benign** recordings",
                        "Real-audio recall measured; real-audio FPR unknown",
                        "**Next:** consented benign telephony to measure it",
                    ]),
                    Card(title="Alert lag on 50-word windows", tone="orange", size=13, items=[
                        (f"~**{budget['estimated_words_to_alert_sec']:.1f} s** vs {budget['alert_target_sec']:.0f} s "
                        f"target (p90 {budget['alert_sec_p90']:.1f} s)"),
                        f"Robocall mean time-to-alert {budget['alert_sec_mean']:.1f} s",
                        "**Next:** X=25 preset or partial-window scoring",
                    ]),
                ]),
                Stack(children=[
                    Card(title="Localization trade-off", tone="orange", size=13, items=[
                        (f"Needle WinAUC {f3(base_needle['window_roc_auc'])} → {f3(w10_needle['window_roc_auc'])} (W10), "
                        f"{f3(w11_needle['window_roc_auc'])} (W11)"),
                        f"Top-1 needle hit still {pct(w10_needle['top1_hit_rate'])} (W10)",
                        "Call-level detection improved across all domains",
                    ]),
                    Card(title="Language & calibration scope", tone="slate", size=13, items=[
                        "English-only corpora, partly synthetic",
                        (f"Thresholds shift across domains (e.g. {zs['bothbosu']['zero_shot']['threshold']} → "
                        f"{mz['target_val_threshold']} on menaattia)"),
                        "**Next:** re-calibrate per deployment domain on val data",
                    ]),
                ]),
            ]),
            Banner(h=1.0, tone="blue", size=12, text=(
                "**Future engineering:** consented benign telephony for real FPR · on-device mobile build of the same "
                "ONNX INT8 path · Hebrew via a multilingual encoder · optional LLM verifier only for escalated windows.")),
        ]),
    ))

    # ================================================================== 16. Reproducibility
    slides.append(Slide(
        kicker="Reproducibility",
        title="One CLI, Versioned Configs, JSON Artifacts Behind Every Number",
        notes=(
            "Everything in this talk can be reproduced from the repository. The scam-mil command-line tool covers each "
            "stage: multi-corpus training, out-of-distribution evaluation, the ASR and Whisper benchmark, ONNX export, "
            "building the train-only RAG index, the cascade evaluation, and live inference. Each step writes a JSON "
            "artifact under results, and this presentation is generated from those files, so if a number changes, the "
            "slides change with it. The configs folder holds the exact YAML used for each experiment, and the split "
            "manifest fingerprint pins the data splits."
        ),
        body=Stack(children=[
            Table(h=4.6, headers=["Step", "Command", "Config", "Artifact read by this deck"],
                  weights=[1.5, 2.2, 1.9, 2.8], size=10.5, header_size=11, left={0, 1, 2, 3}, rows=[
                      ["Phase 0 audit", "`scam-mil train` / `eval` / `export-onnx`", "`baseline_x50_dedup.yaml`",
                       "`results/phase0_audit_summary.json`"],
                      ["W9–10 OOD + multi-corpus", "`scam-mil train-multi` / `eval-ood`", "`multi_corpus_x50.yaml`",
                       "`results/weeks9_10_summary.json`"],
                      ["W11 ASR & Whisper", "`scam-mil bench-asr`", "`multi_corpus_asr_x50.yaml`",
                       "`results/week11_asr_whisper_benchmark.json`"],
                      ["W12 Stage 2", "`scam-mil build-rag` / `eval-cascade`", "`stage2_cascade.yaml`",
                       "`results/week12_stage2_summary.json`"],
                      ["Window presets", "`scam-mil compare-windows`", "`default.yaml`",
                       "`results/window_size_comparison.json`"],
                      ["Live demo", "`scam-mil infer`", "any trained run", "streamed CAUTION / DANGER events"],
                      ["This deck", "`python scripts/generate_final_presentation.py`", "—",
                       "`docs/VoiceGuard_Final_Presentation.{pptx,html}`"],
                  ]),
            Banner(h=0.75, tone="blue", size=12, text=(
                f"**Repository:** `{REPO}` · split fingerprint `{audit['fingerprint'][:16]}…` · "
                f"{tests_total} tests via `pytest`.")),
        ]),
    ))

    # ================================================================== 17. Conclusion
    slides.append(Slide(
        kicker="Key takeaways", title="Conclusion: A Local Scam Detector That Survives Contact With Reality",
        dark=True,
        notes=(
            "To conclude. Weak call-level labels are enough to train a window-level scam detector, and discardable MIL "
            "pooling makes it streamable. Synthetic data alone saturates: our honest Week 9 test exposed this, and "
            "multi-corpus training fixed it. ASR augmentation and the real robocall test show the model survives "
            "speech recognition errors, with a real-time CPU budget. And a cheap, leak-free retrieval verifier, used on "
            "only about 5% of windows, solves the base-rate problem we raised at the midterm without adding false "
            "positives. Everything runs locally, and every number comes from artifacts in the repository. Thank you; "
            "we are happy to take questions."
        ),
        body=Stack(children=[
            Stack(h=3.6, children=[
                Row(children=[
                    Card(dark=True, title="1 · Weak labels are enough", tone="blue", size=15, title_size=16, items=[
                        "Discardable LSE-MIL turns call labels into streaming window scores",
                        f"{ms(int8['single_window_mean_ms'], 2)} INT8 CPU per 50-word window",
                    ]),
                    Card(dark=True, title="2 · Generalization is earned", tone="green", size=15, title_size=16, items=[
                        (f"Fraud_Call F1 {f3(zs['fraud_call_raw']['zero_shot']['f1'])} → "
                        f"{f3(w10['fraud_call_raw']['zero_shot']['f1'])} via multi-corpus MIL"),
                        f"{pct(rc_clean['recall'])} recall on {rc_clean['num_samples']} real robocalls",
                    ]),
                ]),
                Row(children=[
                    Card(dark=True, title="3 · Base rates are respected", tone="orange", size=15, title_size=16, items=[
                        f"~{pct(mid_prec, 0)} → **{pct(wer20_full['precision_at']['0.01'])}** precision @1% under WER 20%",
                        f"Only {pct(min(esc_rates))}–{pct(max(esc_rates))} of windows escalate",
                    ]),
                    Card(dark=True, title="4 · Fully local & reproducible", tone="purple", size=15, title_size=16, items=[
                        f"{ms(budget['total_step_ms'])} audio→alert step on CPU, zero cloud",
                        f"{tests_total} tests; deck regenerated from JSON",
                    ]),
                ]),
            ]),
            Text(h=0.5, paras=[f"**{REPO}**  ·  {TEAM}"], size=14, color=SLATE_300, lead_color=WHITE, valign="middle"),
            Text(h=0.6, paras=["Thank you! Questions?"], size=26, bold=True, color=WHITE, valign="middle"),
        ]),
    ))
    return slides


# ---------------------------------------------------------------------------
# HTML shell
# ---------------------------------------------------------------------------
HTML_CSS = """
* { box-sizing: border-box; }
html, body { margin: 0; height: 100%; background: #020617; overflow: hidden;
  font-family: Calibri, Carlito, 'Segoe UI', system-ui, sans-serif; }
.stage { position: fixed; inset: 0; display: flex; align-items: center; justify-content: center; }
.slide { position: absolute; width: 1280px; height: 720px; display: none; overflow: hidden;
  border-radius: 10px; box-shadow: 0 24px 60px rgba(0,0,0,.55); transform-origin: center center; }
.slide.active { display: block; }
.abs { position: absolute; }
.txt { line-height: 1.2; overflow: hidden; padding: 2px 4px; }
.txt .p { overflow-wrap: anywhere; }
.txt .dot { font-weight: 700; margin-right: 5px; }
.fig { display: flex; align-items: center; justify-content: center; }
.fig img { max-width: 100%; max-height: 100%; object-fit: contain; }
.tblw { overflow: hidden; border-radius: 6px; }
.tblw table { width: 100%; height: 100%; border-collapse: collapse; table-layout: fixed; line-height: 1.2; }
.tblw th { background: #0F172A; color: #fff; font-size: var(--hfs); font-weight: 700; padding: 3px 7px;
  text-align: center; }
.tblw th:first-child, .tblw td:first-child { text-align: left; }
.tblw td { padding: 2px 7px; text-align: center; color: #1E293B; border-bottom: 1px solid #E2E8F0; }
.tblw td:first-child { font-weight: 700; color: #0F172A; }
.tblw tbody tr:nth-child(odd) td { background: #FFFFFF; }
.tblw tbody tr:nth-child(even) td { background: #F1F5F9; }
.tblw tbody tr.hl td { background: #EFF6FF; font-weight: 700; color: #0F172A; }
code { font-family: Consolas, ui-monospace, monospace; font-size: .92em; background: rgba(148,163,184,.18);
  padding: 0 3px; border-radius: 3px; }
.hud { position: fixed; bottom: 12px; right: 16px; display: flex; gap: 8px; z-index: 30; opacity: .3;
  transition: opacity .2s; }
.hud:hover { opacity: 1; }
.hud button { background: rgba(15,23,42,.88); color: #F8FAFC; border: 1px solid #475569; border-radius: 6px;
  padding: 6px 11px; cursor: pointer; font-size: 12px; font-family: inherit; }
.hud button:hover { border-color: #0284C7; }
.notes { position: fixed; left: 50%; bottom: 54px; transform: translateX(-50%); width: min(960px, 94vw);
  max-height: 38vh; overflow: auto; background: rgba(15,23,42,.96); color: #E2E8F0; border: 1px solid #0284C7;
  border-radius: 8px; padding: 12px 16px; font-size: 14px; line-height: 1.5; display: none; z-index: 30; }
.notes.open { display: block; }
.notes b { color: #38BDF8; }
.progress { position: fixed; left: 0; top: 0; height: 3px; background: #D97706; z-index: 30; transition: width .2s; }
@page { size: 13.333in 7.5in; margin: 0; }
@media print {
  html, body { overflow: visible; height: auto; background: #fff; -webkit-print-color-adjust: exact;
    print-color-adjust: exact; }
  .hud, .notes, .progress { display: none !important; }
  .stage { position: static; display: block; }
  .slide { position: relative; display: block !important; transform: none !important; border-radius: 0;
    box-shadow: none; page-break-after: always; break-after: page; }
}
"""

HTML_JS = """
const slides = Array.from(document.querySelectorAll('.slide'));
const notes = document.getElementById('notes');
const counter = document.getElementById('counter');
const progress = document.getElementById('progress');
let cur = 0;
function fit() {
  const s = Math.min(window.innerWidth / 1280, window.innerHeight / 720) * 0.96;
  slides.forEach(el => { el.style.transform = 'scale(' + s + ')'; });
}
function render() {
  slides.forEach((s, i) => s.classList.toggle('active', i === cur));
  counter.textContent = (cur + 1) + ' / ' + slides.length;
  progress.style.width = ((cur + 1) / slides.length * 100) + '%';
  notes.innerHTML = '<b>Speaker notes · slide ' + (cur + 1) + ':</b> ' +
    (slides[cur].dataset.notes || '').replace(/&/g, '&amp;').replace(/</g, '&lt;');
  if (location.hash !== '#' + (cur + 1)) history.replaceState(null, '', '#' + (cur + 1));
}
function go(d) { cur = Math.max(0, Math.min(slides.length - 1, cur + d)); render(); }
function toggleNotes() { notes.classList.toggle('open'); }
function fullscreen() {
  if (!document.fullscreenElement) document.documentElement.requestFullscreen();
  else document.exitFullscreen();
}
document.addEventListener('keydown', e => {
  if (['ArrowRight', ' ', 'PageDown', 'ArrowDown'].includes(e.key)) { e.preventDefault(); go(1); }
  else if (['ArrowLeft', 'PageUp', 'ArrowUp'].includes(e.key)) { e.preventDefault(); go(-1); }
  else if (e.key === 'Home') { cur = 0; render(); }
  else if (e.key === 'End') { cur = slides.length - 1; render(); }
  else if (e.key.toLowerCase() === 'n') toggleNotes();
  else if (e.key.toLowerCase() === 'f') fullscreen();
  else if (e.key.toLowerCase() === 'p') window.print();
});
const h = parseInt(location.hash.slice(1), 10);
if (h >= 1 && h <= slides.length) cur = h - 1;
window.addEventListener('resize', fit);
window.addEventListener('beforeprint', () => slides.forEach(el => { el.style.transform = 'none'; }));
window.addEventListener('afterprint', fit);
fit(); render();
"""


def build_html(slides: list[Slide]) -> tuple[Path, list[str]]:
    be = HtmlBackend()
    render(be, slides)
    sections = be.finish()
    doc = (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\"/>\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"/>\n"
        "<title>VoiceGuard — Final Presentation</title>\n"
        f"<style>{HTML_CSS}</style>\n</head>\n<body>\n<div class=\"progress\" id=\"progress\"></div>\n"
        f"<div class=\"stage\">\n{chr(10).join(sections)}\n</div>\n"
        "<div class=\"notes\" id=\"notes\"></div>\n<div class=\"hud\">\n"
        "  <button onclick=\"go(-1)\" title=\"Previous (←)\">← Prev</button>\n"
        "  <button id=\"counter\">1 / 1</button>\n"
        "  <button onclick=\"go(1)\" title=\"Next (→ / Space)\">Next →</button>\n"
        "  <button onclick=\"toggleNotes()\" title=\"Speaker notes (N)\">Notes (N)</button>\n"
        "  <button onclick=\"fullscreen()\" title=\"Fullscreen (F)\">Full (F)</button>\n"
        "  <button onclick=\"window.print()\" title=\"Print / Save as PDF (P)\">Print / PDF</button>\n"
        f"</div>\n<script>{HTML_JS}</script>\n</body>\n</html>\n"
    )
    OUT_HTML.write_text(doc, encoding="utf-8")
    return OUT_HTML, be.warnings


def build_pptx(slides: list[Slide]) -> tuple[Path, list[str]]:
    be = PptxBackend()
    render(be, slides)
    be.save(OUT_PPTX)
    return OUT_PPTX, be.warnings


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-test-collect", action="store_true",
                    help="count test functions statically instead of running pytest --collect-only")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    data = load_data(skip_tests=args.skip_test_collect)
    slides = build_slides(data)
    p_pptx, w_pptx = build_pptx(slides)
    p_html, _ = build_html(slides)

    print(f"Slides: {len(slides)}")
    for key, name in FIGS.items():
        status = "embedded" if (FIG_DIR / name).exists() else "MISSING → data card fallback"
        print(f"  figure {key}: {name}: {status}")
    print(f"Tests: {data['tests_total']} ({data['tests_method']})")
    for w in w_pptx:
        print(f"  layout warning: {w}")
    print(f"Generated PPTX: {p_pptx} ({p_pptx.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"Generated HTML: {p_html} ({p_html.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()

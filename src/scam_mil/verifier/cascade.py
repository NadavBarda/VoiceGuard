"""Two-stage cascade: fast Stage 1 X=50 triage, Stage 2 X=80 rescore + RAG + fusion."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator

from scam_mil.data.preprocessing import format_dialogue, render_window_text
from scam_mil.data.windowing import Window, slice_windows
from scam_mil.verifier.fusion import (
    RuleBasedFusionScorer,
    Stage2FusionScorer,
    extract_fusion_features,
)
from scam_mil.verifier.rag_index import DualTemplateRAGIndex, RAGQueryResult

AlertTier = Literal["SAFE", "CAUTION", "DANGER"]
CascadeMode = Literal["stage1_only", "stage1_plus_x80", "stage1_plus_rag", "full"]
CASCADE_MODES: tuple[str, ...] = ("stage1_only", "stage1_plus_x80", "stage1_plus_rag", "full")
_TIER_RANK = {"SAFE": 0, "CAUTION": 1, "DANGER": 2}


class Stage2Config(BaseModel):
    embedder_model: str = "BAAI/bge-small-en-v1.5"
    qdrant_path: str = "runs/stage2_qdrant"
    top_k: int = Field(default=5, ge=1)
    borderline_low: float = Field(default=0.35, ge=0.0, le=1.0)
    borderline_high: float = Field(default=0.85, ge=0.0, le=1.0)
    window_size: int = Field(default=50, ge=1)
    stride: int = Field(default=20, ge=1)
    min_window_words: int = Field(default=10, ge=1)
    wide_window_size: int = Field(default=80, ge=1)
    caution_threshold: float = Field(default=0.50, ge=0.0, le=1.0)
    danger_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    consecutive_caution_for_danger: int = Field(default=2, ge=1)
    scam_template_min_prob: float = Field(default=0.85, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_order(self) -> Stage2Config:
        if self.borderline_low > self.borderline_high:
            raise ValueError("borderline_low must be <= borderline_high")
        if self.caution_threshold > self.danger_threshold:
            raise ValueError("caution_threshold must be <= danger_threshold")
        if self.wide_window_size < self.window_size:
            raise ValueError("wide_window_size must be >= window_size")
        return self


@dataclass(frozen=True)
class CascadeDecision:
    alert_tier: AlertTier
    p_50: float
    p_80: float | None
    p_final: float
    escalated: bool
    rag_result: RAGQueryResult | None
    stage1_ms: float
    stage2_ms: float
    total_ms: float
    reason: str


@dataclass(frozen=True)
class WindowCascadeEvent:
    window: Window
    wide_text: str
    decision: CascadeDecision
    tier: AlertTier
    consecutive_caution: int
    hysteresis_reason: str | None


@dataclass
class ConversationCascadeResult:
    mode: str
    events: list[WindowCascadeEvent] = field(default_factory=list)
    call_tier: AlertTier = "SAFE"
    call_score: float = 0.0
    call_score_stage1: float = 0.0
    first_danger_window: int | None = None
    n_windows: int = 0
    n_escalated: int = 0
    escalation_rate: float = 0.0
    latency_ms_mean: float = 0.0
    latency_ms_p50: float = 0.0
    latency_ms_p95: float = 0.0

    @property
    def window_latencies_ms(self) -> list[float]:
        return [e.decision.total_ms for e in self.events]


class Stage2CascadeVerifier:
    """Stage 1 ``WindowPredictor`` triage, escalating only borderline windows to Stage 2."""

    def __init__(
        self,
        predictor: Any,
        rag_index: DualTemplateRAGIndex | None,
        fusion: Stage2FusionScorer | RuleBasedFusionScorer | None = None,
        config: Stage2Config | None = None,
        speaker_mode: str | None = None,
    ) -> None:
        self.predictor = predictor
        self.rag_index = rag_index
        self.fusion = fusion if fusion is not None else RuleBasedFusionScorer()
        self.config = config or Stage2Config()
        meta = getattr(predictor, "metadata", None) or {}
        self.speaker_mode = speaker_mode or meta.get("speaker_mode", "keep")

    # ------------------------------------------------------------------ helpers
    @contextmanager
    def _wide_token_budget(self) -> Iterator[None]:
        """Temporarily widen the tokenizer budget so X=80 windows are not truncated."""
        old = getattr(self.predictor, "max_token_length", None)
        wanted = min(512, int(self.config.wide_window_size * 2.2) + 24)
        if old is not None and old < wanted:
            self.predictor.max_token_length = wanted
        try:
            yield
        finally:
            if old is not None:
                self.predictor.max_token_length = old

    def _tier(self, p: float) -> AlertTier:
        if p >= self.config.danger_threshold:
            return "DANGER"
        if p >= self.config.caution_threshold:
            return "CAUTION"
        return "SAFE"

    def _score_stage1(self, text: str) -> tuple[float, float]:
        t0 = time.perf_counter()
        p = float(self.predictor.predict_proba([text], batch_size=1)[0])
        return p, (time.perf_counter() - t0) * 1000.0

    # ------------------------------------------------------------------ core
    def decide(
        self,
        p_50: float,
        window_50_text: str,
        window_80_text: str | None = None,
        mode: CascadeMode = "full",
        stage1_ms: float = 0.0,
    ) -> CascadeDecision:
        """Cascade decision given an already computed Stage 1 probability."""
        if mode not in CASCADE_MODES:
            raise ValueError(f"Unknown cascade mode: {mode}")
        cfg = self.config

        if mode == "stage1_only":
            return CascadeDecision(
                alert_tier=self._tier(p_50), p_50=p_50, p_80=None, p_final=p_50,
                escalated=False, rag_result=None, stage1_ms=stage1_ms, stage2_ms=0.0,
                total_ms=stage1_ms, reason="stage1_only",
            )
        if p_50 < cfg.borderline_low:
            return CascadeDecision(
                alert_tier="SAFE", p_50=p_50, p_80=None, p_final=p_50, escalated=False,
                rag_result=None, stage1_ms=stage1_ms, stage2_ms=0.0, total_ms=stage1_ms,
                reason=f"fast_exit_safe (p50={p_50:.3f} < {cfg.borderline_low:.2f})",
            )
        if p_50 >= cfg.borderline_high:
            return CascadeDecision(
                alert_tier="DANGER", p_50=p_50, p_80=None, p_final=p_50, escalated=False,
                rag_result=None, stage1_ms=stage1_ms, stage2_ms=0.0, total_ms=stage1_ms,
                reason=f"fast_exit_danger (p50={p_50:.3f} >= {cfg.borderline_high:.2f})",
            )

        t0 = time.perf_counter()
        wide_text = window_80_text if window_80_text else window_50_text
        p_80: float | None = None
        if mode in ("stage1_plus_x80", "full"):
            with self._wide_token_budget():
                p_80 = float(self.predictor.predict_proba([wide_text], batch_size=1)[0])

        rag_result: RAGQueryResult | None = None
        if mode in ("stage1_plus_rag", "full"):
            if self.rag_index is None:
                raise RuntimeError(f"mode '{mode}' requires a DualTemplateRAGIndex")
            rag_result = self.rag_index.query(wide_text, top_k=cfg.top_k)

        if rag_result is None:
            p_final = float(p_80 if p_80 is not None else p_50)
            parts = f"p80={p_final:.3f}"
        else:
            # stage1_plus_rag has no wide rescore: p_50 stands in for p_80.
            p_wide = p_80 if p_80 is not None else p_50
            feats = extract_fusion_features(p_50, p_wide, rag_result)
            p_final = float(np.asarray(self.fusion.predict_proba(feats)).reshape(-1)[0])
            parts = (
                f"p80={p_wide:.3f} margin={rag_result.margin:+.3f} fused={p_final:.3f}"
            )
        stage2_ms = (time.perf_counter() - t0) * 1000.0
        tier = self._tier(p_final)
        return CascadeDecision(
            alert_tier=tier, p_50=p_50, p_80=p_80, p_final=p_final, escalated=True,
            rag_result=rag_result, stage1_ms=stage1_ms, stage2_ms=stage2_ms,
            total_ms=stage1_ms + stage2_ms,
            reason=f"stage2[{mode}] {parts} -> {tier}",
        )

    def evaluate_window(
        self,
        window_50_text: str,
        window_80_text: str | None = None,
        mode: CascadeMode = "full",
    ) -> CascadeDecision:
        p_50, stage1_ms = self._score_stage1(window_50_text)
        return self.decide(p_50, window_50_text, window_80_text, mode=mode, stage1_ms=stage1_ms)

    def scan_conversation(
        self,
        dialogue: str,
        mode: CascadeMode = "full",
        *,
        batch_stage1: bool = True,
    ) -> ConversationCascadeResult:
        """Slide X=50/stride=20 windows with trailing X=80 context and 2-tier hysteresis.

        With ``batch_stage1=True`` Stage 1 is scored in one batch and its wall time is
        amortized evenly across windows; ``False`` scores (and times) window by window.
        """
        cfg = self.config
        formatted = format_dialogue(dialogue, speaker_mode=self.speaker_mode)
        windows = slice_windows(
            formatted,
            window_size=cfg.window_size,
            stride=cfg.stride,
            right_align_tail=True,
            min_window_words=cfg.min_window_words,
        )
        result = ConversationCascadeResult(mode=mode, n_windows=len(windows))
        if not windows:
            return result

        wide_texts: list[str] = []
        for w in windows:
            start = max(0, w.word_end - cfg.wide_window_size)
            text, _ = render_window_text(
                formatted.words[start : w.word_end], include_tags=formatted.include_tags
            )
            wide_texts.append(text)

        if batch_stage1:
            t0 = time.perf_counter()
            p50s = [
                float(p) for p in self.predictor.predict_proba([w.text for w in windows])
            ]
            per_window_ms = (time.perf_counter() - t0) * 1000.0 / len(windows)
            stage1 = [(p, per_window_ms) for p in p50s]
        else:
            stage1 = [self._score_stage1(w.text) for w in windows]

        consecutive = 0
        for w, wide, (p_50, s1_ms) in zip(windows, wide_texts, stage1, strict=True):
            decision = self.decide(p_50, w.text, wide, mode=mode, stage1_ms=s1_ms)
            tier: AlertTier = decision.alert_tier
            hyst_reason: str | None = None
            if tier == "SAFE":
                consecutive = 0
            else:
                consecutive += 1
                if tier == "DANGER":
                    hyst_reason = "single_high"
                elif consecutive >= cfg.consecutive_caution_for_danger:
                    tier = "DANGER"
                    hyst_reason = f"sustained_caution ({consecutive} consecutive)"
            if tier == "DANGER" and result.first_danger_window is None:
                result.first_danger_window = w.window_idx
            result.events.append(
                WindowCascadeEvent(
                    window=w, wide_text=wide, decision=decision, tier=tier,
                    consecutive_caution=consecutive, hysteresis_reason=hyst_reason,
                )
            )

        lat = np.asarray(result.window_latencies_ms, dtype=np.float64)
        result.call_tier = max((e.tier for e in result.events), key=_TIER_RANK.__getitem__)
        result.call_score = float(max(e.decision.p_final for e in result.events))
        result.call_score_stage1 = float(max(e.decision.p_50 for e in result.events))
        result.n_escalated = sum(int(e.decision.escalated) for e in result.events)
        result.escalation_rate = result.n_escalated / len(result.events)
        result.latency_ms_mean = float(lat.mean())
        result.latency_ms_p50 = float(np.percentile(lat, 50))
        result.latency_ms_p95 = float(np.percentile(lat, 95))
        return result

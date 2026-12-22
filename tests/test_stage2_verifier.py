"""Offline CPU tests for the Stage 2 verifier (in-memory Qdrant, fake embedder/predictor)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pytest

from scam_mil.data.preprocessing import format_dialogue
from scam_mil.data.windowing import slice_windows
from scam_mil.evaluation.base_rate import (
    bayes_precision,
    calibrate_two_tier_thresholds,
    compute_prevalence_metrics,
    run_cascade_ablation,
)
from scam_mil.verifier.cascade import Stage2CascadeVerifier, Stage2Config
from scam_mil.verifier.fusion import (
    RuleBasedFusionScorer,
    Stage2FusionScorer,
    extract_fusion_features,
)
from scam_mil.verifier.rag_index import (
    BENIGN_COLLECTION,
    SCAM_COLLECTION,
    DualTemplateRAGIndex,
    RAGQueryResult,
    TextEmbedder,
)


# --------------------------------------------------------------------------- fakes
class FakeEmbedder:
    """Deterministic hashed bag-of-words embedder (L2-normalized)."""

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def encode(self, texts):
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in text.lower().split():
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
                out[i, h % self._dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class FakePredictor:
    """Marker-driven Stage 1: SCAMHIGH -> 0.95, BORDER -> 0.60, else 0.10."""

    def __init__(self) -> None:
        self.metadata = {"speaker_mode": "keep"}
        self.max_token_length = 128
        self.calls: list[list[str]] = []
        self.token_lengths_seen: list[int] = []

    @staticmethod
    def _prob(text: str) -> float:
        if "SCAMHIGH" in text:
            return 0.95
        if "BORDER" in text:
            return 0.60
        return 0.10

    def predict_proba(self, window_texts, batch_size: int = 32):
        self.calls.append(list(window_texts))
        self.token_lengths_seen.append(self.max_token_length)
        return np.asarray([self._prob(t) for t in window_texts], dtype=np.float32)


class ConstantFusion:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict_proba(self, features):
        return np.full((np.atleast_2d(features).shape[0],), self.value)


@dataclass(frozen=True)
class Rec:
    idx: int
    dialogue: str
    label: int
    type: str


def _words(prefix: str, n: int) -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def _scam_call(i: int) -> str:
    # 60 words of harmless greeting, then 60 words of a scam pitch.
    greeting = "caller: " + _words("hello", 30) + " receiver: " + _words("hi", 30)
    pitch = "caller: SCAMHIGH buy gift cards now " + _words("urgent", 55)
    return f"{greeting} {pitch} variant{i}"


def _benign_call(i: int) -> str:
    return "caller: " + _words(f"meeting{i}x", 60) + " receiver: " + _words("sure", 40)


@pytest.fixture()
def train_records() -> list[Rec]:
    recs = [Rec(i, _scam_call(i), 1, "gift_card") for i in range(3)]
    recs += [Rec(10 + i, _benign_call(i), 0, "appointment") for i in range(3)]
    return recs


@pytest.fixture()
def rag_index(train_records) -> DualTemplateRAGIndex:
    index = DualTemplateRAGIndex(FakeEmbedder(), qdrant_path=":memory:")
    index.build_from_train_records(train_records, FakePredictor(), scam_min_prob=0.85)
    return index


def _payload_texts(index: DualTemplateRAGIndex, collection: str) -> list[str]:
    points, _ = index.client.scroll(collection_name=collection, limit=10_000, with_payload=True)
    return [p.payload["text"] for p in points]


# --------------------------------------------------------------------------- RAG index
def test_fake_embedder_satisfies_protocol():
    assert isinstance(FakeEmbedder(), TextEmbedder)


def test_train_only_indexing_excludes_low_prob_scam_windows(rag_index):
    stats = rag_index.build_stats
    assert stats["split"] == "train"
    assert stats["n_scam_rejected_low_prob"] > 0
    assert stats["n_scam_templates"] > 0

    scam_texts = _payload_texts(rag_index, SCAM_COLLECTION)
    assert scam_texts and all("SCAMHIGH" in t for t in scam_texts)
    # Pure greeting windows inside scam calls never become scam templates.
    assert not any(t.startswith("caller: hello0") and "SCAMHIGH" not in t for t in scam_texts)

    benign_texts = _payload_texts(rag_index, BENIGN_COLLECTION)
    assert benign_texts and all("meeting" in t or "sure" in t for t in benign_texts)
    assert rag_index.collection_sizes() == {
        SCAM_COLLECTION: len(scam_texts),
        BENIGN_COLLECTION: len(benign_texts),
    }


def test_build_rejects_non_train_split(train_records):
    index = DualTemplateRAGIndex(FakeEmbedder(), qdrant_path=":memory:")
    with pytest.raises(ValueError, match="train split only"):
        index.build_from_train_records(train_records, FakePredictor(), split_name="val")


def test_benign_template_cap_prioritizes_hard_negatives():
    recs = [Rec(0, "caller: " + _words("plain", 120), 0, "a")]
    recs.append(Rec(1, "caller: BORDER " + _words("tricky", 49), 0, "b"))
    index = DualTemplateRAGIndex(FakeEmbedder(), qdrant_path=":memory:")
    index.build_from_train_records(
        recs, FakePredictor(), max_benign_templates=2, hard_benign_fraction=0.5
    )
    texts = _payload_texts(index, BENIGN_COLLECTION)
    assert len(texts) == 2
    assert any("BORDER" in t for t in texts)  # the hard (high-score) benign window


def test_strict_leakage_assertion_catches_overlap(rag_index, train_records):
    formatted = format_dialogue(train_records[0].dialogue)
    leaked = next(w.text for w in slice_windows(formatted, 50, 20) if "SCAMHIGH" in w.text)

    with pytest.raises(ValueError, match="leakage"):
        rag_index.assert_no_split_leakage([leaked, "caller: totally new text"])

    report = rag_index.assert_no_split_leakage(
        ["  " + leaked.upper() + "  ", "unseen"], strict=False
    )
    assert report == {"n_eval": 2, "n_overlap": 1, "n_scam_overlap": 1, "n_benign_overlap": 0}
    assert rag_index.assert_no_split_leakage(["caller: unseen words"])["n_overlap"] == 0


def test_query_returns_similarities_and_latency(rag_index):
    res = rag_index.query("caller: SCAMHIGH buy gift cards now urgent0 urgent1", top_k=3)
    assert isinstance(res, RAGQueryResult)
    assert len(res.top_scam_matches) <= 3 and len(res.top_benign_matches) <= 3
    assert res.sim_scam_max > res.sim_benign_max
    assert res.margin == pytest.approx(res.sim_scam_max - res.sim_benign_max)
    assert res.sim_scam_max >= res.sim_scam_mean
    assert res.latency_ms > 0.0
    assert all(m.label == 1 and m.call_type == "gift_card" for m in res.top_scam_matches)


def test_on_disk_index_round_trip(tmp_path, train_records):
    path = tmp_path / "qdrant"
    index = DualTemplateRAGIndex(FakeEmbedder(), qdrant_path=path)
    index.build_from_train_records(train_records, FakePredictor())
    sizes = index.collection_sizes()
    hashes = set(index.scam_hashes)
    index.close()

    reopened = DualTemplateRAGIndex.load(FakeEmbedder(), path)
    assert reopened.collection_sizes() == sizes
    assert reopened.scam_hashes == hashes
    reopened.close()


# --------------------------------------------------------------------------- fusion
def _rag(scam: float, benign: float) -> RAGQueryResult:
    return RAGQueryResult(scam, scam, benign, benign, scam - benign, [], [], 0.1)


def test_extract_fusion_features_layout():
    feats = extract_fusion_features(0.5, 1.0, _rag(0.8, 0.3))
    assert feats.shape == (5,)
    assert feats[0] == pytest.approx(0.0)
    assert np.isfinite(feats[1]) and feats[1] > 10  # clipped logit
    np.testing.assert_allclose(feats[2:], [0.8, 0.3, 0.5])


def test_fusion_fit_predict_and_json_parity(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 5))
    y = (x[:, 1] + 0.5 * x[:, 4] + 0.3 * rng.normal(size=300) > 0).astype(int)

    scorer = Stage2FusionScorer().fit(x, y)
    p = scorer.predict_proba(x)
    assert p.shape == (300,)
    assert ((p > 0.5) == y).mean() > 0.85

    path = scorer.save(tmp_path / "fusion.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["kind"] == "stage2_logreg_fusion"
    loaded = Stage2FusionScorer.load(path)
    assert np.max(np.abs(loaded.predict_proba(x) - p)) < 1e-6


def test_fusion_guards():
    x = np.zeros((4, 5))
    with pytest.raises(ValueError, match="val"):
        Stage2FusionScorer().fit(x, [0, 1, 0, 1], split_name="test")
    with pytest.raises(ValueError, match="both"):
        Stage2FusionScorer().fit(x, [1, 1, 1, 1])
    with pytest.raises(RuntimeError):
        Stage2FusionScorer().predict_proba(x)


def test_rule_based_fusion_blend():
    scorer = RuleBasedFusionScorer(p80_weight=0.6, margin_scale=10.0)
    feats = np.stack(
        [extract_fusion_features(0.5, 0.9, _rag(0.9, 0.2)), extract_fusion_features(0.5, 0.9, _rag(0.2, 0.9))]
    )
    p = scorer.predict_proba(feats)
    expected_hi = 0.6 * 0.9 + 0.4 / (1 + np.exp(-7.0))
    assert p[0] == pytest.approx(expected_hi, abs=1e-6)
    assert p[0] > p[1]


# --------------------------------------------------------------------------- cascade
def _verifier(rag_index, fusion=None, **cfg) -> tuple[Stage2CascadeVerifier, FakePredictor]:
    pred = FakePredictor()
    return Stage2CascadeVerifier(pred, rag_index, fusion, Stage2Config(**cfg)), pred


def test_cascade_fast_exit_safe(rag_index):
    verifier, pred = _verifier(rag_index)
    d = verifier.evaluate_window("caller: hello how are you today")
    assert d.alert_tier == "SAFE" and not d.escalated
    assert d.rag_result is None and d.p_80 is None and d.stage2_ms == 0.0
    assert len(pred.calls) == 1
    assert "fast_exit_safe" in d.reason


def test_cascade_fast_exit_danger(rag_index):
    verifier, pred = _verifier(rag_index)
    d = verifier.evaluate_window("caller: SCAMHIGH buy gift cards")
    assert d.alert_tier == "DANGER" and not d.escalated
    assert d.p_final == pytest.approx(0.95)
    assert len(pred.calls) == 1


def test_cascade_borderline_escalates_with_x80_and_rag(rag_index):
    verifier, pred = _verifier(rag_index)
    w50 = "caller: BORDER please confirm your account"
    w80 = "caller: SCAMHIGH buy gift cards now urgent0 " + w50
    d = verifier.evaluate_window(w50, w80, mode="full")
    assert d.escalated
    assert d.p_50 == pytest.approx(0.60) and d.p_80 == pytest.approx(0.95)
    assert d.rag_result is not None and d.rag_result.margin > 0
    assert pred.calls[1] == [w80]
    assert pred.token_lengths_seen[1] >= 200  # widened budget for X=80
    assert pred.max_token_length == 128  # restored afterwards
    assert d.alert_tier in ("CAUTION", "DANGER")
    assert d.total_ms == pytest.approx(d.stage1_ms + d.stage2_ms)

    # Without a wide window the 50-word text is rescored.
    verifier.evaluate_window(w50, None, mode="full")
    assert pred.calls[-1] == [w50]


def test_cascade_ablation_modes(rag_index):
    verifier, _ = _verifier(rag_index)
    w50 = "caller: BORDER please confirm"
    only = verifier.evaluate_window(w50, mode="stage1_only")
    assert not only.escalated and only.alert_tier == "CAUTION" and only.p_final == pytest.approx(0.6)

    x80 = verifier.evaluate_window(w50, "SCAMHIGH " + w50, mode="stage1_plus_x80")
    assert x80.escalated and x80.rag_result is None and x80.p_final == pytest.approx(0.95)

    rag = verifier.evaluate_window(w50, "SCAMHIGH " + w50, mode="stage1_plus_rag")
    assert rag.escalated and rag.p_80 is None and rag.rag_result is not None

    with pytest.raises(ValueError):
        verifier.evaluate_window(w50, mode="bogus")  # type: ignore[arg-type]


def test_two_consecutive_cautions_escalate_to_danger(rag_index):
    verifier, _ = _verifier(rag_index, fusion=ConstantFusion(0.6))
    words = [f"BORDER{i}" if i % 10 == 0 else f"w{i}" for i in range(130)]
    dialogue = " ".join(words)  # untagged transcript: 130 spoken words

    res = verifier.scan_conversation(dialogue, mode="full")
    assert res.n_windows == 5
    tiers = [e.tier for e in res.events]
    raw = [e.decision.alert_tier for e in res.events]
    assert raw == ["CAUTION"] * 5
    assert tiers[0] == "CAUTION" and tiers[1] == "DANGER"
    assert res.events[1].hysteresis_reason.startswith("sustained_caution")
    assert res.call_tier == "DANGER" and res.first_danger_window == 1
    assert res.escalation_rate == 1.0
    assert res.call_score == pytest.approx(0.6)
    assert res.latency_ms_p95 >= res.latency_ms_p50 >= 0.0

    # Trailing X=80 context is aligned to each window's word_end.
    first, third = res.events[0], res.events[2]
    assert first.wide_text == first.window.text
    assert len(third.wide_text.split()) == 80
    assert third.wide_text.split()[-1] == words[third.window.word_end - 1]


def test_single_caution_does_not_escalate(rag_index):
    verifier, _ = _verifier(rag_index, fusion=ConstantFusion(0.6))
    words = [f"w{i}" for i in range(130)]
    words[125] = "BORDER"  # only the tail window is borderline
    res = verifier.scan_conversation(" ".join(words), mode="full")
    assert [e.tier for e in res.events][-1] == "CAUTION"
    assert res.call_tier == "CAUTION" and res.first_danger_window is None


# --------------------------------------------------------------------------- base rate
def test_bayes_precision_exact_math():
    assert bayes_precision(0.95, 0.019, 0.01) == pytest.approx(0.3356, abs=1e-3)

    y = np.array([1] * 100 + [0] * 1000)
    s = np.array([1.0] * 95 + [0.0] * 5 + [1.0] * 19 + [0.0] * 981)
    m = compute_prevalence_metrics(y, s, threshold=0.5, n_bootstrap=200)
    assert m["tpr"] == pytest.approx(0.95) and m["fpr"] == pytest.approx(0.019)
    p1 = m["prevalences"]["0.01"]
    assert p1["precision"] == pytest.approx(0.336, abs=1e-3)
    assert p1["alerts_per_1000_calls"] == pytest.approx(1000 * (0.0095 + 0.99 * 0.019))
    lo, hi = p1["precision_ci95"]
    assert lo <= p1["precision"] <= hi
    assert m["prevalences"]["0.5"]["precision"] == pytest.approx(0.95 / (0.95 + 0.019))
    assert m["prevalences"]["0.05"]["recall"] == pytest.approx(0.95)


def test_calibrate_two_tier_thresholds():
    rng = np.random.default_rng(1)
    y = np.array([1] * 200 + [0] * 2000)
    s = np.concatenate([rng.uniform(0.5, 1.0, 200), rng.uniform(0.0, 0.7, 2000)])
    t = calibrate_two_tier_thresholds(y, s, target_prevalence=0.01, min_danger_precision=0.8)
    assert t["caution_tpr"] >= 0.95
    assert t["danger_threshold"] >= t["caution_threshold"]
    assert t["danger_target_met"] == 1.0
    assert t["danger_precision_at_target"] >= 0.8
    with pytest.raises(ValueError, match="val"):
        calibrate_two_tier_thresholds(y, s, split_name="test")


def test_run_cascade_ablation_writes_reports(rag_index, tmp_path):
    verifier, _ = _verifier(rag_index)
    test_records = [
        Rec(100, "caller: " + _words("pay", 30) + " SCAMHIGH gift cards " + _words("now", 30), 1, "gift_card"),
        Rec(101, "caller: BORDER " + _words("verify", 70), 1, "bank"),
        Rec(102, "caller: " + _words("lunch", 90), 0, "chat"),
        Rec(103, "caller: " + _words("dentist", 40) + " BORDER " + _words("ok", 20), 0, "chat"),
    ]
    report = run_cascade_ablation(
        verifier, test_records, {"default": 0.5}, output_dir=tmp_path, n_bootstrap=20
    )
    assert set(report["modes"]) == {"stage1_only", "stage1_plus_x80", "stage1_plus_rag", "full"}
    assert report["modes"]["stage1_only"]["escalation_rate"] == 0.0
    assert report["modes"]["full"]["escalation_rate"] > 0.0
    for m in report["modes"].values():
        assert set(m["precision_at"]) == {"0.01", "0.02", "0.05", "0.5"}
        assert m["latency_ms_p95"] >= m["latency_ms_p50"]
    assert (tmp_path / "cascade_ablation.json").exists()
    md = (tmp_path / "cascade_ablation.md").read_text(encoding="utf-8")
    assert "Prec@1%" in md and "stage1_plus_rag" in md

"""Offline unit tests for multi-corpus adapters, leak-free splits, sampler, and OOD evaluation."""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from scam_mil.config import AppConfig
from scam_mil.data.corpora import (
    CorpusRecord,
    compute_corpus_eda,
    count_spoken_words,
    detect_schema,
    load_fraud_call_corpus,
    normalize_dialogue_text,
    normalize_label,
    normalize_rows,
    parse_fraud_call_text,
)
from scam_mil.data.dataset import DialogueRecord
from scam_mil.data.multi_corpus import (
    MultiCorpusConfig,
    MultiCorpusMILDataset,
    build_domain_balanced_sampler,
    build_frozen_multi_corpus_splits,
    check_split_disjointness,
    domain_balanced_weights,
    load_split_manifest,
    normalize_for_dedup,
    save_split_manifest,
)
from scam_mil.evaluation.ood_eval import (
    FRAUD_RAW,
    FRAUD_STITCHED,
    build_short_call_stitched_benchmark,
    evaluate_ood_suite,
    evaluate_tfidf_ood_baseline,
)
from scam_mil.inference.predictor import WindowPredictor

_BENIGN_WORDS = ["weather", "lunch", "meeting", "garden", "coffee", "weekend", "soccer", "recipe", "library", "movie", "dinner", "birthday", "holiday", "train", "school", "homework", "concert", "bakery", "picnic", "museum"]
_SCAM_PHRASES = (
    "buy gift cards now to avoid arrest",
    "verify your social security number immediately",
    "your account is suspended send a wire transfer",
    "pay the refund fee with bitcoin today",
)


def _rec(idx: int, text: str, label: int, source: str, rtype: str | None = None) -> CorpusRecord:
    return CorpusRecord(
        idx=idx,
        dialogue=text,
        label=label,
        type=rtype or f"{source}_{'scam' if label else 'benign'}",
        source=source,
        word_count=count_spoken_words(text),
    )


def _long_dialogue(rng: random.Random, uid: str, scam: bool, turns: int = 8) -> str:
    parts = []
    for t in range(turns):
        speaker = "caller" if t % 2 == 0 else "receiver"
        words = [rng.choice(_BENIGN_WORDS) for _ in range(9)]
        if scam and speaker == "caller" and t >= 2:
            words += rng.choice(_SCAM_PHRASES).split()
        parts.append(f"{speaker}: {uid} " + " ".join(words) + ".")
    return " ".join(parts)


def _short_dialogue(rng: random.Random, uid: str, scam: bool) -> str:
    if scam:
        return f"caller: {uid} hello {rng.choice(_SCAM_PHRASES)}. receiver: who is this?"
    return f"caller: {uid} hi about the {rng.choice(_BENIGN_WORDS)} plans. receiver: sounds great thanks."


def _fraud_line(rng: random.Random, uid: str, scam: bool) -> str:
    if scam:
        return f"{uid} congratulations {rng.choice(_SCAM_PHRASES)} call now"
    return f"{uid} see you at the {rng.choice(_BENIGN_WORDS)} later tonight ok"


def _synthetic_corpora(n: int = 40, seed: int = 0) -> tuple[dict[str, list[CorpusRecord]], list[CorpusRecord]]:
    rng = random.Random(seed)
    bb_types = ("ssn", "refund", "support", "reward")
    bothbosu = [
        _rec(
            i,
            _long_dialogue(rng, f"bb{i}", scam=i % 2 == 0),
            int(i % 2 == 0),
            "bothbosu",
            bb_types[i % 4] if i % 2 == 0 else f"benign_{bb_types[i % 4]}",
        )
        for i in range(n)
    ]
    bb_test = [
        _rec(i, _long_dialogue(rng, f"bbt{i}", scam=i % 2 == 0), int(i % 2 == 0), "bothbosu", "test_type")
        for i in range(n // 2)
    ]
    menaattia = [_rec(i, _short_dialogue(rng, f"mn{i}", scam=i % 2 == 0), int(i % 2 == 0), "menaattia") for i in range(n)]
    fraud = [_rec(i, _fraud_line(rng, f"fc{i}", scam=i % 3 == 0), int(i % 3 == 0), "fraud_call") for i in range(n)]
    return {"bothbosu": bothbosu, "menaattia": menaattia, "fraud_call": fraud}, bb_test


class _KeywordPredictor(WindowPredictor):
    """Fake predictor: high logit when any scam keyword is present in the window."""

    _KEYS = ("gift", "social", "suspended", "bitcoin", "congratulations")

    def __init__(self) -> None:
        self.metadata = {"window_size": 50, "stride": 20}
        self.max_token_length = 128

    def predict_logits(self, window_texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        return np.array(
            [3.0 if any(k in t.lower() for k in self._KEYS) else -3.0 for t in window_texts],
            dtype=np.float32,
        )


# --------------------------------------------------------------------------------------
# Schema normalization
# --------------------------------------------------------------------------------------


def test_normalize_label_variants() -> None:
    for v in (1, "1", "scam", "Fraud", "SPAM", True, 1.0):
        assert normalize_label(v) == 1
    for v in (0, "0", "normal", "benign", "Legitimate", "ham", False):
        assert normalize_label(v) == 0
    for v in (None, "maybe", 2, 0.5, float("nan")):
        assert normalize_label(v) is None


def test_speaker_tag_normalization() -> None:
    raw = "Scammer: Hello   there.  Victim : who is it? Caller: ok  RECEIVER: bye"
    out = normalize_dialogue_text(raw)
    assert out == "caller: Hello there. receiver: who is it? caller: ok receiver: bye"
    # Untagged text is left as-is apart from whitespace.
    assert normalize_dialogue_text("  plain   text here ") == "plain text here"


def test_detect_schema_and_normalize_rows() -> None:
    schema = detect_schema(["Conversation", "is_scam", "scam_type"])
    assert schema == {"text": "Conversation", "label": "is_scam", "type": "scam_type"}
    with pytest.raises(ValueError):
        detect_schema(["foo", "bar"])

    rows = [
        {"dialogue": "Agent: please verify your account now. Customer: why?", "label": "scam"},
        {"dialogue": "caller: lunch at noon? receiver: sure", "label": 0},
        {"dialogue": "   ", "label": 1},
        {"dialogue": "caller: something odd here", "label": "unknown"},
    ]
    recs, stats = normalize_rows(rows, source="menaattia", columns=["dialogue", "label"])
    assert stats == {"raw": 4, "dropped_empty": 1, "dropped_bad_label": 1}
    assert [r.label for r in recs] == [1, 0]
    assert recs[0].dialogue.startswith("caller: please verify") and "receiver: why?" in recs[0].dialogue
    assert recs[0].type == "menaattia_scam" and recs[1].type == "menaattia_benign"
    assert recs[0].word_count == 6  # tags are not spoken words
    assert recs[0].to_dialogue_record() == DialogueRecord(
        idx=recs[0].idx, dialogue=recs[0].dialogue, label=1, type="menaattia_scam"
    )


def test_parse_fraud_call_text_and_local_loader(tmp_path: Path) -> None:
    text = (
        "fraud\thello i am bank manager your debit card will expire\n"
        "normal\tSee you tomorrow at the cafe\n"
        "\n"
        "fraud   Congratulations! You have won a £1000 prize! Call 0906 now.\n"
        "normal  Thank you!\n"
        "garbage line without label\n"
    )
    recs = parse_fraud_call_text(text)
    assert [r.label for r in recs] == [1, 0, 1, 0]
    assert recs[2].dialogue.startswith("Congratulations!")
    assert all(r.source == "fraud_call" for r in recs)

    csv_text = 'label,text\nfraud,"send money, now please"\nham,hi there friend\n'
    csv_recs = parse_fraud_call_text(csv_text)
    assert [(r.label, r.dialogue) for r in csv_recs] == [(1, "send money, now please"), (0, "hi there friend")]

    path = tmp_path / "main_dataset_fcd.txt"
    path.write_text(text, encoding="utf-8")
    assert len(load_fraud_call_corpus(local_path=path)) == 4
    # Cache resolution: no network needed when the file is already in cache_dir.
    assert len(load_fraud_call_corpus(cache_dir=tmp_path)) == 4
    with pytest.raises(FileNotFoundError):
        load_fraud_call_corpus(local_path=tmp_path / "missing.txt")


def test_compute_corpus_eda() -> None:
    recs = [
        _rec(0, "caller: one two three four five", 1, "a"),
        _rec(1, "Caller: One, two three four five!", 0, "a"),  # conflict with idx 0
        _rec(2, "six seven eight nine ten eleven", 0, "b"),
        _rec(3, "six seven eight nine ten eleven", 0, "b"),  # exact dup
        _rec(4, "a b c d e f g h i j", 1, "b"),
    ]
    eda = compute_corpus_eda(recs)
    assert eda["total"] == 5 and eda["num_pos"] == 2 and eda["num_neg"] == 3
    assert eda["pos_ratio"] == pytest.approx(0.4)
    assert eda["exact_duplicates"] == 2  # conflict pair + dup pair both share a key
    assert eda["cross_label_conflicts"] == 1
    assert eda["cross_label_conflict_rows"] == 2
    wc = eda["word_count"]
    assert wc["min"] == 5 and wc["max"] == 10 and wc["median"] == 6
    assert wc["p10"] <= wc["median"] <= wc["p90"]
    assert eda["by_source"] == {"a": 2, "b": 3}


# --------------------------------------------------------------------------------------
# Frozen splits
# --------------------------------------------------------------------------------------


def test_normalize_for_dedup() -> None:
    assert normalize_for_dedup("caller: Hello,   WORLD!! receiver: ok.") == "hello world ok"
    assert normalize_for_dedup("Hello world ok") == normalize_for_dedup("caller: hello... world? ok")


def test_frozen_splits_dedup_conflicts_and_disjointness() -> None:
    corpora, bb_test = _synthetic_corpora(n=60)
    mn = corpora["menaattia"]
    fc = corpora["fraud_call"]
    # Inject: intra dup, cross-corpus dup, label conflict, short row, frozen-test leak.
    mn.append(_rec(1000, mn[0].dialogue, mn[0].label, "menaattia"))  # intra dup
    fc.append(_rec(1001, mn[1].dialogue.replace("caller: ", "").replace("receiver: ", ""), mn[1].label, "fraud_call"))  # cross dup
    fc.append(_rec(1002, mn[2].dialogue, 1 - mn[2].label, "fraud_call"))  # conflict (drops both)
    fc.append(_rec(1003, "hi ok", 0, "fraud_call"))  # short
    mn.append(_rec(1004, bb_test[0].dialogue, bb_test[0].label, "menaattia"))  # frozen test leak

    cfg = MultiCorpusConfig(seed=7)
    splits = build_frozen_multi_corpus_splits(cfg, corpora=corpora, bothbosu_test=bb_test)
    audit = splits.data_audit["per_source"]

    assert audit["fraud_call"]["dropped_short"] == 1
    assert audit["menaattia"]["dropped_conflict"] == 1 and audit["fraud_call"]["dropped_conflict"] == 1
    assert audit["menaattia"]["dropped_dup_intra"] == 1
    assert audit["menaattia"]["dropped_test_leak"] == 1
    assert audit["fraud_call"]["dropped_dup_cross"] == 1
    for s, st in audit.items():
        assert st["raw"] == st["kept"] + st["dropped_short"] + st["dropped_conflict"] + st["dropped_dup"], s

    assert check_split_disjointness(splits) == {"train_val": 0, "train_test": 0, "val_test": 0}
    # BothBosu HF test is untouched and is the only bothbosu test content.
    assert splits.by_source("test")["bothbosu"] == bb_test
    assert "bothbosu" in splits.by_source("val") and "bothbosu" in splits.by_source("train")

    # External corpora: ~70/15/15 and stratified by label.
    for s in ("menaattia", "fraud_call"):
        st = audit[s]
        assert abs(st["train"] / st["kept"] - 0.70) < 0.06
        assert abs(st["test"] / st["kept"] - 0.15) < 0.06
        test_s = splits.by_source("test")[s]
        assert 0 < sum(r.label for r in test_s) < len(test_s)

    again = build_frozen_multi_corpus_splits(cfg, corpora=corpora, bothbosu_test=bb_test)
    assert again.data_audit["fingerprint"] == splits.data_audit["fingerprint"]


def test_no_dedup_still_keeps_duplicates_in_one_split() -> None:
    corpora, bb_test = _synthetic_corpora(n=40)
    mn = corpora["menaattia"]
    for k in range(5):
        mn.append(_rec(2000 + k, mn[3].dialogue, mn[3].label, "menaattia"))
    cfg = MultiCorpusConfig(deduplicate=False)
    splits = build_frozen_multi_corpus_splits(cfg, corpora=corpora, bothbosu_test=bb_test)
    assert check_split_disjointness(splits) == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert splits.data_audit["per_source"]["menaattia"]["dropped_dup"] == 0


def test_manifest_round_trip(tmp_path: Path) -> None:
    corpora, bb_test = _synthetic_corpora(n=30)
    splits = build_frozen_multi_corpus_splits(MultiCorpusConfig(), corpora=corpora, bothbosu_test=bb_test)
    path = save_split_manifest(splits, tmp_path / "manifest.json")
    loaded = load_split_manifest(path)
    assert loaded.train == splits.train and loaded.val == splits.val and loaded.test == splits.test
    assert loaded.data_audit["per_source"] == splits.data_audit["per_source"]

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["splits"]["train"][0]["label"] = 1 - payload["splits"]["train"][0]["label"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        load_split_manifest(path)


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        MultiCorpusConfig(train_ratio=0.8, val_ratio=0.15, test_ratio=0.15)
    with pytest.raises(ValueError):
        MultiCorpusConfig(asr_wer_min=0.3, asr_wer_max=0.1)


# --------------------------------------------------------------------------------------
# Dataset & sampler
# --------------------------------------------------------------------------------------


def _app_cfg(**data_overrides: object) -> AppConfig:
    cfg = AppConfig()
    data = cfg.data.model_copy(update={"speaker_tag_dropout": 0.0, **data_overrides})
    windowing = cfg.windowing.model_copy(update={"train_jitter_ratio": 0.0})
    return cfg.model_copy(update={"data": data, "windowing": windowing})


def test_short_call_stitching_and_matched_controls() -> None:
    corpora, _ = _synthetic_corpora(n=20)
    records = corpora["bothbosu"] + corpora["fraud_call"]
    mcfg = MultiCorpusConfig(short_call_stitch_prob=1.0, benign_control_prob=1.0)
    ds = MultiCorpusMILDataset(records, _app_cfg(stitch_train_prob=0.0, stitch_benign_control_prob=0.0), mcfg, seed=3)

    short_scam = next(i for i, r in enumerate(ds.records) if r.source == "fraud_call" and r.label == 1)
    short_benign = next(i for i, r in enumerate(ds.records) if r.source == "fraud_call" and r.label == 0)
    long_scam = next(i for i, r in enumerate(ds.records) if r.source == "bothbosu" and r.label == 1)

    item = ds[short_scam]
    assert item["is_short"] and item["is_stitched"] and item["label"] == 1
    assert item["formatted"].num_words > ds.records[short_scam].word_count
    assert "bb" in item["formatted"].rendered_text  # spliced into a bothbosu host
    # Spliced short call is tagged as `caller`, so no missing-tag shortcut.
    assert all(w.speaker is not None for w in item["formatted"].words)
    assert len(item["windows"]) >= 2

    ctrl = ds[short_benign]
    assert ctrl["is_stitched"] and ctrl["label"] == 0 and "+" in ctrl["type"]

    # Long records use the base AppConfig probabilities (0 here) -> never stitched.
    assert not ds[long_scam]["is_stitched"]

    # Evaluation mode never stitches.
    eval_ds = MultiCorpusMILDataset(records, _app_cfg(), mcfg, is_train=False)
    assert not eval_ds[short_scam]["is_stitched"]

    off = MultiCorpusMILDataset(records, _app_cfg(), MultiCorpusConfig(short_call_stitch_prob=0.0, benign_control_prob=0.0))
    assert not off[short_scam]["is_stitched"] and not off[short_benign]["is_stitched"]


def test_asr_noise_random_wer_in_range() -> None:
    corpora, _ = _synthetic_corpora(n=10)
    mcfg = MultiCorpusConfig(asr_noise_prob=1.0, asr_wer_min=0.05, asr_wer_max=0.20, short_call_stitch_prob=0.0, benign_control_prob=0.0)
    ds = MultiCorpusMILDataset(corpora["bothbosu"], _app_cfg(stitch_train_prob=0.0, stitch_benign_control_prob=0.0), mcfg, seed=1)
    wers = [ds[i]["asr_wer"] for i in range(len(ds))]
    assert all(0.05 <= w <= 0.20 for w in wers)
    assert len(set(wers)) > 1
    text = ds[0]["formatted"].rendered_text
    assert text == text.lower() and "caller:" not in text


def test_domain_balanced_sampler_expected_probabilities() -> None:
    rng = random.Random(0)
    records: list[CorpusRecord] = []
    # Highly imbalanced sources and labels.
    for s, n, pos_frac in (("bothbosu", 600, 0.5), ("menaattia", 200, 0.2), ("fraud_call", 60, 0.1)):
        for i in range(n):
            records.append(_rec(i, f"{s} {i} " + " ".join(rng.choice(_BENIGN_WORDS) for _ in range(6)), int(i < n * pos_frac), s))

    w = np.asarray(domain_balanced_weights(records))
    w = w / w.sum()
    for s in ("bothbosu", "menaattia", "fraud_call"):
        mass_s = sum(wi for wi, r in zip(w, records) if r.source == s)
        mass_pos = sum(wi for wi, r in zip(w, records) if r.source == s and r.label == 1)
        assert mass_s == pytest.approx(1 / 3, abs=1e-9)
        assert mass_pos == pytest.approx(1 / 6, abs=1e-9)

    sampler = build_domain_balanced_sampler(records, seed=42, num_samples=30000)
    draws = [records[i] for i in sampler]
    src = Counter(r.source for r in draws)
    for s in src:
        assert src[s] / len(draws) == pytest.approx(1 / 3, abs=0.02)
        pos = sum(1 for r in draws if r.source == s and r.label == 1)
        assert pos / src[s] == pytest.approx(0.5, abs=0.03)
    # Deterministic for a fixed seed.
    assert list(build_domain_balanced_sampler(records, seed=1)) == list(build_domain_balanced_sampler(records, seed=1))


def test_sampler_single_label_source_gets_full_mass() -> None:
    records = [_rec(i, f"text number {i} a b c", 0, "only_benign") for i in range(5)] + [
        _rec(i, f"other text {i} a b c", i % 2, "mixed") for i in range(10)
    ]
    w = np.asarray(domain_balanced_weights(records))
    w = w / w.sum()
    assert w[:5].sum() == pytest.approx(0.5)


# --------------------------------------------------------------------------------------
# OOD evaluation
# --------------------------------------------------------------------------------------


def _splits_for_eval():
    corpora, bb_test = _synthetic_corpora(n=60, seed=5)
    return build_frozen_multi_corpus_splits(MultiCorpusConfig(), corpora=corpora, bothbosu_test=bb_test)


def test_short_call_stitched_benchmark_is_split_local() -> None:
    splits = _splits_for_eval()
    test_by = splits.by_source("test")
    bench = build_short_call_stitched_benchmark(test_by["fraud_call"], test_by["bothbosu"], seed=1)
    n_pos = sum(r.label for r in test_by["fraud_call"])
    assert sum(s.label for s in bench) == n_pos
    assert len(bench) == len(test_by["fraud_call"])
    assert all(s.splice_word_span[1] > s.splice_word_span[0] for s in bench)
    assert all(s.needle_word_span is not None for s in bench if s.label == 1)


def test_evaluate_ood_suite_with_fake_predictor(tmp_path: Path) -> None:
    splits = _splits_for_eval()
    res = evaluate_ood_suite(_KeywordPredictor(), splits, tmp_path, source_threshold=0.5)
    assert set(res["corpora"]) == {"bothbosu", "menaattia", FRAUD_RAW, FRAUD_STITCHED}
    for name, c in res["corpora"].items():
        for regime in ("zero_shot", "target_val_calibrated"):
            m = c[regime]
            for key in ("roc_auc", "pr_auc", "f1", "precision", "recall", "fpr", "fp", "fn"):
                assert key in m, (name, regime, key)
        assert c["zero_shot"]["roc_auc"] == pytest.approx(1.0), name
        assert c["zero_shot"]["fp"] == 0 and c["zero_shot"]["fn"] == 0
        assert len(c["errors_at_source_threshold"]["top_fp"]) <= 5
    assert "needle_localization_at_source_threshold" in res["corpora"][FRAUD_STITCHED]

    summary = json.loads((tmp_path / "ood_eval_summary.json").read_text(encoding="utf-8"))
    assert summary["source_threshold"] == 0.5
    report = (tmp_path / "ood_eval_report.md").read_text(encoding="utf-8")
    assert "fraud_call_stitched" in report and "zero-shot" in report


def test_evaluate_ood_suite_reports_errors_and_threshold_shift(tmp_path: Path) -> None:
    splits = _splits_for_eval()
    # A threshold above every score -> every scam is a false negative at zero-shot.
    res = evaluate_ood_suite(_KeywordPredictor(), splits, tmp_path, source_threshold=0.99, include_stitched_fraud=False)
    assert FRAUD_STITCHED not in res["corpora"]
    mn = res["corpora"]["menaattia"]
    assert mn["zero_shot"]["recall"] == 0.0 and mn["zero_shot"]["fn"] == mn["zero_shot"]["n_pos"]
    assert 1 <= len(mn["errors_at_source_threshold"]["top_fn"]) <= 5
    assert mn["target_val_calibrated"]["f1"] == pytest.approx(1.0)
    assert mn["target_val_threshold"] < 0.99


def test_tfidf_ood_baseline() -> None:
    splits = _splits_for_eval()
    test_by = splits.by_source("test")
    stitched = build_short_call_stitched_benchmark(test_by["fraud_call"], test_by["bothbosu"], seed=2)
    res = evaluate_tfidf_ood_baseline(
        splits.by_source("train")["bothbosu"],
        splits.by_source("val")["bothbosu"],
        {
            "bothbosu": test_by["bothbosu"],
            "menaattia": test_by["menaattia"],
            FRAUD_RAW: test_by["fraud_call"],
            FRAUD_STITCHED: stitched,
        },
    )
    assert set(res["per_corpus"]) == {"bothbosu", "menaattia", FRAUD_RAW, FRAUD_STITCHED}
    assert 0.0 < res["threshold"] < 1.0
    assert res["num_train_windows"] > 0
    assert res["per_corpus"]["bothbosu"]["roc_auc"] > 0.9
    for m in res["per_corpus"].values():
        assert {"roc_auc", "pr_auc", "f1", "fpr", "fp", "fn"} <= set(m)

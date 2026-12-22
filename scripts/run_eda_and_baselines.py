"""Reproducible EDA and credible baseline benchmarks on BothBosu/scam-dialogue.

Uses the exact split logic (`val_ratio=0.15`, `stratify=type`, `seed=42`), exact
preprocessing/windowing (`X=50, stride=20`), and exact deterministic stitched
needle-in-a-haystack test benchmark (`150 pos + 150 neg`, `seed=244`) as `scam_mil`.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
import time
import types
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]


def _load_pure_module(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# Load pure-Python data utilities from src/scam_mil/data without importing torch
_pkg_scam = types.ModuleType("scam_mil")
_pkg_data = types.ModuleType("scam_mil.data")
sys.modules["scam_mil"] = _pkg_scam
sys.modules["scam_mil.data"] = _pkg_data
_prep = _load_pure_module("scam_mil.data.preprocessing", ROOT / "src/scam_mil/data/preprocessing.py")
_win = _load_pure_module("scam_mil.data.windowing", ROOT / "src/scam_mil/data/windowing.py")
_stitch = _load_pure_module("scam_mil.data.stitching", ROOT / "src/scam_mil/data/stitching.py")
_asr = _load_pure_module("scam_mil.data.asr_noise", ROOT / "src/scam_mil/data/asr_noise.py")

format_dialogue = _prep.format_dialogue
format_turns = _prep.format_turns
parse_turns = _prep.parse_turns
build_needle_benchmark = _stitch.build_needle_benchmark
slice_windows = _win.slice_windows
apply_asr_noise = _asr.apply_asr_noise


@dataclass(frozen=True)
class DialogueRecord:
    idx: int
    dialogue: str
    label: int
    type: str


def download_scam_dialogue(cache_dir: Path) -> tuple[list[DialogueRecord], list[DialogueRecord]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_pq = cache_dir / "train.parquet"
    test_pq = cache_dir / "test.parquet"

    if not train_pq.exists() or not test_pq.exists():
        meta_url = "https://huggingface.co/api/datasets/BothBosu/scam-dialogue/parquet"
        resp = requests.get(meta_url, timeout=30)
        resp.raise_for_status()
        meta = resp.json()
        # Handle {"default": {"train": [...], "test": [...]}}
        cfg = meta.get("default", next(iter(meta.values())))
        for split_name, out_path in (("train", train_pq), ("test", test_pq)):
            url = cfg[split_name][0]
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            out_path.write_bytes(r.content)

    def _read_split(path: Path) -> list[DialogueRecord]:
        table = pq.read_table(path)
        rows = table.to_pylist()
        return [
            DialogueRecord(
                idx=i,
                dialogue=str(row["dialogue"]),
                label=int(row["label"]),
                type=str(row["type"]),
            )
            for i, row in enumerate(rows)
        ]

    return _read_split(train_pq), _read_split(test_pq)


def calibrate_threshold(labels: Sequence[int], probs: Sequence[float]) -> float:
    y = np.asarray(labels, dtype=np.int32)
    p = np.asarray(probs, dtype=np.float64)
    candidates = np.unique(np.concatenate([np.linspace(0.05, 0.95, 91), p]))
    best_f1 = -1.0
    best_thr = 0.50
    for thr in candidates:
        preds = (p >= thr).astype(np.int32)
        f1 = f1_score(y, preds, zero_division=0)
        if f1 > best_f1 or (math.isclose(f1, best_f1) and abs(thr - 0.5) < abs(best_thr - 0.5)):
            best_f1 = f1
            best_thr = float(thr)
    neg_max = float(p[y == 0].max())
    pos_min = float(p[y == 1].min())
    if pos_min > neg_max:
        best_thr = float(np.clip(0.5 * (neg_max + pos_min), 0.25, 0.75))
    return round(best_thr, 4)


def window_overlap_fraction(win, span: tuple[int, int]) -> float:
    inter = max(0, min(win.word_end, span[1]) - max(win.word_start, span[0]))
    return inter / max(1, win.num_words)


def window_iou(win, span: tuple[int, int]) -> float:
    inter = max(0, min(win.word_end, span[1]) - max(win.word_start, span[0]))
    union = max(win.word_end, span[1]) - min(win.word_start, span[0])
    return inter / max(1, union)


def eval_window_scorer(
    name: str,
    score_texts_fn,
    val_records: Sequence[DialogueRecord],
    test_records: Sequence[DialogueRecord],
    stitched_test: Sequence[Any],
    window_size: int = 50,
    stride: int = 20,
    fixed_threshold: float | None = None,
) -> dict[str, Any]:
    def _score_dialogues(records, drop_tags: bool = False):
        flat_texts = []
        lengths = []
        all_wins = []
        for r in records:
            fmt = format_dialogue(r.dialogue, speaker_mode="keep", drop_tags=drop_tags)
            wins = slice_windows(fmt, window_size=window_size, stride=stride, right_align_tail=True, min_window_words=10)
            all_wins.append(wins)
            flat_texts.extend([w.text for w in wins])
            lengths.append(len(wins))
        t0 = time.perf_counter()
        probs = score_texts_fn(flat_texts)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_win_ms = elapsed_ms / max(1, len(flat_texts))
        out = []
        cur = 0
        for r, wins, n in zip(records, all_wins, lengths):
            wp = list(probs[cur : cur + n])
            cur += n
            out.append((r, wins, wp, max(wp) if wp else 0.0))
        return out, per_win_ms

    def _score_stitched(samples):
        flat_texts = []
        lengths = []
        all_wins = []
        for s in samples:
            fmt = format_turns(list(s.turns), speaker_mode="keep", drop_tags=False)
            wins = slice_windows(fmt, window_size=window_size, stride=stride, right_align_tail=True, min_window_words=10)
            all_wins.append(wins)
            flat_texts.extend([w.text for w in wins])
            lengths.append(len(wins))
        probs = score_texts_fn(flat_texts)
        out = []
        cur = 0
        for s, wins, n in zip(samples, all_wins, lengths):
            wp = list(probs[cur : cur + n])
            cur += n
            out.append((s, wins, wp, max(wp) if wp else 0.0))
        return out

    val_scored, _ = _score_dialogues(val_records, drop_tags=False)
    thr = (
        fixed_threshold
        if fixed_threshold is not None
        else calibrate_threshold([r.label for r, _, _, _ in val_scored], [mp for _, _, _, mp in val_scored])
    )

    test_scored, ms_per_win = _score_dialogues(test_records, drop_tags=False)
    test_raw_scored, _ = _score_dialogues(test_records, drop_tags=True)
    stitched_scored = _score_stitched(stitched_test)

    def _bag_metrics(scored):
        y_true = [r.label for r, _, _, _ in scored]
        y_score = [mp for _, _, _, mp in scored]
        y_pred = [1 if s >= thr else 0 for s in y_score]
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        return {
            "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
            "pr_auc": round(float(average_precision_score(y_true, y_score)), 4),
            "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "fpr": round(float(fp / max(1, fp + tn)), 4),
            "fp": int(fp),
            "fn": int(fn),
        }

    # Tier-2 needle metrics
    win_labels, win_scores = [], []
    top1_hits, pos_count = 0, 0
    top1_ious, top1_ovs = [], []
    benign_ctx_scores, benign_ctrl_scores, needle_scores = [], [], []
    stitched_detected, stitched_early_fp = 0, 0
    for sample, wins, w_probs, _ in stitched_scored:
        if sample.label == 1 and sample.needle_word_span is not None and wins:
            pos_count += 1
            best_idx = int(np.argmax(w_probs))
            ov = window_overlap_fraction(wins[best_idx], sample.needle_word_span)
            iou = window_iou(wins[best_idx], sample.needle_word_span)
            top1_ovs.append(ov)
            top1_ious.append(iou)
            if ov > 0.0:
                top1_hits += 1
            # streaming detection / early fp
            n_start, n_end = sample.needle_word_span
            had_early = False
            detected = False
            for w, p in zip(wins, w_probs):
                if p < thr:
                    continue
                if w.word_end <= n_start:
                    had_early = True
                elif w.word_end > n_start and w.word_start < n_end:
                    detected = True
                    break
            if had_early:
                stitched_early_fp += 1
            if detected:
                stitched_detected += 1

            for w, p in zip(wins, w_probs):
                wov = window_overlap_fraction(w, sample.needle_word_span)
                if wov >= 0.45:
                    win_labels.append(1)
                    win_scores.append(p)
                    needle_scores.append(p)
                elif wov == 0.0:
                    win_labels.append(0)
                    win_scores.append(p)
                    benign_ctx_scores.append(p)
        elif sample.label == 0:
            for p in w_probs:
                win_labels.append(0)
                win_scores.append(p)
                benign_ctrl_scores.append(p)

    # Also evaluate benign call #200 if present
    benign_200_max = None
    for r, _wins, _w_probs, mp in test_scored:
        if r.idx == 200:
            benign_200_max = round(float(mp), 4)
            break

    return {
        "name": name,
        "threshold": thr,
        "ms_per_window": round(ms_per_win, 4),
        "test_bag": _bag_metrics(test_scored),
        "test_raw_asr": _bag_metrics(test_raw_scored),
        "needle": {
            "window_roc_auc": round(float(roc_auc_score(win_labels, win_scores)), 4),
            "window_pr_auc": round(float(average_precision_score(win_labels, win_scores)), 4),
            "top1_hit_rate": round(top1_hits / max(1, pos_count), 4),
            "mean_top1_overlap": round(float(np.mean(top1_ovs)), 4),
            "mean_top1_iou": round(float(np.mean(top1_ious)), 4),
            "benign_context_fpr": round(float(np.mean([s >= thr for s in benign_ctx_scores])), 4),
            "benign_control_fpr": round(float(np.mean([s >= thr for s in benign_ctrl_scores])), 4),
            "mean_needle_prob": round(float(np.mean(needle_scores)), 4),
            "mean_ctrl_prob": round(float(np.mean(benign_ctrl_scores)), 4),
            "stitched_recall": round(stitched_detected / max(1, pos_count), 4),
            "early_pre_scam_alert_rate": round(stitched_early_fp / max(1, pos_count), 4),
        },
        "benign_call_200_max_prob": benign_200_max,
    }


def main() -> None:
    cache_dir = Path("/tmp/scam_dialogue_cache")
    full_train, full_test = download_scam_dialogue(cache_dir)

    train_records, val_records = train_test_split(
        full_train,
        test_size=0.15,
        stratify=[r.type for r in full_train],
        random_state=42,
    )
    all_records = full_train + full_test

    # ======================== 1. COMPREHENSIVE EDA ========================
    def _stats(records: Sequence[DialogueRecord]) -> dict[str, Any]:
        word_lens = []
        turn_counts = []
        has_tags = 0
        empty_count = 0
        by_type_words: dict[str, list[int]] = defaultdict(list)
        by_label_words: dict[int, list[int]] = defaultdict(list)
        type_counts = Counter()
        label_counts = Counter()
        for r in records:
            type_counts[r.type] += 1
            label_counts[r.label] += 1
            turns = parse_turns(r.dialogue)
            fmt = format_turns(turns, speaker_mode="keep", drop_tags=False)
            if fmt.num_words == 0:
                empty_count += 1
            if any(t.speaker is not None for t in turns):
                has_tags += 1
            word_lens.append(fmt.num_words)
            turn_counts.append(len(turns))
            by_type_words[r.type].append(fmt.num_words)
            by_label_words[r.label].append(fmt.num_words)

        arr = np.array(word_lens)
        tarr = np.array(turn_counts)
        return {
            "count": len(records),
            "label_counts": dict(label_counts),
            "type_counts": dict(sorted(type_counts.items())),
            "empty_dialogues": empty_count,
            "with_speaker_tags": has_tags,
            "words": {
                "min": int(arr.min()),
                "p10": round(float(np.percentile(arr, 10)), 1),
                "median": round(float(np.median(arr)), 1),
                "mean": round(float(arr.mean()), 1),
                "p90": round(float(np.percentile(arr, 90)), 1),
                "max": int(arr.max()),
            },
            "turns": {
                "min": int(tarr.min()),
                "median": round(float(np.median(tarr)), 1),
                "mean": round(float(tarr.mean()), 1),
                "max": int(tarr.max()),
            },
            "mean_words_by_label": {
                str(k): round(float(np.mean(v)), 1) for k, v in by_label_words.items()
            },
            "mean_words_by_type": {
                k: round(float(np.mean(v)), 1) for k, v in sorted(by_type_words.items())
            },
            "word_lengths_all": word_lens,
            "turn_counts_all": turn_counts,
        }

    # Exact duplicate & cross-split overlap check
    def norm(s: str) -> str:
        return " ".join(s.lower().strip().split())
    train_texts_norm = [norm(r.dialogue) for r in full_train]
    test_texts_norm = [norm(r.dialogue) for r in full_test]
    exact_dups_train = len(train_texts_norm) - len(set(train_texts_norm))
    exact_dups_test = len(test_texts_norm) - len(set(test_texts_norm))
    cross_split_exact = len(set(train_texts_norm) & set(test_texts_norm))

    # Near-duplicate check via TF-IDF cosine similarity (> 0.90) between train and test
    vec_dup = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=10000)
    X_tr_dup = vec_dup.fit_transform([r.dialogue for r in full_train])
    X_te_dup = vec_dup.transform([r.dialogue for r in full_test])
    sim_mat = (X_te_dup @ X_tr_dup.T).toarray()
    max_sim_per_test = sim_mat.max(axis=1)
    near_dups_gt_80 = int((max_sim_per_test > 0.80).sum())
    near_dups_gt_70 = int((max_sim_per_test > 0.70).sum())

    # Keyword "scam" occurrence in benign calls (concrete example!)
    benign_with_scam_word = []
    for r in full_test:
        if r.label == 0 and "scam" in r.dialogue.lower():
            benign_with_scam_word.append({"idx": r.idx, "type": r.type, "snippet": r.dialogue[:420]})

    # Representative examples for slides
    ex_scam = next(r for r in full_test if r.type == "ssn")
    ex_benign_tele = next(r for r in full_test if r.type == "telemarketing")
    ex_benign_200 = full_test[200]

    # Top discriminating n-grams (fitted on train only)
    vec_eda = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", min_df=5, max_features=8000)
    X_eda = vec_eda.fit_transform([format_dialogue(r.dialogue, drop_tags=True).rendered_text for r in train_records])
    y_eda = np.array([r.label for r in train_records])
    clf_eda = LogisticRegression(C=2.0, max_iter=1000)
    clf_eda.fit(X_eda, y_eda)
    feat_names = np.array(vec_eda.get_feature_names_out())
    coefs = clf_eda.coef_[0]
    top_scam_ngrams = [(str(feat_names[i]), round(float(coefs[i]), 3)) for i in np.argsort(coefs)[-12:][::-1]]
    top_benign_ngrams = [(str(feat_names[i]), round(float(coefs[i]), 3)) for i in np.argsort(coefs)[:12]]

    eda_summary = {
        "total_dialogues": len(all_records),
        "splits": {
            "train": len(train_records),
            "val": len(val_records),
            "test": len(full_test),
        },
        "all_stats": {k: v for k, v in _stats(all_records).items() if k not in ("word_lengths_all", "turn_counts_all")},
        "train_stats": {k: v for k, v in _stats(train_records).items() if k not in ("word_lengths_all", "turn_counts_all")},
        "val_stats": {k: v for k, v in _stats(val_records).items() if k not in ("word_lengths_all", "turn_counts_all")},
        "test_stats": {k: v for k, v in _stats(full_test).items() if k not in ("word_lengths_all", "turn_counts_all")},
        "duplicates": {
            "exact_train": exact_dups_train,
            "exact_test": exact_dups_test,
            "cross_split_exact": cross_split_exact,
            "test_max_tfidf_sim_mean": round(float(max_sim_per_test.mean()), 4),
            "test_max_tfidf_sim_max": round(float(max_sim_per_test.max()), 4),
            "test_near_dups_gt_0_70": near_dups_gt_70,
            "test_near_dups_gt_0_80": near_dups_gt_80,
        },
        "top_scam_ngrams": top_scam_ngrams,
        "top_benign_ngrams": top_benign_ngrams,
        "benign_test_with_word_scam_count": len(benign_with_scam_word),
        "examples": {
            "scam_ssn": {"idx": ex_scam.idx, "type": ex_scam.type, "text": ex_scam.dialogue[:500]},
            "benign_telemarketing": {"idx": ex_benign_tele.idx, "type": ex_benign_tele.type, "text": ex_benign_tele.dialogue[:500]},
            "benign_200": {"idx": ex_benign_200.idx, "type": ex_benign_200.type, "text": ex_benign_200.dialogue[:600]},
        },
    }

    # ======================== 2. CREDIBLE BASELINES ========================
    # Match exact 300 stitched calls used by `results/window_size_comparison.json`
    # for strict apples-to-apples comparison on identical test splits.
    stitched_test = build_needle_benchmark(
        full_test,
        num_pos=150,
        num_neg=150,
        seed=42 + 202,
        speaker_mode="keep",
        needle_min_words=45,
        needle_max_words=110,
        without_replacement=False,
    )

    # Baseline 1: Keyword / Regex Heuristic
    SCAM_PATTERNS = [
        r"\bsocial security\b", r"\bssn\b", r"\bgift card", r"\barrest\b", r"\bwarrant\b",
        r"\bsuspended\b", r"\bcompromised\b", r"\bremote access\b", r"\btech support\b",
        r"\brefund\b", r"\boverpaid\b", r"\bprocessing fee\b", r"\bprize\b", r"\bsweepstakes\b",
        r"\blottery\b", r"\bcongratulations\b", r"\bverify your\b", r"\bbank account\b",
        r"\brouting number\b", r"\bcredit card\b", r"\bscam\b", r"\bfraud\b", r"\bvirus\b",
        r"\bmalware\b", r"\blegal action\b", r"\birs\b", r"\bimmediately\b", r"\burgent\b",
    ]
    compiled_pats = [re.compile(p, re.IGNORECASE) for p in SCAM_PATTERNS]

    def score_keyword(texts: Sequence[str]) -> np.ndarray:
        scores = []
        for t in texts:
            hits = sum(1 for p in compiled_pats if p.search(t))
            # smooth monotone score in [0, 1]
            scores.append(1.0 - math.exp(-0.55 * hits))
        return np.array(scores, dtype=np.float64)

    res_keyword = eval_window_scorer(
        "Keyword/Regex Heuristic",
        score_keyword,
        val_records,
        full_test,
        stitched_test,
    )

    # Baseline 2: Full-Call TF-IDF + Logistic Regression (evaluated both on full calls AND on 50-word windows!)
    vec_full = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=15000, sublinear_tf=True)
    X_tr_full = vec_full.fit_transform([r.dialogue for r in train_records])
    y_tr_full = np.array([r.label for r in train_records])
    clf_full = LogisticRegression(C=2.0, max_iter=1000, random_state=42)
    clf_full.fit(X_tr_full, y_tr_full)

    # Full-call evaluation (true non-streaming oracle call score)
    val_full_probs = clf_full.predict_proba(vec_full.transform([r.dialogue for r in val_records]))[:, 1]
    thr_full_call = calibrate_threshold([r.label for r in val_records], val_full_probs)
    test_full_probs = clf_full.predict_proba(vec_full.transform([r.dialogue for r in full_test]))[:, 1]
    test_full_preds = [1 if p >= thr_full_call else 0 for p in test_full_probs]
    tn, fp, fn, tp = confusion_matrix([r.label for r in full_test], test_full_preds, labels=[0, 1]).ravel()
    res_tfidf_fullcall_only = {
        "name": "TF-IDF + LogReg (Full-Call Non-Streaming)",
        "threshold": thr_full_call,
        "roc_auc": round(float(roc_auc_score([r.label for r in full_test], test_full_probs)), 4),
        "pr_auc": round(float(average_precision_score([r.label for r in full_test], test_full_probs)), 4),
        "f1": round(float(f1_score([r.label for r in full_test], test_full_preds)), 4),
        "precision": round(float(precision_score([r.label for r in full_test], test_full_preds)), 4),
        "recall": round(float(recall_score([r.label for r in full_test], test_full_preds)), 4),
        "fp": int(fp),
        "fn": int(fn),
    }

    # Same Full-Call TF-IDF applied to 50-word sliding windows (exposes length shift!)
    def score_tfidf_full_on_win(texts: Sequence[str]) -> np.ndarray:
        return clf_full.predict_proba(vec_full.transform(texts))[:, 1]

    res_tfidf_full_on_win = eval_window_scorer(
        "TF-IDF + LogReg (Full-Call Model on 50w Windows)",
        score_tfidf_full_on_win,
        val_records,
        full_test,
        stitched_test,
    )

    # Baseline 3: Naive Weak-Label Window TF-IDF + LogReg (every window inherits bag label Y)
    win_train_texts, win_train_labels = [], []
    for r in train_records:
        fmt = format_dialogue(r.dialogue, speaker_mode="keep", drop_tags=False)
        wins = slice_windows(fmt, window_size=50, stride=20, right_align_tail=True, min_window_words=10)
        for w in wins:
            win_train_texts.append(w.text)
            win_train_labels.append(r.label)
    vec_win = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=20000, sublinear_tf=True)
    X_tr_win = vec_win.fit_transform(win_train_texts)
    clf_win = LogisticRegression(C=2.0, max_iter=1000, random_state=42)
    clf_win.fit(X_tr_win, np.array(win_train_labels))

    def score_tfidf_weak_win(texts: Sequence[str]) -> np.ndarray:
        return clf_win.predict_proba(vec_win.transform(texts))[:, 1]

    res_tfidf_weak_win = eval_window_scorer(
        "TF-IDF + LogReg (Naive Weak-Label Windows)",
        score_tfidf_weak_win,
        val_records,
        full_test,
        stitched_test,
    )

    # Bonus: LOTO generalization test on TF-IDF Full-Call & Weak-Window (demonstrates dataset topic shift!)
    loto_tfidf = {}
    for scam_type in ("ssn", "refund", "support", "reward"):
        tr_sub = [r for r in train_records if r.type != scam_type]
        val_sub = [r for r in val_records if r.type != scam_type]
        te_unseen = [r for r in full_test if r.label == 0 or r.type == scam_type]
        v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=15000, sublinear_tf=True)
        c = LogisticRegression(C=2.0, max_iter=1000, random_state=42)
        c.fit(v.fit_transform([r.dialogue for r in tr_sub]), [r.label for r in tr_sub])
        vp = c.predict_proba(v.transform([r.dialogue for r in val_sub]))[:, 1]
        t_cal = calibrate_threshold([r.label for r in val_sub], vp)
        tp_probs = c.predict_proba(v.transform([r.dialogue for r in te_unseen]))[:, 1]
        tp_preds = [1 if p >= t_cal else 0 for p in tp_probs]
        y_u = [r.label for r in te_unseen]
        loto_tfidf[scam_type] = {
            "roc_auc": round(float(roc_auc_score(y_u, tp_probs)), 4),
            "recall": round(float(recall_score(y_u, tp_preds)), 4),
            "f1": round(float(f1_score(y_u, tp_preds)), 4),
        }

    # Inspect telemarketing test calls & hardest benign calls under TF-IDF weak window
    tele_samples = []
    for r in full_test:
        if r.type == "telemarketing":
            fmt = format_dialogue(r.dialogue, speaker_mode="keep", drop_tags=False)
            wins = slice_windows(fmt, window_size=50, stride=20, right_align_tail=True, min_window_words=10)
            wp = score_tfidf_weak_win([w.text for w in wins])
            tele_samples.append((float(np.max(wp)), r.idx, wins[int(np.argmax(wp))].text))
    tele_samples.sort(reverse=True)

    # ASR Noise Stress Test (lowercase + no punctuation + 10% & 20% WER) on baselines
    import random as _random
    asr_stress: dict[str, Any] = {}
    for wer_val in (0.10, 0.20):
        rng_asr = _random.Random(42 + int(wer_val * 100))
        noisy_test = [
            DialogueRecord(
                idx=r.idx,
                dialogue=apply_asr_noise(r.dialogue, lowercase=True, strip_punctuation=True, wer=wer_val, rng=rng_asr),
                label=r.label,
                type=r.type,
            )
            for r in full_test
        ]
        # Score each baseline on noisy ASR test calls using its clean validation threshold
        wer_key = f"wer_{int(wer_val * 100)}pct"
        asr_stress[wer_key] = {}
        for b_name, fn, thr in (
            ("keyword_heuristic", score_keyword, res_keyword["threshold"]),
            ("tfidf_fullcall_on_50w", score_tfidf_full_on_win, res_tfidf_full_on_win["threshold"]),
            ("tfidf_naive_weak_win", score_tfidf_weak_win, res_tfidf_weak_win["threshold"]),
        ):
            y_t, y_s = [], []
            for nr in noisy_test:
                fmt = format_dialogue(nr.dialogue, speaker_mode="strip", drop_tags=True)
                wins = slice_windows(fmt, window_size=50, stride=20, right_align_tail=True, min_window_words=10)
                wp = fn([w.text for w in wins])
                y_t.append(nr.label)
                y_s.append(float(max(wp)) if len(wp) else 0.0)
            y_p = [1 if s >= thr else 0 for s in y_s]
            asr_stress[wer_key][b_name] = {
                "roc_auc": round(float(roc_auc_score(y_t, y_s)), 4),
                "f1": round(float(f1_score(y_t, y_p, zero_division=0)), 4),
                "recall": round(float(recall_score(y_t, y_p, zero_division=0)), 4),
                "precision": round(float(precision_score(y_t, y_p, zero_division=0)), 4),
            }

    output = {
        "eda": eda_summary,
        "baselines": {
            "keyword_heuristic": res_keyword,
            "tfidf_fullcall_nonstreaming": res_tfidf_fullcall_only,
            "tfidf_fullcall_on_50w_windows": res_tfidf_full_on_win,
            "tfidf_naive_weak_window": res_tfidf_weak_win,
            "tfidf_loto_unseen_scam": loto_tfidf,
            "asr_noise_stress_test": asr_stress,
        },
        "hardest_telemarketing_windows": [
            {"tfidf_prob": round(p, 4), "test_idx": idx, "window_text": txt}
            for p, idx, txt in tele_samples[:5]
        ],
    }

    out_path = ROOT / "results" / "eda_and_baselines.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print("\n=== EDA SUMMARY ===")
    print(json.dumps({k: v for k, v in eda_summary.items() if k != "examples"}, indent=2))
    print("\n=== BASELINE SUMMARY ===")
    print(json.dumps(output["baselines"], indent=2))


if __name__ == "__main__":
    main()

"""Dual-template semantic RAG index (scam vs. benign) on embedded local Qdrant.

Zero Docker: the Qdrant engine runs in-process via ``QdrantClient(location=":memory:")``
or ``QdrantClient(path=<local dir>)``.

Anti-leakage contract
---------------------
* Templates are built **only** from ``train`` records (``split_name`` must be ``"train"``).
* Windows inside scam calls (``Y=1``) are indexed as scam templates only when the Stage 1
  window probability is ``>= scam_min_prob``; benign chit-chat inside scam calls is skipped.
* Normalized SHA-1 hashes of every indexed template are kept so evaluation texts can be
  checked for exact overlap via :meth:`DualTemplateRAGIndex.assert_no_split_leakage`.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from scam_mil.data.preprocessing import format_dialogue
from scam_mil.data.windowing import slice_windows

SCAM_COLLECTION = "scam_templates"
BENIGN_COLLECTION = "benign_templates"
_MANIFEST_NAME = "template_manifest.json"


# --------------------------------------------------------------------------- embedders
@runtime_checkable
class TextEmbedder(Protocol):
    """Anything that maps texts to an ``(n, dim)`` float array of L2-normalized rows."""

    @property
    def dim(self) -> int: ...

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat[None, :]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return mat / norms


class SentenceTransformerEmbedder:
    """Lazy-loaded ``sentence-transformers`` embedder (default ``BAAI/bge-small-en-v1.5``)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: str = "cpu",
        batch_size: int = 64,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @property
    def dim(self) -> int:
        model = self._load()
        getter = getattr(model, "get_sentence_embedding_dimension", None) or getattr(
            model, "get_embedding_dimension", None
        )
        if getter is not None:
            value = getter()
            if value:
                return int(value)
        return int(self.encode(["dimension probe"]).shape[1])

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        model = self._load()
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        emb = model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return _l2_normalize(emb)


# --------------------------------------------------------------------------- results
@dataclass(frozen=True)
class TemplateMatch:
    text: str
    score: float
    label: int
    source: str
    call_type: str


@dataclass(frozen=True)
class RAGQueryResult:
    sim_scam_max: float
    sim_scam_mean: float
    sim_benign_max: float
    sim_benign_mean: float
    margin: float
    top_scam_matches: list[TemplateMatch] = field(default_factory=list)
    top_benign_matches: list[TemplateMatch] = field(default_factory=list)
    latency_ms: float = 0.0


@dataclass(frozen=True)
class _Candidate:
    text: str
    prob: float
    label: int
    source: str
    call_type: str


def normalize_text_hash(text: str) -> str:
    """SHA-1 of lower-cased, whitespace-collapsed text (speaker tags kept verbatim)."""
    norm = " ".join(text.lower().split())
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- index
class DualTemplateRAGIndex:
    """Two cosine collections (``scam_templates`` / ``benign_templates``) in local Qdrant."""

    def __init__(
        self,
        embedder: TextEmbedder,
        qdrant_path: str | Path = ":memory:",
        *,
        client: Any = None,
        upsert_batch_size: int = 256,
    ) -> None:
        self.embedder = embedder
        self.qdrant_path = str(qdrant_path)
        self.upsert_batch_size = int(upsert_batch_size)
        if client is None:
            from qdrant_client import QdrantClient

            if self.qdrant_path == ":memory:":
                client = QdrantClient(location=":memory:")
            else:
                Path(self.qdrant_path).mkdir(parents=True, exist_ok=True)
                client = QdrantClient(path=self.qdrant_path)
        self.client = client
        self.scam_hashes: set[str] = set()
        self.benign_hashes: set[str] = set()
        self.build_stats: dict[str, Any] = {}

    # ------------------------------------------------------------------ persistence
    @property
    def _manifest_path(self) -> Path | None:
        if self.qdrant_path == ":memory:":
            return None
        return Path(self.qdrant_path) / _MANIFEST_NAME

    def save_manifest(self) -> Path | None:
        path = self._manifest_path
        if path is None:
            return None
        payload = {
            "scam_hashes": sorted(self.scam_hashes),
            "benign_hashes": sorted(self.benign_hashes),
            "build_stats": self.build_stats,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, embedder: TextEmbedder, qdrant_path: str | Path) -> DualTemplateRAGIndex:
        """Re-open a previously built on-disk index (collections + leakage manifest)."""
        index = cls(embedder, qdrant_path)
        path = index._manifest_path
        if path is None or not path.exists():
            raise FileNotFoundError(f"No template manifest found under {qdrant_path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        index.scam_hashes = set(payload.get("scam_hashes", []))
        index.benign_hashes = set(payload.get("benign_hashes", []))
        index.build_stats = dict(payload.get("build_stats", {}))
        return index

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if close is not None:
            close()

    # ------------------------------------------------------------------ building
    def _recreate_collections(self, dim: int) -> None:
        from qdrant_client import models

        for name in (SCAM_COLLECTION, BENIGN_COLLECTION):
            if self.client.collection_exists(name):
                self.client.delete_collection(name)
            self.client.create_collection(
                collection_name=name,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )

    def _upsert(self, collection: str, items: Sequence[_Candidate]) -> None:
        from qdrant_client import models

        for start in range(0, len(items), self.upsert_batch_size):
            batch = list(items[start : start + self.upsert_batch_size])
            vectors = _l2_normalize(self.embedder.encode([c.text for c in batch]))
            points = [
                models.PointStruct(
                    id=start + offset,
                    vector=vectors[offset].tolist(),
                    payload={
                        "text": cand.text,
                        "label": int(cand.label),
                        "source": cand.source,
                        "call_type": cand.call_type,
                        "stage1_prob": float(cand.prob),
                    },
                )
                for offset, cand in enumerate(batch)
            ]
            self.client.upsert(collection_name=collection, points=points, wait=True)

    @staticmethod
    def _stratified_take(
        groups: dict[str, list[_Candidate]], budget: int, rng: random.Random
    ) -> list[_Candidate]:
        """Round-robin over call types; inside each type keep the given order."""
        if budget <= 0:
            return []
        keys = sorted(groups)
        rng.shuffle(keys)
        queues = {k: list(groups[k]) for k in keys}
        taken: list[_Candidate] = []
        while len(taken) < budget and any(queues.values()):
            for key in keys:
                if queues[key] and len(taken) < budget:
                    taken.append(queues[key].pop(0))
        return taken

    def build_from_train_records(
        self,
        train_records: Sequence[Any],
        predictor: Any,
        *,
        window_size: int = 50,
        stride: int = 20,
        scam_min_prob: float = 0.85,
        max_scam_templates: int = 1500,
        max_benign_templates: int = 2000,
        hard_benign_fraction: float = 0.5,
        min_window_words: int = 10,
        speaker_mode: str | None = None,
        batch_size: int = 64,
        seed: int = 42,
        split_name: str = "train",
    ) -> dict[str, Any]:
        """Index Stage-1-confident scam windows and hard + stratified benign windows.

        ``train_records`` items need ``.dialogue``, ``.label`` and (optionally) ``.type``
        / ``.idx`` attributes (e.g. ``DialogueRecord``). Only ``split_name="train"`` is
        accepted, to keep val/test text out of the template store.
        """
        if split_name != "train":
            raise ValueError(
                f"RAG templates must be built from the train split only, got '{split_name}'"
            )
        rng = random.Random(seed)
        mode = speaker_mode or (getattr(predictor, "metadata", None) or {}).get(
            "speaker_mode", "keep"
        )

        texts: list[str] = []
        meta: list[tuple[int, str, str]] = []
        for rec_pos, rec in enumerate(train_records):
            formatted = format_dialogue(rec.dialogue, speaker_mode=mode)
            windows = slice_windows(
                formatted,
                window_size=window_size,
                stride=stride,
                right_align_tail=True,
                min_window_words=min_window_words,
            )
            rec_id = getattr(rec, "idx", rec_pos)
            call_type = str(getattr(rec, "type", "unknown") or "unknown")
            for w in windows:
                texts.append(w.text)
                meta.append((int(rec.label), f"train:{rec_id}:w{w.window_idx}", call_type))

        probs = (
            np.asarray(predictor.predict_proba(texts, batch_size=batch_size), dtype=np.float64)
            if texts
            else np.empty((0,))
        )

        seen: set[str] = set()
        scam_groups: dict[str, list[_Candidate]] = defaultdict(list)
        benign_pool: list[_Candidate] = []
        n_scam_windows = 0
        n_scam_rejected = 0
        for text, prob, (label, source, call_type) in zip(texts, probs, meta, strict=True):
            h = normalize_text_hash(text)
            if h in seen:
                continue
            seen.add(h)
            cand = _Candidate(text, float(prob), label, source, call_type)
            if label == 1:
                n_scam_windows += 1
                if prob >= scam_min_prob:
                    scam_groups[call_type].append(cand)
                else:
                    n_scam_rejected += 1
            else:
                benign_pool.append(cand)

        for group in scam_groups.values():
            group.sort(key=lambda c: -c.prob)
        scam_selected = self._stratified_take(scam_groups, max_scam_templates, rng)

        # Hard negatives first (highest Stage 1 score), then stratified random coverage.
        benign_sorted = sorted(benign_pool, key=lambda c: -c.prob)
        n_hard = min(len(benign_sorted), round(max_benign_templates * hard_benign_fraction))
        hard = benign_sorted[:n_hard]
        rest_groups: dict[str, list[_Candidate]] = defaultdict(list)
        for cand in benign_sorted[n_hard:]:
            rest_groups[cand.call_type].append(cand)
        for group in rest_groups.values():
            rng.shuffle(group)
        benign_selected = hard + self._stratified_take(
            rest_groups, max_benign_templates - len(hard), rng
        )

        self._recreate_collections(int(self.embedder.dim))
        self._upsert(SCAM_COLLECTION, scam_selected)
        self._upsert(BENIGN_COLLECTION, benign_selected)

        self.scam_hashes = {normalize_text_hash(c.text) for c in scam_selected}
        self.benign_hashes = {normalize_text_hash(c.text) for c in benign_selected}
        self.build_stats = {
            "split": split_name,
            "n_records": len(train_records),
            "n_windows": len(texts),
            "n_scam_windows": n_scam_windows,
            "n_scam_rejected_low_prob": n_scam_rejected,
            "n_scam_templates": len(scam_selected),
            "n_benign_pool": len(benign_pool),
            "n_benign_hard": len(hard),
            "n_benign_templates": len(benign_selected),
            "scam_min_prob": scam_min_prob,
            "window_size": window_size,
            "stride": stride,
            "seed": seed,
        }
        self.save_manifest()
        return dict(self.build_stats)

    # ------------------------------------------------------------------ leakage
    def assert_no_split_leakage(
        self, eval_texts: Sequence[str], *, strict: bool = True
    ) -> dict[str, int]:
        """Count exact (normalized) overlaps between eval texts and indexed templates.

        With ``strict=True`` any overlap raises ``ValueError``; otherwise counts are returned.
        """
        n_scam = n_benign = 0
        for text in eval_texts:
            h = normalize_text_hash(text)
            n_scam += int(h in self.scam_hashes)
            n_benign += int(h in self.benign_hashes)
        report = {
            "n_eval": len(eval_texts),
            "n_overlap": n_scam + n_benign,
            "n_scam_overlap": n_scam,
            "n_benign_overlap": n_benign,
        }
        if strict and report["n_overlap"] > 0:
            raise ValueError(f"Split leakage detected between eval texts and RAG index: {report}")
        return report

    # ------------------------------------------------------------------ querying
    def _search(self, collection: str, vector: list[float], top_k: int) -> list[Any]:
        if hasattr(self.client, "query_points"):
            resp = self.client.query_points(
                collection_name=collection, query=vector, limit=top_k, with_payload=True
            )
            return list(resp.points)
        return list(  # pragma: no cover - qdrant-client < 1.10 fallback
            self.client.search(
                collection_name=collection, query_vector=vector, limit=top_k, with_payload=True
            )
        )

    @staticmethod
    def _to_matches(points: Sequence[Any]) -> list[TemplateMatch]:
        out: list[TemplateMatch] = []
        for p in points:
            payload = p.payload or {}
            out.append(
                TemplateMatch(
                    text=str(payload.get("text", "")),
                    score=float(p.score),
                    label=int(payload.get("label", -1)),
                    source=str(payload.get("source", "")),
                    call_type=str(payload.get("call_type", "unknown")),
                )
            )
        return out

    def query(self, text: str, top_k: int = 5) -> RAGQueryResult:
        t0 = time.perf_counter()
        vector = _l2_normalize(self.embedder.encode([text]))[0].tolist()
        scam = self._to_matches(self._search(SCAM_COLLECTION, vector, top_k))
        benign = self._to_matches(self._search(BENIGN_COLLECTION, vector, top_k))
        latency_ms = (time.perf_counter() - t0) * 1000.0

        scam_scores = [m.score for m in scam]
        benign_scores = [m.score for m in benign]
        sim_scam_max = max(scam_scores) if scam_scores else 0.0
        sim_benign_max = max(benign_scores) if benign_scores else 0.0
        return RAGQueryResult(
            sim_scam_max=float(sim_scam_max),
            sim_scam_mean=float(np.mean(scam_scores)) if scam_scores else 0.0,
            sim_benign_max=float(sim_benign_max),
            sim_benign_mean=float(np.mean(benign_scores)) if benign_scores else 0.0,
            margin=float(sim_scam_max - sim_benign_max),
            top_scam_matches=scam,
            top_benign_matches=benign,
            latency_ms=float(latency_ms),
        )

    def collection_sizes(self) -> dict[str, int]:
        return {
            name: int(self.client.count(collection_name=name).count)
            for name in (SCAM_COLLECTION, BENIGN_COLLECTION)
            if self.client.collection_exists(name)
        }

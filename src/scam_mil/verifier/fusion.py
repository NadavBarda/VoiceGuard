"""Stage 2 score fusion: val-fitted logistic regression and a rule-based ablation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from scam_mil.verifier.rag_index import RAGQueryResult

FEATURE_NAMES: tuple[str, ...] = (
    "logit_p50",
    "logit_p80",
    "sim_scam_max",
    "sim_benign_max",
    "margin",
)
_EPS = 1e-6


def _logit(p: float) -> float:
    q = float(np.clip(p, _EPS, 1.0 - _EPS))
    return float(np.log(q / (1.0 - q)))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -60.0, 60.0)))


def extract_fusion_features(
    p_50: float, p_80: float, rag_res: RAGQueryResult
) -> np.ndarray:
    """``[logit(p_50), logit(p_80), sim_scam_max, sim_benign_max, margin]`` as float64."""
    return np.array(
        [
            _logit(p_50),
            _logit(p_80),
            float(rag_res.sim_scam_max),
            float(rag_res.sim_benign_max),
            float(rag_res.margin),
        ],
        dtype=np.float64,
    )


def _as_2d(features: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(features, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"Expected {len(FEATURE_NAMES)} fusion features, got {arr.shape[1]}")
    return arr


class Stage2FusionScorer:
    """StandardScaler + balanced LogisticRegression, fitted strictly on the ``val`` split."""

    def __init__(self, C: float = 1.0, max_iter: int = 1000) -> None:
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(C=self.C, class_weight="balanced", max_iter=self.max_iter),
                ),
            ]
        )
        self.fitted = False
        self.fit_info: dict[str, Any] = {}

    def fit(
        self,
        features: np.ndarray,
        labels: Sequence[int] | np.ndarray,
        *,
        split_name: str = "val",
    ) -> Stage2FusionScorer:
        if split_name != "val":
            raise ValueError(f"Stage2FusionScorer must be fitted on 'val' only, got '{split_name}'")
        x = _as_2d(features)
        y = np.asarray(labels, dtype=np.int64).reshape(-1)
        if len(np.unique(y)) < 2:
            raise ValueError("Fusion fit requires both positive and negative examples")
        self.pipeline.fit(x, y)
        self.fitted = True
        self.fit_info = {
            "split": split_name,
            "n_samples": len(y),
            "n_positive": int(y.sum()),
        }
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Positive-class probability, shape ``(n,)``."""
        if not self.fitted:
            raise RuntimeError("Stage2FusionScorer is not fitted")
        return self.pipeline.predict_proba(_as_2d(features))[:, 1]

    # ------------------------------------------------------------------ JSON I/O
    def to_dict(self) -> dict[str, Any]:
        if not self.fitted:
            raise RuntimeError("Cannot serialize an unfitted Stage2FusionScorer")
        scaler: StandardScaler = self.pipeline.named_steps["scaler"]
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        return {
            "kind": "stage2_logreg_fusion",
            "version": 1,
            "feature_names": list(FEATURE_NAMES),
            "C": self.C,
            "max_iter": self.max_iter,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "coef": clf.coef_.tolist(),
            "intercept": clf.intercept_.tolist(),
            "classes": [int(c) for c in clf.classes_],
            "fit_info": self.fit_info,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Stage2FusionScorer:
        if payload.get("kind") != "stage2_logreg_fusion":
            raise ValueError(f"Not a Stage 2 fusion payload: {payload.get('kind')!r}")
        if list(payload["feature_names"]) != list(FEATURE_NAMES):
            raise ValueError("Fusion feature names mismatch")
        obj = cls(C=payload.get("C", 1.0), max_iter=payload.get("max_iter", 1000))
        n_feat = len(FEATURE_NAMES)

        scaler: StandardScaler = obj.pipeline.named_steps["scaler"]
        scaler.mean_ = np.asarray(payload["scaler_mean"], dtype=np.float64)
        scaler.scale_ = np.asarray(payload["scaler_scale"], dtype=np.float64)
        scaler.var_ = scaler.scale_**2
        scaler.n_features_in_ = n_feat
        scaler.n_samples_seen_ = np.int64(payload.get("fit_info", {}).get("n_samples", 0))

        clf: LogisticRegression = obj.pipeline.named_steps["clf"]
        clf.coef_ = np.asarray(payload["coef"], dtype=np.float64).reshape(1, n_feat)
        clf.intercept_ = np.asarray(payload["intercept"], dtype=np.float64).reshape(1)
        clf.classes_ = np.asarray(payload["classes"], dtype=np.int64)
        clf.n_features_in_ = n_feat
        clf.n_iter_ = np.asarray([0], dtype=np.int32)

        obj.fitted = True
        obj.fit_info = dict(payload.get("fit_info", {}))
        return obj

    def save(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: Path | str) -> Stage2FusionScorer:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class RuleBasedFusionScorer:
    """Ablation: ``w * p_80 + (1 - w) * sigmoid(margin_scale * (margin - margin_offset))``."""

    def __init__(
        self,
        p80_weight: float = 0.6,
        margin_scale: float = 10.0,
        margin_offset: float = 0.0,
    ) -> None:
        if not 0.0 <= p80_weight <= 1.0:
            raise ValueError("p80_weight must lie in [0, 1]")
        self.p80_weight = float(p80_weight)
        self.margin_scale = float(margin_scale)
        self.margin_offset = float(margin_offset)
        self.fitted = True

    def fit(self, features: np.ndarray, labels: Any, **_: Any) -> RuleBasedFusionScorer:
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        x = _as_2d(features)
        p_80 = _sigmoid(x[:, 1])
        rag = _sigmoid(self.margin_scale * (x[:, 4] - self.margin_offset))
        return self.p80_weight * p_80 + (1.0 - self.p80_weight) * rag

"""Week 12 lightweight Stage 2 verifier: local Qdrant RAG, X=80 rescore, val-fitted fusion."""

from scam_mil.verifier.cascade import (
    CASCADE_MODES,
    CascadeDecision,
    ConversationCascadeResult,
    Stage2CascadeVerifier,
    Stage2Config,
    WindowCascadeEvent,
)
from scam_mil.verifier.fusion import (
    FEATURE_NAMES,
    RuleBasedFusionScorer,
    Stage2FusionScorer,
    extract_fusion_features,
)
from scam_mil.verifier.rag_index import (
    DualTemplateRAGIndex,
    RAGQueryResult,
    SentenceTransformerEmbedder,
    TemplateMatch,
    TextEmbedder,
    normalize_text_hash,
)

__all__ = [
    "CASCADE_MODES",
    "FEATURE_NAMES",
    "CascadeDecision",
    "ConversationCascadeResult",
    "DualTemplateRAGIndex",
    "RAGQueryResult",
    "RuleBasedFusionScorer",
    "SentenceTransformerEmbedder",
    "Stage2CascadeVerifier",
    "Stage2Config",
    "Stage2FusionScorer",
    "TemplateMatch",
    "TextEmbedder",
    "WindowCascadeEvent",
    "extract_fusion_features",
    "normalize_text_hash",
]

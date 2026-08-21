"""EchoBase Hybrid Retrieval, Confidence Gating, and Web Fallback Module."""

from app.retrieval.confidence_gate import RetrievalConfidenceGate
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.query_classifier import QueryClassifier
from app.retrieval.reranker import LocalCrossEncoderReranker, MockReranker
from app.retrieval.service import HybridRetrievalService
from app.retrieval.web_search import SearXNGWebRetriever

__all__ = [
    "HybridRetriever",
    "LocalCrossEncoderReranker",
    "MockReranker",
    "HybridRetrievalService",
    "RetrievalConfidenceGate",
    "SearXNGWebRetriever",
    "QueryClassifier",
]

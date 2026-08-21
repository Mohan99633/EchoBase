"""Unit tests for EchoBase Multi-Signal RetrievalConfidenceGate."""

import pytest
from app.core.schemas import DocumentMetadata, SearchResult
from app.retrieval.confidence_gate import RetrievalConfidenceGate


def test_confidence_gate_high_confidence():
    gate = RetrievalConfidenceGate(high_threshold=0.85, medium_threshold=0.60)
    meta = DocumentMetadata(doc_id="doc_1", language="hi", source="ai4bharat")
    candidates = [
        SearchResult(
            id="c1",
            text="भारत की राजधानी नई दिल्ली है। नई दिल्ली में राष्ट्रपति भवन स्थित है।",
            score=0.92,
            rank=1,
            source="hybrid",
            metadata=meta,
        ),
        SearchResult(
            id="c2",
            text="नई दिल्ली भारत का प्रमुख प्रशासनिक केंद्र है।",
            score=0.88,
            rank=2,
            source="dense",
            metadata=meta,
        ),
    ]

    conf = gate.evaluate(
        candidates=candidates,
        query="भारत की राजधानी क्या है?",
        target_language="hi",
    )

    assert conf.confidence_level == "HIGH"
    assert conf.confidence_score >= 0.85
    assert conf.language_match is True
    assert conf.query_coverage_score > 0.0


def test_confidence_gate_medium_confidence():
    gate = RetrievalConfidenceGate(high_threshold=0.88, medium_threshold=0.60)
    meta = DocumentMetadata(doc_id="doc_2", language="te", source="ai4bharat")
    candidates = [
        SearchResult(
            id="c1",
            text="హైదరాబాద్ తెలంగాణ రాష్ట్ర రాజధాని నగరం.",
            score=0.72,
            rank=1,
            source="hybrid",
            metadata=meta,
        ),
    ]

    conf = gate.evaluate(
        candidates=candidates,
        query="తెలంగాణ రాజధాని ఏది?",
        target_language="te",
    )

    assert conf.confidence_level in ("HIGH", "MEDIUM")
    assert conf.language_match is True


def test_confidence_gate_low_confidence_empty():
    gate = RetrievalConfidenceGate()
    conf = gate.evaluate(candidates=[], query="What is the speed of sound?")

    assert conf.confidence_level == "LOW"
    assert conf.confidence_score == 0.0
    assert conf.supporting_chunks_count == 0


def test_confidence_gate_cross_language_penalty():
    gate = RetrievalConfidenceGate(high_threshold=0.85, medium_threshold=0.60)
    # Query is in Telugu ('te'), but candidate is in English ('en')
    meta = DocumentMetadata(doc_id="doc_en", language="en", source="ai4bharat")
    candidates = [
        SearchResult(
            id="c1",
            text="New Delhi is the capital city of India.",
            score=0.95,
            rank=1,
            source="hybrid",
            metadata=meta,
        ),
    ]

    conf = gate.evaluate(
        candidates=candidates,
        query="భారతదేశ రాజధాని ఏది?",
        target_language="te",
    )

    # Cross-language penalty should prevent HIGH confidence for language-scoped queries
    assert conf.language_match is False
    assert conf.confidence_score <= 0.65

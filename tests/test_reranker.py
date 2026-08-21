"""Tests for Cross-Encoder and Mock Rerankers."""

import pytest
from app.core.schemas import DocumentMetadata, SearchResult
from app.retrieval.reranker import LocalCrossEncoderReranker, MockReranker


@pytest.fixture
def candidate_chunks():
    return [
        SearchResult(
            id="cand_1",
            text="सूर्य हमारे सौर मंडल के केंद्र में स्थित तारा है।",
            score=0.015,
            rank=1,
            source="hybrid",
        ),
        SearchResult(
            id="cand_2",
            text="नई दिल्ली भारत की आधिकारिक राजधानी है और यहाँ संसद स्थित है।",
            score=0.014,
            rank=2,
            source="hybrid",
        ),
        SearchResult(
            id="cand_3",
            text="ताजमहल मुगल सम्राट शाहजहाँ द्वारा निर्मित एक स्थापत्य स्मारक है।",
            score=0.013,
            rank=3,
            source="hybrid",
        ),
    ]


@pytest.mark.asyncio
async def test_mock_reranker(candidate_chunks):
    """Verify MockReranker promotes the chunk with highest keyword/token overlap."""
    reranker = MockReranker()
    reranked = await reranker.rerank(
        query="भारत की राजधानी क्या है?",
        candidates=candidate_chunks,
        top_k=2,
    )

    assert len(reranked) == 2
    # cand_2 has "भारत", "राजधानी", "है" -> should be #1
    assert reranked[0].id == "cand_2"
    assert reranked[0].rank == 1
    assert reranked[0].source == "reranked"


@pytest.mark.asyncio
async def test_cross_encoder_reranker_fallback(candidate_chunks):
    """Verify LocalCrossEncoderReranker handles execution cleanly."""
    reranker = LocalCrossEncoderReranker(model_name="mock-model")
    reranked = await reranker.rerank(
        query="ताजमहल किसने बनवाया?",
        candidates=candidate_chunks,
        top_k=1,
    )

    assert len(reranked) == 1
    assert reranked[0].id == "cand_3"

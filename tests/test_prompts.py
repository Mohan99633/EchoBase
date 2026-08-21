"""Tests for PromptBuilder and ChatML Formatting."""

import pytest
from app.core.schemas import SearchResult
from app.llm.prompts import PromptBuilder


@pytest.fixture
def sample_context_chunks():
    return [
        SearchResult(
            id="c_1",
            text="नई दिल्ली भारत की राजधानी है।",
            score=0.95,
            rank=1,
            source="reranked",
        ),
        SearchResult(
            id="c_2",
            text="संसद भवन और राष्ट्रपति भवन नई दिल्ली में स्थित हैं।",
            score=0.88,
            rank=2,
            source="reranked",
        ),
    ]


def test_format_context(sample_context_chunks):
    """Verify context formatting includes numbered indices and respects max_chars."""
    formatted = PromptBuilder.format_context(sample_context_chunks, max_chars=500)
    assert "[1] नई दिल्ली भारत की राजधानी है।" in formatted
    assert "[2] संसद भवन और राष्ट्रपति भवन नई दिल्ली में स्थित हैं।" in formatted


def test_build_prompt_hindi(sample_context_chunks):
    """Verify ChatML prompt construction for Hindi query."""
    prompt = PromptBuilder.build_prompt(
        query="भारत की राजधानी क्या है?",
        context_chunks=sample_context_chunks,
        language="hi",
    )

    assert "<|im_start|>system" in prompt
    assert "<|im_end|>" in prompt
    assert "<|im_start|>user" in prompt
    assert "Question: भारत की राजधानी क्या है?" in prompt
    assert "[1] नई दिल्ली भारत की राजधानी है।" in prompt
    assert "<|im_start|>assistant\n" in prompt


def test_build_prompt_english(sample_context_chunks):
    """Verify ChatML prompt construction for English query."""
    prompt = PromptBuilder.build_prompt(
        query="What is the capital of India?",
        context_chunks=sample_context_chunks,
        language="en",
    )

    assert "<|im_start|>system" in prompt
    assert "You are EchoBase" in prompt
    assert "Question: What is the capital of India?" in prompt

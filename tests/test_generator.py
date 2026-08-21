"""Tests for Local and Mock LLM Generators and TTFT Measurement."""

import pytest
from app.core.schemas import GenerationResult
from app.llm.generator import LocalLLMGenerator, MockLLMGenerator


@pytest.mark.asyncio
async def test_mock_llm_generator():
    """Verify MockLLMGenerator produces valid GenerationResult with TTFT and token count."""
    generator = MockLLMGenerator()
    prompt = "<|im_start|>user\nContext:\n[1] नई दिल्ली भारत की राजधानी है।\n\nQuestion: भारत की राजधानी क्या है?<|im_end|>\n<|im_start|>assistant\n"
    
    result = await generator.generate(prompt, max_tokens=30)
    assert isinstance(result, GenerationResult)
    assert "नई दिल्ली" in result.text
    assert result.token_count > 0
    assert result.ttft_ms > 0.0
    assert result.generation_ms >= result.ttft_ms
    assert result.finish_reason == "stop"


@pytest.mark.asyncio
async def test_mock_llm_streaming():
    """Verify MockLLMGenerator streams tokens asynchronously."""
    generator = MockLLMGenerator()
    prompt = "Context: [1] ताजमहल आगरा में है। Question: ताजमहल कहाँ है?"

    tokens = []
    async for token in generator.generate_stream(prompt, max_tokens=20):
        tokens.append(token)

    assert len(tokens) > 0
    combined = "".join(tokens).strip()
    assert "ताजमहल" in combined or "आगरा" in combined or "संदर्भ" in combined


@pytest.mark.asyncio
async def test_local_llm_generator_fallback():
    """Verify LocalLLMGenerator falls back cleanly to mock generator when weights are not present."""
    generator = LocalLLMGenerator()
    prompt = "Context: [1] सूर्य एक तारा है। Question: सूर्य क्या है?"

    result = await generator.generate(prompt, max_tokens=25)
    assert isinstance(result, GenerationResult)
    assert len(result.text) > 0
    assert result.ttft_ms > 0.0

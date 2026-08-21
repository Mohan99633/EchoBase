"""Tests for Official Qwen3-4B LLM Configuration, Manager, and Generation."""

from pathlib import Path
import pytest
from app.core.config import get_settings
from app.core.schemas import SearchResult
from app.llm.generator import LocalLLMGenerator, MockLLMGenerator
from app.llm.manager import ModelManager, ModelNotFoundError
from app.llm.prompts import PromptBuilder
from scripts.download_llm import verify_model_file


def test_qwen3_4b_configuration():
    """Verify default official Qwen3-4B configuration settings."""
    settings = get_settings()
    assert settings.LLM_REPO_ID == "Qwen/Qwen3-4B-GGUF"
    assert settings.LLM_FILENAME == "Qwen3-4B-Q4_K_M.gguf"
    assert settings.LLM_PROVIDER in ["local_llama_cpp", "mock", "gemini"]
    assert settings.LLM_MODEL_PATH.name == "Qwen3-4B-Q4_K_M.gguf"
    assert settings.LLM_CONTEXT_WINDOW == 2048
    assert settings.LLM_MAX_OUTPUT_TOKENS in [80, 256]


def test_model_manager_singleton_and_hardware():
    """Verify ModelManager singleton instance and hardware detection."""
    m1 = ModelManager()
    m2 = ModelManager()
    assert m1 is m2

    hardware = m1.detect_hardware()
    assert "os" in hardware
    assert "cpu_threads" in hardware
    assert "cuda_available" in hardware


def test_model_manager_missing_model_handling(tmp_path: Path):
    """Verify that attempting to load a missing model throws clear ModelNotFoundError."""
    manager = ModelManager()
    missing_path = tmp_path / "non_existent_model.gguf"
    with pytest.raises(ModelNotFoundError) as exc_info:
        manager.load_llama_instance(missing_path)
    assert "Qwen3-4B model not found" in str(exc_info.value)
    assert "Run: python scripts/download_llm.py" in str(exc_info.value)


def test_model_file_verification(tmp_path: Path):
    """Verify GGUF file size validation logic."""
    fake_empty = tmp_path / "empty.gguf"
    fake_empty.write_bytes(b"")
    assert not verify_model_file(fake_empty, min_size_mb=100)

    fake_small = tmp_path / "small.gguf"
    fake_small.write_bytes(b"x" * 1024)
    assert not verify_model_file(fake_small, min_size_mb=1)


@pytest.mark.asyncio
async def test_prompt_builder_grounding_and_languages():
    """Verify PromptBuilder produces strict ChatML prompts across languages."""
    chunks = [
        SearchResult(id="c1", text="नई दिल्ली भारत की राजधानी है।", score=0.95, rank=1),
    ]

    prompt_hi = PromptBuilder.build_prompt(
        query="भारत की राजधानी क्या है?",
        context_chunks=chunks,
        language="hi",
    )
    assert "<|im_start|>system" in prompt_hi
    assert "EchoBase" in prompt_hi
    assert "<|im_start|>user" in prompt_hi
    assert "नई दिल्ली भारत की राजधानी है।" in prompt_hi
    assert "<|im_start|>assistant" in prompt_hi

    prompt_en = PromptBuilder.build_prompt(
        query="What is the capital?",
        context_chunks=chunks,
        language="en",
    )
    assert "Answer the question concisely" in prompt_en
    assert "ONLY the provided Context" in prompt_en


@pytest.mark.asyncio
async def test_mock_llm_generator_multilingual():
    """Verify MockLLMGenerator produces accurate grounded answers."""
    gen = MockLLMGenerator()
    prompt = "Question: भारत की राजधानी क्या है?"
    res = await gen.generate(prompt, max_tokens=80)
    assert "नई दिल्ली" in res.text
    assert res.ttft_ms >= 0
    assert res.generation_ms > 0
    assert res.token_count > 0


@pytest.mark.asyncio
async def test_local_llm_generator_fallback_when_unweighted():
    """Verify LocalLLMGenerator gracefully handles missing weights with informative fallback."""
    gen = LocalLLMGenerator()
    prompt = "Question: What is the capital of India?"
    res = await gen.generate(prompt, max_tokens=80)
    assert "New Delhi" in res.text
    assert res.token_count > 0

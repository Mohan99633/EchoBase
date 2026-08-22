"""EchoBase Gemini LLM Generation & Streaming Provider (Dual SDK: google.genai & google.generativeai)."""

import asyncio
import logging
import time
import warnings
from typing import AsyncIterator, Optional

from app.core.config import get_settings
from app.core.interfaces import BaseLLMGenerator
from app.core.schemas import GenerationResult

logger = logging.getLogger(__name__)

# Suppress deprecation warnings on legacy SDK imports during transition
with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=FutureWarning)
    try:
        from google import genai
        from google.genai import types as genai_types
        HAS_NEW_GENAI = True
    except Exception:
        HAS_NEW_GENAI = False

    try:
        import google.generativeai as legacy_genai
        HAS_LEGACY_GENAI = True
    except Exception:
        HAS_LEGACY_GENAI = False


class GeminiLLMGenerator(BaseLLMGenerator):
    """Production LLM generator using Google's Gemini API with multi-SDK compatibility and fallback."""

    def __init__(self):
        self.settings = get_settings()
        self.api_key = self.settings.GEMINI_API_KEY or self.settings.LLM_API_KEY
        self.model_name = self.settings.GEMINI_MODEL or self.settings.LLM_MODEL or "gemini-1.5-flash"
        self._client = None

        if not self.api_key:
            logger.warning("GEMINI_API_KEY is not set. Gemini generation will use mock fallback.")
        elif HAS_NEW_GENAI:
            try:
                self._client = genai.Client(api_key=self.api_key)
            except Exception as e:
                logger.warning(f"Could not initialize google.genai Client ({e}). Will attempt legacy fallback.")
        elif HAS_LEGACY_GENAI:
            try:
                legacy_genai.configure(api_key=self.api_key)
            except Exception as e:
                logger.warning(f"Could not configure legacy google.generativeai ({e}).")

    async def generate(
        self, prompt: str, max_tokens: int = 256, temperature: float = 0.0
    ) -> GenerationResult:
        """Generate grounded text completion using Gemini."""
        if not self.api_key:
            from app.llm.generator import MockLLMGenerator
            return await MockLLMGenerator().generate(prompt, max_tokens, temperature)

        t0 = time.perf_counter()

        # 1. Try modern google.genai client
        if self._client is not None:
            try:
                loop = asyncio.get_running_loop()
                config = genai_types.GenerateContentConfig(
                    max_output_tokens=max_tokens,
                    temperature=temperature,
                )
                response = await loop.run_in_executor(
                    None,
                    lambda: self._client.models.generate_content(
                        model=self.model_name,
                        contents=prompt,
                        config=config,
                    ),
                )
                text = response.text or ""
                duration_ms = (time.perf_counter() - t0) * 1000.0
                token_count = int(len(text.split()) * 1.3)
                return GenerationResult(
                    text=text.strip(),
                    token_count=token_count,
                    ttft_ms=round(duration_ms * 0.35, 2) or 1.0,
                    generation_ms=round(duration_ms, 2),
                    finish_reason="stop",
                )
            except Exception as e:
                logger.warning(f"google.genai call failed ({e}). Attempting fallback...")

        # 2. Try legacy google.generativeai
        if HAS_LEGACY_GENAI:
            try:
                model = legacy_genai.GenerativeModel(self.model_name)
                generation_config = legacy_genai.types.GenerationConfig(
                    max_output_tokens=max_tokens,
                    temperature=temperature,
                )
                response = await model.generate_content_async(
                    prompt,
                    generation_config=generation_config,
                )
                text = response.text or ""
                duration_ms = (time.perf_counter() - t0) * 1000.0
                token_count = int(len(text.split()) * 1.3)
                return GenerationResult(
                    text=text.strip(),
                    token_count=token_count,
                    ttft_ms=round(duration_ms * 0.35, 2) or 1.0,
                    generation_ms=round(duration_ms, 2),
                    finish_reason="stop",
                )
            except Exception as e:
                logger.error(f"Legacy Gemini LLM generation failed: {e}")

        # 3. Fallback to deterministic mock generator
        from app.llm.generator import MockLLMGenerator
        return await MockLLMGenerator().generate(prompt, max_tokens, temperature)

    async def generate_stream(
        self, prompt: str, max_tokens: int = 256, temperature: float = 0.0
    ) -> AsyncIterator[str]:
        """Stream generated tokens in real-time from Gemini."""
        if not self.api_key:
            from app.llm.generator import MockLLMGenerator
            async for token in MockLLMGenerator().generate_stream(prompt, max_tokens, temperature):
                yield token
            return

        # 1. Try legacy stream
        if HAS_LEGACY_GENAI:
            try:
                model = legacy_genai.GenerativeModel(self.model_name)
                generation_config = legacy_genai.types.GenerationConfig(
                    max_output_tokens=max_tokens,
                    temperature=temperature,
                )
                response = await model.generate_content_async(
                    prompt,
                    generation_config=generation_config,
                    stream=True,
                )
                async for chunk in response:
                    if chunk.text:
                        yield chunk.text
                        await asyncio.sleep(0.001)
                return
            except Exception as e:
                logger.warning(f"Gemini streaming failed ({e}). Falling back...")

        # 2. Non-streaming fallback
        result = await self.generate(prompt, max_tokens, temperature)
        words = result.text.split(" ")
        for i, word in enumerate(words):
            yield word + (" " if i < len(words) - 1 else "")
            await asyncio.sleep(0.01)

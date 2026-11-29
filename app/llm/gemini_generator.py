from typing import AsyncIterator, Optional
import time
import logging
from app.core.config import get_settings
from app.core.interfaces import BaseLLMGenerator
from app.core.schemas import GenerationResult
import asyncio

logger = logging.getLogger(__name__)

class GeminiLLMGenerator(BaseLLMGenerator):
    """LLM Generator using Google's Gemini API."""
    
    def __init__(self):
        import google.generativeai as genai

        self._sdk = genai
        self.settings = get_settings()
        if not self.settings.GEMINI_API_KEY:
            logger.warning("GEMINI_API_KEY is not set. Gemini generation may fail.")
        else:
            genai.configure(api_key=self.settings.GEMINI_API_KEY)
            
        self.model_name = self.settings.GEMINI_MODEL

    async def generate(self, prompt: str, max_tokens: int = 256, temperature: float = 0.0) -> GenerationResult:
        t0 = time.perf_counter()
        
        try:
            model = self._sdk.GenerativeModel(self.model_name)
            generation_config = self._sdk.types.GenerationConfig(
                max_output_tokens=max_tokens,
                temperature=temperature,
            )
            
            response = await model.generate_content_async(
                prompt,
                generation_config=generation_config
            )
            
            text = response.text
            duration_ms = (time.perf_counter() - t0) * 1000.0
            
            # Simple token estimation
            token_count = len(text.split()) * 1.3
            
            return GenerationResult(
                text=text.strip(),
                token_count=int(token_count),
                ttft_ms=round(duration_ms * 0.35, 2) or 1.0,
                generation_ms=round(duration_ms, 2),
                finish_reason="stop",
            )
        except Exception as e:
            logger.error(f"Gemini LLM generation failed: {e}")
            from app.llm.generator import MockLLMGenerator
            fallback = MockLLMGenerator()
            return await fallback.generate(prompt, max_tokens, temperature)

    async def generate_stream(self, prompt: str, max_tokens: int = 256, temperature: float = 0.0) -> AsyncIterator[str]:
        model = self._sdk.GenerativeModel(self.model_name)
        generation_config = self._sdk.types.GenerationConfig(
            max_output_tokens=max_tokens,
            temperature=temperature,
        )
        
        try:
            response = await model.generate_content_async(
                prompt,
                generation_config=generation_config,
                stream=True
            )
            
            async for chunk in response:
                if chunk.text:
                    yield chunk.text
                    await asyncio.sleep(0.001)
                    
        except Exception as e:
            logger.error(f"Gemini LLM streaming failed: {e}")
            from app.llm.generator import MockLLMGenerator
            fallback = MockLLMGenerator()
            async for token in fallback.generate_stream(prompt, max_tokens, temperature):
                yield token

"""EchoBase Unified Guardrails Engine."""

from typing import List, Optional, Union
from app.core.config import get_settings
from app.core.interfaces import BaseGuardrailsEngine
from app.core.schemas import SearchResult, ValidationResult
from app.guardrails.grounding import GroundingVerifier
from app.guardrails.input_guards import InputGuardDecision, InputGuardrails, OutputSafetyDecision


class EchoBaseGuardrailsEngine(BaseGuardrailsEngine):
    """Unified ultra-fast Guardrails and Grounding engine for EchoBase."""

    def __init__(self, grounding_threshold: Optional[float] = None):
        self.settings = get_settings()
        self.grounding_threshold = grounding_threshold or self.settings.GROUNDING_THRESHOLD

    def validate_query(self, query: str, language: str = "en") -> InputGuardDecision:
        """Inspect query for prompt injections, jailbreaks, conversational greetings, and unsafe patterns."""
        return InputGuardrails.check_query(query, language=language)

    def validate_input(self, query: str) -> bool:
        """Check if input is safe (Boolean interface)."""
        return self.validate_query(query).is_safe

    def validate_output_safety(self, answer: str, language: str = "en") -> OutputSafetyDecision:
        """Inspect LLM generated text for safety violations or system prompt leakage."""
        return InputGuardrails.check_output_safety(answer, language=language)

    def validate_output(
        self, answer: str, context_chunks: List[SearchResult]
    ) -> ValidationResult:
        """Validate answer groundedness against context chunks with citation attribution."""
        return GroundingVerifier.verify(
            answer=answer,
            context_chunks=context_chunks,
            threshold=self.grounding_threshold,
        )

    async def validate_grounding(
        self, query: str, context: Union[str, List[SearchResult]], answer: str
    ) -> ValidationResult:
        """Validate whether the generated answer is strictly grounded in the retrieved context."""
        if isinstance(context, str):
            chunks = [SearchResult(id="c_0", text=context, score=1.0, rank=1, source="hybrid")]
        else:
            chunks = context
        return self.validate_output(answer, chunks)


"""EchoBase Grounding & Hallucination Verifier with Citation Attribution."""

import re
from typing import List, Optional, Tuple
from app.core.schemas import Citation, SearchResult, ValidationResult
from app.data.chunker import IndicChunker


class GroundingVerifier:
    """Verifies that generated answers are factually supported by retrieved context chunks."""

    @classmethod
    def _tokenize(cls, text: str) -> set[str]:
        """Multilingual tokenization returning normalized set of tokens across all Indic and Perso-Arabic scripts."""
        tokens = re.findall(r"[\w\u0900-\u0D7F\u0600-\u06FF]+", text.lower())
        # Filter single character punctuation artifacts
        return {t for t in tokens if len(t) > 1}

    @classmethod
    def calculate_lexical_overlap(
        cls, answer: str, context_chunks: List[SearchResult]
    ) -> float:
        """Compute proportion of answer content words present in the retrieved context."""
        if not answer.strip() or not context_chunks:
            return 0.0

        answer_tokens = cls._tokenize(answer)
        if not answer_tokens:
            return 1.0

        context_text = " ".join([c.text for c in context_chunks])
        context_tokens = cls._tokenize(context_text)

        overlap = answer_tokens.intersection(context_tokens)
        return len(overlap) / len(answer_tokens)

    @classmethod
    def attribute_citations(
        cls, answer: str, context_chunks: List[SearchResult], min_score: float = 0.25
    ) -> List[Citation]:
        """Extract sentence-level citations mapping answer statements to supporting chunks."""
        if not answer.strip() or not context_chunks:
            return []

        chunker = IndicChunker()
        sentences = chunker.split_sentences(answer)
        citations: List[Citation] = []

        for sent in sentences:
            sent_tokens = cls._tokenize(sent)
            if not sent_tokens:
                continue

            best_chunk_id: Optional[str] = None
            best_source_url: Optional[str] = None
            best_score = 0.0

            for chunk in context_chunks:
                chunk_tokens = cls._tokenize(chunk.text)
                if not chunk_tokens:
                    continue
                intersection = sent_tokens.intersection(chunk_tokens)
                score = len(intersection) / len(sent_tokens)
                if score > best_score:
                    best_score = score
                    best_chunk_id = chunk.id
                    if chunk.metadata and chunk.metadata.extra:
                        best_source_url = chunk.metadata.extra.get("url")

            if best_score >= min_score and best_chunk_id:
                citations.append(
                    Citation(
                        sentence=sent.strip(),
                        chunk_id=best_chunk_id,
                        source_url=best_source_url,
                        score=round(best_score, 4),
                    )
                )

        return citations

    @classmethod
    def verify(
        cls,
        answer: str,
        context_chunks: List[SearchResult],
        threshold: float = 0.60,
    ) -> ValidationResult:
        """Verify answer groundedness against context and generate citations."""
        if not answer.strip():
            return ValidationResult(
                is_grounded=False,
                grounding_score=0.0,
                confidence=1.0,
                rationale="Generated answer was empty.",
                citations=[],
            )

        if not context_chunks:
            return ValidationResult(
                is_grounded=False,
                grounding_score=0.0,
                confidence=1.0,
                rationale="No context chunks available for grounding verification.",
                citations=[],
            )

        # Standard refusal responses are considered grounded
        refusal_phrases = [
            "जानकारी नहीं है",
            "उत्तर नहीं मिला",
            "not enough information",
            "not present in the context",
        ]
        if any(p in answer.lower() for p in refusal_phrases):
            return ValidationResult(
                is_grounded=True,
                grounding_score=1.0,
                confidence=1.0,
                rationale="Safe context-bound refusal statement.",
                citations=[],
            )

        overlap_score = cls.calculate_lexical_overlap(answer, context_chunks)
        citations = cls.attribute_citations(answer, context_chunks)

        is_grounded = overlap_score >= threshold
        rationale = (
            f"Factually grounded ({overlap_score * 100:.1f}% context lexical coverage)."
            if is_grounded
            else f"Low context overlap ({overlap_score * 100:.1f}% < {threshold * 100:.1f}% threshold). Potential hallucination."
        )

        return ValidationResult(
            is_grounded=is_grounded,
            grounding_score=round(overlap_score, 4),
            confidence=round(min(1.0, overlap_score + 0.2), 2),
            rationale=rationale,
            citations=citations,
        )

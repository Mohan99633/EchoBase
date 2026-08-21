"""EchoBase Text Quality Cleaner & Noise Sanitizer.

Implements structural cleaning, boilerplate stripping, Unicode normalization,
and composite quality scoring for multilingual retrieval.
"""

import html
import re
import unicodedata
from typing import Dict, Tuple


class TextQualityCleaner:
    """Sanitizes text and calculates quality scores for RAG chunking."""

    # Common boilerplate / navigation patterns across web text
    BOILERPLATE_PATTERNS = [
        re.compile(r"^(cookies?|privacy policy|terms of (use|service)|all rights reserved).*", re.IGNORECASE),
        re.compile(r"^(\s*\|\s*|\s*•\s*|\s*-\s*)+$"),
        re.compile(r"click here to (read|view|subscribe|learn) more.*", re.IGNORECASE),
        re.compile(r"javascript is (disabled|required).*", re.IGNORECASE),
        re.compile(r"subscribe to our newsletter.*", re.IGNORECASE),
    ]

    # HTML tag strip regex
    HTML_TAG_REGEX = re.compile(r"<[^>]+>")
    # Multiple whitespace regex
    MULTI_WS_REGEX = re.compile(r"[ \t]+")
    # Excessive newlines regex
    MULTI_NL_REGEX = re.compile(r"\n{3,}")

    @classmethod
    def clean_text(cls, text: str) -> str:
        """Thoroughly clean text while preserving multilingual characters, math, and layout."""
        if not text:
            return ""

        # 1. Unescape HTML entities (&amp;, &nbsp;, etc.)
        cleaned = html.unescape(text)

        # 2. Strip HTML tags
        cleaned = cls.HTML_TAG_REGEX.sub(" ", cleaned)

        # 3. Unicode normalization (NFC ensures consistent Indic conjuncts and accents)
        cleaned = unicodedata.normalize("NFC", cleaned)

        # 4. Remove zero-width characters (except Zero-Width Joiner/Non-Joiner used in Indic scripts)
        # ZWNJ (\u200C) and ZWJ (\u200D) are essential for Indic scripts like Hindi, Bengali, Malayalam.
        cleaned = re.sub(r"[\u200B\uFEFF\u00A0]", " ", cleaned)

        # 5. Clean up line by line
        lines = []
        for line in cleaned.split("\n"):
            line_str = cls.MULTI_WS_REGEX.sub(" ", line).strip()
            if not line_str:
                continue
            # Check for boilerplate line
            is_bp = any(pat.match(line_str) for pat in cls.BOILERPLATE_PATTERNS)
            if not is_bp:
                lines.append(line_str)

        result = "\n".join(lines)
        result = cls.MULTI_NL_REGEX.sub("\n\n", result).strip()
        return result

    @classmethod
    def compute_quality_score(cls, text: str, title: str = "", query: str = "") -> float:
        """Compute a composite quality score (0.0 to 1.0) for a passage or chunk.

        Factors:
        - Text length (ideal range: 100 - 3000 chars)
        - Unicode character validity and printable ratio
        - Structural indicators (sentence boundaries, capitalization/danda)
        - Query/Title presence and relevance
        """
        if not text or len(text.strip()) < 20:
            return 0.0

        score = 0.5  # Base score for non-empty text
        char_len = len(text)

        # 1. Length scoring (0.0 to 0.25 bonus)
        if 150 <= char_len <= 2500:
            score += 0.20
        elif 80 <= char_len < 150:
            score += 0.10
        elif char_len > 2500:
            score += 0.10
        else:
            score -= 0.15

        # 2. Printable character ratio (0.0 to 0.15 bonus)
        printable_count = sum(1 for c in text if c.isprintable() or c in "\n\t")
        printable_ratio = printable_count / max(char_len, 1)
        if printable_ratio > 0.95:
            score += 0.15
        elif printable_ratio < 0.80:
            score -= 0.30

        # 3. Punctuation and sentence structure (0.0 to 0.10 bonus)
        has_punctuation = bool(re.search(r"[\.।\?!;:,\n]", text))
        if has_punctuation:
            score += 0.05

        # 4. Context presence (Title / Query metadata) (0.0 to 0.10 bonus)
        if title and len(title.strip()) > 3:
            score += 0.05
        if query and len(query.strip()) > 3:
            score += 0.05

        return round(max(0.0, min(1.0, score)), 3)

    @classmethod
    def prepare_retrieval_text(cls, text: str, title: str = "", section: str = "") -> str:
        """Format an enriched retrieval representation preserving document hierarchy."""
        clean = cls.clean_text(text)
        parts = []
        if title and title.strip():
            parts.append(f"Title: {title.strip()}")
        if section and section.strip() and section.strip() != title.strip():
            parts.append(f"Section: {section.strip()}")
        parts.append(clean)
        return "\n".join(parts)

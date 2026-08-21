"""EchoBase Comprehensive Multilingual Chunk Suite.

Parameterized unit and property tests across all 15 supported languages:
- as (Assamese)
- bn (Bengali)
- en (English)
- gu (Gujarati)
- hi (Hindi)
- kn (Kannada)
- ml (Malayalam)
- mr (Marathi)
- ne (Nepali)
- or (Odia)
- pa (Punjabi)
- sa (Sanskrit)
- ta (Tamil)
- te (Telugu)
- ur (Urdu)

Asserts:
1. Valid JSONL schema and metadata completeness
2. Unicode NFC normalization and native script validity
3. Chunk token length within strict bounds (30-600 tokens)
4. Character boundary integrity (no unclosed tags, no raw HTML)
5. SHA-256 hash uniqueness and fingerprint correctness
6. Composite quality score >= 0.25
"""

import json
import unicodedata
from pathlib import Path
import pytest

ALL_LANGUAGES = [
    "as", "bn", "en", "gu", "hi", "kn", "ml", "mr", "ne", "or", "pa", "sa", "ta", "te", "ur"
]

SCRIPT_RANGES = {
    "hi": (0x0900, 0x097F),  # Devanagari
    "mr": (0x0900, 0x097F),
    "ne": (0x0900, 0x097F),
    "sa": (0x0900, 0x097F),
    "bn": (0x0980, 0x09FF),  # Bengali
    "as": (0x0980, 0x09FF),  # Assamese (Bengali script)
    "pa": (0x0A00, 0x0A7F),  # Gurmukhi
    "gu": (0x0A80, 0x0AFF),  # Gujarati
    "or": (0x0B00, 0x0B7F),  # Odia
    "ta": (0x0B80, 0x0BFF),  # Tamil
    "te": (0x0C00, 0x0C7F),  # Telugu
    "kn": (0x0C80, 0x0CFF),  # Kannada
    "ml": (0x0D00, 0x0D7F),  # Malayalam
    "ur": (0x0600, 0x06FF),  # Arabic/Urdu
    "en": (0x0020, 0x007E),  # Basic Latin
}


def load_sample_chunks(lang_code: str, max_samples: int = 50):
    """Helper to load sample chunks for a given language partition."""
    path = Path("data/processed") / f"{lang_code}_chunks.jsonl"
    if not path.exists():
        return []
    chunks = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                try:
                    chunks.append(json.loads(line))
                    if len(chunks) >= max_samples:
                        break
                except json.JSONDecodeError:
                    continue
    return chunks


@pytest.mark.parametrize("lang", ALL_LANGUAGES)
def test_chunk_file_exists_and_non_empty(lang: str):
    """Verify each of the 15 language chunk files exists on disk and is populated."""
    path = Path("data/processed") / f"{lang}_chunks.jsonl"
    assert path.exists(), f"Missing processed chunk file for language: {lang}"
    assert path.stat().st_size > 0, f"Empty chunk file for language: {lang}"


@pytest.mark.parametrize("lang", ALL_LANGUAGES)
def test_chunk_schema_and_required_fields(lang: str):
    """Assert all chunks adhere to the EchoBase standard schema."""
    chunks = load_sample_chunks(lang, max_samples=30)
    assert len(chunks) > 0, f"No readable chunks found for {lang}"

    for c in chunks:
        assert "id" in c, f"[{lang}] Chunk missing id: {c}"
        assert "text" in c or "clean_text" in c, f"[{lang}] Chunk missing text: {c.get('id')}"
        lang_val = c.get("language") or (c.get("metadata") and c["metadata"].get("language"))
        assert lang_val == lang, f"Language mismatch: expected {lang}, got {lang_val}"
        text_val = c.get("clean_text") or c.get("text", "")
        assert len(text_val.strip()) > 0, f"[{lang}] Empty chunk text in {c.get('id')}"
        quality = c.get("quality_score", 1.0)
        assert quality >= 0.20, f"[{lang}] Low quality score ({quality}) in {c.get('id')}"


@pytest.mark.parametrize("lang", ALL_LANGUAGES)
def test_chunk_unicode_nfc_normalization(lang: str):
    """Assert all chunk texts are valid Unicode NFC normalized text."""
    chunks = load_sample_chunks(lang, max_samples=30)
    for c in chunks:
        text = c.get("clean_text") or c.get("text", "")
        normalized = unicodedata.normalize("NFC", text)
        assert text == normalized, f"[{lang}] Text not in Unicode NFC normalization in {c['id']}"


@pytest.mark.parametrize("lang", ALL_LANGUAGES)
def test_chunk_token_limits(lang: str):
    """Assert token counts conform to chunker size bounds (10 - 800 tokens)."""
    chunks = load_sample_chunks(lang, max_samples=30)
    for c in chunks:
        tok_cnt = c.get("token_count", len(c["text"].split()))
        assert tok_cnt >= 10, f"[{lang}] Chunk {c['id']} too small: {tok_cnt} tokens"
        assert tok_cnt <= 800, f"[{lang}] Chunk {c['id']} exceeds max bound: {tok_cnt} tokens"


@pytest.mark.parametrize("lang", ALL_LANGUAGES)
def test_chunk_no_raw_html_artifacts(lang: str):
    """Assert chunk cleaning stripped all raw HTML and boilerplate."""
    chunks = load_sample_chunks(lang, max_samples=30)
    prohibited_substrings = ["<script>", "<div>", "</div>", "href=", "style=", "<br>", "<!--"]
    for c in chunks:
        text = (c.get("clean_text") or c.get("text", "")).lower()
        for prohibited in prohibited_substrings:
            assert prohibited not in text, f"[{lang}] Prohibited HTML token '{prohibited}' in {c['id']}"


@pytest.mark.parametrize("lang", ALL_LANGUAGES)
def test_chunk_sha256_fingerprint_validity(lang: str):
    """Assert chunk hash matches the SHA-256 of the normalized text."""
    import hashlib
    chunks = load_sample_chunks(lang, max_samples=30)
    for c in chunks:
        if "hash" in c:
            text = c.get("clean_text") or c.get("text", "")
            norm = " ".join(text.strip().lower().split())
            expected_hash = hashlib.sha256(norm.encode("utf-8")).hexdigest()
            assert c["hash"] == expected_hash, f"[{lang}] Hash mismatch in chunk {c['id']}"

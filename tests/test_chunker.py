"""Tests for Indic-Aware Chunker and Sentence Boundary Detection."""

import pytest
from app.data.chunker import IndicChunker


def test_chunker_unicode_normalization():
    """Verify Unicode NFC normalization and whitespace cleanup."""
    chunker = IndicChunker()
    # Decomposed Hindi text (NFD vs NFC)
    raw_text = "भारत   एक    महान \t देश \n\n है।"
    normalized = chunker.normalize_text(raw_text)
    assert "   " not in normalized
    assert "भारत एक महान देश" in normalized and "है।" in normalized


def test_hindi_sentence_splitting_danda():
    """Verify splitting on Devanagari Danda (।) and Double Danda (॥)."""
    chunker = IndicChunker()
    text = "नई दिल्ली भारत की राजधानी है। यह एक ऐतिहासिक शहर है॥ यहाँ कई स्मारक हैं।"
    sentences = chunker.split_sentences(text)
    assert len(sentences) == 3
    assert sentences[0] == "नई दिल्ली भारत की राजधानी है।"
    assert sentences[1] == "यह एक ऐतिहासिक शहर है॥"
    assert sentences[2] == "यहाँ कई स्मारक हैं।"


def test_bengali_sentence_splitting():
    """Verify splitting Bengali text using Danda."""
    chunker = IndicChunker(language="bn")
    text = "কলকাতা পশ্চিমবঙ্গের রাজধানী। এটি একটি প্রাচীন শহর।"
    sentences = chunker.split_sentences(text)
    assert len(sentences) == 2
    assert "কলকাতা" in sentences[0]
    assert "প্রাচীন" in sentences[1]


def test_abbreviation_and_decimal_protection():
    """Verify that numbers and abbreviations are not falsely split."""
    chunker = IndicChunker()
    text = "मूल्य 3.14 रुपये है। डॉ. शर्मा ने भाषण दिया।"
    sentences = chunker.split_sentences(text)
    assert len(sentences) == 2
    assert "3.14" in sentences[0]
    assert "डॉ." in sentences[1]


def test_chunking_with_token_limits_and_overlap():
    """Verify that chunk_text respects token limits and generates overlapping chunks."""
    chunker = IndicChunker(chunk_size_tokens=30, chunk_overlap_tokens=10)
    text = (
        "पहला वाक्य यहाँ है। दूसरा वाक्य भी काफी महत्वपूर्ण है। "
        "तीसरा वाक्य विवरण जोड़ता है। चौथा वाक्य निष्कर्ष की ओर ले जाता है। "
        "पाँचवाँ वाक्य सारांश प्रस्तुत करता है।"
    )
    chunks = chunker.chunk_text(text=text, doc_id="doc_test_100", title="परीक्षण")

    assert len(chunks) >= 2
    for idx, c in enumerate(chunks):
        assert c.id == f"doc_test_100_chunk_{idx}"
        assert c.metadata.doc_id == "doc_test_100"
        assert c.metadata.language == "hi"
        assert c.metadata.title == "परीक्षण"
        assert c.token_count is not None
        assert c.token_count > 0


def test_oversized_sentence_fallback():
    """Verify that a single excessively long sentence is cleanly split on word boundaries."""
    chunker = IndicChunker(chunk_size_tokens=15, chunk_overlap_tokens=5)
    long_sentence = "यह एक बहुत ही लंबा वाक्य है जिसमें बिना किसी पूर्ण विराम के कई सारे शब्द लगातार आते चले जा रहे हैं।"
    chunks = chunker.chunk_text(text=long_sentence, doc_id="doc_long_1")

    assert len(chunks) >= 2
    for c in chunks:
        assert len(c.text.split()) <= 25

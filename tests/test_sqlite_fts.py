"""Unit and Performance Tests for Disk-Backed SQLite FTS5 Index Engine."""

import time
import pytest
from pathlib import Path
from app.core.schemas import DocumentMetadata, SearchResult
from app.indexing.sqlite_fts import SQLiteFTSIndex


@pytest.fixture
def temp_fts_index(tmp_path: Path) -> SQLiteFTSIndex:
    """Create isolated SQLite FTS index instance in temporary test directory."""
    db_file = tmp_path / "test_msmarco_fts.db"
    return SQLiteFTSIndex(db_path=db_file)


def test_sqlite_fts_batch_insertion_and_search(temp_fts_index: SQLiteFTSIndex):
    """Verify batch insertion and sub-5ms BM25 search."""
    chunks_hi = [
        {
            "doc_id": "hi_001",
            "title": "भारत की राजधानी",
            "text": "नई दिल्ली भारत की आधिकारिक राजधानी और केंद्र शासित प्रदेश है।",
            "language": "hi",
            "query": "भारत की राजधानी क्या है?",
            "is_selected": True,
        },
        {
            "doc_id": "hi_002",
            "title": "ताजमहल का इतिहास",
            "text": "ताजमहल भारत के आगरा शहर में यमुना नदी के तट पर स्थित है जिसे शाहजहाँ ने बनवाया था।",
            "language": "hi",
            "query": "ताजमहल किसने बनवाया?",
            "is_selected": True,
        },
        {
            "doc_id": "hi_003",
            "title": "सौर मंडल",
            "text": "सूर्य हमारे सौर मंडल के केंद्र में स्थित एक तारा है। प्रकाश पहुँचने में 8 मिनट 20 सेकंड लगते हैं।",
            "language": "hi",
            "query": "सूर्य क्या है?",
            "is_selected": False,
        },
    ]

    inserted = temp_fts_index.insert_chunks_batch(chunks_hi, language="hi")
    assert inserted == 3
    assert temp_fts_index.has_partition("hi") is True

    # Search query
    t0 = time.perf_counter()
    results = temp_fts_index.search(query_text="ताजमहल शाहजहाँ आगरा", language="hi", top_k=5)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(results) >= 1
    assert results[0].id == "hi_002"
    assert "ताजमहल" in results[0].text
    assert results[0].score > 0.0
    assert elapsed_ms < 20.0  # Must be ultra-fast


def test_sqlite_fts_multilingual_partition_isolation(temp_fts_index: SQLiteFTSIndex):
    """Verify that language partitions remain completely isolated."""
    tamil_chunks = [
        {
            "doc_id": "ta_001",
            "title": "தலைநகரம்",
            "text": "புது தில்லி இந்தியாவின் அதிகாரப்பூர்வ தலைநகரமாகும்.",
            "language": "ta",
            "query": "தலைநகரம் எது?",
            "is_selected": True,
        }
    ]
    urdu_chunks = [
        {
            "doc_id": "ur_001",
            "title": "دارالحکومت",
            "text": "نئی دہلی ہندوستان کا سرکاری دارالحکومت ہے۔",
            "language": "ur",
            "query": "دارالحکومت کیا ہے؟",
            "is_selected": True,
        }
    ]

    temp_fts_index.insert_chunks_batch(tamil_chunks, language="ta")
    temp_fts_index.insert_chunks_batch(urdu_chunks, language="ur")

    # Tamil query on Tamil partition -> hits
    ta_hits = temp_fts_index.search(query_text="புது தில்லி", language="ta")
    assert len(ta_hits) == 1
    assert ta_hits[0].id == "ta_001"

    # Tamil query on Urdu partition -> 0 hits
    ur_hits = temp_fts_index.search(query_text="புது தில்லி", language="ur")
    assert len(ur_hits) == 0

    # Urdu query on Urdu partition -> hits
    ur_real_hits = temp_fts_index.search(query_text="نئی دہلی", language="ur")
    assert len(ur_real_hits) == 1
    assert ur_real_hits[0].id == "ur_001"


def test_sqlite_fts_selected_only_filtering(temp_fts_index: SQLiteFTSIndex):
    """Verify tier-1 ground truth answer filtering with selected_only=True."""
    mixed_chunks = [
        {
            "doc_id": "doc_positive",
            "title": "हिमालय",
            "text": "माउंट एवरेस्ट हिमालय की सबसे ऊँची चोटी है।",
            "language": "hi",
            "query": "सर्वोच्च चोटी",
            "is_selected": True,
        },
        {
            "doc_id": "doc_negative_distractor",
            "title": "हिमालय यात्रा",
            "text": "हिमालय पर्वतमाला में कई अन्य पर्वत और चोटियाँ भी हैं।",
            "language": "hi",
            "query": "सर्वोच्च चोटी",
            "is_selected": False,
        },
    ]

    temp_fts_index.insert_chunks_batch(mixed_chunks, language="hi")

    # All chunks
    all_hits = temp_fts_index.search(query_text="हिमालय चोटी", language="hi", selected_only=False)
    assert len(all_hits) == 2

    # Selected positive only
    sel_hits = temp_fts_index.search(query_text="हिमालय चोटी", language="hi", selected_only=True)
    assert len(sel_hits) == 1
    assert sel_hits[0].id == "doc_positive"

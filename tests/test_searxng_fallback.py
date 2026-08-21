"""Unit tests for SearXNGWebRetriever, SSRF Mitigation, and HTML Passage Extraction."""

import pytest
from app.retrieval.web_search import SearXNGWebRetriever


def test_ssrf_safety_checks():
    retriever = SearXNGWebRetriever()

    # Disallowed URLs (SSRF risk)
    assert retriever.is_safe_url("http://127.0.0.1:8000/admin") is False
    assert retriever.is_safe_url("http://localhost:8080/search") is False
    assert retriever.is_safe_url("http://10.0.0.1/secrets") is False
    assert retriever.is_safe_url("http://192.168.1.1/router") is False
    assert retriever.is_safe_url("http://169.254.169.254/latest/meta-data") is False
    assert retriever.is_safe_url("ftp://example.com/file") is False
    assert retriever.is_safe_url("file:///etc/passwd") is False

    # Allowed URLs
    assert retriever.is_safe_url("https://en.wikipedia.org/wiki/India") is True
    assert retriever.is_safe_url("https://timesofindia.indiatimes.com/news") is True
    assert retriever.is_safe_url("http://bbc.co.uk/world") is True


def test_html_cleaning():
    html_doc = """
    <!DOCTYPE html>
    <html>
      <head><title>Test Page</title></head>
      <body>
        <nav><a href="/">Home</a><a href="/news">News</a></nav>
        <header><h1>Header Navigation</h1></header>
        <article>
          <p>Quantum computing is a rapidly advancing field of technology.</p>
          <script>console.log("tracking script");</script>
          <style>.ad-banner { display: block; }</style>
          <p>It leverages principles of quantum mechanics like superposition and entanglement.</p>
        </article>
        <footer><p>&copy; 2026 Example Corp. All rights reserved.</p></footer>
      </body>
    </html>
    """
    clean_text = SearXNGWebRetriever.clean_html_content(html_doc)

    assert "Quantum computing is a rapidly advancing field" in clean_text
    assert "superposition and entanglement" in clean_text
    assert "console.log" not in clean_text
    assert ".ad-banner" not in clean_text
    assert "Header Navigation" not in clean_text


def test_chunk_extracted_text():
    sample_text = (
        "Artificial Intelligence is revolutionizing multiple industries. "
        "Natural Language Processing allows machines to understand human languages. "
        "Speech recognition transforms spoken audio into textual representations. "
        "Large language models can summarize documents with high accuracy."
    )
    chunks = SearXNGWebRetriever.chunk_extracted_text(sample_text, chunk_size=100, chunk_overlap=20)

    assert len(chunks) >= 1
    assert any("Artificial Intelligence" in c for c in chunks)


@pytest.mark.asyncio
async def test_searxng_graceful_offline_fallback():
    # When disabled, should safely return empty list without throwing an unhandled exception
    retriever_disabled = SearXNGWebRetriever(enabled=False)
    results_disabled = await retriever_disabled.search_and_extract(query="test query", language="en")
    assert results_disabled == []

    # When searxng is unreachable, should gracefully fallback or return list without error
    retriever_fallback = SearXNGWebRetriever(searxng_url="http://127.0.0.1:59999", timeout_seconds=0.2)
    results_fallback = await retriever_fallback.search_and_extract(query="what is quantum computing", language="en")
    assert isinstance(results_fallback, list)

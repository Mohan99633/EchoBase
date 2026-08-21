"""EchoBase Qdrant Dense Vector Indexing & Search Tests.

Tests:
1. Qdrant local embedded collection initialization
2. Batch document insertion with vector embeddings
3. Approximate Nearest Neighbor (ANN) cosine similarity search
4. Language-scoped vector filtering
5. Metadata payload retrieval integrity
"""

import pytest
import uuid
from pathlib import Path
from app.core.schemas import DocumentChunk, DocumentMetadata
from app.indexing.embeddings import MockEmbedder
from app.indexing.vector_store import QdrantVectorStore


@pytest.fixture
def in_memory_qdrant():
    """Isolated in-memory Qdrant instance for test isolation."""
    collection_id = f"test_col_{uuid.uuid4().hex[:8]}"
    return QdrantVectorStore(collection_name=collection_id, dimension=384, in_memory=True)


@pytest.mark.asyncio
async def test_qdrant_collection_creation_and_insertion(in_memory_qdrant):
    """Verify collection initialization and chunk insertion."""
    embedder = MockEmbedder(dimension=384)
    chunks = [
        DocumentChunk(
            id="doc_en_1",
            text="Machine learning algorithms build mathematical models based on sample data.",
            retrieval_text="Title: Machine Learning\nMachine learning algorithms build mathematical models.",
            metadata=DocumentMetadata(doc_id="doc_en_1", chunk_index=0, language="en", source="test", title="Machine Learning"),
            token_count=12,
        ),
        DocumentChunk(
            id="doc_hi_1",
            text="मशीन लर्निंग कृत्रिम बुद्धिमत्ता की एक शाखा है।",
            retrieval_text="Title: Machine Learning Hindi\nमशीन लर्निंग कृत्रिम बुद्धिमत्ता की एक शाखा है।",
            metadata=DocumentMetadata(doc_id="doc_hi_1", chunk_index=0, language="hi", source="test", title="Machine Learning Hindi"),
            token_count=9,
        ),
        DocumentChunk(
            id="doc_te_1",
            text="కృత్రిమ మేధస్సు మరియు మెషిన్ లెర్నింగ్ ఆధునిక సాంకేతికత.",
            retrieval_text="Title: Machine Learning Telugu\nకృత్రిమ మేధస్సు మరియు మెషిన్ లెర్నింగ్ ఆధునిక సాంకేతికత.",
            metadata=DocumentMetadata(doc_id="doc_te_1", chunk_index=0, language="te", source="test", title="Machine Learning Telugu"),
            token_count=8,
        ),
    ]

    # Embed and insert
    texts = [c.retrieval_text for c in chunks]
    vecs = await embedder.embed_documents(texts)
    for c, v in zip(chunks, vecs):
        c.vector = v

    inserted_count = await in_memory_qdrant.insert(chunks)
    assert inserted_count == 3


@pytest.mark.asyncio
async def test_qdrant_vector_search_and_ranking(in_memory_qdrant):
    """Verify semantic vector search returns top-k nearest neighbors with cosine scores."""
    embedder = MockEmbedder(dimension=384)
    chunks = [
        DocumentChunk(
            id="ml_chunk",
            text="Artificial neural networks and deep learning models.",
            retrieval_text="Artificial neural networks and deep learning models.",
            metadata=DocumentMetadata(doc_id="ml_chunk", chunk_index=0, language="en", source="test", title="Deep Learning"),
            token_count=8,
        ),
        DocumentChunk(
            id="geo_chunk",
            text="Mount Everest is the highest mountain peak above sea level.",
            retrieval_text="Mount Everest is the highest mountain peak above sea level.",
            metadata=DocumentMetadata(doc_id="geo_chunk", chunk_index=0, language="en", source="test", title="Geography"),
            token_count=10,
        ),
    ]

    texts = [c.retrieval_text for c in chunks]
    vecs = await embedder.embed_documents(texts)
    for c, v in zip(chunks, vecs):
        c.vector = v

    await in_memory_qdrant.insert(chunks)

    # Query for machine learning
    query_vec = await embedder.embed_query("artificial neural networks and deep learning")
    results = await in_memory_qdrant.search(query_vector=query_vec, top_k=2)

    assert len(results) >= 1
    top_result = results[0]
    assert top_result.id == "ml_chunk"
    assert top_result.score > 0.50
    assert top_result.metadata.title == "Deep Learning"


@pytest.mark.asyncio
async def test_qdrant_language_payload_filtering(in_memory_qdrant):
    """Verify that language filtering in Qdrant isolates language partitions."""
    embedder = MockEmbedder(dimension=384)
    chunks = [
        DocumentChunk(
            id="chunk_en",
            text="Photosynthesis is the process by which green plants create food from sunlight.",
            retrieval_text="Photosynthesis is the process by which green plants create food.",
            metadata=DocumentMetadata(doc_id="chunk_en", chunk_index=0, language="en", source="test", title="Photosynthesis"),
            token_count=12,
        ),
        DocumentChunk(
            id="chunk_hi",
            text="प्रकाश संश्लेषण वह प्रक्रिया है जिसके द्वारा पौधे अपना भोजन बनाते हैं।",
            retrieval_text="प्रकाश संश्लेषण वह प्रक्रिया है जिसके द्वारा पौधे भोजन बनाते हैं।",
            metadata=DocumentMetadata(doc_id="chunk_hi", chunk_index=0, language="hi", source="test", title="Photosynthesis Hindi"),
            token_count=13,
        ),
    ]

    texts = [c.retrieval_text for c in chunks]
    vecs = await embedder.embed_documents(texts)
    for c, v in zip(chunks, vecs):
        c.vector = v

    await in_memory_qdrant.insert(chunks)

    # Search with Hindi language filter
    query_vec = await embedder.embed_query("प्रकाश संश्लेषण")
    hi_results = await in_memory_qdrant.search(query_vector=query_vec, top_k=2, language="hi")

    assert len(hi_results) == 1
    assert hi_results[0].id == "chunk_hi"
    assert hi_results[0].metadata.language == "hi"

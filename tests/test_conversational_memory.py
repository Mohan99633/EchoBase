"""EchoBase Multi-Turn Conversational Memory & Cross-Lingual Context Tests.

Tests:
1. SessionManager creation, turn recording, and sliding-window context eviction.
2. CrossLingualCoreferenceEngine entity extraction and pronoun resolution across languages.
3. Multi-turn cross-lingual dialogue (e.g. Turn 1 English -> Turn 2 Telugu/Hindi/Tamil).
4. End-to-end RAGOrchestrator session persistence and contextualized query rewriting.
5. FastAPI Sessions REST API endpoints.
"""

import pytest
import uuid
from fastapi.testclient import TestClient
from app.api.main import create_app
from app.core.schemas import QueryRequest, QueryResponse
from app.llm.generator import MockLLMGenerator
from app.memory.coreference import CrossLingualCoreferenceEngine, MULTILINGUAL_PRONOUN_MAP
from app.memory.session_manager import ConversationTurn, SessionManager, get_session_manager
from app.orchestrator.pipeline import RAGOrchestrator


@pytest.fixture
def session_manager():
    mgr = get_session_manager()
    # Reset state for isolation
    mgr._sessions.clear()
    return mgr


@pytest.fixture
def test_client():
    app = create_app()
    return TestClient(app)


def test_session_manager_lifecycle(session_manager):
    """Verify session creation, turn insertion, and sliding-window pruning."""
    sess = session_manager.get_or_create_session(sliding_window=2)
    assert sess.session_id is not None
    assert len(sess.turns) == 0

    # Add turns beyond sliding window (2 * 2 = 4 max turns)
    for i in range(6):
        sess.add_turn(
            ConversationTurn(
                turn_id=str(uuid.uuid4()),
                role="user",
                query=f"Query {i}",
                answer=f"Answer {i}",
                language="en",
                extracted_entities=[f"Entity_{i}"],
            )
        )

    assert len(sess.turns) <= 4
    assert sess.turns[-1].query == "Query 5"
    assert "Entity_5" in sess.active_entities

    # Clear session
    sess.clear()
    assert len(sess.turns) == 0
    assert len(sess.active_entities) == 0


def test_cross_lingual_coreference_english_to_telugu():
    """Verify pronoun resolution from English Turn 1 to Telugu Turn 2."""
    mgr = get_session_manager()
    sess = mgr.get_or_create_session()
    
    # Turn 1: English
    sess.add_turn(
        ConversationTurn(
            turn_id="t1",
            role="user",
            query="Who is the CEO of Apple?",
            answer="Tim Cook is the current CEO of Apple Inc.",
            language="en",
            extracted_entities=["Apple CEO Tim Cook"],
        )
    )

    # Turn 2: Telugu query with pronoun "ఆయన" (He/His)
    query_te = "ఆయన నికర విలువ ఎంత?"
    is_rewritten, rewritten, entity = CrossLingualCoreferenceEngine.resolve_coreference(
        current_query=query_te,
        language="te",
        session_memory=sess,
    )

    assert is_rewritten is True
    assert "Apple CEO Tim Cook" in rewritten
    assert entity == "Apple CEO Tim Cook"


def test_cross_lingual_coreference_english_to_hindi():
    """Verify pronoun resolution from English Turn 1 to Hindi Turn 2."""
    mgr = get_session_manager()
    sess = mgr.get_or_create_session()

    # Turn 1: English
    sess.add_turn(
        ConversationTurn(
            turn_id="t1",
            role="user",
            query="Tell me about the Taj Mahal in Agra",
            answer="The Taj Mahal is an ivory-white marble mausoleum.",
            language="en",
            extracted_entities=["Taj Mahal"],
        )
    )

    # Turn 2: Hindi query with pronoun "वह" (It/That)
    query_hi = "वह कहाँ स्थित है?"
    is_rewritten, rewritten, entity = CrossLingualCoreferenceEngine.resolve_coreference(
        current_query=query_hi,
        language="hi",
        session_memory=sess,
    )

    assert is_rewritten is True
    assert "Taj Mahal" in rewritten
    assert entity == "Taj Mahal"


def test_cross_lingual_coreference_hindi_to_tamil():
    """Verify pronoun resolution from Hindi Turn 1 to Tamil Turn 2."""
    mgr = get_session_manager()
    sess = mgr.get_or_create_session()

    # Turn 1: Hindi
    sess.add_turn(
        ConversationTurn(
            turn_id="t1",
            role="user",
            query="प्रकाश संश्लेषण क्या है?",
            answer="प्रकाश संश्लेषण पौधों द्वारा भोजन बनाने की प्रक्रिया है।",
            language="hi",
            extracted_entities=["प्रकाश संश्लेषण"],
        )
    )

    # Turn 2: Tamil query with pronoun "அது" (It)
    query_ta = "அது எவ்வாறு செயல்படுகிறது?"
    is_rewritten, rewritten, entity = CrossLingualCoreferenceEngine.resolve_coreference(
        current_query=query_ta,
        language="ta",
        session_memory=sess,
    )

    assert is_rewritten is True
    assert "प्रकाश संश्लेषण" in rewritten
    assert entity == "प्रकाश संश्लेषण"


@pytest.mark.parametrize("lang", list(MULTILINGUAL_PRONOUN_MAP.keys()))
def test_multilingual_pronoun_map_completeness(lang: str):
    """Verify that all 15 languages have defined pronoun sets."""
    pronouns = MULTILINGUAL_PRONOUN_MAP[lang]
    assert len(pronouns) >= 3, f"Language '{lang}' has insufficient pronoun definitions"


@pytest.mark.asyncio
async def test_end_to_end_orchestrator_multi_turn_session():
    from app.indexing.bm25_index import BM25Index
    from app.indexing.embeddings import MockEmbedder
    from app.indexing.vector_store import QdrantVectorStore
    from app.retrieval.reranker import MockReranker
    from app.retrieval.service import HybridRetrievalService

    retrieval_svc = HybridRetrievalService(
        embedder=MockEmbedder(),
        vector_store=QdrantVectorStore(in_memory=True),
        lexical_index=BM25Index(),
        reranker=MockReranker(),
    )
    orchestrator = RAGOrchestrator(
        retrieval_service=retrieval_svc,
        generator=MockLLMGenerator(),
    )
    sid = f"test_session_{uuid.uuid4().hex[:8]}"

    # Turn 1: Define topic
    req1 = QueryRequest(
        query="What is Artificial Intelligence?",
        language="en",
        top_k=2,
        session_id=sid,
    )
    resp1 = await orchestrator.query(req1)
    assert resp1.status == "success"
    assert resp1.session_id == sid

    # Turn 2: Follow-up question with pronoun in Telugu
    req2 = QueryRequest(
        query="దాని ఉపయోగాలు ఏమిటి?",  # "What are its uses?"
        language="te",
        top_k=2,
        session_id=sid,
    )
    resp2 = await orchestrator.query(req2)
    assert resp2.status in ["success", "no_result"]
    assert resp2.session_id == sid
    assert resp2.rewritten_query is not None
    assert "Artificial Intelligence" in resp2.rewritten_query or "Intelligence" in resp2.rewritten_query


def test_sessions_api_endpoints(test_client):
    """Verify FastAPI Sessions REST endpoints."""
    # 1. Create session
    create_res = test_client.post("/api/v1/sessions/new", json={"sliding_window_size": 3})
    assert create_res.status_code == 200
    sess_data = create_res.json()
    sid = sess_data["session_id"]
    assert sid is not None
    assert sess_data["turns_count"] == 0
    assert "title" in sess_data

    # 2. List sessions
    list_res = test_client.get("/api/v1/sessions")
    assert list_res.status_code == 200
    summaries = list_res.json()
    assert isinstance(summaries, list)
    assert any(s["session_id"] == sid for s in summaries)

    # 3. Get session
    get_res = test_client.get(f"/api/v1/sessions/{sid}")
    assert get_res.status_code == 200
    assert get_res.json()["session_id"] == sid

    # 4. Clear session turns
    clear_res = test_client.post(f"/api/v1/sessions/{sid}/clear")
    assert clear_res.status_code == 200
    assert clear_res.json()["status"] == "cleared"

    # 5. Delete session
    del_res = test_client.delete(f"/api/v1/sessions/{sid}")
    assert del_res.status_code == 200
    assert del_res.json()["status"] == "deleted"

    # 6. Get deleted session returns 404
    get_deleted = test_client.get(f"/api/v1/sessions/{sid}")
    assert get_deleted.status_code == 404


@pytest.mark.asyncio
async def test_voice_rag_multi_turn_session_continuity():
    """Verify VoiceRAGService preserves session context across multiple voice turns."""
    from app.voice.service import VoiceRAGService
    from app.voice.stt import MockSTTEngine
    from app.orchestrator.pipeline import RAGOrchestrator
    from app.llm.generator import MockLLMGenerator
    from app.indexing.vector_store import QdrantVectorStore
    from app.indexing.bm25_index import BM25Index
    from app.indexing.embeddings import MockEmbedder
    from app.retrieval.reranker import MockReranker
    from app.retrieval.service import HybridRetrievalService

    retrieval_svc = HybridRetrievalService(
        embedder=MockEmbedder(),
        vector_store=QdrantVectorStore(in_memory=True),
        lexical_index=BM25Index(),
        reranker=MockReranker(),
    )
    orchestrator = RAGOrchestrator(
        retrieval_service=retrieval_svc,
        generator=MockLLMGenerator(),
    )
    voice_service = VoiceRAGService(
        stt_engine=MockSTTEngine(),
        orchestrator=orchestrator,
    )
    sid = f"voice_sess_{uuid.uuid4().hex[:8]}"

    # Turn 1: Voice audio query
    dummy_wav = b"RIFF" + b"\x00" * 300
    resp1 = await voice_service.process_voice_query(
        audio_bytes=dummy_wav,
        language_code="hi-IN",
        top_k=2,
        session_id=sid,
    )
    assert resp1.rag_response.session_id == sid

    # Turn 2: Voice follow-up with same session
    resp2 = await voice_service.process_voice_query(
        audio_bytes=dummy_wav,
        language_code="hi-IN",
        top_k=2,
        session_id=sid,
    )
    assert resp2.rag_response.session_id == sid


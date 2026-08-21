# EchoBase Architecture & Design Specification

## 1. Executive Summary
**EchoBase** is an ultra-low-latency, local-first, open-source Voice RAG system engineered for cross-platform deployment (Windows, macOS, Linux). The core engineering constraint is a mandatory **P100 RAG latency of < 200 ms**.

EchoBase delivers grounded question-answering across Indic languages and English using the **AI4Bharat/MSMARCO-XI** dataset, local embedding models, hybrid retrieval (dense + lexical BM25), reciprocal rank fusion (RRF), ultra-fast cross-encoder reranking, small quantized local LLMs (GGUF via llama.cpp), and deterministic grounding guardrails, paired with Sarvam AI's low-latency Speech-to-Text API.

---

## 2. End-to-End Pipeline Architecture

```mermaid
graph TD
    subgraph Voice Layer [Phase 8-9: Voice Interface]
        User([User Audio / Text]) -->|Audio Stream| STT[Sarvam STT Engine]
        STT -->|Normalized Transcript| API[FastAPI Gateway]
    end

    subgraph Orchestration [Phase 6: RAG Harness]
        API --> Orchestrator[RAG Pipeline Orchestrator]
        Orchestrator --> Preprocess[Query Normalization & Language Tagging]
    end

    subgraph Hybrid Retrieval [Phase 3-4: Dual Search & Fusion]
        Preprocess -->|Parallel Dispatch| DenseBranch[Dense Embedding: BGE-Micro ONNX]
        Preprocess -->|Parallel Dispatch| SparseBranch[Lexical Index: In-Memory BM25]
        
        DenseBranch --> Qdrant[Local Qdrant Vector Store]
        SparseBranch --> BM25Index[BM25 Indic Inverted Index]
        
        Qdrant -->|Top-20 Dense| Fusion[Reciprocal Rank Fusion RRF]
        BM25Index -->|Top-20 BM25| Fusion
    end

    subgraph Reranking & Context [Phase 4: Cross-Encoder]
        Fusion -->|Top-10 Candidates| Reranker[Fast Cross-Encoder / TinyBERT]
        Reranker -->|Top-3 Grounded Chunks| ContextBuilder[Context & Prompt Assembly]
    end

    subgraph Generation & Guardrails [Phase 5 & 7: Inference & Grounding]
        ContextBuilder --> LocalLLM[Local Quantized GGUF LLM]
        LocalLLM -->|Streamed Output / TTFT| Guardrails[Deterministic Grounding Verifier]
        Guardrails -->|Grounding Validated| FinalResponse([Synthesized Response + Audio])
    end
```

---

## 3. Sub-200 ms Latency Budget Allocation

To guarantee deterministic sub-200ms latency on consumer hardware (e.g., RTX 3050 4GB VRAM / 8-core CPU), the pipeline enforces strict per-stage budgets:

| Stage | Target (ms) | P50 (ms) | P100 (ms) | Optimization Strategy |
|---|---|---|---|---|
| **Query Preprocessing** | 1 - 3 | 1.0 | 2.5 | Fast Unicode NFC normalization & Indic regex |
| **Dense Embedding** | 5 - 10 | 6.5 | 9.8 | BGE-Micro-v2 / MiniLM quantized ONNX runtime |
| **Dense Retrieval** | 3 - 8 | 4.0 | 7.5 | Local Qdrant with HNSW in-memory payload cache |
| **Lexical (BM25)** | 1 - 3 | 1.2 | 2.8 | In-memory inverted index executed in parallel (`asyncio.gather`) |
| **Hybrid Fusion (RRF)** | < 1 | 0.3 | 0.8 | $RRF(d) = \sum \frac{1}{k + r_i}$ with $k=60$ in C/NumPy |
| **Reranking** | 5 - 15 | 8.0 | 14.5 | TinyBERT cross-encoder with batch inference |
| **Context Assembly** | 1 - 3 | 1.0 | 2.0 | Zero-copy string concatenation & prompt template cache |
| **LLM Time-to-First-Token (TTFT)** | 30 - 60 | 38.0 | 58.0 | Quantized 4-bit GGUF (Qwen3-4B-Q4_K_M.gguf) loaded in VRAM |
| **LLM Token Generation** | 30 - 50 | 32.0 | 48.0 | Concise response budget (30-50 tokens max) |
| **Grounding / Guardrails** | 3 - 10 | 4.5 | 9.0 | Deterministic token overlap + heuristic fact checking |
| **Total Pipeline (Text)** | **~85 - 160** | **~95** | **< 185 ms** | **Comfortably under mandatory 200 ms ceiling** |
| **Voice STT (Sarvam)** | 35 - 75 | 45.0 | 75.0 | Direct HTTP/2 streaming to Sarvam Indic STT |

---

## 4. Technology Stack & Component Specifications

### 4.1. Core Framework & Orchestration
- **Runtime:** Python 3.11+
- **API Server:** FastAPI with Uvicorn (ASGI) and non-blocking asynchronous event loop.
- **Profiling & Metrics:** Nanosecond `time.perf_counter()` harness computing real-time P50, P70, P90, P99, and P100 percentiles.

### 4.2. Dataset & Advanced Chunking
- **Dataset:** `AI4Bharat/MSMARCO-XI` (Hindi, Bengali, Tamil, Telugu, Marathi, Gujarati, Kannada, Malayalam, Punjabi, Odia, Assamese, English).
- **Chunking Strategy:** Semantic sentence-boundary chunking with Indic NLP tokenization, maintaining metadata linkage (`doc_id`, `chunk_id`, `language`, `token_count`).

### 4.3. Hybrid Indexing & Retrieval
- **Dense Vector Index:** Qdrant (embedded / local Docker) utilizing Cosine similarity and HNSW indexing.
- **Sparse Lexical Index:** In-memory BM25 with language-specific tokenizers and stopword filters.
- **Fusion:** Reciprocal Rank Fusion (RRF) combining dense and sparse ranks in parallel.

### 4.4. Local Inference & Acceleration
- **Embedding Model:** `BAAI/bge-micro-v2` or `all-MiniLM-L6-v2` (dimension 384).
- **Reranking Model:** `cross-encoder/ms-marco-TinyBERT-L-2-v2`.
- **Local LLM Engine:** `llama.cpp` Python bindings running official 4-bit GGUF model (`Qwen3-4B-Q4_K_M.gguf` from `Qwen/Qwen3-4B-GGUF`).
- **Hardware Acceleration:** Native CUDA 12/13 for NVIDIA GPUs, Apple Silicon Metal (MPS) on macOS, and AVX2/AVX-512 CPU fallback.

### 4.5. Voice & Speech Layer
- **STT Provider:** Sarvam AI Speech-to-Text API supporting Indic languages and code-mixed speech.
- **Audio Format:** 16kHz Mono WAV / WebM / MP3 with chunked streaming.

---

## 5. Directory Structure

```
EchoBase/
├── app/
│   ├── __init__.py
│   ├── core/                  # Configuration, schemas, interfaces, profiler
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── schemas.py
│   │   ├── interfaces.py
│   │   └── profiler.py
│   ├── api/                   # FastAPI gateway and route handlers
│   │   ├── __init__.py
│   │   ├── main.py
│   │   └── routers/
│   │       ├── __init__.py
│   │       ├── system.py
│   │       ├── rag.py
│   │       └── voice.py
│   ├── data/                  # Ingestion & chunking (Phase 2)
│   ├── indexing/              # Embeddings & vector/lexical index (Phase 3)
│   ├── retrieval/             # Hybrid fusion & reranking (Phase 4)
│   ├── llm/                   # Local LLM generator & prompt templates (Phase 5)
│   ├── orchestrator/          # End-to-end RAG pipeline harness (Phase 6)
│   ├── guardrails/            # Grounding & hallucination checks (Phase 7)
│   └── voice/                 # Sarvam STT & voice client (Phase 8-9)
├── benchmarks/                # Performance benchmarks (Phase 10)
├── tests/                     # Test suites across all phases
├── Dockerfile                 # Multi-platform containerization (Phase 11)
├── docker-compose.yml
├── requirements.txt
├── ARCHITECTURE.md
└── DECISIONS.md
```

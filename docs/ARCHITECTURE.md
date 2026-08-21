# EchoBase System Architecture & Technical Specifications

## 1. System Overview
EchoBase is engineered as a modular, local-first Voice RAG system optimized for strict sub-200ms end-to-end response budgets on Indic knowledge domains.

```
                  ┌─────────────────────────────────────┐
                  │          FastAPI Web Layer          │
                  │  (/api/v1/rag, /api/v1/voice, /)   │
                  └──────────────────┬──────────────────┘
                                     │
                  ┌──────────────────▼──────────────────┐
                  │           RAG Orchestrator          │
                  │    (Coordination & Nanosecond Timer)│
                  └──────┬───────────┬───────────┬──────┘
                         │           │           │
         ┌───────────────▼┐          │          ┌▼─────────────────┐
         │ Input Guards   │          │          │ Grounding Engine │
         │ (Anti-Injection│          │          │ (Citation Overlap│
         │  Toxicity)     │          │          │  Factuality)     │
         └────────────────┘          │          └──────────────────┘
                                     ▼
         ┌─────────────────────────────────────────────────────────┐
         │              Hybrid Retrieval Service                   │
         │  ┌─────────────────────────┐   ┌───────────────────────┐│
         │  │   Dense Vector Store    │   │  Inflection BM25 Index││
         │  │ (Qdrant Local HNSW 384d)│   │ (Sub-token Inverted)  ││
         │  └────────────┬────────────┘   └───────────┬───────────┘│
         │               └────────────┬───────────────┘            │
         │                            ▼                            │
         │               Reciprocal Rank Fusion (RRF)              │
         │                            ▼                            │
         │               Cross-Encoder Reranker (Top-3)            │
         └────────────────────────────┬────────────────────────────┘
                                      │
                                      ▼
         ┌─────────────────────────────────────────────────────────┐
         │                 Local LLM Generator                     │
         │        (GGUF / Llama.cpp Async Token Streamer)          │
         └─────────────────────────────────────────────────────────┘
```

---

## 2. Core Subsystems

### A. Data Ingestion & Advanced Chunking (`app/data/`)
* **Unicode Normalization**: Applies NFC normalization to maintain Indic conjuncts and matra ordering.
* **Extensible Chunking Framework**:
  - `SentenceBoundaryChunker`: Punctuation-aware splitter respecting Indic Dandam (`।`, `॥`) and Latin delimiters.
  - `RetrievalOptimizedChunker`: Compact 80-token chunks with 20-token overlap for minimal latency.
  - `AdaptiveSemanticChunker`: Paragraph and heading boundary preservation.
* **JSONL Persistent Storage**: Memory-efficient streaming parser and validator.

### B. Hybrid Retrieval Layer (`app/indexing/`, `app/retrieval/`)
* **Dense Embedding Engine**: Local SentenceTransformer generating 384-dimensional normalized vectors with in-memory caching.
* **Qdrant Vector Store**: Embedded local disk storage with Cosine distance metric and automatic in-memory fallback.
* **Inflection-Aware BM25 Index**: Generates root sub-tokens for inflected Indic word forms (e.g. `পশ্চিমবঙ্গের` ↔ `পশ্চিমবঙ্গ`).
* **Reciprocal Rank Fusion (RRF)**: $RRF(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$ with default $k=60$.
* **Cross-Encoder Reranker**: Deep attention scoring over top candidate pairs, pruned to top 3 evidence chunks.

### C. Generation & Grounding Engine (`app/llm/`, `app/guardrails/`)
* **ChatML Prompt Template**: Strict contextual grounding prompts explicitly preventing out-of-context hallucination.
* **Local GGUF LLM Manager**: Non-blocking async execution with Time-To-First-Token (TTFT) instrumentation.
* **Grounding Verifier**: Sentence-level citation attribution mapping generated statements to supporting document IDs.

### D. Voice Processing & Sarvam STT (`app/voice/`)
* **Audio Preprocessor**: Normalization to 16kHz mono WAV, RMS calculation, and silence trimming.
* **Sarvam STT Client**: Integration with `saaras:v1` REST endpoint with error recovery and mock fallback.

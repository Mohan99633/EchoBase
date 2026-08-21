# EchoBase Technical Decision Log

## Decision 1: Hardware Constraints & Quantized Local LLMs
- **Context:** The system must run on consumer-grade hardware (including 4GB VRAM NVIDIA GPUs, Apple Silicon MacBooks, and modern multi-core x86/ARM CPUs) without sacrificing sub-200ms latency.
- **Decision:** Use 4-bit quantized GGUF models (`Qwen3-4B-Q4_K_M.gguf` from `Qwen/Qwen3-4B-GGUF`) driven by `llama.cpp`. These models achieve < 50ms TTFT in GPU memory while maintaining reasoning accuracy for concise Indic/English grounded generation.
- **Status:** Accepted (Phase 1).

## Decision 2: Dual Hybrid Retrieval (Dense Vector + Lexical BM25 with RRF)
- **Context:** Indic language search requires both semantic understanding (transliterated or synonym matching) and precise lexical keyword matching. Cloud vector databases introduce variable network latency (30-100ms) that breaks the 200ms budget.
- **Decision:** Run local Qdrant (HNSW index) concurrently with an in-memory BM25 index via `asyncio.gather()`, combined using Reciprocal Rank Fusion (RRF, $k=60$).
- **Status:** Accepted (Phase 1).

## Decision 3: Sub-Millisecond Profiling & Metric Aggregation
- **Context:** Latency must not be an afterthought or estimated via averages; P50, P70, P90, P99, and P100 must be tracked per stage and aggregated deterministically.
- **Decision:** Built-in `StageTimer` using high-resolution monotonic clocks (`time.perf_counter`) integrated directly into the core execution harness, feeding into `LatencyStats` for real-time statistical computation.
- **Status:** Accepted (Phase 1).

## Decision 4: Deterministic Heuristic Guardrails & Grounding
- **Context:** Using a secondary LLM call for fact-checking / guardrails adds 50-100ms and introduces latency jitter.
- **Decision:** Implement token-level and n-gram overlap grounding heuristics with confidence thresholds, reserving secondary LLM validation only for async background quality scoring.
- **Status:** Accepted (Phase 1).

## Decision 5: STT Integration Strategy
- **Context:** Real-time Indic voice transcription requires high accuracy across regional dialects and code-mixed speech.
- **Decision:** Use Sarvam AI STT API with user-provided API keys and streaming HTTP/2 client connections.
- **Status:** Accepted (Phase 1).

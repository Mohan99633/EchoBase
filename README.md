---
title: EchoBase Voice RAG
emoji: 🎙️
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# EchoBase

Ask a question by voice or text and see the passages behind the answer. EchoBase is a multilingual retrieval-augmented generation (RAG) workspace focused on Indic languages, with editable transcripts, conversation history, and source citations.

[Quickstart](#quickstart) · [How it works](#how-it-works) · [Development](#development) · [License](LICENSE)

![EchoBase workspace with language selection, voice input, and sample questions](docs/workspace.png)

## Quickstart

The offline demo uses a bundled sample corpus, mock embeddings and reranking, and a mock answer generator. It runs on CPU without model downloads or API keys.

Requires Python 3.10 or later. Run from the repository root on Linux or macOS. On Windows, activate the virtual environment with `.venv\Scripts\activate`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Initialize the sample corpus in a fresh checkout. Use a separate data directory if you already have a populated index.

```bash
python scripts/download_dataset.py --use-sample
python scripts/build_index.py --use-mock
python scripts/verify_index.py
```

Start the demo:

```bash
ENVIRONMENT=test MODE=LOCAL_FULL DEVICE=cpu LLM_PROVIDER=mock SEARCH_WEB_ENABLED=false \
  python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

Open [the workspace](http://localhost:8000) and try **What is the capital of India?** Select a language to see sample questions in that language. [Interactive API docs](http://localhost:8000/docs) are available on the same server.

## How it works

1. The browser sends a typed question or a reviewed transcript to FastAPI.
2. Qdrant vector search and BM25 lexical search retrieve passages in parallel. The pipeline fuses and reranks the candidates and assesses evidence quality.
3. The standard query endpoint builds an answer from the selected evidence, checks grounding, and returns source passages and timings. If the evidence is insufficient, it can try configured web search or return a no-result response.

The UI provides 15 language options, including Hindi, Bengali, Tamil, Telugu, Marathi, and English. The offline demo is best suited to the topics covered by its sample data. See [the architecture](ARCHITECTURE.md) for the component design.

### Optional integrations

| Integration | Configuration |
| --- | --- |
| Sarvam speech-to-text | Set `SARVAM_API_KEY` for server-side transcription. |
| Gemini generation | Set `LLM_PROVIDER=gemini`, `GEMINI_API_KEY`, and an available `GEMINI_MODEL`. |
| Local GGUF generation | Follow the [local model guide](docs/LLM_SETUP.md) and set `LLM_PROVIDER=local_llama_cpp`. |
| Web retrieval | Enable `SEARCH_WEB_ENABLED` and configure `SEARXNG_URL` for a SearXNG instance. |
| Real embeddings and reranking | Use development or production settings and build a separate index with the configured embedding model. |

Use [.env.example](.env.example) as a settings reference. Browser microphone access requires permission and a secure context such as localhost or HTTPS.

## Development

Stop the demo before running the suite against the same embedded Qdrant index.

```bash
ENVIRONMENT=test MODE=LOCAL_FULL DEVICE=cpu LLM_PROVIDER=mock SEARCH_WEB_ENABLED=false HF_HUB_OFFLINE=1 \
  python -m pytest tests/ -q
node --check static/app.js
```

| Path | What belongs there |
| --- | --- |
| [`app/`](app/) | FastAPI, retrieval, indexing, voice, generation, and guardrails |
| [`static/`](static/) | Browser UI, styles, and audio controls |
| [`scripts/`](scripts/) | Corpus ingestion, index preparation, and model utilities |
| [`tests/`](tests/) | Unit and integration tests |
| [`benchmarks/`](benchmarks/) | Benchmark runner and query fixtures |
| [`docs/`](docs/) | Architecture, model setup, and benchmark references |

### Performance

Run the sample benchmark in a disposable checkout or against a disposable index because the harness indexes sample passages as it prepares the run.

```bash
MODE=LOCAL_FULL SEARCH_WEB_ENABLED=false \
  python benchmarks/benchmark_rag.py --iterations 100 --output-dir scratch/benchmark
```

The benchmark reports latency percentiles and the share of queries completed within the 200 ms target. Its mock timings cover the local pipeline. Real-model generation, live speech transcription, and web retrieval need separate measurements.

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines and [LICENSE](LICENSE) for the MIT license.

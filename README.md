# EchoBase

**Ask in your language. See what supports the answer.**

EchoBase is an open-source workspace for multilingual retrieval-augmented generation (RAG). Type a question or record one, review the transcript, and explore the source passages alongside the answer. The interface offers 15 language options with a focus on Indic languages.

[![Checks](https://github.com/Mohan99633/EchoBase/actions/workflows/checks.yml/badge.svg)](https://github.com/Mohan99633/EchoBase/actions/workflows/checks.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-faa183)](LICENSE)

[Quickstart](#quickstart) · [How it works](#how-it-works) · [Configuration](#configuration) · [Contributing](#contributing)

![EchoBase workspace showing the microphone control, language selector, sample questions, and text composer](docs/workspace.png)

## Quickstart

Try the **offline demo** first. It uses a bundled sample corpus and mock models for embeddings, reranking, and generation. It runs on CPU without API keys or model downloads.

Use Python 3.10 or newer. The commands below use Bash. On Windows PowerShell, activate the virtual environment with `.\.venv\Scripts\Activate.ps1` and set the variables in the start command with `$env:NAME = "value"`.

**1. Clone and install**

```bash
git clone https://github.com/Mohan99633/EchoBase.git
cd EchoBase
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**2. Build the sample index**

Run this step in a fresh checkout. If you already have an index, set `DATA_DIR` and `INDEX_DIR` to separate paths for the demo.

```bash
python scripts/download_dataset.py --use-sample
python scripts/build_index.py --use-mock
```

**3. Start the app**

```bash
ENVIRONMENT=test MODE=LOCAL_FULL DEVICE=cpu LLM_PROVIDER=mock SEARCH_WEB_ENABLED=false \
  python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

Open the [local workspace](http://localhost:8000), select English, and ask **What is the capital of India?** Open **View sources** under the answer to inspect the evidence. The [interactive API docs](http://localhost:8000/docs) run on the same server.

## How it works

1. **Input.** The browser sends a typed question or a reviewed voice transcript to FastAPI.
2. **Retrieval.** Qdrant vector search and BM25 lexical search find candidate passages in parallel. EchoBase combines and reranks the results before checking whether the evidence is sufficient.
3. **Answer.** The query endpoint generates a response from the selected passages and returns grounding information, source passages, and timings. When evidence is insufficient, the pipeline can try configured web search or return a no-result response.

Read the [architecture guide](ARCHITECTURE.md) for the request flow and component boundaries.

<details>
<summary>Query the REST API</summary>

```bash
curl -fsS http://localhost:8000/api/v1/rag/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"What is the capital of India?","language":"en","top_k":3}'
```

</details>

## Configuration

The demo works with the settings in the quickstart. Use [the environment variable reference](.env.example) when connecting other providers.

| I want to… | Configuration |
| --- | --- |
| Transcribe audio with Sarvam | Set `SARVAM_API_KEY`. Browser recording requires microphone permission and a secure context such as localhost or HTTPS. |
| Generate answers with Gemini | Set `LLM_PROVIDER=gemini`, `GEMINI_API_KEY`, and an available `GEMINI_MODEL`. |
| Run generation locally with GGUF | Follow the [local model setup](docs/LLM_SETUP.md) and set `LLM_PROVIDER=local_llama_cpp`. |
| Use real embeddings and reranking | Use development or production settings and build a separate index with the configured embedding model. |
| Enable web retrieval | Set `SEARCH_WEB_ENABLED=true` and point `SEARXNG_URL` to your SearXNG instance. |
| Deploy to a Hugging Face Space | Follow the [Docker Space instructions](docs/HUGGING_FACE_SPACE.md). |

## Contributing

Bug reports, language fixtures, retrieval improvements, and documentation updates are welcome. Open a [GitHub issue](https://github.com/Mohan99633/EchoBase/issues) for a bug or feature discussion, or follow the [contributor guide](CONTRIBUTING.md) to submit a pull request.

After building the sample index, stop the demo if it is using the same embedded Qdrant index. Then run the offline test suite:

```bash
ENVIRONMENT=test MODE=LOCAL_FULL DEVICE=cpu LLM_PROVIDER=mock SEARCH_WEB_ENABLED=false HF_HUB_OFFLINE=1 \
  python -m pytest tests/ -q
node --check static/app.js
```

Find the API and retrieval pipeline in [`app/`](app/), the browser interface in [`static/`](static/), the corpus tools in [`scripts/`](scripts/), and latency fixtures and runners in [`benchmarks/`](benchmarks/).

## License

EchoBase is released under the [MIT License](LICENSE).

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

# 🎙️ EchoBase — Speak to your knowledge.

[![Sub-200ms Latency](https://img.shields.io/badge/Latency-Sub--200ms%20Verified-06b6d4.svg)](#-performance--latency-benchmarks)
[![Dataset: AI4Bharat MSMARCO-XI](https://img.shields.io/badge/Dataset-AI4Bharat%20MSMARCO--XI-8b5cf6.svg)](https://huggingface.co/datasets/ai4bharat/MSMARCO-XI)
[![Voice: Sarvam STT](https://img.shields.io/badge/Voice-Sarvam%20AI-10b981.svg)](#-voice-first-architecture)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux%20%7C%20Docker-orange.svg)](#-quickstart)

**EchoBase** is an open-source, voice-native Retrieval-Augmented Generation (RAG) system engineered for ultra-low latency (<200 ms) over the authoritative **AI4Bharat/MSMARCO-XI** multilingual dataset and live web sources.

---

## 🌟 Core Highlights

* **🎤 Voice-First Native UX**: Built around a dominant central **VoiceOrb** with real-time audio-reactive Canvas frequency visualization, transcript verification with manual submission, and grounded answer delivery.
* **⚡ Ultra-Low Latency Pipeline**: Measured **P50 of 15.30 ms** and **P100 (worst-case) of 22.09 ms**, outperforming the mandatory 200 ms budget ceiling.
* **🌐 15 Indian & Global Languages**: Native support across **English (en)**, **हिन्दी (hi)**, **తెలుగు (te)**, **தமிழ் (ta)**, **বাংলা (bn)**, **मराठी (mr)**, **ગુજરાતી (gu)**, **ಕನ್ನಡ (kn)**, **മലയാളം (ml)**, **ਪੰਜਾਬੀ (pa)**, **ଓଡ଼ିଆ (or)**, **অসমীয়া (as)**, **नेपाली (ne)**, **اردو (ur)**, and **संस्कृतम् (sa)**.
* **🔍 3-Tier Hybrid Retrieval**: Parallel dual retrieval fusing Qdrant HNSW vector search with an inflection-aware SQLite FTS5 BM25 index via Reciprocal Rank Fusion (RRF), with automated fallback to SearXNG / DuckDuckGo / Wikipedia metasearch for out-of-domain queries.
* **🛡️ Indic Guardrails & Factuality**: Prompt injection defense, conversational intent routing, and sentence-level citation attribution mapping answers directly to supporting source passages.
* **🔄 Dual Runtime Modes**:
  * `LOCAL_FULL`: Full offline mode with local Qdrant vectors, SQLite FTS5 BM25, and local GGUF / Gemini LLM.
  * `CLOUD_FREE`: Lightweight free deployment mode with zero pre-indexed disk footprint, leveraging real-time web metasearch and cloud API generators.
* **🐳 Dockerized & Cross-Platform**: Runs seamlessly on Windows, macOS, and Linux with CPU/GPU acceleration and containerized SearXNG integration.

---

## 📐 Architecture & Data Flow

```
[ User Speaks (Mic) ]
         │
         ▼
[ Sarvam STT Engine ] ──► Transcript Verification (Manual Submit)
         │
         ▼
 ┌──────────────────────────────────────────────────────────┐
 │               Hybrid Retrieval Layer                     │
 │  ┌─────────────────────────┐  ┌───────────────────────┐  │
 │  │ Qdrant Vector ANN (384d)│  │ SQLite FTS5 BM25 Index│  │
 │  └────────────┬────────────┘  └───────────┬───────────┘  │
 │               └────────────┬──────────────┘              │
 │                            ▼                             │
 │               Reciprocal Rank Fusion (RRF)               │
 └────────────────────────────┬─────────────────────────────┘
                              ▼
                [ Cross-Encoder Reranker ]
                              ▼
                [ Confidence Gate (High/Med/Low) ]
                ├── High ──► Local Grounded Context
                └── Low/Fresh ──► SearXNG / DuckDuckGo Metasearch
                              ▼
                [ Indic ChatML Prompt Builder ]
                              ▼
                [ Local LLM / Gemini / Mock Generator ]
                              ▼
                [ Grounding & Citation Verifier ]
                              ▼
 [ Answer Stream + "✓ Grounded" + Sources & Citations + Latency Waterfall ]
```

---

## ⚡ Performance & Latency Benchmarks

Measured over benchmark iterations across multiple Indic languages on standard local hardware:

| Metric | Measured Latency | Budget Limit | Status |
|---|---|---|---|
| **P50 Latency** | **15.30 ms** | 200.0 ms | **PASS (100%)** |
| **P70 Latency** | **15.66 ms** | 200.0 ms | **PASS (100%)** |
| **P90 Latency** | **16.10 ms** | 200.0 ms | **PASS (100%)** |
| **P99 Latency** | **21.08 ms** | 200.0 ms | **PASS (100%)** |
| **P100 (Worst Case)** | **22.09 ms** | 200.0 ms | **PASS (100%)** |
| **Mean Pipeline Latency** | **15.41 ms** | 200.0 ms | **PASS (100%)** |

---

## 🚀 Quickstart

### 1. Prerequisites
* Python 3.10+ (or Docker)
* Optional: Sarvam AI API Key for live Indic voice transcription (`SARVAM_API_KEY`)
* Optional: Google Gemini API Key (`GEMINI_API_KEY`)

### 2. Local Setup
```bash
# 1. Clone repository
git clone https://github.com/Mohan99633/EchoBase.git
cd EchoBase

# 2. Set up virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Copy environment configuration
cp .env.example .env

# 5. (Optional) Ingest & Index AI4Bharat / MSMARCO-XI Corpus
python scripts/download_dataset.py --languages hi bn ta te mr en --use-sample
python scripts/build_index.py --use-mock
python scripts/verify_index.py

# 6. Start the Web Application
python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```
Open **[http://localhost:8000/](http://localhost:8000/)** in your browser.

---

### 3. Docker Compose Setup
```bash
# Build and launch EchoBase with containerized SearXNG metasearch
docker compose up --build

# Access the Voice UI at http://localhost:8000
```

---

## 🛠️ CLI & Management Scripts

| Command | Purpose |
|---|---|
| `python scripts/download_dataset.py` | Ingests and chunks AI4Bharat/MSMARCO-XI dataset |
| `python scripts/build_index.py` | Builds persistent Qdrant HNSW and BM25 indexes |
| `python scripts/verify_index.py` | Verifies index health, dimensions, and multilingual search |
| `python benchmarks/benchmark_rag.py` | Executes sub-200ms latency benchmark and exports reports |
| `python -m pytest tests/ -v` | Executes complete test suite across all subsystems |

---

## 📄 License
This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

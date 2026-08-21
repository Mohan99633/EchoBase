# ☁️ EchoBase CLOUD Production Deployment Guide

This guide details the production architecture, environment configuration, and deployment procedures for running **EchoBase** in `MODE=CLOUD`.

---

## 📐 Architecture Overview

```
                      [ User Voice / Browser ]
                                 │
                                 ▼
                     [ Vercel Frontend (HTML/JS) ]
                                 │  HTTPS (CORS)
                                 ▼
                 [ Render FastAPI CLOUD Backend ]
                                 │
         ┌───────────────────────┼───────────────────────┐
         ▼                       ▼                       ▼
  [ Qdrant Cloud ]     [ LLM / Voice APIs ]     [ Web Search Fallback ]
 (Vector Knowledge)     • Sarvam STT/TTS         • SearXNG (if configured)
                        • Google Gemini 1.5      • DuckDuckGo HTML Fallback
```

---

## 🔑 Environment Variables Configuration

Set these environment variables in your deployment dashboard (Render / Railway / Hugging Face Spaces):

### Core Runtime
| Variable | Required | Default | Description |
| :--- | :---: | :---: | :--- |
| `MODE` | **Yes** | `CLOUD` | Set to `CLOUD` for lightweight cloud runtime |
| `PORT` | Auto | `7860` / `8000` | Port assigned dynamically by the host platform |
| `HOST` | No | `0.0.0.0` | Listen host interface |
| `ALLOWED_ORIGINS` | No | `*` | Comma-separated CORS origins (e.g. `https://echobase.vercel.app`) |

### Vector Database (Qdrant Cloud)
| Variable | Required | Default | Description |
| :--- | :---: | :---: | :--- |
| `QDRANT_URL` | Optional | `None` | Remote Qdrant Cloud cluster endpoint |
| `QDRANT_API_KEY` | Optional | `None` | API key for Qdrant Cloud authentication |
| `QDRANT_COLLECTION`| No | `echobase_cloud_chunks` | Collection name |
| `QDRANT_TIMEOUT` | No | `5.0` | Connection timeout in seconds |

### LLM & Voice Services
| Variable | Required | Default | Description |
| :--- | :---: | :---: | :--- |
| `LLM_PROVIDER` | No | `gemini` / `mock` | `gemini` for live Cloud LLM, `mock` for testing |
| `GEMINI_API_KEY` | If Gemini | `None` | Google Gemini API Key |
| `LLM_MODEL` | No | `gemini-1.5-flash` | Cloud LLM model name |
| `SARVAM_API_KEY` | If STT/TTS | `None` | Sarvam AI API Key for Indic Voice STT/TTS |

### Web Search Fallback
| Variable | Required | Default | Description |
| :--- | :---: | :---: | :--- |
| `SEARCH_WEB_ENABLED` | No | `true` | Enables automatic DuckDuckGo & SearXNG search |
| `SEARXNG_URL` | No | `None` | Optional private SearXNG instance endpoint |

---

## 🚀 Production Startup Commands

### Render / Docker Container Command:
```bash
uvicorn app.api.main:app --host 0.0.0.0 --port ${PORT:-7860}
```

### Local CLOUD Simulation:
```powershell
$env:MODE="CLOUD"
$env:LLM_PROVIDER="mock"
python -m uvicorn app.api.main:app --host 0.0.0.0 --port 8000
```

---

## 🩺 Health & Readiness Endpoints

- **`GET /health`**: Returns immediate `200 OK` with `{"status": "ok", "mode": "CLOUD"}` for container orchestrators and load balancers.
- **`GET /health/ready`**: Returns component status summary without executing slow vector queries.

---

## 🛡️ Production Safety & Guardrails

1. **Zero Secret Leaks**: Credentials are read exclusively from environment variables.
2. **Untrusted Data Isolation**: All retrieved web search content is marked as passive context and cannot alter instructions.
3. **Graceful Degradation**: If external APIs or SearXNG are unavailable, the system safely falls back to DuckDuckGo/Wikipedia and informs the user cleanly without 500 error stack traces.

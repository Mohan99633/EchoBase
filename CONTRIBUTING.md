# Contributing to EchoBase

Thank you for your interest in contributing to EchoBase! We welcome contributions to improve the performance, Indic language support, voice UX, and retrieval accuracy of the system.

---

## 🛠️ Development Setup

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/your-username/EchoBase.git
   cd EchoBase
   ```

2. Set up a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Ingest and build test indexes:
   ```bash
   python scripts/download_dataset.py --languages hi bn ta te mr en --use-sample
   python scripts/build_index.py --use-mock
   python scripts/verify_index.py
   ```

---

## 🧪 Testing & Validation

Before submitting a pull request, ensure all tests and benchmarks pass:

```bash
# 1. Run unit and integration tests
python -m pytest tests/ -v

# 2. Run latency benchmark
python benchmarks/benchmark_rag.py --iterations 100
```

---

## 📜 Pull Request Guidelines
* Keep PRs focused on a single feature or bug fix.
* Maintain strict sub-200ms latency compliance on all RAG pipeline modifications.
* Ensure all code is cleanly formatted and documented.

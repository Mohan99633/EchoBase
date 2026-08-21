# EchoBase Local LLM Integration Guide (Official Qwen3-4B GGUF)

## 1. Official Model Specifications

* **Model Name**: `Qwen3-4B-Q4_K_M.gguf`
* **Hugging Face Repository**: [`Qwen/Qwen3-4B-GGUF`](https://huggingface.co/Qwen/Qwen3-4B-GGUF)
* **Parameter Count**: ~4 Billion Parameters
* **Quantization**: 4-bit Medium Quantization (`Q4_K_M`)
* **File Size**: ~2.5 GB
* **Local Storage Path**: `EchoBase/models/Qwen3-4B-Q4_K_M.gguf`
* **Target Latency**: Sub-50 ms TTFT on GPU / Sub-100 ms on CPU

---

## 2. Automated Download & Verification

EchoBase provides a dedicated downloader script that fetches and verifies the official weights:

```bash
# Download official Qwen3-4B GGUF weights (~2.5 GB)
python scripts/download_llm.py

# Verify that the model is downloaded and intact without re-downloading
python scripts/download_llm.py --verify-only
```

### Manual Download (Alternative)
If you prefer downloading manually:
1. Download `Qwen3-4B-Q4_K_M.gguf` from [https://huggingface.co/Qwen/Qwen3-4B-GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF).
2. Move the file to `EchoBase/models/Qwen3-4B-Q4_K_M.gguf`.

---

## 3. Configuration

In your `.env` file (see `.env.example`):

```ini
# Enable local llama-cpp runtime
LLM_PROVIDER=local_llama_cpp
LLM_REPO_ID=Qwen/Qwen3-4B-GGUF
LLM_FILENAME=Qwen3-4B-Q4_K_M.gguf

# Context & Output Token Limits (Tuned for Sub-200ms RAG)
LLM_CONTEXT_WINDOW=2048
LLM_MAX_OUTPUT_TOKENS=80
LLM_TEMPERATURE=0.0

# Hardware Acceleration (-1 = offload all layers to GPU)
LLM_GPU_LAYERS=-1
```

---

## 4. Hardware Modes & Execution

### GPU Mode (NVIDIA CUDA / Apple Metal)
* **NVIDIA CUDA**: When CUDA drivers and PyTorch/llama-cpp CUDA binaries are detected, EchoBase automatically offloads all model layers (`LLM_GPU_LAYERS=-1`) to VRAM.
* **Apple Silicon (macOS Metal)**: Automatically uses Metal Performance Shaders (MPS) for high-efficiency M1/M2/M3 inference.

### CPU Mode (Cross-Platform Fallback)
* If no dedicated GPU is available, EchoBase automatically falls back to multi-threaded CPU inference (`LLM_GPU_LAYERS=0`).
* Configured by `NUM_THREADS` in `.env` (default: 4 threads).

---

## 5. Benchmarking Qwen3-4B Inference

To benchmark raw model inference latency, Time-To-First-Token (TTFT), and generation throughput:

```bash
# Run standalone Qwen3-4B benchmark (20 iterations)
python benchmarks/llm/benchmark_llm.py --iterations 20

# Run with mock generator for CI/CD latency validation
python benchmarks/llm/benchmark_llm.py --use-mock
```

---

## 6. Troubleshooting

| Issue | Cause | Solution |
|---|---|---|
| `ModelNotFoundError: Qwen3-4B model not found` | GGUF file missing in `models/` | Run `python scripts/download_llm.py` |
| `CUDA out of memory` | VRAM smaller than 3 GB | Set `LLM_GPU_LAYERS=16` or `0` for CPU in `.env` |
| `Cannot find module llama_cpp` | Optional local runtime missing | Run `pip install llama-cpp-python` |

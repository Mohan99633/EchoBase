"""EchoBase Local LLM Benchmark Script."""

import importlib
import logging
import statistics
import time
from huggingface_hub import hf_hub_download

# Suppress logging
logging.getLogger("llama_cpp").setLevel(logging.ERROR)

models_to_test = [
    {
        "repo": "Qwen/Qwen3-4B-GGUF",
        "file": "Qwen3-4B-Q4_K_M.gguf",
        "name": "Qwen3 4B (Q4_K_M)",
    }
]

prompt = "<|user|>\nAnswer concisely using only the context. Context: Paris is the capital of France.\nQuestion: What is the capital of France?\n<|assistant|>\n"


def main():
    print("--- Local LLM Benchmark ---")
    try:
        llama_cpp = importlib.import_module("llama_cpp")
        Llama = getattr(llama_cpp, "Llama")
    except ImportError:
        print("[WARNING] 'llama_cpp' module not installed. Please install llama-cpp-python to run raw GGUF benchmarks.")
        return

    for m in models_to_test:
        print(f"\nDownloading/Loading {m['name']}...")
        try:
            model_path = hf_hub_download(repo_id=m["repo"], filename=m["file"])

            start_load = time.time()
            # n_gpu_layers=-1 attempts to offload all layers to GPU
            llm = Llama(model_path=model_path, n_ctx=512, n_gpu_layers=-1, verbose=False)
            load_time = time.time() - start_load
            print(f"Loaded in {load_time:.2f}s")

            # Warmup
            llm(prompt, max_tokens=2, stop=["\n", "<|end|>"])

            ttfts = []
            gen_times = []
            total_latencies = []
            generations = []

            for _ in range(10):
                start = time.time()

                # Stream to measure TTFT
                stream = llm(prompt, max_tokens=20, stop=["\n", "<|end|>"], stream=True)

                first_token_time = None
                output = ""
                for chunk in stream:
                    if first_token_time is None:
                        first_token_time = time.time()
                    text = chunk["choices"][0]["text"]
                    output += text

                end_time = time.time()

                ttfts.append((first_token_time - start) * 1000)
                total_latencies.append((end_time - start) * 1000)
                gen_times.append((end_time - first_token_time) * 1000)
                generations.append(output.strip())

            # Calculate P100s
            p100_ttft = max(ttfts)
            p100_total = max(total_latencies)
            mean_ttft = statistics.mean(ttfts)
            mean_total = statistics.mean(total_latencies)

            print(f"[{m['name']}] TTFT -> Mean: {mean_ttft:.2f}ms | P100: {p100_ttft:.2f}ms")
            print(f"[{m['name']}] Total Latency -> Mean: {mean_total:.2f}ms | P100: {p100_total:.2f}ms")
            print(f"[{m['name']}] Sample Output: '{generations[-1]}'")

            # Free memory
            del llm
        except Exception as e:
            print(f"Error loading/running {m['name']}: {e}")


if __name__ == "__main__":
    main()

import time
import statistics
from sentence_transformers import SentenceTransformer

models = [
    "BAAI/bge-micro-v2", 
    "sentence-transformers/all-MiniLM-L6-v2"
]

# Simulate 50 sequential queries
queries = ["What is the capital of France?"] * 50

print("--- Embedding Benchmark ---")
for model_name in models:
    print(f"\nLoading {model_name}...")
    start_load = time.time()
    model = SentenceTransformer(model_name)
    load_time = time.time() - start_load
    print(f"Loaded in {load_time:.2f}s")
    
    # warmup
    model.encode(["warmup query"])
    
    latencies = []
    for q in queries:
        start = time.time()
        model.encode([q])
        latencies.append((time.time() - start) * 1000)
    
    # Calculate P50, P70, P100
    sorted_lat = sorted(latencies)
    p50 = sorted_lat[int(len(sorted_lat)*0.50)]
    p70 = sorted_lat[int(len(sorted_lat)*0.70)]
    p100 = sorted_lat[-1]
    
    print(f"[{model_name}] Mean: {statistics.mean(latencies):.2f}ms")
    print(f"[{model_name}] P50: {p50:.2f}ms | P70: {p70:.2f}ms | P100: {p100:.2f}ms")

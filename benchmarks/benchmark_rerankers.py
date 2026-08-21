import time
import statistics
from sentence_transformers import CrossEncoder

models = [
    "cross-encoder/ms-marco-TinyBERT-L-2-v2", # Extremely fast
    "BAAI/bge-reranker-v2-m3" # Accurate but might be slower
]

query = "What is the capital of France?"
documents = [
    "Paris is the capital of France.",
    "London is the capital of the UK.",
    "Berlin is the capital of Germany.",
    "Madrid is the capital of Spain.",
    "Rome is the capital of Italy."
]

print("--- Reranker Benchmark ---")
for model_name in models:
    print(f"\nLoading {model_name}...")
    start_load = time.time()
    try:
        model = CrossEncoder(model_name, max_length=512)
        load_time = time.time() - start_load
        print(f"Loaded in {load_time:.2f}s")
        
        # Warmup
        model.predict([(query, documents[0])])
        
        latencies = []
        # Score 5 documents per query, over 50 queries
        for _ in range(50):
            start = time.time()
            pairs = [[query, doc] for doc in documents]
            scores = model.predict(pairs)
            latencies.append((time.time() - start) * 1000)
            
        p50 = sorted(latencies)[int(len(latencies)*0.50)]
        p100 = max(latencies)
        
        print(f"[{model_name}] Mean: {statistics.mean(latencies):.2f}ms")
        print(f"[{model_name}] P50: {p50:.2f}ms | P100: {p100:.2f}ms")
        print(f"[{model_name}] Top score: {max(scores)}")
    except Exception as e:
        print(f"Error loading {model_name}: {e}")

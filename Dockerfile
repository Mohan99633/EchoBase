# ==============================================================================
# EchoBase Production Dockerfile (Universal: Local Docker & Hugging Face Spaces)
# ==============================================================================

# Build Stage
FROM python:3.11-slim as builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Final Runtime Stage
FROM python:3.11-slim as runtime

# Create non-root user (UID 1000 for Hugging Face Spaces compatibility)
RUN useradd -m -u 1000 user

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder
COPY --from=builder /root/.local /home/user/.local
ENV PATH=/home/user/.local/bin:$PATH
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV HF_HOME=/home/user/.cache/huggingface

# Cloud default environment variables
ENV MODE=CLOUD
ENV RUNTIME_MODE=CLOUD
ENV HOST=0.0.0.0
ENV PORT=7860
ENV OMP_NUM_THREADS=1
ENV MKL_NUM_THREADS=1
ENV OPENBLAS_NUM_THREADS=1
ENV TORCH_NUM_THREADS=1
ENV MALLOC_TRIM_THRESHOLD_=100000

# Copy project source code
COPY app/ ./app/
COPY static/ ./static/
COPY scripts/ ./scripts/
COPY pyproject.toml .env.example README.md LICENSE ./

# Ensure appropriate directory permissions
RUN mkdir -p data models .cache /home/user/.cache && chown -R user:user /app /home/user

USER user

# Pre-bake embedding model weights into Docker image so runtime retrieval requires zero network downloads
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

EXPOSE 7860
EXPOSE 8000

HEALTHCHECK --interval=20s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -f http://localhost:${PORT:-7860}/health || curl -f http://localhost:${PORT:-7860}/api/v1/health || exit 1

CMD ["sh", "-c", "uvicorn app.api.main:app --host 0.0.0.0 --port ${PORT:-7860}"]

"""EchoBase Official Qwen3-4B Model Weight & Runtime Manager."""

import logging
import os
import platform
from pathlib import Path
from typing import Any, Dict, Optional
from app.core.config import get_settings

logger = logging.getLogger(__name__)


class ModelNotFoundError(FileNotFoundError):
    """Raised when the expected Qwen3-4B GGUF model weights are not present locally."""
    pass


class ModelManager:
    """Manages downloading, caching, hardware detection, and lifecycle for Qwen3-4B GGUF models."""

    _instance = None
    _loaded_model = None
    _loaded_model_path = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(ModelManager, cls).__new__(cls)
        return cls._instance

    @classmethod
    def get_instance(cls) -> "ModelManager":
        """Singleton accessor for ModelManager."""
        return cls()

    def __init__(self):
        self.settings = get_settings()

    def detect_hardware(self) -> Dict[str, Any]:
        """Detect underlying host hardware, OS, CPU, and GPU/VRAM acceleration."""
        info = {
            "os": platform.system(),
            "os_release": platform.release(),
            "architecture": platform.machine(),
            "cpu_threads": os.cpu_count() or self.settings.NUM_THREADS,
            "cuda_available": False,
            "gpu_name": None,
            "gpu_count": 0,
            "vram_gb": 0.0,
            "metal_available": False,
        }

        # Apple Silicon Metal detection
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            info["metal_available"] = True

        # NVIDIA CUDA detection
        try:
            import torch
            if torch.cuda.is_available():
                info["cuda_available"] = True
                info["gpu_count"] = torch.cuda.device_count()
                info["gpu_name"] = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                info["vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
        except Exception:
            pass

        return info

    def get_model_path(
        self,
        repo_id: Optional[str] = None,
        filename: Optional[str] = None,
        auto_download: bool = False,
    ) -> Optional[Path]:
        """Check for local cached GGUF model path, optionally downloading if requested."""
        target_repo = repo_id or self.settings.LLM_REPO_ID
        target_file = filename or self.settings.LLM_FILENAME

        # 1. Check if model exists locally in models/
        local_direct = self.settings.MODELS_DIR / target_file
        if local_direct.exists():
            return local_direct

        if not auto_download:
            return None

        # 2. Download from Hugging Face Hub if explicitly requested
        try:
            from huggingface_hub import hf_hub_download

            logger.info(f"Downloading official GGUF model '{target_file}' from '{target_repo}'...")
            downloaded = hf_hub_download(
                repo_id=target_repo,
                filename=target_file,
                local_dir=str(self.settings.MODELS_DIR),
            )
            return Path(downloaded)
        except Exception as e:
            logger.warning(
                f"Could not download model '{target_file}' from Hugging Face: {e}. "
                f"Run: python scripts/download_llm.py"
            )
            return None

    def get_model(self):
        """Get or load the default local LLM instance if available."""
        path = self.get_model_path()
        if not path or not path.exists():
            return None
        try:
            return self.load_llama_instance(path)
        except Exception as e:
            logger.warning(f"Could not load local LLM: {e}")
            return None

    def load_llama_instance(
        self,
        model_path: Path,
        n_ctx: int = 2048,
        n_gpu_layers: int = -1,
    ):
        """Instantiate or reuse warmed llama-cpp-python engine dynamically."""
        if not model_path.exists():
            raise ModelNotFoundError(
                f"Qwen3-4B model not found at {model_path}.\n"
                f"Run: python scripts/download_llm.py"
            )

        if getattr(ModelManager, "_load_failed", False):
            return None

        if ModelManager._loaded_model is not None and ModelManager._loaded_model_path == model_path:
            return ModelManager._loaded_model

        try:
            import importlib
            llama_mod = importlib.import_module("llama_cpp")
            llama_cls = getattr(llama_mod, "Llama")

            hardware = self.detect_hardware()
            gpu_layers = n_gpu_layers if hardware.get("cuda_available") or hardware.get("metal_available") else 0

            logger.info(
                f"Loading official Qwen3-4B from {model_path.name} "
                f"(n_ctx={n_ctx}, n_gpu_layers={gpu_layers}, threads={self.settings.NUM_THREADS})..."
            )

            llm = llama_cls(
                model_path=str(model_path),
                n_ctx=n_ctx,
                n_gpu_layers=gpu_layers,
                n_threads=self.settings.NUM_THREADS,
                verbose=False,
            )
            logger.info(f"Successfully loaded and warmed official Qwen3-4B from {model_path.name}")
            ModelManager._loaded_model = llm
            ModelManager._loaded_model_path = model_path
            return llm

        except Exception as e:
            logger.warning(
                f"Failed to load llama_cpp Llama instance with GPU layers ({n_gpu_layers}): {e}. "
                f"Attempting CPU fallback..."
            )
            try:
                import importlib
                llama_mod = importlib.import_module("llama_cpp")
                llama_cls = getattr(llama_mod, "Llama")
                llm = llama_cls(
                    model_path=str(model_path),
                    n_ctx=n_ctx,
                    n_gpu_layers=0,
                    n_threads=self.settings.NUM_THREADS,
                    verbose=False,
                )
                ModelManager._loaded_model = llm
                ModelManager._loaded_model_path = model_path
                return llm
            except Exception as ex_cpu:
                logger.error(f"CPU fallback also failed for {model_path}: {ex_cpu}")
                ModelManager._load_failed = True
                return None

    def is_model_ready(self) -> bool:
        """Check if official Qwen3-4B model file is present and valid."""
        model_path = self.settings.LLM_MODEL_PATH
        return model_path.exists() and model_path.stat().st_size > 0

    def get_model_info(self) -> Dict[str, Any]:
        """Return metadata regarding the configured LLM."""
        model_path = self.settings.LLM_MODEL_PATH
        exists = model_path.exists()
        size_bytes = model_path.stat().st_size if exists else 0
        return {
            "model_name": "Qwen3-4B-Q4_K_M",
            "repo_id": self.settings.LLM_REPO_ID,
            "filename": self.settings.LLM_FILENAME,
            "provider": self.settings.LLM_PROVIDER,
            "path": str(model_path.name),
            "exists": exists,
            "size_bytes": size_bytes,
            "is_warmed": ModelManager._loaded_model is not None,
            "context_window": self.settings.LLM_CONTEXT_WINDOW,
            "max_output_tokens": self.settings.LLM_MAX_OUTPUT_TOKENS,
        }

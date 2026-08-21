"""EchoBase Official Qwen3-4B GGUF Model Downloader & Verifier.

Downloads and validates the official Qwen3-4B-Q4_K_M.gguf model from Hugging Face Hub (Qwen/Qwen3-4B-GGUF).
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from app.core.config import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("download_llm")


def format_size(num_bytes: int) -> str:
    """Format bytes into human-readable MB / GB representation."""
    if num_bytes >= 1024 ** 3:
        return f"{num_bytes / (1024 ** 3):.2f} GB"
    elif num_bytes >= 1024 ** 2:
        return f"{num_bytes / (1024 ** 2):.2f} MB"
    elif num_bytes >= 1024:
        return f"{num_bytes / 1024:.2f} KB"
    return f"{num_bytes} bytes"


def verify_model_file(model_path: Path, min_size_mb: int = 500) -> bool:
    """Verify that model file exists and has reasonable non-empty GGUF size."""
    if not model_path.exists():
        return False
    size = model_path.stat().st_size
    min_bytes = min_size_mb * 1024 * 1024
    if size < min_bytes:
        logger.warning(
            f"Model file '{model_path.name}' size ({format_size(size)}) is below expected minimum ({min_size_mb} MB)."
        )
        return False
    return True


def download_qwen_model(
    repo_id: str = "Qwen/Qwen3-4B-GGUF",
    filename: str = "Qwen3-4B-Q4_K_M.gguf",
    destination_dir: Path = None,
    force_download: bool = False,
    verify_only: bool = False,
) -> bool:
    """Download and verify official Qwen3-4B GGUF model."""
    settings = get_settings()
    dest_dir = destination_dir or settings.MODELS_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    target_path = dest_dir / filename

    print("\n=======================================================")
    print("  EchoBase Official Qwen3-4B GGUF Model Downloader")
    print("=======================================================")
    print(f"  Target Repository : {repo_id}")
    print(f"  Target Filename   : {filename}")
    print(f"  Destination Path  : {target_path}")
    print("=======================================================\n")

    # 1. Check if model already exists and is valid
    if target_path.exists() and not force_download:
        file_size = target_path.stat().st_size
        logger.info(f"Model file already exists: {target_path} ({format_size(file_size)})")
        if verify_model_file(target_path):
            print("\n[SUCCESS] Model verified and ready for EchoBase local inference!")
            print(f"  Path: {target_path}")
            print(f"  Size: {format_size(file_size)}\n")
            return True
        else:
            logger.warning("Existing file appears corrupted or incomplete. Proceeding to redownload...")

    if verify_only:
        print("\n[FAIL] Model not found or invalid during verify-only check.")
        return False

    # 2. Download from Hugging Face Hub
    try:
        from huggingface_hub import hf_hub_download

        logger.info(f"Initiating download from Hugging Face Hub: {repo_id}/{filename}...")
        logger.info("This is a one-time download (~2.5 GB). Please wait...")

        downloaded_file = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(dest_dir),
            local_dir_use_symlinks=False,
            force_download=force_download,
        )

        final_path = Path(downloaded_file)
        if final_path.exists():
            final_size = final_path.stat().st_size
            print("\n=======================================================")
            print("  [SUCCESS] Qwen3-4B GGUF Model Downloaded Successfully!")
            print(f"  Model Path : {final_path}")
            print(f"  Model Size : {format_size(final_size)}")
            print("=======================================================\n")
            return True
        else:
            print("\n[ERROR] Download completed but target file was not found at expected location.")
            return False

    except Exception as e:
        logger.error(f"Failed to download model '{filename}' from '{repo_id}': {e}")
        print("\n=======================================================")
        print(f"  [ERROR] Model Download Failed: {e}")
        print("  Troubleshooting:")
        print("  1. Verify your internet connection.")
        print(f"  2. Manually download {filename} from https://huggingface.co/{repo_id}")
        print(f"  3. Place it in: {dest_dir.resolve()}/{filename}")
        print("=======================================================\n")
        return False


def main():
    parser = argparse.ArgumentParser(description="Download official Qwen3-4B GGUF model for EchoBase")
    parser.add_argument("--repo-id", "-r", type=str, default="Qwen/Qwen3-4B-GGUF", help="Hugging Face repo ID")
    parser.add_argument("--filename", "-f", type=str, default="Qwen3-4B-Q4_K_M.gguf", help="GGUF filename")
    parser.add_argument("--destination", "-d", type=str, default=None, help="Local directory to store weights")
    parser.add_argument("--force", action="store_true", help="Force redownload even if file exists")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing model without downloading")
    args = parser.parse_args()

    dest = Path(args.destination) if args.destination else None
    success = download_qwen_model(
        repo_id=args.repo_id,
        filename=args.filename,
        destination_dir=dest,
        force_download=args.force,
        verify_only=args.verify_only,
    )
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()

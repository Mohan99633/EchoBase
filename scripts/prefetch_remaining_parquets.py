"""Concurrent multi-threaded pre-fetch for remaining MSMARCO-XI validation parquets."""

import os
import time
import requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

FILES_TO_PREFETCH = [
    ("sa", "validation/sanval.parquet"),
    ("kn", "validation/kanval.parquet"),
    ("ml", "validation/malval.parquet"),
    ("ur", "validation/urdval.parquet"),
]

raw_dir = Path("data/raw/msmarco_xi")
raw_dir.mkdir(parents=True, exist_ok=True)
hf_cache = Path(os.path.expanduser("~/.cache/huggingface/hub/datasets--ai4bharat--msmarco-xi/snapshots"))


def download_single_parquet(item):
    lang, rel_path = item
    dest = raw_dir / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and dest.stat().st_size > 10000000:
        print(f"[{lang}] Already downloaded: {dest} ({dest.stat().st_size / (1024*1024):.1f} MB)")
        return dest

    # Check HF Hub cache
    if hf_cache.exists():
        for snap in hf_cache.iterdir():
            cand = snap / rel_path.replace("/", os.sep)
            if cand.exists() and cand.stat().st_size > 10000000:
                print(f"[{lang}] Found in HF cache: {cand} ({cand.stat().st_size / (1024*1024):.1f} MB)")
                return cand

    url = f"https://huggingface.co/datasets/ai4bharat/MSMARCO-XI/resolve/main/{rel_path}"
    tmp_file = dest.with_suffix(".tmp")
    print(f"[{lang}] Starting direct stream download from {url}...")
    try:
        with requests.get(url, stream=True, timeout=180, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}) as r:
            r.raise_for_status()
            total_len = int(r.headers.get("content-length", 0))
            downloaded = 0
            t0 = time.time()
            with open(tmp_file, "wb") as f:
                for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_len > 0 and downloaded % (40 * 1024 * 1024) < len(chunk):
                            elapsed = time.time() - t0
                            speed = downloaded / max(elapsed, 0.001) / (1024 * 1024)
                            print(f"[{lang}] {downloaded / (1024*1024):.1f}/{total_len / (1024*1024):.1f} MB ({(downloaded/total_len)*100:.1f}%) | {speed:.1f} MB/s")
        tmp_file.replace(dest)
        print(f"[{lang}] Successfully downloaded {dest} ({dest.stat().st_size / (1024*1024):.1f} MB) in {time.time()-t0:.1f}s!")
        return dest
    except Exception as e:
        print(f"[{lang}] Download failed: {e}")
        return None


if __name__ == "__main__":
    print(f"Starting concurrent download for {len(FILES_TO_PREFETCH)} missing languages...")
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(download_single_parquet, FILES_TO_PREFETCH))
    print(f"All pre-fetches completed: {results}")

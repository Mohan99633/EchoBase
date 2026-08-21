"""EchoBase Chunk Storage and Persistence Engine."""

import json
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Union, Any
from app.core.schemas import DocumentChunk, DocumentMetadata


class ChunkStorage:
    """Handles serialization, deserialization, and dataset metrics for ingested chunks."""

    @staticmethod
    def save_chunks_jsonl(
        chunks: List[DocumentChunk], filepath: Union[str, Path]
    ) -> int:
        """Serialize a list of DocumentChunk objects to a JSONL file."""
        target_path = Path(filepath)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        with open(target_path, "w", encoding="utf-8") as f:
            for chunk in chunks:
                record = chunk.model_dump()
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        return len(chunks)

    @staticmethod
    def load_chunks_jsonl(
        filepath: Union[str, Path], limit: Optional[int] = None
    ) -> Iterator[DocumentChunk]:
        """Stream DocumentChunk objects from a JSONL file without loading the whole file into RAM."""
        target_path = Path(filepath)
        if not target_path.exists():
            raise FileNotFoundError(f"Chunk file not found at: {target_path}")

        count = 0
        with open(target_path, "r", encoding="utf-8") as f:
            for line in f:
                if limit is not None and count >= limit:
                    break
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                yield DocumentChunk(**data)
                count += 1

    @staticmethod
    def load_all_chunks(
        filepath: Union[str, Path], limit: Optional[int] = None
    ) -> List[DocumentChunk]:
        """Load all chunks into a list."""
        return list(ChunkStorage.load_chunks_jsonl(filepath, limit=limit))

    load_chunks_from_jsonl = load_all_chunks

    @staticmethod
    def get_dataset_stats(filepath: Union[str, Path]) -> Dict[str, Any]:
        """Compute statistical summary of an indexed chunk file."""
        target_path = Path(filepath)
        if not target_path.exists():
            return {"error": "File not found", "path": str(target_path)}

        total_chunks = 0
        unique_docs = set()
        languages: Dict[str, int] = {}
        token_counts: List[int] = []

        for chunk in ChunkStorage.load_chunks_jsonl(target_path):
            total_chunks += 1
            unique_docs.add(chunk.metadata.doc_id)
            lang = chunk.metadata.language
            languages[lang] = languages.get(lang, 0) + 1
            if chunk.token_count:
                token_counts.append(chunk.token_count)

        avg_tokens = sum(token_counts) / len(token_counts) if token_counts else 0.0
        min_tokens = min(token_counts) if token_counts else 0
        max_tokens = max(token_counts) if token_counts else 0

        return {
            "file_path": str(target_path),
            "total_chunks": total_chunks,
            "unique_documents": len(unique_docs),
            "languages": languages,
            "avg_tokens_per_chunk": round(avg_tokens, 2),
            "min_tokens": min_tokens,
            "max_tokens": max_tokens,
        }

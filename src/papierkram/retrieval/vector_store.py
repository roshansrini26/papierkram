from pathlib import Path
from typing import Protocol

import chromadb

from papierkram.retrieval.models import Chunk


class VectorStore(Protocol):
    def all_chunks(self) -> list[Chunk]: ...

    def search(
        self, query_vector: list[float], n: int, allowed_sources: set[str] | None = None
    ) -> list[str]: ...


class ChromaVectorStore:
    def __init__(self, path: Path, collection_name: str):
        client = chromadb.PersistentClient(path=str(path))
        self._collection = client.get_or_create_collection(
            name=collection_name,
            configuration={"hnsw": {"space": "cosine"}},
        )

    def all_chunks(self) -> list[Chunk]:
        items = self._collection.get(include=["documents", "metadatas"])
        return [
            Chunk(
                id=chunk_id,
                text=text,
                source=(meta or {}).get("source", "unknown"),
                chunk_index=(meta or {}).get("chunk_index", "unknown"),
            )
            for chunk_id, text, meta in zip(items["ids"], items["documents"], items["metadatas"], strict=True)
        ]

    def search(self, query_vector: list[float], n: int, allowed_sources: set[str] | None = None) -> list[str]:
        """IDs of the n chunks nearest to the query vector. With allowed_sources, Chroma filters first."""
        if self._collection.count() == 0:
            return []
        where = {"source": {"$in": sorted(allowed_sources)}} if allowed_sources else None
        result = self._collection.query(query_embeddings=[query_vector], n_results=n, where=where)
        return result["ids"][0]

    def add(self, chunks: list[Chunk], vectors: list[list[float]], page_metadata: dict[str, str]) -> None:
        """Store chunks with their vectors. page_metadata (url, topic) is copied onto every chunk."""
        self._collection.add(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=vectors,
            metadatas=[{"source": c.source, "chunk_index": c.chunk_index, **page_metadata} for c in chunks],
        )

    def delete_source(self, source: str) -> None:
        """Remove every chunk of one page."""
        self._collection.delete(where={"source": source})

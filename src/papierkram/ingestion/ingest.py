"""Build the knowledge base: parsed pages -> chunks -> embeddings -> Chroma.

A page is re-indexed only when its text changed: the hash of each page's text is kept in
data/manifest.json. Pages removed from sources.yaml are removed from the index.

run after fetch and parse.
"""

import json
from pathlib import Path

from langchain_core.embeddings import Embeddings

from papierkram.config import get_settings
from papierkram.ingestion.chunking import chunk_markdown
from papierkram.ingestion.fetch import SOURCES_FILE, Source, load_sources
from papierkram.ingestion.hashing import hash_text
from papierkram.llm import get_embeddings
from papierkram.retrieval.models import Chunk
from papierkram.retrieval.vector_store import ChromaVectorStore


def load_manifest(path: Path) -> dict[str, str]:
    """Source name -> hash of the text that was last indexed. Empty on the first run."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(manifest: dict[str, str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def build_chunks(source: Source, markdown: str, max_chars: int, overlap: int) -> list[Chunk]:
    """Cut one page into chunks with stable ids: <source name>-<position>."""
    texts = chunk_markdown(markdown, max_chars, overlap)
    return [
        Chunk(id=f"{source.name}-{i}", text=text, source=source.name, chunk_index=i)
        for i, text in enumerate(texts)
    ]


def ingest_all(
    sources: list[Source],
    parsed_dir: Path,
    store: ChromaVectorStore,
    embeddings: Embeddings,
    manifest_path: Path,
    max_chars: int = 800,
    overlap: int = 2,
) -> list[str]:
    """Index new and changed pages and drop removed ones. Returns the names of the pages indexed."""
    manifest = load_manifest(manifest_path)

    # A page that is no longer in sources.yaml must not keep answering questions.
    current_names = {s.name for s in sources}
    for name in sorted(set(manifest) - current_names):
        store.delete_source(name)
        del manifest[name]
        print(f"removed  {name}")

    indexed: list[str] = []
    for source in sources:
        md_file = parsed_dir / f"{source.name}.md"
        if not md_file.exists():
            print(f"SKIP     {source.name}: no parsed file, run fetch and parse first")
            continue

        markdown = md_file.read_text(encoding="utf-8")
        text_hash = hash_text(markdown)
        if manifest.get(source.name) == text_hash:
            print(f"same     {source.name}")
            continue

        chunks = build_chunks(source, markdown, max_chars, overlap)
        vectors = embeddings.embed_documents([c.text for c in chunks])
        # Delete first, then add: a page that shrank from 10 chunks to 8 must not keep old chunks 8 and 9.
        store.delete_source(source.name)
        store.add(chunks, vectors, {"url": str(source.url), "topic": source.topic})
        manifest[source.name] = text_hash
        indexed.append(source.name)
        print(f"indexed  {source.name}: {len(chunks)} chunks")

    save_manifest(manifest, manifest_path)
    return indexed


def main() -> None:
    settings = get_settings()
    store = ChromaVectorStore(settings.chroma_dir, settings.collection_name)
    indexed = ingest_all(
        sources=load_sources(SOURCES_FILE),
        parsed_dir=settings.data_dir / "parsed",
        store=store,
        embeddings=get_embeddings(settings),
        manifest_path=settings.data_dir / "manifest.json",
        max_chars=settings.chunk_max_chars,
        overlap=settings.chunk_overlap_sentences,
    )
    print(f"Indexed {len(indexed)} pages. The knowledge base now holds {len(store.all_chunks())} chunks.")


if __name__ == "__main__":
    main()

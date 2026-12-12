"""ChromaVectorStore against a real Chroma database in a temporary folder."""

from papierkram.retrieval.models import Chunk
from papierkram.retrieval.vector_store import ChromaVectorStore


def test_search_filters_by_source_inside_chroma(tmp_path):
    store = ChromaVectorStore(tmp_path / "chroma", "test_kb")
    rb = Chunk(id="rb-0", text="Rundfunkbeitrag", source="rundfunkbeitrag", chunk_index=0)
    tk = Chunk(id="tk-0", text="Krankenversicherung", source="tk", chunk_index=0)
    store.add([rb], [[1.0, 0.0, 0.0]], {"url": "https://example.org/rb", "topic": "rundfunkbeitrag"})
    store.add([tk], [[0.0, 1.0, 0.0]], {"url": "https://example.org/tk", "topic": "tk"})

    # The query vector points at the Rundfunkbeitrag chunk, but only TK is allowed.
    assert store.search([1.0, 0.0, 0.0], n=5, allowed_sources={"tk"}) == ["tk-0"]
    assert store.search([1.0, 0.0, 0.0], n=5) == ["rb-0", "tk-0"]

"""Ingestion tests against a real Chroma database in a temporary folder, with fake embeddings."""

import json

import pytest

from papierkram.ingestion.fetch import Source
from papierkram.ingestion.ingest import build_chunks, ingest_all
from papierkram.retrieval.vector_store import ChromaVectorStore

PAGE = """# Rundfunkbeitrag

## Befreiung

Studierende mit BAföG können eine Befreiung beantragen. Der Antrag muss z. B. per Post gestellt werden.

## Zahlung

Der Beitrag wird vierteljährlich gezahlt. Die Zahlung per Lastschrift ist am einfachsten.
"""


class CountingEmbeddings:
    """Gives each text its own vector (cosine cannot compare all-zero vectors) and counts the calls."""

    def __init__(self):
        self.calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [[float(len(t)), 1.0, 0.5] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), 1.0, 0.5]


def make_source(name: str) -> Source:
    return Source(name=name, url=f"https://example.org/{name}", topic="test")


@pytest.fixture
def kb(tmp_path):
    """A parsed/ folder, an empty Chroma store, a manifest path and fake embeddings."""
    parsed_dir = tmp_path / "parsed"
    parsed_dir.mkdir()
    store = ChromaVectorStore(tmp_path / "chroma", "test_kb")
    return parsed_dir, store, tmp_path / "manifest.json", CountingEmbeddings()


def ingest(kb, sources, max_chars=800):
    parsed_dir, store, manifest_path, embeddings = kb
    return ingest_all(sources, parsed_dir, store, embeddings, manifest_path, max_chars=max_chars)


def test_chunk_ids_are_stable():
    chunks = build_chunks(make_source("rb"), PAGE, max_chars=800, overlap=2)
    assert [c.id for c in chunks] == [f"rb-{i}" for i in range(len(chunks))]


def test_new_page_is_indexed(kb):
    parsed_dir, store, manifest_path, _ = kb
    (parsed_dir / "rb.md").write_text(PAGE, encoding="utf-8")

    assert ingest(kb, [make_source("rb")]) == ["rb"]
    assert store.all_chunks()
    assert {c.source for c in store.all_chunks()} == {"rb"}
    assert "rb" in json.loads(manifest_path.read_text(encoding="utf-8"))


def test_unchanged_page_is_not_embedded_again(kb):
    parsed_dir, _, _, embeddings = kb
    (parsed_dir / "rb.md").write_text(PAGE, encoding="utf-8")

    ingest(kb, [make_source("rb")])
    assert ingest(kb, [make_source("rb")]) == []
    assert embeddings.calls == 1


def test_changed_page_leaves_no_old_chunks(kb):
    parsed_dir, store, _, _ = kb
    (parsed_dir / "rb.md").write_text(PAGE + PAGE.replace("#", "##"), encoding="utf-8")
    ingest(kb, [make_source("rb")], max_chars=80)
    before = len(store.all_chunks())

    (parsed_dir / "rb.md").write_text(PAGE, encoding="utf-8")
    ingest(kb, [make_source("rb")], max_chars=80)

    expected = len(build_chunks(make_source("rb"), PAGE, max_chars=80, overlap=2))
    assert len(store.all_chunks()) == expected < before


def test_removed_source_is_deleted_from_the_index(kb):
    parsed_dir, store, manifest_path, _ = kb
    for name in ("rb", "anmeldung"):
        (parsed_dir / f"{name}.md").write_text(PAGE, encoding="utf-8")
    ingest(kb, [make_source("rb"), make_source("anmeldung")])

    ingest(kb, [make_source("rb")])

    assert {c.source for c in store.all_chunks()} == {"rb"}
    assert list(json.loads(manifest_path.read_text(encoding="utf-8"))) == ["rb"]

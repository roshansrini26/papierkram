"""API tests. The real startup (lifespan) connects to Chroma and Ollama, so we
build the app state ourselves with fakes and skip the lifespan."""

import pytest
from fastapi.testclient import TestClient

from papierkram.api.main import app
from papierkram.retrieval.hybrid import HybridRetriever
from tests.conftest import FakeEmbeddings, FakeLLM, FakeVectorStore


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM(answer="You must register within two weeks (Anmeldung).")


@pytest.fixture
def client(sample_chunks, fake_llm):
    store = FakeVectorStore(sample_chunks, dense_ranking=["anm-0"])
    app.state.retriever = HybridRetriever(store, FakeEmbeddings())
    app.state.llm = fake_llm
    # Not using `with TestClient(app)`: that would run the lifespan and connect to real services.
    return TestClient(app)


def test_health_reports_index_size(client, sample_chunks):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "indexed_chunks": len(sample_chunks)}


def test_chat_returns_answer_and_sources(client):
    response = client.post("/chat", json={"question": "Wann muss ich mich anmelden?"})
    assert response.status_code == 200
    body = response.json()
    assert "two weeks" in body["answer"]
    assert any(s["source"] == "anmeldung" for s in body["sources"])


def test_chat_puts_question_and_sources_in_prompt(client, fake_llm):
    client.post("/chat", json={"question": "Wann muss ich mich anmelden?"})
    assert "Wann muss ich mich anmelden?" in fake_llm.last_prompt
    assert "[source: anmeldung, chunk 0]" in fake_llm.last_prompt


def test_chat_can_be_scoped_to_sources(client):
    response = client.post("/chat", json={"question": "Studierende", "sources": ["tk"]})
    assert {s["source"] for s in response.json()["sources"]} == {"tk"}


def test_empty_question_is_rejected(client):
    assert client.post("/chat", json={"question": ""}).status_code == 422

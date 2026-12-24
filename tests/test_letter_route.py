"""Tests for POST /letter: the whole path from an uploaded PDF to the fields, with a fake model."""

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from langchain_core.exceptions import OutputParserException

from papierkram.api import main
from tests.test_extract import LETTER, FakeExtractor

PDF = {"Content-Type": "application/pdf"}


def letter_pdf(text: str = LETTER) -> bytes:
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), text)
    return document.tobytes()


@pytest.fixture
def fake_llm() -> FakeExtractor:
    return FakeExtractor(action_deadline="15.01.2027", amount="1.255,08 Euro")


@pytest.fixture
def client(fake_llm) -> TestClient:
    main.app.state.llm = fake_llm
    return TestClient(main.app)


def test_a_pdf_letter_comes_back_as_fields(client):
    response = client.post("/letter", content=letter_pdf(), headers=PDF)
    assert response.status_code == 200
    body = response.json()
    assert body["action_deadline"] == "2027-01-15"
    assert body["amount"] == "1255.08"
    assert body["references"] == {"Beitragsnummer": "123 456 789"}


def test_the_letter_is_redacted_before_the_model_sees_it(client, fake_llm):
    client.post("/letter", content=letter_pdf(), headers=PDF)
    assert "15.01.2027" in fake_llm.last_prompt
    assert "Mustermann" not in fake_llm.last_prompt


def test_a_file_over_the_limit_is_refused(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 100)
    assert client.post("/letter", content=letter_pdf(), headers=PDF).status_code == 413


def test_another_file_type_is_refused(client):
    response = client.post("/letter", content=b"hello", headers={"Content-Type": "text/plain"})
    assert response.status_code == 415


def test_a_damaged_file_gives_a_readable_error(client):
    response = client.post("/letter", content=b"not a pdf", headers=PDF)
    assert response.status_code == 422
    assert "damaged" in response.json()["detail"]


def test_a_letter_too_long_for_the_model_is_refused(client, fake_llm, monkeypatch):
    """Ollama would cut it off without telling us, and the deadline could be in the missing part."""
    monkeypatch.setattr(main, "MAX_LETTER_CHARS", 100)
    assert client.post("/letter", content=letter_pdf(), headers=PDF).status_code == 422
    assert fake_llm.last_prompt == ""


@pytest.mark.parametrize(
    ("error", "status"),
    [(httpx.ConnectError("refused"), 503), (OutputParserException("bad JSON"), 502)],
)
def test_a_model_problem_is_not_blamed_on_the_file(client, fake_llm, monkeypatch, error, status):
    def fail(prompt):
        raise error

    monkeypatch.setattr(fake_llm, "invoke", fail)
    assert client.post("/letter", content=letter_pdf(), headers=PDF).status_code == status

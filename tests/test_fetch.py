"""Fetcher tests. httpx.MockTransport answers instead of the internet, so no test makes a real request."""

import httpx
import pytest
from pydantic import ValidationError

from papierkram.ingestion.fetch import Source, fetch, fetch_all, load_sources, save_raw


def make_source(name: str = "page", url: str = "https://example.org/page") -> Source:
    return Source(name=name, url=url, topic="test")


def fake_client(status: int, body: bytes = b"<html>ok</html>") -> httpx.Client:
    """A client whose every request gets the same fake response."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, content=body)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_load_sources_reads_yaml(tmp_path):
    path = tmp_path / "sources.yaml"
    path.write_text(
        "- name: rb\n  url: https://example.org/rb\n  topic: rundfunkbeitrag\n",
        encoding="utf-8",
    )
    sources = load_sources(path)
    assert [s.name for s in sources] == ["rb"]
    assert str(sources[0].url) == "https://example.org/rb"


def test_load_sources_rejects_bad_url(tmp_path):
    path = tmp_path / "sources.yaml"
    path.write_text("- name: rb\n  url: not-a-url\n  topic: x\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_sources(path)


def test_load_sources_rejects_duplicate_names(tmp_path):
    path = tmp_path / "sources.yaml"
    entry = "- name: rb\n  url: https://example.org/rb\n  topic: x\n"
    path.write_text(entry + entry, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        load_sources(path)


def test_fetch_returns_page_body():
    with fake_client(200, b"Rundfunkbeitrag") as client:
        assert fetch(make_source(), client) == b"Rundfunkbeitrag"


def test_fetch_raises_on_404():
    with fake_client(404) as client, pytest.raises(httpx.HTTPStatusError):
        fetch(make_source(), client)


def test_save_raw_picks_the_extension(tmp_path):
    html = save_raw(make_source("page"), b"<html/>", tmp_path)
    pdf = save_raw(make_source("form", "https://example.org/form.pdf"), b"%PDF", tmp_path)
    assert html.name == "page.html"
    assert pdf.name == "form.pdf"
    assert html.read_bytes() == b"<html/>"


def test_fetch_all_skips_a_failing_page(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        status = 404 if request.url.path == "/broken" else 200
        return httpx.Response(status, content=b"ok")

    sources = [
        make_source("good", "https://example.org/good"),
        make_source("bad", "https://example.org/broken"),
    ]
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        saved = fetch_all(sources, client, tmp_path)
    assert [p.name for p in saved] == ["good.html"]

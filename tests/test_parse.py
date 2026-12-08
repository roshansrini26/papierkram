"""Parser tests on a small, made-up official page: no network, no real files."""

import pytest

from papierkram.ingestion.chunking import chunk_markdown
from papierkram.ingestion.parse import html_to_markdown, parse_all

SAMPLE_PAGE = """<html><head><title>Rundfunkbeitrag</title></head><body>
<nav><a href="/">Start</a> <a href="/formulare">Formulare</a></nav>
<div id="cookie-banner">Wir verwenden Cookies. Akzeptieren</div>
<main><article>
<h1>Rundfunkbeitrag für Studierende</h1>
<p>Wer in einer eigenen Wohnung lebt, muss den Rundfunkbeitrag zahlen.
Das gilt auch für Studierende in einer Wohngemeinschaft.</p>
<h2>Befreiung</h2>
<p>Studierende, die BAföG erhalten und nicht bei den Eltern wohnen, können eine Befreiung beantragen.
Der Antrag muss z. B. per Post gestellt werden.</p>
<h3>Nachweis</h3>
<p>Dem Antrag muss eine Kopie des BAföG-Bescheids beiliegen.</p>
<h2>Zahlung</h2>
<p>Der Rundfunkbeitrag wird in der Regel vierteljährlich gezahlt.
Die Zahlung per Lastschrift ist am einfachsten.</p>
</article></main>
<footer>Impressum Datenschutz Kontakt</footer>
</body></html>"""


def test_keeps_headings_and_text():
    markdown = html_to_markdown(SAMPLE_PAGE)
    assert "# Rundfunkbeitrag für Studierende" in markdown
    assert "## Befreiung" in markdown
    assert "BAföG erhalten" in markdown


def test_drops_navigation_cookie_banner_and_footer():
    markdown = html_to_markdown(SAMPLE_PAGE)
    assert "Formulare" not in markdown
    assert "Cookies" not in markdown
    assert "Impressum" not in markdown


def test_empty_page_raises():
    with pytest.raises(ValueError, match="no main content"):
        html_to_markdown("<html><body></body></html>")


def test_too_little_content_raises():
    """A page that yields one short paragraph is reported, not saved as if it were fine."""
    short_page = "<html><body><article><p>Im Zweifel rufen Sie uns einfach an.</p></article></body></html>"
    with pytest.raises(ValueError, match="characters of content"):
        html_to_markdown(short_page)


def test_output_feeds_the_chunker():
    """The whole point of keeping headings: every chunk knows its section."""
    chunks = chunk_markdown(html_to_markdown(SAMPLE_PAGE))
    assert any(c.startswith("Rundfunkbeitrag für Studierende > Befreiung\n") for c in chunks)


def test_parse_all_writes_markdown_and_skips_empty_pages(tmp_path):
    raw_dir, parsed_dir = tmp_path / "raw", tmp_path / "parsed"
    raw_dir.mkdir()
    (raw_dir / "good.html").write_text(SAMPLE_PAGE, encoding="utf-8")
    (raw_dir / "empty.html").write_text("<html><body></body></html>", encoding="utf-8")

    parsed = parse_all(raw_dir, parsed_dir)

    assert [p.name for p in parsed] == ["good.md"]
    assert "## Befreiung" in (parsed_dir / "good.md").read_text(encoding="utf-8")

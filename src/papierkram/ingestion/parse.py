"""Turn the raw pages in data/raw/ into clean markdown in data/parsed/.

trafilatura finds the main content of a page and drops navigation, cookie banners
and footers. Headings stay as markdown (#, ##, ###), so chunk_markdown can split on them.

Run with:  uv run python -m papierkram.ingestion.parse
"""

from pathlib import Path

import trafilatura

from papierkram.config import get_settings

MIN_CHARS = 500


def html_to_markdown(html: bytes | str) -> str:
    """Extract the main content of a page as markdown. Raises ValueError if nothing is found."""
    markdown = trafilatura.extract(
        html,
        output_format="markdown",
        include_tables=True,
        include_links=False,
        include_comments=False,
    )
    if not markdown or not markdown.strip():
        raise ValueError("no main content found")
    markdown = markdown.strip()
    if len(markdown) < MIN_CHARS:
        raise ValueError(f"only {len(markdown)} characters of content, probably not the real page")
    return markdown + "\n"


def parse_file(raw_file: Path, parsed_dir: Path) -> Path:
    """Parse one raw HTML file and write data/parsed/<name>.md. Returns the new file's path."""
    # Bytes, not text: trafilatura detects the page's encoding itself, so umlauts survive.
    html = raw_file.read_bytes()
    markdown = html_to_markdown(html)
    parsed_dir.mkdir(parents=True, exist_ok=True)
    out_file = parsed_dir / f"{raw_file.stem}.md"
    out_file.write_text(markdown, encoding="utf-8")
    return out_file


def parse_all(raw_dir: Path, parsed_dir: Path) -> list[Path]:
    """Parse every HTML file in raw_dir. A page with no content is reported and skipped."""
    parsed: list[Path] = []
    for raw_file in sorted(raw_dir.glob("*.html")):
        try:
            out_file = parse_file(raw_file, parsed_dir)
            parsed.append(out_file)
            print(f"ok    {raw_file.name} -> {out_file.name} ({out_file.stat().st_size:,} bytes)")
        except ValueError as error:
            print(f"Error parsing {raw_file.name}: {error}")
    for pdf_file in sorted(raw_dir.glob("*.pdf")):
        print(f"Skipping {pdf_file.name}: PDF parsing is added with the first PDF source")
    return parsed


def main() -> None:
    data_dir = get_settings().data_dir
    parsed = parse_all(data_dir / "raw", data_dir / "parsed")
    print(f"Parsed {len(parsed)} pages to {data_dir / 'parsed'}")


if __name__ == "__main__":
    main()

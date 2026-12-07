"""Download the official pages listed in sources.yaml and save them unchanged in data/raw/.

Each page keeps its source URL, so every answer can cite where it came from.

"""

from pathlib import Path

import httpx
import yaml
from pydantic import BaseModel, HttpUrl

from papierkram.config import get_settings

SOURCES_FILE = Path("sources.yaml")
USER_AGENT = "Papierkram/0.1 (student project, github.com/roshansrini26/papierkram)"
TIMEOUT_SECONDS = 20.0


class Source(BaseModel):
    """One official page from sources.yaml."""

    name: str  # unique short id, also used as the file name: "rundfunkbeitrag-studierende"
    url: HttpUrl  # Pydantic rejects anything that is not a valid http(s) URL
    topic: str  # groups pages by subject: "rundfunkbeitrag", "tk", "anmeldung"


def load_sources(path: Path) -> list[Source]:
    """Read sources.yaml and validate every entry before anything is downloaded."""
    entries = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    sources = [Source.model_validate(entry) for entry in entries]

    names = [s.name for s in sources]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"Duplicate source names in {path}: {duplicates}")
    return sources


def make_client() -> httpx.Client:
    """One shared client: a polite User-Agent, a timeout, and redirects followed."""
    return httpx.Client(
        headers={"User-Agent": USER_AGENT},
        timeout=TIMEOUT_SECONDS,
        follow_redirects=True,
    )


def fetch(source: Source, client: httpx.Client) -> bytes:
    """Download one page. A 4xx or 5xx answer raises instead of returning an error page."""
    response = client.get(str(source.url))
    response.raise_for_status()
    return response.content


def raw_path(source: Source, raw_dir: Path) -> Path:
    """data/raw/<name>.pdf for PDF links, data/raw/<name>.html for everything else."""
    suffix = ".pdf" if str(source.url).lower().endswith(".pdf") else ".html"
    return raw_dir / f"{source.name}{suffix}"


def save_raw(source: Source, content: bytes, raw_dir: Path) -> Path:
    """Write the bytes exactly as downloaded and return where they went."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_path(source, raw_dir)
    path.write_bytes(content)
    return path


def fetch_all(sources: list[Source], client: httpx.Client, raw_dir: Path) -> list[Path]:
    """Fetch every source. One failing page is reported and skipped, so it cannot stop the rest."""
    saved: list[Path] = []
    for source in sources:
        try:
            saved.append(save_raw(source, fetch(source, client), raw_dir))
            print(f"ok    {source.name}")
        except httpx.HTTPError as error:
            print(f"FAIL  {source.name}: {error}")
    return saved


def main() -> None:
    sources = load_sources(SOURCES_FILE)
    raw_dir = get_settings().data_dir / "raw"
    with make_client() as client:
        saved = fetch_all(sources, client, raw_dir)
    print(f"Saved {len(saved)} of {len(sources)} pages to {raw_dir}/")


if __name__ == "__main__":
    main()

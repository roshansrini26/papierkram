"""Letter reading tests. The letters are drawn in the test itself, so no real letter is ever needed.

Tests that run Tesseract are skipped on machines where it is not installed.
"""

import io
import shutil

import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from papierkram.letters import ocr
from papierkram.letters.ocr import read_letter, render_dpi

needs_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract is not installed")

# Plain ASCII on purpose: Pillow's built-in font draws umlauts badly, which would test the font, not our code.
LETTER_LINES = [
    "ARD ZDF Deutschlandradio Beitragsservice",
    "Bitte zahlen Sie 55,08 Euro bis zum 15.01.2027.",
]


def letter_png(lines: list[str]) -> bytes:
    """Draw a simple letter as a PNG, the way a clean scan would look."""
    image = Image.new("RGB", (1400, 100 + 80 * len(lines)), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=40)
    for i, line in enumerate(lines):
        draw.text((40, 40 + 80 * i), line, fill="black", font=font)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@needs_tesseract
def test_reads_amount_and_deadline_from_a_photo():
    text = read_letter(letter_png(LETTER_LINES), "brief.png")
    assert "55,08" in text
    assert "15.01.2027" in text


def test_pdf_with_a_text_layer_is_read_without_ocr(monkeypatch):
    document = pymupdf.open()
    document.new_page().insert_text(
        (72, 72), "Festsetzungsbescheid zum Rundfunkbeitrag, faellig am 15.01.2027"
    )
    pdf_bytes = document.tobytes()

    def no_ocr(image):
        raise AssertionError("OCR must not run on a PDF that already contains text")

    monkeypatch.setattr(ocr, "ocr_image", no_ocr)
    assert "15.01.2027" in read_letter(pdf_bytes, "bescheid.pdf")


@needs_tesseract
def test_scanned_pdf_is_read_with_ocr():
    document = pymupdf.open()
    page = document.new_page()
    page.insert_image(page.rect, stream=letter_png(LETTER_LINES))  # an image only, no text layer
    assert "55,08" in read_letter(document.tobytes(), "scan.pdf")


@pytest.mark.parametrize("filename", ["letter.pdf", "letter.png"])
def test_a_damaged_file_raises_value_error(filename):
    with pytest.raises(ValueError, match="damaged"):
        read_letter(b"not really a letter", filename)


def test_a_tiny_file_that_unpacks_to_a_huge_image_is_refused():
    """A "decompression bomb": under 100 KB as a file, 400 million pixels in memory."""
    buffer = io.BytesIO()
    Image.new("1", (20_000, 20_000)).save(buffer, format="PNG")
    assert len(buffer.getvalue()) < 100_000
    with pytest.raises(ValueError, match="too large"):
        read_letter(buffer.getvalue(), "bomb.png")


def test_a_pdf_with_too_many_pages_is_refused():
    document = pymupdf.open()
    for _ in range(ocr.MAX_PAGES + 1):
        document.new_page()
    with pytest.raises(ValueError, match="pages"):
        read_letter(document.tobytes(), "book.pdf")


def test_unsupported_file_type_raises():
    with pytest.raises(ValueError, match="unsupported file type"):
        read_letter(b"not a letter", "brief.docx")


@needs_tesseract
def test_blank_page_raises():
    with pytest.raises(ValueError, match="no text found"):
        read_letter(letter_png([]), "blank.png")


def test_render_dpi_keeps_a4_at_full_resolution():
    assert render_dpi(595) == 300


def test_render_dpi_shrinks_oversized_phone_scans():
    """A page 10x wider than A4 must not become a 10x wider image."""
    huge_page_width = 5950
    pixels_wide = huge_page_width / 72 * render_dpi(huge_page_width)
    assert 2400 < pixels_wide < 2600

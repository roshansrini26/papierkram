"""Turn an uploaded letter (photo or PDF) into text.

Letters hold names, addresses and insurance numbers, so nothing here writes to disk:
bytes come in, text goes out, and everything stays in memory.
"""

import io

import pymupdf
import pytesseract
from PIL import Image, ImageOps

IMAGE_TYPES = {".png", ".jpg", ".jpeg"}
OCR_LANGUAGE = "deu"  # Tesseract's German model: knows ä, ö, ü, ß and German words
OCR_DPI = 300  # PDF pages are rendered at this resolution before OCR; below ~200, small print gets misread
MIN_TEXT_PER_PAGE = 50  # a PDF page with less embedded text than this is treated as a scan
MAX_PAGES = 10  # OCR takes seconds per page, so a 500-page PDF would block the server
A4_WIDTH_POINTS = 595  # PDF sizes are in points (1/72 inch); an A4 page is 595 points wide


def open_image(data: bytes) -> Image.Image:
    """Open an uploaded image. Damaged files, and tiny files that unpack to huge images, are a ValueError."""
    try:
        image = Image.open(io.BytesIO(data))
        image.load()  # open() only reads the header; load() reads the pixels and finds a cut-off file
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError("the image is damaged or too large to open") from error
    return image


def ocr_image(image: Image.Image) -> str:
    """Read the text in one image with Tesseract."""
    image = ImageOps.exif_transpose(image)  # phone photos are often stored sideways, with a rotation tag
    image = image.convert("L")  # greyscale: colour only adds noise for OCR
    return pytesseract.image_to_string(image, lang=OCR_LANGUAGE)


def render_dpi(page_width_points: float) -> int:
    """The DPI that renders a page as wide as an A4 page at OCR_DPI (about 2,500 pixels).

    Phone scanning apps often save pages many times larger than A4. At a fixed 300 DPI such a
    page becomes a 90-megapixel image: slow, memory-hungry, and stopped by Pillow's size limit.
    """
    return round(OCR_DPI * min(1.0, A4_WIDTH_POINTS / page_width_points))  # PyMuPDF wants a whole number


def pdf_to_text(data: bytes) -> str:
    """Read every page of a PDF. A page with real embedded text is read directly; a scanned page is OCR'd."""
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except pymupdf.FileDataError as error:
        raise ValueError("the PDF is damaged") from error

    pages: list[str] = []
    with document:
        if len(document) > MAX_PAGES:
            raise ValueError(f"the PDF has {len(document)} pages, the limit is {MAX_PAGES}")
        for page in document:
            text = page.get_text()
            if len(text.strip()) < MIN_TEXT_PER_PAGE:
                pixmap = page.get_pixmap(dpi=render_dpi(page.rect.width))
                text = ocr_image(Image.open(io.BytesIO(pixmap.tobytes("png"))))
            pages.append(text.strip())
    return "\n\n".join(pages)


def read_letter(data: bytes, filename: str) -> str:
    """Return the text of an uploaded letter. Raises ValueError for unsupported files or empty results."""
    suffix = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix == ".pdf":
        text = pdf_to_text(data)
    elif suffix in IMAGE_TYPES:
        text = ocr_image(open_image(data))
    else:
        raise ValueError(f"unsupported file type {suffix or '(none)'}: upload a PDF, PNG or JPG")

    if not text.strip():
        raise ValueError("no text found: is the photo sharp and the whole letter visible?")
    return text.strip()

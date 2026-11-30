"""
The fixtures of the upload test set (evaluation/upload_cases.json, "fixtures"), made in memory from the CC0 notes file. Shared by
tests/test_uploads.py and evaluation/upload_eval.py. Nothing here is written to disk.

- notes_md: evaluation/fixtures/upload_sample_iceberg_notes.md as uploaded (iceberg_notes.md);
- notes_pdf: the same notes as a text PDF, one Markdown section per page, so every chunk's page is known;
- notes_txt: the notes as plain text;
- scanned_pdf: every page of notes_pdf rendered to an image, so the PDF has no text layer;
- encrypted_pdf: notes_pdf with a user password;
- too_big: a text file of 10 MB + 1 byte;
- wrong_type: a .docx name; not_utf8: Latin-1 bytes that are not valid UTF-8;
- over_cap: a text PDF long enough for more than 600 chunks.
"""

import sys
from pathlib import Path

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import settings  # noqa: E402
from src.core import uploads  # noqa: E402

NOTES_FILE = PROJECT_ROOT / "evaluation" / "fixtures" / "upload_sample_iceberg_notes.md"
CASES_FILE = PROJECT_ROOT / "evaluation" / "upload_cases.json"
SHA_FILE = PROJECT_ROOT / "evaluation" / "upload_cases.sha256"
_PAGE = pymupdf.Rect(50, 50, 545, 792)


def notes_md() -> bytes:
    return NOTES_FILE.read_bytes()


def notes_sections() -> list[tuple[str, str]]:
    return uploads.markdown_sections(notes_md().decode("utf-8"))


def _pdf(pages: list[str]) -> bytes:
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        if page.insert_textbox(_PAGE, text, fontsize=10, fontname="helv") < 0:
            raise ValueError("a fixture page does not fit")
    return document.tobytes()


def notes_pdf() -> bytes:
    """One section per page: page n holds the n-th Markdown section (heading line, then its text)."""
    return _pdf([f"{heading}\n\n{body}" for heading, body in notes_sections()])


def notes_txt() -> bytes:
    return "\n\n".join(f"{heading}\n\n{body}" for heading, body in notes_sections()).encode("utf-8")


def scanned_pdf() -> bytes:
    """Each page of notes_pdf as a picture only: what a scanned document looks like to PyMuPDF."""
    source = pymupdf.open(stream=notes_pdf(), filetype="pdf")
    scanned = pymupdf.open()
    for page in source:
        picture = page.get_pixmap(dpi=72)
        new = scanned.new_page(width=page.rect.width, height=page.rect.height)
        new.insert_image(new.rect, stream=picture.tobytes("jpeg"))       # compressed, so the file stays far under 10 MB
    return scanned.tobytes(deflate=True)


def encrypted_pdf() -> bytes:
    source = pymupdf.open(stream=notes_pdf(), filetype="pdf")
    return source.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="student", owner_pw="owner")


def too_big() -> bytes:
    return b"a" * (settings.UPLOAD_MAX_BYTES + 1)


def wrong_type() -> bytes:
    return b"PK\x03\x04 not a supported file"


def not_utf8() -> bytes:
    return "Café crème brûlée notes".encode("latin-1")


def over_cap() -> bytes:
    """About 3 chunks per page over 250 pages: well over the 600-chunk cap."""
    paragraph = " ".join(f"Sentence {i} about table formats and snapshots in a long reading pack." for i in range(1, 9))
    return _pdf([f"Page {n}\n\n" + "\n\n".join([paragraph] * 4) for n in range(1, 251)])


FIXTURES = {"notes_md": ("iceberg_notes.md", notes_md), "notes_pdf": ("iceberg_notes.pdf", notes_pdf),
            "notes_txt": ("iceberg_notes.txt", notes_txt), "scanned_pdf": ("scanned.pdf", scanned_pdf),
            "encrypted_pdf": ("locked.pdf", encrypted_pdf), "too_big": ("big.txt", too_big),
            "wrong_type": ("notes.docx", wrong_type), "not_utf8": ("latin.txt", not_utf8), "over_cap": ("long.pdf", over_cap)}


def fixture(key: str) -> tuple[str, bytes]:
    """(file name, bytes) of one fixture; the name is the one recorded in the case file."""
    name, make = FIXTURES[key]
    return name, make()


def recorded_hashes() -> dict[str, str]:
    """{file name: SHA-256} from evaluation/upload_cases.sha256, written before the upload code."""
    out = {}
    for line in SHA_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            out[name.lstrip("*").strip()] = digest
    return out

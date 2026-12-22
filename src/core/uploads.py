"""
Session-only uploads (feature C, approved by the supervisor on 2026-11-30; design: docs/feature_design_2026-11-28.md, section C).

A student's PDF, TXT or MD file becomes a small search index for this browser session only:
1. EXTRACTION with the knowledge base's tools: PyMuPDF (notebook 01's tool) opens a PDF from the bytes in memory, so no temporary
   file is made; TXT and MD files are read as UTF-8.
2. CHUNKING with the knowledge base's sizes: Markdown is split by its headings first (notebook 02's shape); each piece, PDF page or
   text file is then cut at CHUNK_SIZE characters with CHUNK_OVERLAP overlap, preferring the same split points as notebook 02
   (TEXT_SPLIT_SEPARATORS: paragraph, sentence, line, word). split_text is a plain-Python copy of that splitter, so LangChain stays
   out of the app (Report TODO 27). A PDF chunk never crosses a page, so every chunk knows its page.
3. EMBEDDING with the same bge-small model (the pipeline's loaded model, passed in as encode) into a SEPARATE faiss.IndexFlatIP.

Nothing is written to disk and nothing is added to data/ or the frozen index: the UploadIndex lives in st.session_state and is gone
after New chat, after the file is removed, or after an app restart. SessionRetriever searches the course index and the uploads with
one query vector and keeps the best TOP_K of both (same model and cosine, so the scores are comparable). UI-free: files are attached in
the chat box (src/app/attachments.py). Uploads are excluded from notebook 04 and 05 scoring; the runners never import this module.
"""

import re
import time
from collections import ChainMap
from collections.abc import Callable
from dataclasses import dataclass

import faiss
import pymupdf
import numpy as np

from config import settings
from src.core.retriever import RetrievedChunk, Retriever
from src.core.spelling import WORD

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


class UploadError(Exception):
    """A file that cannot be used. The message is written for the student and is shown as it is."""


@dataclass
class UploadedFile:
    """One indexed file of the session, as the sidebar lists it."""
    number: int                    # the n in its chunk IDs Un-dddd
    name: str
    kind: str                      # "pdf", "txt" or "md"
    size_bytes: int
    chunk_ids: list[str]
    pages: int | None              # PDFs only
    seconds: float                 # extraction + chunking + embedding time
    note: str | None = None        # set when the file was indexed only up to the chunk cap
    outline: list[list] | None = None    # a PDF's bookmarks [level, title, page] (study plan from a file); IDs and sections unchanged
    headings: list[str] | None = None    # a Markdown file's headings, also those with no text under them (brief check only)


# ---------------------------------------------------------------- chunking (the knowledge base's sizes and split points)

def split_text(text: str, size: int | None = None, overlap: int | None = None,
               separators: list[str] | None = None) -> list[str]:
    """Cut text into pieces of at most size characters with overlap characters shared by neighbours, cutting at the first
    separator that occurs (a paragraph, then a sentence, a line, a word), as notebook 02's splitter does (keep_separator="end")."""
    size = size or settings.CHUNK_SIZE
    overlap = settings.CHUNK_OVERLAP if overlap is None else overlap
    pieces = _split(text, list(separators or settings.TEXT_SPLIT_SEPARATORS), size, overlap)
    return [p.strip() for p in pieces if p.strip()]


def _split(text: str, separators: list[str], size: int, overlap: int) -> list[str]:
    separator, rest = separators[-1], []
    for i, candidate in enumerate(separators):
        if candidate == "" or candidate in text:
            separator, rest = candidate, separators[i + 1:]
            break
    if separator == "":
        parts = list(text)
    else:
        raw = text.split(separator)
        parts = [p + separator for p in raw[:-1]] + ([raw[-1]] if raw[-1] else [])
    chunks, fitting = [], []
    for part in parts:
        if len(part) <= size:
            fitting.append(part)
            continue
        if fitting:
            chunks.extend(_merge(fitting, size, overlap))
            fitting = []
        chunks.extend(_split(part, rest, size, overlap) if rest else [part])
    if fitting:
        chunks.extend(_merge(fitting, size, overlap))
    return chunks


def _merge(parts: list[str], size: int, overlap: int) -> list[str]:
    """Join small parts into chunks of at most size characters; each new chunk starts with up to overlap characters of the last."""
    chunks, current, length = [], [], 0
    for part in parts:
        if current and length + len(part) > size:
            chunks.append("".join(current))
            while current and (length > overlap or length + len(part) > size):
                length -= len(current[0])
                current.pop(0)
        current.append(part)
        length += len(part)
    if current:
        chunks.append("".join(current))
    return chunks


def _all_sections(text: str) -> list[tuple[str, str]]:
    """(heading, body) pairs, split at Markdown headings outside code fences; text before the first heading has the heading "".
    A heading with nothing under it is included, with an empty body."""
    sections, heading, lines, in_fence = [], "", [], False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else _HEADING.match(line)
        if match:
            sections.append((heading, "\n".join(lines)))
            heading, lines = match.group(2).strip(), []
        else:
            lines.append(line)
    sections.append((heading, "\n".join(lines)))
    return [(h, body.strip()) for h, body in sections]


def markdown_sections(text: str) -> list[tuple[str, str]]:
    """The sections that have text under their heading: what is chunked and indexed."""
    return [(h, body) for h, body in _all_sections(text) if body]


def markdown_headings(text: str) -> list[str]:
    """Every heading in file order, also one with no text under it (which is in no chunk). Used only by the assignment-brief check
    (src/core/file_quiz.py file_signals); chunking ignores it."""
    return [h for h, _ in _all_sections(text) if h]


# ---------------------------------------------------------------- extraction

def file_kind(name: str) -> str:
    """The file's type from its name ("pdf", "txt" or "md"); anything else is rejected."""
    kind = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if kind not in settings.UPLOAD_TYPES:
        raise UploadError(settings.UPLOAD_MSG_TYPE.format(name=name))
    return kind


def pdf_pages(name: str, data: bytes) -> list[str]:
    """The text of every page, read from the bytes in memory. A password-protected PDF and a PDF without a usable text layer (less
    than UPLOAD_MIN_TEXT_CHARS in all, or more than half of the pages under UPLOAD_MIN_PAGE_CHARS) are rejected."""
    try:
        document = pymupdf.open(stream=data, filetype="pdf")
    except Exception as error:                      # not a PDF at all, or damaged
        raise UploadError(settings.UPLOAD_MSG_UNREADABLE.format(name=name)) from error
    with document:
        if document.needs_pass:
            raise UploadError(settings.UPLOAD_MSG_ENCRYPTED.format(name=name))
        pages = [page.get_text("text") for page in document]
    total = sum(len(p.strip()) for p in pages)
    thin = sum(len(p.strip()) < settings.UPLOAD_MIN_PAGE_CHARS for p in pages)
    if not pages or total < settings.UPLOAD_MIN_TEXT_CHARS or thin > len(pages) / 2:
        raise UploadError(settings.UPLOAD_MSG_SCANNED.format(name=name))
    return pages


def pdf_outline(data: bytes) -> list[list]:
    """A PDF's bookmarks as [level, title, first page] (PyMuPDF get_toc), or [] when it has none or they cannot be read. Used only
    to name the sub-topics of a study plan from the file (src/core/file_plan.py); chunking ignores it."""
    try:
        with pymupdf.open(stream=data, filetype="pdf") as document:
            return [[int(level), str(title), int(page)] for level, title, page, *_ in document.get_toc(simple=True)]
    except Exception:                               # damaged bookmarks never stop an upload
        return []


def extract(name: str, data: bytes) -> tuple[str, int | None, list[dict]]:
    """(kind, number of PDF pages or None, pieces): each piece has its section, page and text, plus the text embedded for it
    (settings.EMBED_TEXT_TEMPLATE with the heading, as notebook 03 embedded the course chunks)."""
    kind = file_kind(name)
    if len(data) > settings.UPLOAD_MAX_BYTES:
        raise UploadError(settings.UPLOAD_MSG_TOO_BIG.format(name=name, size=len(data) / (1024 * 1024)))
    pieces, pages = [], None
    if kind == "pdf":
        page_texts = pdf_pages(name, data)
        pages = len(page_texts)
        for number, page_text in enumerate(page_texts, 1):
            for text in split_text(page_text):
                pieces.append({"section": settings.UPLOAD_PAGE_SECTION.format(page=number), "page": number, "text": text,
                               "embed": text})
    else:
        try:
            text = data.decode("utf-8-sig")         # UTF-8, with or without a byte-order mark
        except UnicodeDecodeError as error:
            raise UploadError(settings.UPLOAD_MSG_NOT_UTF8.format(name=name)) from error
        sections = markdown_sections(text) if kind == "md" else [("", text)]
        for heading, body in sections:
            for part in split_text(body):
                pieces.append({"section": heading, "page": None, "text": part,
                               "embed": settings.EMBED_TEXT_TEMPLATE.format(section=heading, text=part) if heading else part})
        if kind == "txt":
            for n, piece in enumerate(pieces, 1):
                piece["section"] = settings.UPLOAD_TXT_SECTION.format(n=n)
    pieces = [p for p in pieces if len(p["text"]) >= settings.UPLOAD_MIN_CHUNK_CHARS]
    if not pieces:
        raise UploadError(settings.UPLOAD_MSG_EMPTY.format(name=name))
    return kind, pages, pieces


def _page_ranges(pages: list[int]) -> str:
    """[3, 4, 5, 9] -> "3-5, 9"."""
    out, start, last = [], None, None
    for p in sorted(set(pages)):
        if start is None:
            start = last = p
        elif p == last + 1:
            last = p
        else:
            out.append(f"{start}-{last}" if last > start else str(start))
            start = last = p
    if start is not None:
        out.append(f"{start}-{last}" if last > start else str(start))
    return ", ".join(out)


# ---------------------------------------------------------------- the session's index

class UploadIndex:
    """One browser session's uploads: their chunks (same fields as the course chunks, source_type "upload") and a separate
    faiss.IndexFlatIP over their embeddings. Held in memory only."""

    def __init__(self):
        self.files: list[UploadedFile] = []
        self.chunks: dict[str, dict] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self._ids: list[str] = []
        self._index = None
        self.words: frozenset[str] = frozenset()      # every word of the files: the spelling correction leaves these alone

    def __len__(self) -> int:
        return len(self.chunks)

    def __bool__(self) -> bool:
        return bool(self.chunks)

    def add(self, name: str, data: bytes, encode: Callable[[list[str]], np.ndarray],
            progress: Callable[[int, int], None] | None = None) -> UploadedFile:
        """Check, extract, chunk and embed one file, then add it to the index. encode(texts) returns normalised float32 vectors
        (Retriever.encode_passages); progress(done, total) is called after each batch. Raises UploadError with the reason."""
        if len(self.files) >= settings.UPLOAD_MAX_FILES:
            raise UploadError(settings.UPLOAD_MSG_TOO_MANY.format(name=name))
        if any(f.name == name for f in self.files):
            raise UploadError(settings.UPLOAD_MSG_DUPLICATE.format(name=name))
        room = settings.UPLOAD_MAX_CHUNKS - len(self.chunks)
        if room <= 0:
            raise UploadError(settings.UPLOAD_MSG_FULL.format(name=name))
        start = time.perf_counter()
        kind, pages, pieces = extract(name, data)
        note = None
        if len(pieces) > room:
            kept, dropped = pieces[:room], pieces[room:]
            note = (settings.UPLOAD_MSG_CAPPED_PAGES.format(name=name, pages=_page_ranges([p["page"] for p in dropped]))
                    if kind == "pdf" else settings.UPLOAD_MSG_CAPPED_TEXT.format(name=name))
            pieces = kept
        number = min(set(range(1, settings.UPLOAD_MAX_FILES + 2)) - {f.number for f in self.files})
        texts = [p["embed"] for p in pieces]
        batches = []
        for first in range(0, len(texts), settings.UPLOAD_EMBED_BATCH):
            batches.append(np.asarray(encode(texts[first:first + settings.UPLOAD_EMBED_BATCH]), dtype="float32"))
            if progress:
                progress(min(first + settings.UPLOAD_EMBED_BATCH, len(texts)), len(texts))
        vectors = np.vstack(batches)
        ids = [settings.UPLOAD_CHUNK_ID.format(file=number, n=n) for n in range(1, len(pieces) + 1)]
        for chunk_id, piece, vector in zip(ids, pieces, vectors):
            self.chunks[chunk_id] = {"chunk_id": chunk_id, "source_id": f"U{number}",
                                     "source_name": settings.UPLOAD_SOURCE_NAME.format(file=name), "source_type": "upload",
                                     "section": piece["section"], "page": piece["page"], "file": name, "topic": None,
                                     "difficulty": None, "text": piece["text"]}
            self._vectors[chunk_id] = vector
        record = UploadedFile(number=number, name=name, kind=kind, size_bytes=len(data), chunk_ids=ids, pages=pages,
                              seconds=round(time.perf_counter() - start, 2), note=note,
                              outline=pdf_outline(data) if kind == "pdf" else None,
                              headings=markdown_headings(data.decode("utf-8-sig")) if kind == "md" else None)
        self.files.append(record)
        self._rebuild()
        return record

    def remove(self, number: int) -> None:
        """Drop one file and its chunks."""
        for record in [f for f in self.files if f.number == number]:
            for chunk_id in record.chunk_ids:
                self.chunks.pop(chunk_id, None)
                self._vectors.pop(chunk_id, None)
            self.files.remove(record)
        self._rebuild()

    def clear(self) -> None:
        """Drop every file (New chat)."""
        self.__init__()

    def _rebuild(self) -> None:
        self._ids = list(self.chunks)
        self.words = frozenset(w.lower() for c in self.chunks.values() for w in WORD.findall(c["text"]))
        self._index = None
        if self._ids:
            matrix = np.vstack([self._vectors[i] for i in self._ids]).astype("float32")
            self._index = faiss.IndexFlatIP(matrix.shape[1])
            self._index.add(matrix)

    def search(self, vector, top_k: int) -> list[RetrievedChunk]:
        """The top_k upload chunks for an already embedded question, best first."""
        if self._index is None:
            return []
        scores, rows = self._index.search(vector, min(top_k, len(self._ids)))
        return [self.retrieved(self._ids[row], float(score)) for score, row in zip(scores[0], rows[0]) if row >= 0]

    def search_file(self, vector, number: int, top_k: int) -> list[RetrievedChunk]:
        """The top_k chunks of ONE file (Un-dddd) for an already embedded question, best first: a quiz from that file searches
        nothing else. The vectors are normalised, so the dot product is the cosine, as in the IndexFlatIP."""
        ids = [i for f in self.files if f.number == number for i in f.chunk_ids]
        if not ids:
            return []
        scores = np.vstack([self._vectors[i] for i in ids]) @ np.asarray(vector, dtype="float32").reshape(-1)
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [self.retrieved(ids[row], float(scores[row])) for row in order]

    def file_chunks(self, number: int) -> list[RetrievedChunk]:
        """Every chunk of one file, in file order."""
        return [self.retrieved(i) for f in self.files if f.number == number for i in f.chunk_ids]

    def retrieved(self, chunk_id: str, score: float = 1.0) -> RetrievedChunk:
        c = self.chunks[chunk_id]
        return RetrievedChunk(chunk_id=chunk_id, score=score, text=c["text"], source_id=c["source_id"],
                              source_name=c["source_name"], source_type=c["source_type"], section=c["section"],
                              page=c["page"], file=c["file"], topic=None)


class SessionRetriever:
    """The course retriever plus one session's uploads, with the Retriever interface the pipeline uses (retrieve, chunks, model):
    the question is embedded once, both indexes are searched, and the best top_k of both are kept, best first."""

    def __init__(self, course: Retriever, uploads: UploadIndex):
        self.course = course
        self.uploads = uploads

    @property
    def model(self):
        return self.course.model

    @property
    def chunks(self):
        """Every chunk the session can cite: its uploads and the course."""
        return ChainMap(self.uploads.chunks, self.course.chunks)

    def retrieve(self, question: str, top_k: int | None = None) -> list[RetrievedChunk]:
        top_k = top_k or settings.TOP_K
        vector = self.course.encode_query(question)
        hits = self.course.search_vector(vector, top_k) + self.uploads.search(vector, top_k)
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:top_k]

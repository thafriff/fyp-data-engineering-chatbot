"""
How an excerpt's text is shown in the chat/quiz Sources list and the study plan's "Read this part" (display only; author,
2026-12-08). Nothing here changes a chunk, the retrieval, the prompt or the citation check.

- Code chunks (.sql, .py) stay a code block, and a student's .txt upload stays plain text, as before.
- Text from a PDF (course sources S01-S04, S07 and a student's .pdf upload) is reflowed (author, 2026-12-15): the PDF's line ends
  inside a sentence are joined, a word split by a hyphen is joined, bullets stay list items, and SQL or formula lines become a
  code block. The rules are in settings (EXCERPT_REFLOW_*). The source line above the excerpt is not touched.
- Text from a Markdown file (the DE Wiki, the Zoomcamp notes, a student's .md upload) is drawn as formatted Markdown instead of
  raw symbols: lists, bold, links, tables and code blocks keep their layout, and a heading becomes a bold line so it is never
  bigger than the answer text.
- A Mermaid diagram in the excerpt is drawn, with "Diagram from the course material [n]" under it (as for answers,
  src/core/diagrams.py). One that cannot be drawn (cut off by the chunking, or not starting with a diagram type) is replaced by
  settings.EXCERPT_DIAGRAM_NOTE; theme.css shows the same note if the browser still fails to draw one.
- Images (their files are not in the knowledge base), raw HTML tags and "$" (Streamlit reads $...$ as maths) are made safe.
"""

import re
from functools import lru_cache

import streamlit as st

from config import settings
from src.core import catalog

# A fenced block: the opening fence and its info word, the code, then the closing fence (or the end of the excerpt: cut off).
_FENCE = re.compile(r"^([ \t]*)(```+)[ \t]*([^\n`]*)\n(.*?)(?:(?P<close>^[ \t]*\2[ \t]*$)|\Z)", re.MULTILINE | re.DOTALL)
_HEADING = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+(.+?)[ \t#]*$", re.MULTILINE)
_IMAGE = re.compile(r"!\[[^\]\n]*\]\([^)\n]*\)")
_FOOTNOTE = re.compile(r"\[\^([^\]\s]+)\](?!:)")
_INLINE_CODE = re.compile(r"(`+)[^`\n]*?\1")
_TAG = re.compile(r"</?([a-zA-Z][a-zA-Z0-9]*)\b[^>\n]*>")


def is_markdown(source: dict) -> bool:
    """True for an excerpt that came from a Markdown file (course notes or a student's .md upload), not for code."""
    return source.get("source_type") != "code" and str(source.get("file") or "").lower().endswith(".md")


def diagram_can_draw(code: str) -> bool:
    """True when the Mermaid code starts (after %% comment and init lines) with a diagram type, so Mermaid can draw it."""
    for line in code.splitlines():
        line = line.strip()
        if not line or line.startswith("%%"):
            continue
        return line.split()[0].lower() in settings.EXCERPT_MERMAID_TYPES
    return False


def _safe(text: str, in_table: bool) -> str:
    """Text outside inline code: raw HTML (Streamlit would print it as text) and "$" (read as maths) made safe. <br> becomes a
    line break, or a space inside a table row (a line break would split the row); <summary> becomes bold; other tags go."""
    def tag(match: re.Match) -> str:
        name = match.group(1).lower()
        if name == "br":
            return " " if in_table else "  \n"
        return "**" if name == "summary" else ""
    return _TAG.sub(tag, text).replace("$", r"\$")


def _line(row: str) -> str:
    """One prose line made safe, leaving inline code as written (a backslash would show there)."""
    in_table = row.lstrip().startswith("|")
    pieces, last = [], 0
    for code in _INLINE_CODE.finditer(row):
        pieces += [_safe(row[last:code.start()], in_table), code.group(0)]
        last = code.end()
    pieces.append(_safe(row[last:], in_table))
    return "".join(pieces)


def _prose(text: str, whole: str) -> str:
    """Markdown outside code blocks, made safe: headings as bold lines, images replaced, raw HTML and "$" made safe, and a
    footnote mark ([^1]) dropped when its note is not in the excerpt (whole), where it would show as raw text."""
    text = _FOOTNOTE.sub(lambda m: m.group(0) if f"[^{m.group(1)}]:" in whole else "", text)
    text = _HEADING.sub(lambda m: f"**{m.group(1).strip()}**", text)
    text = _IMAGE.sub(settings.EXCERPT_IMAGE_NOTE, text)
    return "\n".join(_line(row) for row in text.split("\n"))


def _caption(number: int | None, upload: bool) -> str:
    """The line under a drawn diagram, naming the excerpt by its number when it has one."""
    caption = settings.DIAGRAM_CAPTION_UPLOAD if upload else settings.DIAGRAM_CAPTION
    return caption.format(n=number) if number is not None else caption.replace(" [{n}]", "")


def excerpt_markdown(text: str, number: int | None = None, upload: bool = False) -> str:
    """A Markdown excerpt as shown: prose made safe, code blocks kept (a cut-off one closed), a Mermaid block drawn with its
    caption or replaced by the "diagram in the original source" note."""
    out, last = [], 0
    for block in _FENCE.finditer(text):
        out.append(_prose(text[last:block.start()], text))
        indent, fence, info, code = block.group(1, 2, 3, 4)
        closed = block.group("close") is not None
        if info.strip().lower().startswith("mermaid"):
            if closed and diagram_can_draw(code):
                out.append(f"```mermaid\n{code.rstrip()}\n```\n\n{_caption(number, upload)}\n")
            else:
                out.append(f"*{settings.EXCERPT_DIAGRAM_NOTE}*\n")
        else:
            out.append(f"{indent}{fence}{info}\n{code.rstrip()}\n{indent}{fence}\n")
        last = block.end()
    out.append(_prose(text[last:], text))
    return "".join(out).rstrip()


# ---------------------------------------------------------------------------
# PDF text reflow (display only)
# ---------------------------------------------------------------------------

_BULLET = re.compile(r"^\s*(?:[•▪◦●‣∙]\s*|[-–]\s+|(\d{1,2}[.)])\s+)(?=\S)")
_GLYPH_SPLIT = re.compile(r"(?<=\S)\s+(?=[•▪◦●‣∙])")
_SENTENCE_END = re.compile(r"[.?!:][\"'”’)\]]*$")
_LOWER_PAIR = re.compile(r"\b(?=([a-z]{2,})\s+([a-z]{2,})\b)")   # every pair of lower-case words in a row
_QUOTED = re.compile(r"\([^()]*\)|‘[^’]*’|'[^']*'|\"[^\"]*\"")
_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>#|~$])")
_WORD = re.compile(r"[a-z]+")
_DEFINITION = re.compile(r"^[A-Za-z][\w ()/'-]{0,40}:(?!//)\s?\S")          # "column: see attribute", a glossary line
_CALL = re.compile(r"[A-Za-z_][\w.]*\(.*\)\)?")                   # "filter(func)" alone on a line


def is_pdf_text(source: dict) -> bool:
    """True for an excerpt extracted from a PDF: a course source in settings.EXCERPT_REFLOW_SOURCES, or a student's .pdf upload."""
    if source.get("source_type") == "code":
        return False
    if source.get("source_type") == "upload":
        return str(source.get("file") or "").lower().endswith(".pdf")
    return str(source.get("chunk_id", "")).split("-", 1)[0] in settings.EXCERPT_REFLOW_SOURCES


@lru_cache(maxsize=1)
def _course_words() -> frozenset:
    """Every lower-case word in the course text, read once: a hyphen at a line end is dropped only when the joined word is one."""
    return frozenset(w for c in catalog.chunks() for w in _WORD.findall(c["text"].lower()))


def _sql_line(line: str) -> bool:
    """A line that starts with an SQL keyword in capitals and is not prose: two plain lower-case words in a row that are not
    SQL words make it prose ("DROP TABLE is used to", "SELECT statement with WHERE criteria"); "qty >= 20 and qty" is SQL."""
    words = line.split()
    if not words or words[0] not in settings.EXCERPT_SQL_KEYWORDS:
        return False
    sql_words = settings.EXCERPT_SQL_LOWER_WORDS
    return not any(a not in sql_words and b not in sql_words for a, b in _LOWER_PAIR.findall(_QUOTED.sub(" ", line)))


def _formula_line(line: str) -> bool:
    """A {...} line such as a set or a tuple: shown as code, never joined to the prose around it."""
    s = line.strip()
    return "{" in s and (s.startswith("{") or s.endswith("}"))


def _code_starts(lines: list[str], i: int) -> bool:
    """Whether a code run starts at line i: a formula line, or an SQL line that ends like code or is followed by another one."""
    line = lines[i].strip()
    if _formula_line(line):
        return True
    if not _sql_line(line):
        return False
    following = lines[i + 1].strip() if i + 1 < len(lines) else ""
    return line.endswith((";", "(", ",", ")")) or _sql_line(following) or following.startswith(")")


def _code_run(lines: list[str], i: int) -> int:
    """The index after the code run that starts at line i: it goes on while brackets are open, a line ends with a comma or "(",
    or the next line is another SQL or formula line; it stops after a ";" with every bracket closed."""
    depth, j = 0, i
    while j < len(lines):
        line = lines[j].strip()
        depth += line.count("(") - line.count(")")
        j += 1
        if line.endswith(";") and depth <= 0:
            break
        following = lines[j].strip() if j < len(lines) else ""
        if not following:
            break
        if depth > 0 or line.endswith((",", "(")) or following.startswith(")") or _sql_line(following) \
                or (_formula_line(following) and _formula_line(line)):
            continue
        break
    return j


def _joins(line: str, following: str, wrap: int) -> str | None:
    """How the PDF line `line` meets the next one: "" (no space: a word split by a hyphen, or a web address cut at a slash),
    "-" (a soft hyphen to drop), " " (the same paragraph) or None (a real break).
    A full-width line (wrap or longer) runs on, even after a full stop, because the PDF wrapped it; but a short capitalised
    line with no full stop after a sentence end is a heading and keeps its break. A shorter line runs on only when it does not
    end a sentence and the next line starts in lower case (and the line is at least EXCERPT_REFLOW_MIN_JOIN_SHARE of the wrap,
    so a slide list like "map(func)" stays apart). A next line that starts a definition ("column: see attribute") or is a lone
    call ("filter(func)") keeps its own line."""
    prev, nxt = line.rstrip(), following.strip()
    short = settings.EXCERPT_REFLOW_MIN_JOIN_SHARE * wrap
    split = re.search(r"([A-Za-z]+)-$", prev)
    if split and nxt[:1].islower():
        tail = re.match(r"[a-z]+", nxt).group(0)
        return "-" if (split.group(1).lower() + tail) in _course_words() else ""
    if prev.endswith("/") and nxt and not nxt[:1].isupper():
        return ""
    if _DEFINITION.match(nxt) or _CALL.fullmatch(nxt):
        return None
    ends = bool(_SENTENCE_END.search(prev))
    if len(prev) >= wrap:
        heading = ends and nxt[:1].isupper() and len(nxt) < short and not _SENTENCE_END.search(nxt)
        return None if heading else " "
    if ends:
        return None
    return " " if nxt[:1].islower() and len(prev) >= short else None


def _escape(line: str) -> str:
    """A prose line as literal Markdown text: symbols that would format it are escaped, and a line of only - or = (which would
    make the line above a heading) is escaped too."""
    line = _MD_SPECIAL.sub(r"\\\1", line)
    if re.fullmatch(r"\s*[-=+]+\s*", line):
        line = "\\" + line.lstrip()
    return line


def pdf_markdown(text: str) -> str:
    """PDF text as Markdown for display: paragraphs reflowed, blank lines kept as paragraph breaks, bullets as list items (a
    wrapped bullet joined back), SQL and formula runs as code blocks (not reflowed). The text itself is not changed."""
    lines = [part for line in text.split("\n") for part in _GLYPH_SPLIT.split(line)]   # "•a •b" on one line: two bullets
    longest = max((len(l.rstrip()) for l in lines), default=0)
    wrap = max(settings.EXCERPT_REFLOW_MIN_WRAP_CHARS, int(settings.EXCERPT_REFLOW_WRAP_SHARE * longest))
    blocks: list[tuple[str, list[str]]] = []      # ("p", lines kept apart) / ("li", [marker, text]) / ("code", lines)
    current = None                                # the paragraph or list item still open for joining
    last = ""                                     # the last PDF line added to it (the joins are measured on this line)
    i = 0
    while i < len(lines):
        raw = lines[i]
        if not raw.strip():
            current = None
            i += 1
            continue
        if _code_starts(lines, i):
            end = _code_run(lines, i)
            blocks.append(("code", [l.rstrip() for l in lines[i:end]]))
            current, i = None, end
            continue
        bullet = _BULLET.match(raw)
        if bullet:
            marker = f"{bullet.group(1)[:-1]}." if bullet.group(1) else "-"
            blocks.append(("li", [marker, raw[bullet.end():].strip()]))
            current, last = blocks[-1], raw
            i += 1
            continue
        how = _joins(last, raw, wrap) if current is not None else None
        if how is not None:
            body = current[1]
            body[-1] = (body[-1][:-1] if how == "-" else body[-1].rstrip()) + ("" if how in ("", "-") else " ") + raw.strip()
        elif current is not None and current[0] == "p":
            current[1].append(raw.strip())
        else:                                     # a new paragraph (after a list item, a real break ends the list)
            blocks.append(("p", [raw.strip()]))
            current = blocks[-1]
        last = raw
        i += 1

    out: list[str] = []
    for n, (kind, body) in enumerate(blocks):
        if n:
            out.append("\n" if kind == "li" and blocks[n - 1][0] == "li" else "\n\n")
        if kind == "code":
            language = "sql" if _sql_line(body[0].strip()) else "text"
            out.append(f"```{language}\n" + "\n".join(body) + "\n```")
        elif kind == "li":
            out.append(f"{body[0]} {_escape(body[1])}")
        else:
            out.append("  \n".join(_escape(line) for line in body))
    return "".join(out)


def show_excerpt(box, source: dict, number: int | None = None) -> None:
    """Draw one excerpt's text into box (a container or the page): code as code, Markdown formatted, PDF text reflowed, other
    text (a .txt upload) plain."""
    if source.get("source_type") == "code":
        box.code(source["text"], language=None, wrap_lines=True)
    elif is_markdown(source):
        box.markdown(excerpt_markdown(source["text"], number, upload=str(source.get("chunk_id", "")).startswith("U")))
    elif is_pdf_text(source):
        box.markdown(pdf_markdown(source["text"]))
    else:                                     # a .txt upload: plain, as written
        box.text(source["text"])

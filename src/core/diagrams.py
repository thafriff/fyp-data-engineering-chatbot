"""
Mermaid diagrams in answers (display only; author, 2026-12-06, option A).

Streamlit draws a ```mermaid block in st.markdown as a diagram. A model may copy one from an excerpt (35 course chunks hold
Mermaid code, e.g. the DE Wiki's data-lake diagram); qwen3.5:2b does, the cloud models did not in notebook 04. So that no
unsourced diagram is ever drawn:
- a diagram whose code matches a retrieved chunk's Mermaid code keeps being drawn, with a caption under it naming that excerpt
  by its citation number: "Diagram from the course material [n]" (settings.DIAGRAM_CAPTION);
- a diagram that matches no retrieved chunk (or is cut off) is shown as plain code (```text) instead of being drawn.
Matching is line based: the answer's diagram lines (trimmed, spaces collapsed, lower case) found in one chunk's Mermaid lines,
at least DIAGRAM_MATCH_MIN_SHARE of them and at least DIAGRAM_MATCH_MIN_LINES lines.

Nothing here changes the prompt, the model's answer or the citation check: it rewrites only the text shown to the student.
A matched chunk the answer did not cite in its text is added after the cited ones as a "diagram source", so [n] still opens it
in the Sources list; the citation counts (citations.CitationCheck) stay as measured.
"""

import re
from collections.abc import Iterable, Iterator

from config import settings

# A fenced Mermaid block: the opening fence (any case, optional spaces), its code, then the closing fence or the end of the text.
_BLOCK = re.compile(r"```[ \t]*mermaid[^\n]*\n(.*?)(```|\Z)", re.IGNORECASE | re.DOTALL)
_OPENER = re.compile(r"```([ \t]*)mermaid\b", re.IGNORECASE)


def _lines(code: str) -> list[str]:
    """The diagram's lines as compared: trimmed, inner spaces collapsed, lower case, empty lines dropped."""
    return [" ".join(line.split()).lower() for line in code.splitlines() if line.strip()]


def chunk_diagram_lines(text: str) -> set[str]:
    """Every Mermaid line in a chunk's text (a chunk cut inside a diagram still counts what it has)."""
    found = set()
    for match in _BLOCK.finditer(text):
        found.update(_lines(match.group(1)))
    return found


def best_match(code: str, sources: list[dict]) -> str | None:
    """The retrieved chunk whose Mermaid code this diagram comes from, or None. Ties go to the earlier (higher-ranked) chunk."""
    lines = _lines(code)
    if not lines:
        return None
    best, best_share = None, 0.0
    for source in sources:
        theirs = chunk_diagram_lines(source.get("text") or "")
        if not theirs:
            continue
        common = sum(line in theirs for line in lines)
        share = common / len(lines)
        if (common >= settings.DIAGRAM_MATCH_MIN_LINES and share >= settings.DIAGRAM_MATCH_MIN_SHARE
                and share > best_share):
            best, best_share = source["chunk_id"], share
    return best


def label(text: str, sources: list[dict], cited_ids: list[str]) -> tuple[str, list[str]]:
    """The answer as shown: matched diagrams captioned, unmatched ones turned into plain code. Returns the text and the
    diagram-only source IDs (matched chunks the text does not cite), numbered after cited_ids. No Mermaid block: unchanged."""
    if not _BLOCK.search(text):
        return text, []
    extra: list[str] = []

    def rewrite(match: re.Match) -> str:
        closed = bool(match.group(2))
        chunk_id = best_match(match.group(1), sources) if closed else None
        if chunk_id is None:                                   # unsourced or cut off: shown as code, never drawn
            return _OPENER.sub(r"```\1text", match.group(0), count=1)
        if chunk_id not in cited_ids and chunk_id not in extra:
            extra.append(chunk_id)
        number = (cited_ids.index(chunk_id) if chunk_id in cited_ids else len(cited_ids) + extra.index(chunk_id)) + 1
        caption = settings.DIAGRAM_CAPTION_UPLOAD if chunk_id.startswith("U") else settings.DIAGRAM_CAPTION
        return match.group(0) + "\n\n" + caption.format(n=number) + "\n"

    return _BLOCK.sub(rewrite, text), extra


def hold_while_streaming(stream: Iterable[str], raw: list[str]) -> Iterator[str]:
    """Pass a streamed answer through with every Mermaid fence opener written as ```text, so nothing is drawn before the
    answer is complete and checked (label() then decides). The pieces as received are appended to raw. A tail that may be
    an unfinished fence (backticks with no newline after them yet) is held back until the next piece."""
    pending = ""
    for piece in stream:
        raw.append(piece)
        pending += piece
        tick = pending.rfind("`")
        cut = len(pending)
        if tick >= 0 and "\n" not in pending[tick:]:
            cut = tick
            while cut > 0 and pending[cut - 1] == "`":
                cut -= 1
        ready, pending = pending[:cut], pending[cut:]
        if ready:
            yield _OPENER.sub(r"```\1text", ready)
    if pending:
        yield _OPENER.sub(r"```\1text", pending)

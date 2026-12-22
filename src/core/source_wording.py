"""
Takes phrases such as "the course materials highlight that" out of a finished or streaming answer (author, 2026-12-22: to a student it
sounds as if THEY gave the chatbot the materials). The opening rule (settings.ANSWER_OPENING_INSTRUCTION) asks every model for this, but
the frozen SYSTEM_PROMPT tells it to say "the course materials", so the small offline model keeps writing it. Only the wording about the
source changes: facts, citations, code blocks and the fixed fallback message stay as they are. No prompt is touched.
"""

import re
from collections.abc import Iterable, Iterator

from config import settings

_CODE = re.compile(r"(```.*?(?:```|\Z))", re.DOTALL)
_PLURAL = r"(?:course\s+(?:materials|excerpts)|excerpts)"
_SINGLE = r"(?:course\s+material(?:\s+excerpt)?|excerpt)"
_WHO = r"(?:the|these|this|your)\s+(?:(?:provided|given|available|retrieved)\s+)?"
_SOURCE = rf"{_WHO}(?:course\s+material\s+excerpts|{_PLURAL}|{_SINGLE})\b"
_SAYS = (r"(?:highlight|state|explain|indicate|note|emphasi[sz]e|mention|show|suggest|say|describe|specify|confirm|stress|"
         r"point\s+out)s?")
# "According to the course materials, X" and "The course materials (also) highlight that X" -> "X"
_LEAD = re.compile(rf"\b(?:According\s+to|Based\s+on|As\s+\w+\s+in|From|In|Per)\s+{_SOURCE}(?:\s+provided)?,\s+(\S)", re.I)
_THAT = re.compile(rf"\b{_SOURCE}\s+(?:(?:also|explicitly|further|clearly|specifically)\s+)*{_SAYS}\s+that\s+(\S)", re.I)
# any other mention is named "the sources", like the Sources list under the answer; never inside the fallback message
_NAMED = re.compile(rf"(?<!not find this in )\b{_SOURCE}", re.I)


def _without(match: re.Match) -> str:
    """Drop the phrase; when it opened the sentence, the next word opens it now."""
    first = match.group(1)
    return first.upper() if match.group(0)[0].isupper() else first


def _named(match: re.Match) -> str:
    """"The sources" for a plural mention, "the source text" for a singular one, so the verb after it still fits."""
    name = "the sources" if re.search(r"(?:materials|excerpts)$", match.group(0), re.I) else "the source text"
    return name[0].upper() + name[1:] if match.group(0)[0].isupper() else name


def clean(text: str) -> str:
    """The answer without phrases about "the course materials"; code blocks are left alone."""
    if not settings.SOURCE_WORDING_ENABLED:
        return text
    parts = _CODE.split(text)
    for i in range(0, len(parts), 2):
        parts[i] = _NAMED.sub(_named, _THAT.sub(_without, _LEAD.sub(_without, parts[i])))
    return "".join(parts)


def clean_stream(stream: Iterable[str]) -> Iterator[str]:
    """The same for an answer shown while it is written: the last SOURCE_WORDING_HOLD_CHARS wait until it is clear what follows them."""
    if not settings.SOURCE_WORDING_ENABLED:
        yield from stream
        return
    text, shown = "", 0
    for piece in stream:
        text += piece
        ready = len(text) - settings.SOURCE_WORDING_HOLD_CHARS
        if ready > 0:
            # the cleaned text up to a point that a phrase still being written cannot change
            done = clean(text)
            safe = len(done) - settings.SOURCE_WORDING_HOLD_CHARS
            if safe > shown:
                yield done[shown:safe]
                shown = safe
    rest = clean(text)[shown:]
    if rest:
        yield rest

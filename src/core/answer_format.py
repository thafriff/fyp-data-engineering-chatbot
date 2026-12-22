"""
App-layer answer formats, appended to the user message after the answer reminder:
- the OPENING RULE for every generated answer: start with the answer itself, never with "The course materials ...";
- the COMPARISON FORMAT for questions that compare things ("difference between", "vs", "same as", "which ... or ..."): an
  "In simple terms:" line with one plain-English bullet per item, then a markdown table (one column per item, one row per
  aspect, 3 to 5 rows, citations in the cells), then at most 1 sentence.

SYSTEM FEATURES of the chat prototype, evaluated in notebook 05, like coach mode (guardrail.py). They are NOT part of the
notebook 04 comparison: the runners never route, and llm.build_messages() is untouched, so every frozen prompt stays
byte-identical. The rules and the instructions live in config/settings.py (COMPARISON_*, ANSWER_OPENING_*).
"""

import re
from collections.abc import Callable, Iterable, Iterator

from config import settings
from src.core import conversation as conversation_rules
from src.core import guardrail

_PATTERNS = [re.compile(p, re.IGNORECASE) for p in settings.COMPARISON_PATTERNS]


def detect_comparison(*texts: str) -> str | None:
    """The first comparison phrase found in any of the texts (the message as typed, then its cleaned search text), or None.
    Returns None when the feature is switched off."""
    if not settings.COMPARISON_FORMAT_ENABLED:
        return None
    for text in texts:
        for pattern in _PATTERNS:
            if text and (match := pattern.search(text)):
                return match.group(0)
    return None


def _append(messages: list[dict], instruction: str) -> list[dict]:
    """The messages with one instruction appended to the last (current) user message; the system prompt and any earlier
    chat turns are unchanged."""
    *head, user = messages
    return [*head, {"role": user["role"], "content": f"{user['content']}\n\n{instruction}"}]


def comparison_messages(messages: list[dict]) -> list[dict]:
    """The normal messages from llm.build_messages(), with the comparison format instruction appended to the user message."""
    return _append(messages, settings.COMPARISON_FORMAT_INSTRUCTION)


def opening_messages(messages: list[dict]) -> list[dict]:
    """The messages with the opening rule appended to the user message (for every generated answer in the app)."""
    return _append(messages, settings.ANSWER_OPENING_INSTRUCTION)


def upload_messages(messages: list[dict]) -> list[dict]:
    """The messages with the upload line appended to the user message (feature C): only when an upload excerpt was retrieved."""
    return _append(messages, settings.UPLOAD_INSTRUCTION)


def detect_simplify(*texts: str) -> bool:
    """True when the message asks for a simpler, shorter or plainer answer (settings.SIMPLIFY_PATTERN)."""
    if not settings.SIMPLIFY_ENABLED:
        return False
    return any(re.search(settings.SIMPLIFY_PATTERN, t or "", re.I) for t in texts)


def simplify_messages(messages: list[dict]) -> list[dict]:
    """The messages with the simplify line appended to the user message."""
    return _append(messages, settings.SIMPLIFY_INSTRUCTION)


# The end of a sentence that is followed by another one: . ! or ? (not in "e.g.", "i.e.", "vs." or a list number), any citations after
# it, then a new sentence or list item; or the end of a line without a full stop (a list item, but not an intro ending in a colon).
_NEXT = r"(?=[*\-\"'(\s]*[A-Za-z0-9])"
_SENTENCE_END = re.compile(r"(?m)(?:(?<!^\d)(?<!e\.g)(?<!i\.e)(?<!\bvs)[.!?][\"')*]*(?:\s*\[[^\]]*\])*(?=\s+[*\-\"'(\s]*[A-Z0-9])"
                           r"|[^\s:.!?](?=[ \t]*\n" + _NEXT + r"))")


def first_sentences(stream: Iterable[str], limit: int) -> Iterator[str]:
    """The stream, stopped after this many sentences. Closing the stream also stops the model, so the student waits less. Spaces and
    list marks are held back until more text follows, so a cut answer never ends in an empty bullet."""
    text, shown = "", 0
    for piece in stream:
        text += piece
        ends = [m.end() for m in _SENTENCE_END.finditer(text)]
        if len(ends) >= limit:
            if ends[limit - 1] > shown:
                yield text[shown:ends[limit - 1]]
            if hasattr(stream, "close"):
                stream.close()
            return
        safe = len(text.rstrip(" \t\r\n*-\"'(["))
        if safe > shown:
            yield text[shown:safe]
            shown = safe
    if len(text) > shown:
        yield text[shown:]


def app_transform(coach: bool = False, comparison: bool = False, history: list | None = None,
                  uploads: bool = False, simplify: bool = False) -> Callable[[list[dict]], list[dict]] | None:
    """The function the pipeline passes to the generator: the opening rule first (if switched on), then, in a multi-turn chat,
    the earlier exchanges chosen by conversation.select_history (inserted as chat turns, with the history instruction), then the
    coach instruction for a task request or the comparison instruction for a comparison (coach wins). None when nothing is to be
    added. With no history the result is exactly the single-turn one. uploads (feature C): an excerpt from the student's upload is
    among the retrieved chunks, so the upload line follows the opening rule; without one nothing changes."""
    steps = [opening_messages] if settings.ANSWER_OPENING_RULE_ENABLED else []
    if uploads:
        steps.append(upload_messages)
    if history:
        steps.append(lambda messages: conversation_rules.with_history(messages, history))
    if coach:
        steps.append(guardrail.coach_messages)
    elif simplify:                    # a request for a simpler answer: short and plain, no table
        steps.append(simplify_messages)
    elif comparison:
        steps.append(comparison_messages)
    if not steps:
        return None

    def transform(messages: list[dict]) -> list[dict]:
        for step in steps:
            messages = step(messages)
        return messages
    return transform

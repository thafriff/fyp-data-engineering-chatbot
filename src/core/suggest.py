"""
"Did you mean ...?" for a question that fell back (author's test, 2026-12-06: "what is a data leak" -> fallback).

The spelling corrector only fixes words that are not English words, so a real-word slip ("leak" for "lake", "quarry" for "query")
reaches the search unchanged and the question falls below the similarity threshold. The typed question may also be meant as
written ("data leak" is a real topic, just not a course one), so the question is NOT answered as if corrected. Instead, when it
falls back, the "suggest" rows of the reviewed close-term table (close_terms.py, approved by the author) found in the question
are tried: all of them together, then each alone. A version whose search reaches the threshold is offered to the student as a
suggestion they can click; the fallback itself is unchanged. A row is skipped when one of its guard words is in the question,
so "how do I prevent a data leak" gets no suggestion.

No model call: only a few embedding searches (settings.SUGGEST_MAX_SEARCHES at most), and only after a fallback.
"""

from collections.abc import Callable

from config import settings
from src.core import close_terms, phrases


def options(typed: str, search_text: str) -> list[list[dict]]:
    """The row sets to try, in order: every suggest row found together (when more than one), then each row alone."""
    found = close_terms.suggest_rows(typed, search_text)
    return ([found] if len(found) > 1 else []) + [[row] for row in found]


def did_you_mean(typed: str, search_text: str, top_score: Callable[[str], float]) -> str | None:
    """The typed question with suggest rows replaced by their terms, when that version's search reaches the threshold; else None.
    top_score(text) returns the best similarity for a text. The shown question keeps the student's own wording when every
    replaced text is in it; otherwise the search text is shown."""
    if not settings.SUGGEST_ENABLED:
        return None
    best, best_score = None, settings.SIMILARITY_THRESHOLD
    for chosen in options(typed, search_text)[:settings.SUGGEST_MAX_SEARCHES]:
        fixed = close_terms.replace(search_text, chosen)
        if fixed is None:
            continue
        score = top_score(fixed)
        if score >= best_score:
            best, best_score = close_terms.replace(typed, chosen) or fixed, score
    # A real-word slip in a course phrase ("fat table"; 2026-12-22). Not when the reviewed table knows a word of the message: its rows
    # and guard words then decide alone ("how do I prevent a data leak" gets no suggestion).
    if best is None and settings.PHRASE_CONTEXT_ENABLED and not close_terms.suggest_rows("", search_text):
        fixed = phrases.fix_real_word(search_text)
        if fixed and top_score(fixed) >= settings.SIMILARITY_THRESHOLD:
            return fixed
    return best

"""
A second try before "I could not find this" (author, 2026-12-22: "quiz me on str chem").

The spelling steps before the search trust a word that exists somewhere, so with BOTH words of a phrase misspelt nothing was left to go by.
options() is used only when a message, quiz topic or plan topic would get the fallback, or still has an unknown word (still_unknown: the
new reading must then match better than the old one). It compares the whole phrase as typed with every
phrase and term the course uses, and returns the best few readings; the caller (RagPipeline._rescue) keeps one only when its search passes
the normal similarity threshold, which is the same for everything.

It stays away from other subjects:
- only a word that is unknown or rare in English is changed ("str", "chem"; never "wars" or "table");
- every other content word of the message must be a course term ("chem exam tips" is not read as "schema exam tips").
Plain Python: no model call, no new package.
"""

import math
from functools import lru_cache

from config import settings
from src.core import conversation, course_terms, phrases
from src.core.spelling import WORD


def _allowed(word: str, table: list = settings.RESCUE_SLIPS) -> int:
    """How many slips a word may have: more for longer words."""
    return next(slips for letters, slips in table if len(word) >= letters)


def _cost(typed: str, word: str) -> float | None:
    """Slips between the typed word and a course word, or None when there are too many."""
    if typed == word:
        return 0.0
    near = phrases.cost(typed, word)
    if near is not None:
        return near
    limit = _allowed(typed)
    slips = phrases.distance(typed, word, limit)
    return slips if slips <= limit else None


_LEFT_ALONE = set(settings.SPELL_SKIP_WORDS) | set(settings.FOLLOWUP_REFERBACK_WORDS)          # Malay and follow-up words


def _is_code(word: str) -> bool:
    """True for a three-letter word that is in none of the course's phrases and not a protected term ("str")."""
    first, second = phrases._pairs()
    return len(word) == 3 and word not in settings.SPELL_PROTECTED_TERMS and word not in first and word not in second


def still_unknown(search_text: str) -> bool:
    """True when the corrected text still has a word that neither English nor the course knows, or a code word like "str": it may have
    passed the threshold with a wrong reading ("str chema" -> "str schema")."""
    course, _, english, _ = course_terms._frequencies()
    words = [w.lower() for w in WORD.findall(search_text)]
    return any(len(w) >= settings.SPELL_MIN_WORD_LENGTH and w not in _LEFT_ALONE and w not in settings.SPELL_PROTECTED_TERMS
               and not english[w] and (not course[w] or _is_code(w)) for w in words)


def _looks_wrong(word: str) -> bool:
    """True for a word that is unknown or rare in English and not a course term (or a code word like "str")."""
    return (len(word) >= settings.SPELL_MIN_WORD_LENGTH and word not in _LEFT_ALONE
            and (_is_code(word) or not course_terms.is_course_term(word))
            and course_terms._frequencies()[2][word] < settings.RESCUE_RARE_WORD_MAX)


@lru_cache(maxsize=2048)
def _readings(word: str, beside_wrong: bool) -> dict[str, float]:
    """{course phrase word: cost} for one typed word. A word that does not look wrong is itself, or one slip away when the word beside
    it does look wrong ("fat atbble" -> "fact table")."""
    first, second = phrases._pairs()
    if not _looks_wrong(word):
        near = {w: 1.0 for w in first.keys() | second.keys() if phrases.distance(word, w, 1) == 1} if beside_wrong else {}
        return {**near, word: 0.0}
    return {w: c for w in first.keys() | second.keys() if (c := _cost(word, w)) is not None}


@lru_cache(maxsize=1)
def _terms() -> dict[str, int]:
    """{course term: count} for single words ("normalization", "kafka")."""
    course = course_terms._frequencies()[0]
    return {w: n for w, n in course.items() if len(w) > 3 and n >= settings.PHRASE_MIN_COUNT and course_terms.is_course_term(w)}


def _score(count: int, cost: float) -> float:
    return math.log(count) - settings.PHRASE_SLIP_COST * cost


def options(text: str) -> list[tuple[str, tuple[str, str]]]:
    """[(the text with the phrase put right, (typed words, course words))], best first, at most RESCUE_MAX_SEARCHES."""
    first, _ = phrases._pairs()
    words = list(WORD.finditer(text))
    low = [m.group().lower() for m in words]
    wrong = [_looks_wrong(w) for w in low]
    found = []                                   # (score, first word index, last word index, course words)
    for i, word in enumerate(low):
        if i + 1 < len(low) and (wrong[i] or wrong[i + 1]):
            after = _readings(low[i + 1], wrong[i])
            for a, cost_a in _readings(word, wrong[i + 1]).items():
                for b, count in first.get(a, {}).items():
                    if b in after:
                        found.append((_score(count, cost_a + after[b]), i, i + 1, f"{a} {b}"))
        if wrong[i] and len(word) >= settings.RESCUE_JOINED_MIN_LETTERS:            # "starschema"
            for a, nexts in first.items():
                for b, count in nexts.items():
                    slips = phrases.distance(word, a + b, _allowed(word) - (len(word) < 10))
                    if slips <= _allowed(word) - (len(word) < 10):
                        found.append((_score(count, slips), i, i, f"{a} {b}"))
        if wrong[i] and len(word) > 3:
            for term, count in _terms().items():
                cost = _cost(word, term)
                if cost is not None and cost <= _allowed(word, settings.RESCUE_SINGLE_SLIPS) + 0.5:
                    found.append((_score(count, cost), i, i, term))
    chosen, seen = [], set()
    for _, i, j, fixed in sorted(found, reverse=True):
        rest = " ".join(low[:i] + low[j + 1:])
        others = [w for w in conversation.topic_words(rest) if w not in settings.PHRASE_NOT_CONTEXT_WORDS]
        new = text[:words[i].start()] + fixed + text[words[j].end():]
        if new.lower() in seen or any(_looks_wrong(w) or not course_terms.is_course_term(w) for w in others):
            continue
        seen.add(new.lower())
        chosen.append((new, (text[words[i].start():words[j].end()], fixed)))
        if len(chosen) == settings.RESCUE_MAX_SEARCHES:
            break
    return chosen

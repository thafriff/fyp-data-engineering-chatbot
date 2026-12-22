"""
Typos read in the context of course phrases (author, 2026-12-22: "quiz me on star chem", "data lak").

The word-by-word corrector (spelling.py) does not look at the neighbouring word, so "star chem" became "star them" and "data lak"
"data law". This module counts the word pairs of the course chunks ("star schema", "data lake") and reads a misspelt word as the word
that the course really uses next to its neighbour. The idea is the pair ("bigram") dictionary of SymSpell's compound lookup and
retrieval-based query correction; it is plain Python on our own chunks, with no new package, no model call and no download.

best(word, before, after) scores each course pair: how often the course uses it, minus a cost for each slip. fix_real_word() does the same
for a word that is a real English word ("fat table"); it is used only to offer "Did you mean ...?" after a fallback, never on its own.
"""

import json
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from config import settings

_TOKEN = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_VOWELS = re.compile(r"[aeiou]")
_COMMON = ENGLISH_STOP_WORDS | set(settings.PHRASE_NOT_CONTEXT_WORDS)


def distance(a: str, b: str, limit: int = 2) -> int:
    """Slips between two words (a letter added, dropped, changed, or two neighbours swapped); limit + 1 when there are more."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    before, row = [], list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        older, before, row = before, row, [i]
        for j, y in enumerate(b, 1):
            best = min(before[j] + 1, row[j - 1] + 1, before[j - 1] + (x != y))
            if i > 1 and j > 1 and x == b[j - 2] and a[i - 2] == y:
                best = min(best, older[j - 2] + 1)
            row.append(best)
    return min(row[-1], limit + 1)


def cost(typed: str, word: str) -> float | None:
    """How far typed is from word in slips, or None when too far. Left-out vowels ("prcssing", "wndw") count as one and a half slips."""
    limit = 2 if len(typed) >= settings.PHRASE_TWO_SLIPS_MIN_LETTERS else 1
    slips = distance(typed, word, limit)
    if len(typed) >= 3 and typed[0] == word[0] and len(typed) < len(word) and _VOWELS.sub("", typed) == _VOWELS.sub("", word):
        return min(slips, 1.5)
    return slips if slips <= limit else None


def neighbours(text: str) -> list[tuple[re.Match, str | None, str | None]]:
    """(word, the word before it, the word after it), lower case; None when there is none or punctuation stands between them."""
    found = list(_TOKEN.finditer(text))
    def joined(a, b): return text[a.end():b.start()] in (" ", "-", "  ", "\n")      # noqa: E704
    return [(m, found[i - 1].group().lower() if i and joined(found[i - 1], m) else None,
             found[i + 1].group().lower() if i + 1 < len(found) and joined(m, found[i + 1]) else None) for i, m in enumerate(found)]


@lru_cache(maxsize=1)
def _pairs() -> tuple[dict, dict]:
    """({first word: {second: count}}, {second word: {first: count}}) for the pairs of content words the course uses often enough."""
    counts = Counter()
    for chunk in json.loads(settings.CHUNKS_FILE.read_text(encoding="utf-8")):
        for match, _, after in neighbours(chunk["text"]):
            word = match.group().lower()
            if after and len(word) > 2 and len(after) > 2 and word not in _COMMON and after not in _COMMON:
                counts[word, after] += 1
    first, second = defaultdict(dict), defaultdict(dict)
    for (a, b), n in counts.items():
        if n >= settings.PHRASE_MIN_COUNT:
            first[a][b] = second[b][a] = n
    return dict(first), dict(second)


def _score(count: int, slips: float) -> float:
    return math.log(count) - settings.PHRASE_SLIP_COST * slips


@lru_cache(maxsize=4096)
def _close(word: str) -> tuple[tuple[str, float], ...]:
    """The words of the course pairs that a misspelt word may be, with their cost."""
    first, second = _pairs()
    return tuple((w, c) for w in first.keys() | second.keys() if (c := cost(word, w)) is not None)


def best(word: str, before: str | None, after: str | None) -> tuple[str, float] | None:
    """(the course word that fits beside its neighbour, its score) for a misspelt word, or None. A neighbour that is misspelt too
    ("forein ky") is read as any course word close to it."""
    first, second = _pairs()
    found = []
    for other, index in ((before, first), (after, second)):
        if not other or other in _COMMON:
            continue
        known = other in first or other in second
        for near, extra in ((other, 0.0),) if known else _close(other):
            for candidate, count in index.get(near, {}).items():
                slips = cost(word, candidate)
                if slips is not None:
                    found.append((_score(count, slips + extra), candidate))
    return max(found)[::-1] if found else None


def plain_score(typed: str, word: str, course_term: bool) -> float:
    """The score of a correction made without context, comparable with best(). A filler word ("chem" -> "them") is unlikely beside a
    course word, unless its letters are only swapped ("wiht" -> "with")."""
    filler = word in ENGLISH_STOP_WORDS and sorted(typed) != sorted(word)
    return (_score(1, distance(typed, word)) + (settings.PHRASE_COURSE_TERM_BONUS if course_term else 0)
            - (settings.PHRASE_FILLER_PENALTY if filler else 0))


def fix_real_word(text: str) -> str | None:
    """The text with ONE real word read as the course word that fits its neighbour ("fat table" -> "fact table"), or None. Only one slip,
    and only when the course never uses the typed pair."""
    first, _ = _pairs()
    options = []
    for match, before, after in neighbours(text):
        word = match.group().lower()
        if len(word) < 3 or word in _COMMON or word in first.get(before, {}) or after in first.get(word, {}):
            continue
        found = best(word, before, after)
        if found and found[0] != word and distance(word, found[0], 1) == 1 and not (word + "s" == found[0] or found[0] + "s" == word):
            options.append((found[1], text[:match.start()] + found[0] + text[match.end():]))
    return max(options)[1] if options else None

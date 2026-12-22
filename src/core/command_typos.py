"""
Typos in the words of a REQUEST ("quz me on kafka", "plan 3 huors for sql", "thnks"; author, 2026-12-22).

The spelling corrector (spelling.py) is tuned to course words: it turns "quz" into "que" and is not used at all when a study plan is
read, because it breaks Malay words. So a slip in "quiz", "plan", "hours" or "study" made the message an ordinary question. repair()
returns the message with such words put right. It never decides anything: the caller still needs the WHOLE repaired message to match a
quiz, plan, small-talk or simpler-answer pattern, so an ordinary question is not changed. The search text and the model's prompt do
not use the repaired text.

A word is repaired when it is not a word (or a very rare one) and is one slip from a request word, two for six letters or more. It is
left alone when a course term is as close ("dat" may be "data"). A few places also accept a real word: "male me a quiz", "play 3 hours for".
Pure text operations: no model call and no search.
"""

import re
from functools import lru_cache

from config import settings
from src.core import course_terms
from src.core.phrases import distance
from src.core.spelling import WORD

_SKIP = set(settings.SPELL_SKIP_WORDS) | set(settings.FOLLOWUP_REFERBACK_WORDS)
_NUMBER = r"(?:\d+(?:\.\d+)?|" + "|".join(settings.PLAN_NUMBER_WORDS) + r")"
_ME = "|".join(settings.COMMAND_ME_FORMS)
_START = r"^(\W*(?:(?:please|pls|can you|could you|can u)\s+)?)"
# (pattern with the doubtful word as group 2, the words it may be): places where even a real word is taken as a slip.
_PLACES = [(re.compile(_START + rf"([a-z]+)(?=\s+(?:{_ME})\s+(?:on|about)\b)", re.I), ("quiz", "test")),
           (re.compile(_START + rf"([a-z]+)(?=\s+(?:{_ME})\s)", re.I), ("quiz", "test", "make", "give")),
           (re.compile(_START + rf"([a-z]+)(?=\s+{_NUMBER}\s)", re.I), ("plan",)),
           (re.compile(r"(\b(?:study|revision)\s+)([a-z]+)(?=\s+(?:for|on|about)\b|\s*$|\s+\d)", re.I), ("plan",)),
           (re.compile(r"(^\W*i\s+)([a-z]+)(?=\s+to\s+(?:study|revise|learn)\b)", re.I), ("want", "need")),
           (re.compile(rf"(^\W*i\s+)([a-z]+)(?=\s+{_NUMBER}\s)", re.I), ("have",))]
_AFTER_ME = re.compile(_START + rf"(quiz|test|make|give)\s+(?:{_ME})\b", re.I)


@lru_cache(maxsize=1)
def _course_words() -> tuple[str, ...]:
    return tuple(w for w in course_terms._frequencies()[0] if len(w) > 2 and course_terms.is_course_term(w))


def is_doubtful(word: str) -> bool:
    """True for a word of 3+ letters that is not in the course and unknown or very rare in English ("quz", "yest")."""
    if len(word) < settings.SPELL_MIN_WORD_LENGTH or word in _SKIP or word in settings.SPELL_PROTECTED_TERMS:
        return False
    course, _, english, _ = course_terms._frequencies()
    return not course[word] and english[word] < settings.COMMAND_RARE_WORD_MAX


@lru_cache(maxsize=4096)
def _nearest(word: str, vocabulary: tuple[str, ...]) -> str | None:
    """The closest request word, or None when none is close enough or a course term is at least as close."""
    allowed = 1 if len(word) < settings.COMMAND_TWO_SLIPS_MIN_LETTERS else 2
    found = min(((distance(word, v), v[0] != word[0], n) for n, v in enumerate(vocabulary)), default=None)
    if found is None or found[0] > allowed:
        return None
    if any(distance(word, term) <= found[0] for term in _course_words() if term not in vocabulary):
        return None
    return vocabulary[found[2]]


def repair(text: str, vocabulary: tuple[str, ...] = settings.COMMAND_WORDS) -> str:
    """The message with its request words put right; the same text when nothing is doubtful."""
    def fix(match: re.Match) -> str:
        word = match.group(0).lower()
        if word in vocabulary:
            return match.group(0)
        if word in settings.COMMAND_SHORTHAND:
            return settings.COMMAND_SHORTHAND[word]
        return (_nearest(word, vocabulary) if is_doubtful(word) else None) or match.group(0)

    text = WORD.sub(fix, text)
    for joined, apart in settings.COMMAND_JOINED.items():          # "quizme" is itself a listed word, so it is reached with a slip too
        text = re.sub(rf"\b{joined}\b", apart, text, flags=re.I)
    if vocabulary is settings.COMMAND_WORDS:
        for pattern, words in _PLACES:
            match = pattern.search(text)
            if match and match.group(2).lower() not in words:
                near = min(words, key=lambda w: distance(match.group(2).lower(), w))
                if distance(match.group(2).lower(), near) == 1:
                    text = text[:match.start(2)] + near + text[match.end(2):]
        text = _AFTER_ME.sub(r"\1\2 me", text)
    return text

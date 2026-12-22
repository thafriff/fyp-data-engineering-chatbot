"""
Spelling corrector for the retrieval query.

Typos such as "whst is olap" lower the embedding similarity enough to fall below the relevance threshold, so the
question wrongly gets the "not in the course materials" fallback. This module corrects obvious misspellings in the
text that is EMBEDDED for the search; the original message is kept for display, history and the LLM prompt.

Offline: pyspellchecker's English word list, extended with every word that occurs in the course chunks (weighted up),
so domain terms are treated as correct and typos of them are corrected towards the course term.
"""

import json
import re
from collections import Counter

from spellchecker import SpellChecker

from config import settings
from src.core import phrases

# Letters-only words (an apostrophe inside is allowed: "what's"); everything else is left exactly as typed.
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
WORD = _WORD      # shared with search_text.py, so the typed and corrected words line up one to one


# Common Malay words are left as typed, never "corrected" into English ("apa itu" -> "api it"; settings.SPELL_SKIP_WORDS).
# 2026-12-05: the follow-up words are left as typed too ("senang sikit" -> "penang sikit" made a follow-up look like a new topic).
_SKIP = set(settings.SPELL_SKIP_WORDS) | set(settings.FOLLOWUP_REFERBACK_WORDS)


class _RememberingChecker(SpellChecker):
    """pyspellchecker that remembers the candidates of a word: the same word is checked several times per message, and a long unknown
    word takes about a second each time. The results are the same."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.remembered = {}

    def candidates(self, word):
        if word not in self.remembered:
            if len(self.remembered) >= settings.SPELL_REMEMBER_WORDS:
                self.remembered.clear()
            self.remembered[word] = super().candidates(word)
        return self.remembered[word]


class SpellCorrector:
    """Built once (a few seconds: reads the course vocabulary), then corrects queries in about a millisecond."""

    def __init__(self):
        """Load the English dictionary and add the course vocabulary and the protected domain terms."""
        self.checker = _RememberingChecker(distance=settings.SPELL_MAX_EDIT_DISTANCE)
        chunks = json.loads(settings.CHUNKS_FILE.read_text(encoding="utf-8"))
        course_counts = Counter(w.lower() for c in chunks for w in _WORD.findall(c["text"]) if len(w) > 1)
        self.course_words = frozenset(course_counts)
        self.checker.word_frequency.load_json(
            {w: n * settings.SPELL_COURSE_WORD_WEIGHT for w, n in course_counts.items()})
        self.checker.word_frequency.load_words(settings.SPELL_PROTECTED_TERMS)

    def correct(self, text: str, keep: frozenset[str] = frozenset()) -> str:
        """Return text with unknown words replaced by their most likely correction; known words, short words,
        words typed in ALL CAPS (acronyms such as CSS, FIFA; not when the whole message is in capitals) and words with no good candidate are left unchanged.
        keep: more words that are right as they are (lower case): those of the student's own file."""
        words = _WORD.findall(text)
        if len(words) >= settings.SPELL_SHOUT_MIN_WORDS and all(w.isupper() for w in words):
            text = text.lower()                    # "WHAT IS A SNOWFALKE SHCEMA": the whole message in capitals

        beside = {m.start(): (before, after) for m, before, after in phrases.neighbours(text)}

        def fix(match: re.Match) -> str:
            word = match.group(0)
            lower = word.lower()
            if (len(lower) < settings.SPELL_MIN_WORD_LENGTH or word.isupper() or lower in self.checker
                    or lower in _SKIP or lower in keep):
                return word
            from src.core import course_terms                # here: course_terms imports this module's WORD
            best = self.checker.correction(lower)
            if best and best not in self.course_words:       # "nosl" -> "nosql", not "nose": a course term that is as close wins
                terms = [c for c in self.checker.candidates(lower) or () if course_terms.is_course_term(c)]
                best = max(terms, key=lambda c: self.checker.word_frequency[c]) if terms else best
            if settings.PHRASE_CONTEXT_ENABLED:              # "star chem" -> "star schema", not "star them" (phrases.py)
                in_phrase = phrases.best(lower, *beside.get(match.start(), (None, None)))
                if in_phrase and (not best or in_phrase[1] > phrases.plain_score(lower, best, course_terms.is_course_term(best))):
                    return in_phrase[0]
            return best if best else word

        return _WORD.sub(fix, text)

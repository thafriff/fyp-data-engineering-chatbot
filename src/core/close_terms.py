"""
Close terms: real-word and split-word confusions the spelling corrector cannot catch (author, 2026-12-06: "data leak" meant
"data lake"). Every word of "pipe line", "star scheme" or "quarry" is a real English word, so a dictionary corrector leaves them
alone. This module reads the reviewed table settings.CLOSE_TERMS_FILE (generated from the knowledge base, approved by the author
row by row) and offers two operations:

- apply_auto(text): fixes the table's "auto" rows (split words and phrases with no meaning of their own) in a search text;
  RagPipeline.search_text calls it before spelling correction and keeps the result only when it scores higher.
- suggest_rows(message, search): the "suggest" rows (real words such as "leak" or "quarry") found in a message, for the
  "Did you mean ...?" button after a fallback (suggest.py). A row whose guard words appear in the message is skipped, so
  "how do I prevent a data leak" gets no "data lake" suggestion.

Pure text operations: no model call and no search here.
"""

import json
import re
from functools import lru_cache

from config import settings

_WORDS = re.compile(r"[a-z0-9]+")


@lru_cache(maxsize=1)
def table() -> dict:
    """The reviewed table: {"meta", "rows": [{typed, term, kind, action, guard_words, ...}], "protected_pairs": [{a, b, source}]}."""
    return json.loads(settings.CLOSE_TERMS_FILE.read_text(encoding="utf-8"))


def _pattern(typed: str) -> re.Pattern:
    """typed as whole words, any case, any run of spaces between its words; never part of a longer word or a hyphenated term."""
    return re.compile(r"(?<![\w-])" + r"\s+".join(re.escape(w) for w in typed.split()) + r"(?![\w-])", re.IGNORECASE)


@lru_cache(maxsize=1)
def protected() -> frozenset:
    """The protected pairs as frozensets of their two texts (lower case)."""
    return frozenset(frozenset((p["a"].lower(), p["b"].lower())) for p in table()["protected_pairs"])


@lru_cache(maxsize=2)
def rows(action: str) -> tuple:
    """(row, compiled pattern) for every row with this action, longest typed text first (so "data where house" wins over
    "where house"); a row whose typed text and term form a protected pair is never used."""
    found = [r for r in table()["rows"] if r["action"] == action
             and frozenset((r["typed"].lower(), r["term"].lower())) not in protected()]
    return tuple((r, _pattern(r["typed"])) for r in sorted(found, key=lambda r: -len(r["typed"])))


def apply_auto(text: str) -> tuple[str, list[tuple[str, str]]]:
    """text with every auto row's typed text replaced by its term, and the (as typed, term) pairs replaced, in order of
    appearance. ("star scheme vs snow flake" -> "star schema vs snowflake", [("star scheme", "star schema"), ("snow flake",
    "snowflake")]). Unchanged text and [] when nothing matches."""
    pairs: list[tuple[int, str, str]] = []
    for row, pattern in rows("auto"):
        def fix(match: re.Match, term=row["term"]) -> str:
            pairs.append((match.start(), match.group(0), term))
            return term
        text = pattern.sub(fix, text)
    return text, [(typed, term) for _, typed, term in sorted(pairs)]


def suggest_rows(message: str, search: str) -> list[dict]:
    """The suggest rows found in the search text (longest first, no two overlapping), skipping a row when one of its guard words
    is a word of the message."""
    words = set(_WORDS.findall((message or "").lower()))
    found, taken = [], []
    for row, pattern in rows("suggest"):
        if words & set(row["guard_words"]):
            continue
        spans = [m.span() for m in pattern.finditer(search or "")]
        if spans and not any(a < tb and ta < b for a, b in spans for ta, tb in taken):
            found.append(row)
            taken += spans
    return found


def replace(text: str, chosen: list[dict]) -> str | None:
    """text with each chosen row's typed text replaced by its term, or None when one of them is not in text."""
    for row in chosen:
        pattern = _pattern(row["typed"])
        if not pattern.search(text):
            return None
        text = pattern.sub(row["term"], text)
    return text


def hint_pairs(pairs: list[tuple[str, str]], excerpts: list[str]) -> list[tuple[str, str]]:
    """The auto pairs to name in the model's "Assuming you mean ..." hint: all of them when every term appears as a whole phrase in
    the retrieved excerpts (the spelling hint's own rule), else none."""
    text = "\n".join(excerpts).lower()
    ok = pairs and all(_pattern(term).search(text) for _, term in pairs)
    return list(pairs) if ok else []

"""
Typo coverage of the existing spelling corrector (src/core/spelling.py) on the domain term list (author's request, 2026-12-06).
Non-word typos are NOT in the close-term table: the corrector already handles them, so this script measures how well it does.

For every word (4+ letters, letters only) of the 461 domain terms in evaluation/features/runs/close_terms_draft.json (run
generate_draft.py first), it makes typos that are NOT real words (not in the corrector's own dictionary) and checks whether the
corrector restores the word exactly:
  - one-letter typos: EVERY variant of each kind (a letter dropped, two neighbours swapped, a letter changed, a letter added);
  - two-letter typos: a seeded random sample (seed 42) of two one-letter edits, SAMPLE_TWO per word.
A typo the corrector turns into a DIFFERENT real word is "wrong"; one left as typed is "unchanged". Words typed in ALL CAPS and
words under 3 letters are never corrected by design, so all typos here are lower case.
Writes evaluation/features/runs/typo_coverage.json (Git ignored). No model, no search.

Usage (from the project root):   venv\\Scripts\\python evaluation\\close_terms\\typo_coverage.py
"""

import json
import random
import string
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from src.core.spelling import SpellCorrector  # noqa: E402

DRAFT = ROOT / "evaluation" / "features" / "runs" / "close_terms_draft.json"
OUT = ROOT / "evaluation" / "features" / "runs" / "typo_coverage.json"
SAMPLE_TWO = 10
SEED = 42
L = string.ascii_lowercase


def edits(word: str) -> dict[str, set[str]]:
    """Every one-letter edit of word, by kind."""
    s = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    return {"dropped": {a + b[1:] for a, b in s if b},
            "swapped": {a + b[1] + b[0] + b[2:] for a, b in s if len(b) > 1},
            "changed": {a + c + b[1:] for a, b in s if b for c in L},
            "added": {a + c + b for a, b in s for c in L}}


def main() -> None:
    terms = [t["term"] for t in json.loads(DRAFT.read_text(encoding="utf-8"))["terms"]]
    words = sorted({w for t in terms for w in t.split() if len(w) >= 4 and w.isalpha()})
    speller = SpellCorrector()
    known = speller.checker
    rng = random.Random(SEED)
    tally = {k: Counter() for k in ("dropped", "swapped", "changed", "added", "two letters")}
    examples = {k: [] for k in tally}
    started = time.time()
    for word in words:
        one = edits(word)
        batches = {kind: sorted(v - {word}) for kind, v in one.items()}
        flat = sorted(set().union(*one.values()) - {word})
        two = {rng.choice(sorted(edits(rng.choice(flat)).get(rng.choice(list(one)), {word}))) for _ in range(SAMPLE_TWO * 3)}
        batches["two letters"] = sorted(t for t in two if t != word)[:SAMPLE_TWO]
        for kind, typos in batches.items():
            for typo in typos:
                if typo in known:                      # a real word: that is a close term, not a typo for the corrector
                    tally[kind]["real word (not tested)"] += 1
                    continue
                fixed = speller.correct(typo)
                outcome = "restored" if fixed == word else "unchanged" if fixed == typo else "wrong"
                tally[kind][outcome] += 1
                if outcome == "wrong" and len(examples[kind]) < 12:
                    examples[kind].append(f"{typo} -> {fixed} (meant {word})")
    report = {"words": len(words), "seconds": round(time.time() - started), "sample_two_per_word": SAMPLE_TWO, "seed": SEED,
              "tally": {k: dict(v) for k, v in tally.items()}, "wrong_examples": examples}
    for kind, t in tally.items():
        tested = t["restored"] + t["unchanged"] + t["wrong"]
        report.setdefault("rates", {})[kind] = {"tested": tested, "restored %": round(100 * t["restored"] / tested, 1),
                                                "wrong %": round(100 * t["wrong"] / tested, 1),
                                                "unchanged %": round(100 * t["unchanged"] / tested, 1)}
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("words", "seconds", "rates")}, indent=1))
    for kind, ex in examples.items():
        print(kind, ex[:6])


if __name__ == "__main__":
    main()

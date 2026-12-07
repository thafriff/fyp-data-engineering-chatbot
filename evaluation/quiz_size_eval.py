"""
Quiz size choice (3 / 5 / 10), deterministic part: parsing, rounding, the local cap, the excerpts per size and that a request
without a size is read exactly as before. Cases hashed BEFORE the code: evaluation/quiz_size_cases.json (+ .sha256). No model is
called. The paid part (live quizzes) is evaluation/quiz_count_check.py --size.

Usage (from the project root):   venv\Scripts\python evaluation\quiz_size_eval.py
"""

import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from config import settings  # noqa: E402
from src.core import quiz  # noqa: E402
from src.core.search_text import remove_leading  # noqa: E402

CASES = PROJECT_ROOT / "evaluation" / "quiz_size_cases.json"
HASH = PROJECT_ROOT / "evaluation" / "quiz_size_cases.sha256"


def main() -> None:
    digest, _ = HASH.read_text(encoding="utf-8").split(maxsplit=1)
    if hashlib.sha256(CASES.read_bytes()).hexdigest() != digest:
        sys.exit("HASH MISMATCH: quiz_size_cases.json changed after it was hashed")
    data = json.loads(CASES.read_text(encoding="utf-8"))
    for group in ("size_cases", "size_held_out"):
        ok = 0
        for case in data[group]:
            text = remove_leading(case["text"])
            got = {"topic": quiz.detect(text), "requested": quiz.requested_size(text), "size": quiz.size_for(quiz.requested_size(text))}
            want = {k: case[k] for k in got}
            ok += got == want
            print(f"{case['id']:5} {'PASS' if got == want else 'FAIL'} {case['text']!r} -> {got}" + ("" if got == want else f"  expected {want}"))
        print(f"{group}: {ok}/{len(data[group])}\n")
    ok = 0
    for case in data["local_cases"]:
        used, note = quiz.fit_size(case["size"], case["model"])
        good = used == case["used"] and bool(note) == case["note"]
        ok += good
        print(f"{case['id']:5} {'PASS' if good else 'FAIL'} size {case['size']} on {case['model']} -> {used}, note {note!r}")
    print(f"local_cases: {ok}/{len(data['local_cases'])}\n")
    before = data["default_unchanged"]["before"]
    changed = {m: (b, quiz.detect(remove_leading(m))) for m, b in before.items() if quiz.detect(remove_leading(m)) != b}
    print(f"default_unchanged: {len(before) - len(changed)}/{len(before)}" + (f"  CHANGED {changed}" if changed else ""))
    shape = settings.QUIZ_SIZES[settings.QUIZ_DEFAULT_SIZE]
    print("default size 3 shape unchanged:", (shape["mcq"], shape["short"], shape["top_k"], shape["max_tokens"]) ==
          (settings.QUIZ_MCQ_COUNT, settings.QUIZ_SHORT_COUNT, None, settings.QUIZ_MAX_OUTPUT_TOKENS))


if __name__ == "__main__":
    main()

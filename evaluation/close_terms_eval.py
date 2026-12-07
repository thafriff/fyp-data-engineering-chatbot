"""
Evaluation of the close-term check (config/close_terms.json; src/core/close_terms.py, suggest.py) against the test set written and
hashed BEFORE the code (evaluation/close_terms_cases.json; hashes in evaluation/close_terms_cases.sha256).

No model is called: retrieval, routing and the hint are deterministic, and a fake model "answers" when generation is reached
(the intent classifier is replaced by REAL_QUESTION, as in the other offline checks). Also checks that none of the 100 evaluation
questions changes its search text or route with the feature on vs off. Writes evaluation/features/runs/close_terms_eval.json
(Git ignored).

Usage (from the project root):   venv\\Scripts\\python evaluation\\close_terms_eval.py
"""

import hashlib
import json
import sys
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from config import settings  # noqa: E402
from src.core import intent, llm  # noqa: E402
from src.core.rag import RagPipeline  # noqa: E402

CASES = PROJECT_ROOT / "evaluation" / "close_terms_cases.json"
HASHES = PROJECT_ROOT / "evaluation" / "close_terms_cases.sha256"
OUT = PROJECT_ROOT / "evaluation" / "features" / "runs" / "close_terms_eval.json"


def verify_hashes() -> None:
    """Stop unless the case file (and the table it was written against) still match the hashes recorded before the code."""
    for line in HASHES.read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        actual = hashlib.sha256((PROJECT_ROOT / name.lstrip("*")).read_bytes()).hexdigest()
        if actual != digest:
            sys.exit(f"HASH MISMATCH: {name} changed after the cases were hashed")


def run(pipeline: RagPipeline, message: str) -> dict:
    """Route + retrieve one message with a fake model; returns search text, top score, fallback, suggestion and the hint line."""
    seen = {}

    def fake_stream(question, chunks, model=None, corrections=None, **kw):
        seen["hint"] = llm.spelling_hint(corrections)
        return iter(["ANSWERED"])

    with mock.patch.object(intent, "classify", lambda m: "REAL_QUESTION"), \
         mock.patch.object(llm, "stream_generate", fake_stream):
        result = pipeline.answer(message, model=settings.DEV_LLM_MODEL)
        "".join(result.answer_stream)
    return {"search": pipeline.search_text(message), "top": round(pipeline._top_score(message), 3),
            "route": result.routing.path if result.routing else None, "fallback": result.used_fallback,
            "suggestion": result.suggestion, "hint": seen.get("hint", "")}


def check(case: dict, on: dict, off: dict) -> list[str]:
    """The failed expectations of one case ([] = pass)."""
    e, fails = case["expect"], []
    for text in e.get("search_contains", []):
        if text not in on["search"].lower():
            fails.append(f"search lacks '{text}'")
    if e.get("search_unchanged") and on["search"] != off["search"]:
        fails.append(f"search changed: '{off['search']}' -> '{on['search']}'")
    if "fallback" in e and on["fallback"] != e["fallback"]:
        fails.append(f"fallback {on['fallback']} (expected {e['fallback']}; top {on['top']})")
    if "suggestion" in e and on["suggestion"] != e["suggestion"]:
        fails.append(f"suggestion {on['suggestion']!r} (expected {e['suggestion']!r})")
    for text in e.get("hint_contains", []):
        if text not in on["hint"].lower():
            fails.append(f"hint lacks '{text}' (hint: {on['hint'][:120]!r})")
    return fails


def main() -> None:
    verify_hashes()
    pipeline = RagPipeline()
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    rows, groups = [], {}
    for case in cases:
        on = run(pipeline, case["message"])
        with mock.patch.object(settings, "CLOSE_TERMS_ENABLED", False):
            off = {"search": pipeline.search_text(case["message"])}
        fails = check(case, on, off)
        rows.append({"id": case["id"], "group": case["group"], "message": case["message"], "result": on, "fails": fails})
        g = groups.setdefault(case["group"], [0, 0])
        g[0] += not fails
        g[1] += 1
        print(f"{case['id']} {'PASS' if not fails else 'FAIL'} {case['message']!r}: {on['search']!r} top {on['top']} "
              f"fallback {on['fallback']} suggestion {on['suggestion']!r}" + (f"  <- {'; '.join(fails)}" if fails else ""))
    # The 100 evaluation questions: search text and route identical with the feature on and off.
    questions = json.loads(settings.TEST_QUESTIONS_FILE.read_text(encoding="utf-8")) if hasattr(settings, "TEST_QUESTIONS_FILE") \
        else json.loads((PROJECT_ROOT / "evaluation" / "test_questions.json").read_text(encoding="utf-8"))
    questions = questions if isinstance(questions, list) else questions["questions"]
    changed = []
    with mock.patch.object(intent, "classify", lambda m: "REAL_QUESTION"):
        for q in questions:
            on = (pipeline.search_text(q["question"]), intent.route(q["question"], clean=pipeline.search_text).path)
            with mock.patch.object(settings, "CLOSE_TERMS_ENABLED", False):
                off = (pipeline.search_text(q["question"]), intent.route(q["question"], clean=pipeline.search_text).path)
            if on != off:
                changed.append({"id": q.get("id"), "on": on, "off": off})
    summary = {g: f"{p}/{n}" for g, (p, n) in groups.items()}
    print("\nGROUPS:", summary)
    print(f"EVALUATION QUESTIONS changed (search text or route): {len(changed)} of {len(questions)}", changed or "")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"summary": summary, "eval_questions_changed": changed, "cases": rows}, indent=1,
                              ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

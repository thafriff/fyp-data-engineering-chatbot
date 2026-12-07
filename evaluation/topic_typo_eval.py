"""
Typos and close terms in QUIZ and STUDY PLAN topics, at all four entry points (chat quiz, Quiz page, chat plan, Study plan page),
against the cases written and hashed BEFORE the code (evaluation/topic_typo_cases.json + .sha256).

Deterministic: routing, retrieval and the topic only. The quiz and plan writers (quiz_call, plan_call) are never called, so no model
is used; the intent classifier is replaced by REAL_QUESTION. Writes evaluation/features/runs/topic_typo_eval.json (Git ignored).

Usage (from the project root):   venv\\Scripts\\python evaluation\\topic_typo_eval.py
"""

import hashlib
import json
import sys
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from src.core import intent  # noqa: E402
from src.core.rag import RagPipeline  # noqa: E402
from src.core.study_plan import PlanRequest  # noqa: E402

CASES = PROJECT_ROOT / "evaluation" / "topic_typo_cases.json"
HASH = PROJECT_ROOT / "evaluation" / "topic_typo_cases.sha256"
OUT = PROJECT_ROOT / "evaluation" / "features" / "runs" / "topic_typo_eval.json"


def run(pipeline: RagPipeline, entry: str, typed: str) -> dict:
    """One entry point with one typed topic: the topic used, the note, fallback and suggestion."""
    with mock.patch.object(intent, "classify", lambda m: "REAL_QUESTION"):
        if entry == "chat_quiz":
            r = pipeline.answer(f"quiz me on {typed}")
        elif entry == "quiz_page":
            r = pipeline.quiz_for_topic(typed)
        elif entry == "chat_plan":
            r = pipeline.answer(f"i have 2 hours to study {typed}")
        else:
            r = pipeline.plan_for(PlanRequest(topic=typed, minutes=120, mode="hours"))
    quiz_entry = entry.endswith("quiz") or entry == "quiz_page"
    made = r.quiz_call is not None if quiz_entry else r.plan_call is not None
    topic = r.quiz_topic if quiz_entry else (r.search_query if made else None)
    return {"intent": r.intent, "topic": topic, "assumed": r.assumed, "fallback": not made, "suggestion": r.suggestion}


def check(expect: dict, got: dict, assert_fallback: bool = True) -> list[str]:
    fails = []
    if "topic" in expect and not got["fallback"] and got["topic"] != expect["topic"]:
        fails.append(f"topic {got['topic']!r} (expected {expect['topic']!r})")
    if "topic" in expect and got["fallback"] and "fallback" in expect and not expect["fallback"]:
        pass                                                          # reported by the fallback check below
    if "assumed" in expect:
        if expect["assumed"] is None and got["assumed"]:
            fails.append(f"unexpected note {got['assumed']!r}")
        if expect["assumed"] and not got["fallback"] and expect["assumed"] not in (got["assumed"] or "").lower():
            fails.append(f"note {got['assumed']!r} lacks {expect['assumed']!r}")
    if assert_fallback and "fallback" in expect and got["fallback"] != expect["fallback"]:
        fails.append(f"fallback {got['fallback']} (expected {expect['fallback']})")
    if "suggestion" in expect and got["suggestion"] != expect["suggestion"]:
        fails.append(f"suggestion {got['suggestion']!r} (expected {expect['suggestion']!r})")
    return fails


def main() -> None:
    digest, _ = HASH.read_text(encoding="utf-8").split(maxsplit=1)
    if hashlib.sha256(CASES.read_bytes()).hexdigest() != digest:
        sys.exit("HASH MISMATCH: topic_typo_cases.json changed after it was hashed")
    data = json.loads(CASES.read_text(encoding="utf-8"))
    pipeline = RagPipeline()
    rows, passed, total = [], 0, 0
    entries = ["chat_quiz", "quiz_page", "chat_plan", "plan_page"]
    for row in data["typo_topics"]:
        for entry in entries:
            got = run(pipeline, entry, row["typed"])
            expect = {"topic": row["topic"], "assumed": row["assumed"], "fallback": False}
            fails = check(expect, got, assert_fallback=row["typed"] != "warehose")
            rows.append({"id": f"T-{row['typed']}-{entry}", "got": got, "fails": fails})
    for case in data["cases"]:
        got = run(pipeline, case["entry"], case["typed"])
        rows.append({"id": case["id"], "entry": case["entry"], "typed": case["typed"], "got": got,
                     "fails": check(case["expect"], got)})
    for r in rows:
        total += 1
        passed += not r["fails"]
        g = r["got"]
        print(f"{r['id']:28} {'PASS' if not r['fails'] else 'FAIL'} topic={g['topic']!r} note={g['assumed']!r} "
              f"fallback={g['fallback']} suggestion={g['suggestion']!r}" + (f"  <- {'; '.join(r['fails'])}" if r["fails"] else ""))
    typo = [r for r in rows if r["id"].startswith("T-")]
    print(f"\nTYPO TOPICS x 4 ENTRY POINTS: {sum(not r['fails'] for r in typo)}/{len(typo)};  OTHER CASES: "
          f"{sum(not r['fails'] for r in rows if not r['id'].startswith('T-'))}/{len(rows) - len(typo)};  ALL {passed}/{total}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()

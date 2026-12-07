"""
Checks the study plan fixes of 2026-12-07 against evaluation/plan_fix_cases.json (written and hashed BEFORE the fix; the hash is
checked first). No model call: plans are built by code only (study_plan.build), the model writes goals and questions later.

    venv\\Scripts\\python evaluation\\plan_fix_eval.py            (prints every failure, then a summary per group)
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import settings  # noqa: E402
from src.core import study_plan  # noqa: E402
from src.core.retriever import RetrievedChunk  # noqa: E402
from src.core.study_plan import PlanRequest  # noqa: E402

CASES = ROOT / "evaluation" / "plan_fix_cases.json"
HASH = ROOT / "evaluation" / "plan_fix_cases.sha256"


def check_hash() -> None:
    """Stop if the case file changed after it was hashed."""
    expected = HASH.read_text(encoding="utf-8").split()[0]
    actual = hashlib.sha256(CASES.read_bytes()).hexdigest()
    if actual != expected:
        sys.exit(f"plan_fix_cases.json changed after it was hashed ({actual[:8]} != {expected[:8]})")


def lengths_problem(lengths: list[int], budget: int) -> str | None:
    """None when the session lengths keep the rules; else what is wrong."""
    breaks = settings.PLAN_BREAK_MINUTES * (len(lengths) - 1)
    if max(lengths) > settings.PLAN_SESSION_MINUTES:
        return f"session over the cap: {lengths}"
    if budget >= settings.PLAN_MIN_SESSION_MINUTES and min(lengths) < settings.PLAN_MIN_SESSION_MINUTES:
        return f"session under the minimum: {lengths}"
    if sum(lengths) + breaks > budget:
        return f"over the budget: {lengths} + {breaks} min of breaks > {budget}"
    return None


def plan_problem(plan: dict) -> str | None:
    """None when every session of a built plan is within the cap and its items add up to it."""
    for s in plan["sessions"]:
        if s["minutes"] > settings.PLAN_SESSION_MINUTES:
            return f"session {s['n']} is {s['minutes']} min"
        if sum(i["minutes"] for i in s["items"]) != s["minutes"]:
            return f"session {s['n']}: items add up to {sum(i['minutes'] for i in s['items'])}, not {s['minutes']}"
    return None


def fake_chunk(n: int, title: str, text: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=f"X-{n:04d}", score=score, text=text, source_id="S99", source_name="Test", source_type="course_notes",
                          section=title, page=None, file=None, topic=None)


def main() -> None:
    check_hash()
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    results: dict[str, list[bool]] = {}

    def record(group: str, case_id: str, ok: bool, detail: str = "") -> None:
        results.setdefault(group, []).append(ok)
        if not ok:
            print(f"FAIL {group} {case_id}: {detail}")

    # 1. the cap
    for budget in cases["cap"]["hours_budgets"]:
        problem = lengths_problem(study_plan.session_lengths(budget), budget)
        record("cap_lengths", f"{budget} min", problem is None, problem or "")
    for per_day in cases["cap"]["days_minutes_per_day"]:
        problem = lengths_problem(study_plan.session_lengths(per_day), per_day)
        record("cap_lengths", f"{per_day} min a day", problem is None, problem or "")
    from src.core.rag import RagPipeline          # the real plans need the index (loaded once)
    pipeline = RagPipeline()
    real = {}
    for case in cases["cap"]["real_plans"]:
        if case["mode"] == "days":
            request = PlanRequest(topic=case["topic"], minutes=case["days"] * case["minutes_per_day"], mode="days",
                                  days=case["days"], minutes_per_day=case["minutes_per_day"], per_day_given=True)
        else:
            request = PlanRequest(topic=case["topic"], minutes=case["minutes"], mode="hours")
        chunks = study_plan.gather(request.topic, pipeline.plan_search)
        plan = study_plan.build(request, chunks, lambda cid: pipeline.course.chunks[cid]["difficulty"])
        real[case["id"]] = plan
        problem = plan_problem(plan)
        record("cap_real_plans", case["id"], problem is None, problem or "")

    # 2. titles
    for case in cases["titles"]:
        got = study_plan.section_title(case["section"])[0]
        record("titles", case["id"], got == case["out"], f"{got!r} != {case['out']!r}")
    shown = [i["title"] for p in real.values() for s in p["sessions"] for i in s["items"]]
    numbered = [t for t in shown if study_plan.strip_number(t) != t]
    record("titles", "real plans: no numbered title", not numbered, str(numbered))

    # 3. resources
    for case in cases["skip"]["by_title"]:
        got = study_plan.is_resources(case["title"], ["Some real material about the topic, explained in a sentence."])
        record("skip", case["id"], got == case["skip"], f"{case['title']!r} skip={got}")
    for case in cases["skip"]["by_content"]:
        got = study_plan.is_resources(case["title"], case["texts"])
        record("skip", case["id"], got == case["skip"], f"{case['title']!r} skip={got}")
    prose = "A section of real course material, explained in full sentences about the topic and its parts."
    chunks = [fake_chunk(0, "Resources", "- [Docs](https://example.org/docs)\n- [Video](https://example.org/v)", 0.95)]
    chunks += [fake_chunk(n, f"Real section {n}", prose, 0.90 - n / 100) for n in range(1, 9) for _ in range(3)]
    chunks = [fake_chunk(i, c.section, c.text, c.score) for i, c in enumerate(chunks)]     # unique IDs
    plan = study_plan.build(PlanRequest(topic="test", minutes=90, mode="hours"), chunks, lambda cid: "beginner")
    titles = [i["title"] for s in plan["sessions"] for i in s["items"]] + [m["title"] for m in plan["more_time"]]
    record("skip", "SP01", "Resources" not in titles and all(t.startswith(("Real section", "Review")) for t in titles), str(titles))
    record("skip", "real plans: no resources item", not [t for t in shown if study_plan.is_resources(t, [])], str(shown))

    # 4. plurals
    def note(sections: int) -> str:
        groups = [fake_chunk(n, f"Section {n}", prose, 0.9) for n in range(sections)]
        return study_plan.build(PlanRequest(topic="x", minutes=600, mode="hours"), groups, lambda cid: "beginner")["note"]
    from src.app import plan_view
    for case in cases["plural"]:
        if case["call"] == "note":
            text = note(case["sections"])
        elif case["call"] == "more_time":
            text = f"If you have more time · {study_plan.plural(case['count'], 'more section')}"
            source = (ROOT / "src" / "app" / "plan_view.py").read_text(encoding="utf-8")
            text = text if "plural(len(plan['more_time']), 'more section')" in source else "more section(s)"
        elif case["call"] == "budget_days":
            text = plan_view._budget({"mode": "days", "days": case["days"], "minutes_per_day": 120, "per_day_given": True})
        elif case["call"] == "markdown_days":
            text = study_plan.to_markdown({**real["P05"], "days": case["days"]})
        else:
            text = "\n".join(study_plan.to_markdown(p) + p["note"] + plan_view._budget(p) for p in real.values())
            for name in ("src/core/study_plan.py", "src/app/plan_view.py", "src/app/pages/1_Study_plan.py"):
                code = (ROOT / name).read_text(encoding="utf-8")
                text += "\n".join(line for line in code.splitlines() if "(s)" in line and 'f"' in line)
        ok = case["contains"] in text if "contains" in case else case["contains_not"] not in text
        record("plural", case["id"], ok, text[:160].replace("\n", " | "))

    print()
    for group, oks in results.items():
        print(f"{group}: {sum(oks)}/{len(oks)}")
    print("P01 (the author's ETL 3-hour plan):")
    for s in real["P01"]["sessions"]:
        print(f"  Session {s['n']} · {s['minutes']} min: " + "; ".join(f"{i['title']} {i['minutes']}" for i in s["items"]))
    print(f"  note: {real['P01']['note']}")


if __name__ == "__main__":
    main()

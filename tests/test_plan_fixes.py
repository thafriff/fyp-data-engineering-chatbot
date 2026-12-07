"""
Offline tests for the study plan fixes of 2026-12-07 (the author's ETL 3-hour plan): no session over the 45-minute cap, no leading
section numbers in titles, no study time for resource / link-list sections, and proper plurals. The hashed cases are checked by
evaluation/plan_fix_eval.py (real retrieval); these tests need no index and no model.

Run from the project root:  venv\\Scripts\\python tests\\test_plan_fixes.py
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from config import settings  # noqa: E402
from src.core import study_plan  # noqa: E402
from src.core.retriever import RetrievedChunk  # noqa: E402
from src.core.study_plan import PlanRequest  # noqa: E402

PROSE = "A section of real course material, explained in full sentences about the topic and its parts."


def chunks_for(sections: dict[str, tuple[int, float, str]]) -> list[RetrievedChunk]:
    """Fake retrieved chunks: {title: (how many chunks, score, text)}."""
    out = []
    for title, (count, score, text) in sections.items():
        for _ in range(count):
            out.append(RetrievedChunk(chunk_id=f"X-{len(out):04d}", score=score, text=text, source_id="S99", source_name="Test",
                                      source_type="course_notes", section=title, page=None, file=None, topic=None))
    return out


def build(minutes: int, sections: dict, mode: str = "hours", days: int = 1) -> dict:
    if mode == "days":
        request = PlanRequest(topic="t", minutes=minutes * days, mode="days", days=days, minutes_per_day=minutes, per_day_given=True)
    else:
        request = PlanRequest(topic="t", minutes=minutes, mode="hours")
    return study_plan.build(request, chunks_for(sections), lambda cid: "beginner")


class SessionCap(unittest.TestCase):
    def test_no_session_exceeds_the_cap_for_any_budget(self):
        """Every budget from 20 minutes to 40 hours: no session over 45, none under 20, breaks included it fits the budget."""
        for budget in range(settings.PLAN_MIN_MINUTES, settings.PLAN_MAX_HOURS * 60 + 1):
            lengths = study_plan.session_lengths(budget)
            self.assertLessEqual(max(lengths), settings.PLAN_SESSION_MINUTES, (budget, lengths))
            self.assertGreaterEqual(min(lengths), settings.PLAN_MIN_SESSION_MINUTES, (budget, lengths))
            self.assertLessEqual(sum(lengths) + settings.PLAN_BREAK_MINUTES * (len(lengths) - 1), budget, (budget, lengths))

    def test_three_hours_is_no_longer_54_minutes(self):
        self.assertEqual(study_plan.session_lengths(180), [38, 38, 37, 37])

    def test_built_plans_keep_the_cap_and_items_add_up(self):
        sections = {f"Section {n}": (n % 5 + 1, 0.9 - n / 100, PROSE) for n in range(12)}
        for minutes, mode, days in [(50, "hours", 1), (180, "hours", 1), (165, "hours", 1), (120, "days", 3), (90, "days", 2)]:
            plan = build(minutes, sections, mode, days)
            for s in plan["sessions"]:
                self.assertLessEqual(s["minutes"], settings.PLAN_SESSION_MINUTES, (minutes, mode, s["n"]))
                self.assertEqual(sum(i["minutes"] for i in s["items"]), s["minutes"], (minutes, mode, s["n"]))


class Titles(unittest.TestCase):
    def test_leading_numbers_removed(self):
        for typed, shown in [("2.  Ingestion Patterns", "Ingestion Patterns"), ("8.5 Data Lakes", "Data Lakes"),
                             ("Chapter 13 Database Development Process", "Database Development Process"),
                             ("6) Typical use cases", "Typical use cases"), ("2. A / 3. B", "A / B")]:
            self.assertEqual(study_plan.section_title(f"Parent > {typed}"), (shown, "Parent"))

    def test_numbers_that_are_part_of_the_name_stay(self):
        for title in ["3NF", "1NF vs 2NF", "03-data-warehouse", "5 Vs of Big Data", "Chapter 1", "Spark 3.0 features"]:
            self.assertEqual(study_plan.section_title(title)[0], title)


class Resources(unittest.TestCase):
    def test_resource_titles_and_link_lists_skipped(self):
        links = "- [Docs](https://example.org/docs)\n- [Video](https://example.org/v)\n- https://example.org/slack"
        self.assertTrue(study_plan.is_resources("Resources", [PROSE]))
        self.assertTrue(study_plan.is_resources("3. Further reading:", [PROSE]))
        self.assertTrue(study_plan.is_resources("Getting Started", [links]))
        self.assertFalse(study_plan.is_resources("Resource management", [PROSE]))
        self.assertFalse(study_plan.is_resources("Setup", [links, PROSE]))

    def test_a_resources_section_gets_no_time_even_when_it_scores_best(self):
        sections = {"Resources": (1, 0.95, PROSE)} | {f"Real {n}": (3, 0.9 - n / 100, PROSE) for n in range(8)}
        plan = build(90, sections)
        titles = [i["title"] for s in plan["sessions"] for i in s["items"]] + [m["title"] for m in plan["more_time"]]
        self.assertNotIn("Resources", titles)
        self.assertEqual(sum(s["minutes"] for s in plan["sessions"]), sum(i["minutes"] for s in plan["sessions"]
                                                                          for i in s["items"] if i["title"].startswith("Real")))


class Plurals(unittest.TestCase):
    def test_plural(self):
        self.assertEqual(study_plan.plural(1, "section"), "1 section")
        self.assertEqual(study_plan.plural(5, "section"), "5 sections")
        self.assertEqual(study_plan.plural(1.5, "hour"), "1.5 hours")

    def test_note_and_markdown(self):
        self.assertIn("in 1 section;", build(600, {"Only": (1, 0.9, PROSE)})["note"])
        plan = build(600, {f"S{n}": (1, 0.9, PROSE) for n in range(5)})
        self.assertIn("in 5 sections;", plan["note"])
        markdown = study_plan.to_markdown(build(90, {f"S{n}": (2, 0.9, PROSE) for n in range(3)}, "days", 1))
        self.assertIn("1 day x 1.5 hours a day", markdown)
        self.assertNotIn("(s)", markdown + plan["note"])


if __name__ == "__main__":
    unittest.main(verbosity=1)

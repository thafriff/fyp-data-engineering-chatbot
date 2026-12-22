"""
Offline tests for the study plan display fixes (author, 2026-12-08; DISPLAY ONLY, plans are generated exactly as before):
1. each sub-topic line says where to read it (source + page range, or the section for sources without pages, or compact citation
   runs such as [1-14]) instead of a long citation list; the numbered Sources list under the plan is unchanged;
2. an "Ask the chatbot" question is offered in one session only (a session that loses one shows fewer, no padding);
3. the question buttons sit in a container whose CSS keeps a wrapped question left-aligned;
4. reading inside the app: a "Read:" label, the source name linking to its free online copy, and a collapsed "Read this part" with
   the sub-topic's own excerpts in citation order and a licence line; text only for the licence-gated sources (S03 and S06 wait for
   the author's confirmation: link only) and for the student's own upload (no link).
No model is called.

Run from the project root:  venv\\Scripts\\python tests\\test_plan_display.py
"""

import copy
import json
import os
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.stdout.reconfigure(encoding="utf-8")
os.environ["HF_HUB_OFFLINE"] = "1"

from streamlit.testing.v1 import AppTest  # noqa: E402

from config import settings  # noqa: E402
from src.app import plan_view  # noqa: E402
from src.app.shared import sources_of  # noqa: E402
from src.core import intent, llm, study_plan  # noqa: E402

PLAN_PAGE = str(ROOT / "src" / "app" / "pages" / "1_Study_plan.py")
LONG_LIST = re.compile(r"\[\d+(, \d+){3,}\]")          # "[1, 2, 3, 4]" or longer: what the card must no longer show


def src(cid, name="OpenStax - Introduction to Computer Science", page=None, section="", kind="textbook", file=None):
    return {"chunk_id": cid, "source_name": name, "page": page, "section": section, "source_type": kind, "file": file,
            "score": 0.8, "text": "x"}


def item(title, *ids, **extra):
    return {"title": title, "minutes": 10, "chunk_ids": list(ids), **extra}


def session(n, questions, *items):
    return {"n": n, "day": None, "minutes": 45, "break_after": 0, "checkpoint": False, "goal": f"Goal {n}.",
            "questions": questions, "items": list(items)}


def plan_of(*sessions):
    return {"topic": "data warehousing", "mode": "hours", "days": 1, "minutes_per_day": 0, "per_day_given": False,
            "budget_minutes": 45 * len(sessions), "sessions": list(sessions), "more_time": [], "note": "", "chunk_ids": []}


class Ranges(unittest.TestCase):
    def test_compact_runs(self):
        self.assertEqual(plan_view.compact_ranges([1, 2, 3, 5, 7, 8]), "1-3, 5, 7-8")
        self.assertEqual(plan_view.compact_ranges(range(1, 15)), "1-14")
        self.assertEqual(plan_view.compact_ranges([4]), "4")
        self.assertEqual(plan_view.compact_ranges([3, 1, 2, 2]), "1-3")

    def test_pages(self):
        self.assertEqual(plan_view._pages_text([412]), "p. 412")
        self.assertEqual(plan_view._pages_text([410, 411, 412, 418]), "pp. 410-412, 418")
        self.assertEqual(plan_view._pages_text(list(range(410, 419))), "pp. 410-418")
        many = [1, 3, 5, 7, 9]                                     # more runs than PLAN_WHERE_MAX_PAGE_RUNS: first-last
        self.assertEqual(plan_view._pages_text(many), "pp. 1-9")


class WhereToRead(unittest.TestCase):
    def where(self, it, sources):
        by_id = {s["chunk_id"]: s for s in sources}
        numbers = {s["chunk_id"]: n for n, s in enumerate(sources, 1)}
        return plan_view.where_to_read(it, by_id, numbers)

    def test_pages_replace_a_long_citation_list(self):
        sources = [src(f"S04-{i:04d}", page=p) for i, p in enumerate(range(410, 419), 1)] + [src("S04-0100", page=430)]
        got = self.where(item("Data Warehousing", *[s["chunk_id"] for s in sources]), sources)
        self.assertEqual(got, "OpenStax - Introduction to Computer Science · pp. 410-418, 430")
        self.assertNotRegex(got, LONG_LIST)

    def test_a_source_without_pages_gives_its_section(self):
        s = src("S06-0001", "DataTalksClub - Data Engineering Zoomcamp", None,
                "03-data-warehouse > Data Warehouse and BigQuery > What is a data warehouse", "course_notes")
        self.assertEqual(self.where(item("What is a data warehouse", "S06-0001"), [s]),
                         "DataTalksClub - Data Engineering Zoomcamp · 03-data-warehouse › Data Warehouse and BigQuery")

    def test_a_section_that_is_only_the_title_gives_compact_numbers(self):
        sources = [src("S05-0001", "Data Engineering Wiki", None, "Data Warehouse", "wiki"),
                   src("S05-0002", "Data Engineering Wiki", None, "Data Warehouse", "wiki"),
                   src("S05-0003", "Data Engineering Wiki", None, "Data Warehouse", "wiki")]
        self.assertEqual(self.where(item("Data Warehouse", "S05-0001", "S05-0002", "S05-0003"), sources),
                         "Data Engineering Wiki [1-3]")

    def test_long_section_levels_are_cut(self):
        s = src("S05-0009", "Data Engineering Wiki", None, "Queue > " + "Queue (SQS) vs Message Broker / Log (Kafka) — Beginner "
                "Friendly > 5) Replay / backfill > Kafka", "wiki")
        got = self.where(item("Kafka", "S05-0009"), [s])
        level = got.split(" · ", 1)[1].split(" › ")
        self.assertEqual(len(level), settings.PLAN_WHERE_MAX_SECTION_LEVELS)
        self.assertTrue(all(len(p) <= settings.PLAN_WHERE_MAX_LEVEL_CHARS + 1 for p in level), level)
        self.assertTrue(level[1].endswith("…"))

    def test_more_sources_are_counted(self):
        sources = [src("A", "Source A", 1), src("B", "Source B", 2), src("C", "Source C", 3)]
        self.assertEqual(self.where(item("Mixed", "A", "B", "C"), sources), "Source A · p. 1; Source B · p. 2; +1 more")

    def test_markdown_in_names_is_escaped(self):
        s = src("U1-0001", "Your file: my_notes.pdf", 3, "p. 3", "upload", "my_notes.pdf")
        self.assertEqual(self.where(item("Intro", "U1-0001"), [s]), "my\\_notes.pdf · p. 3")

    def test_file_plan_parts(self):
        pdf = [src("U1-0001", "", 6, "p. 6", "upload", "slides.pdf"), src("U1-0002", "", 7, "p. 7", "upload", "slides.pdf")]
        self.assertEqual(self.where(item("Part 2: pages 6-7", "U1-0001", "U1-0002"), pdf), "slides.pdf",
                         "the title already names the pages")
        txt = [src(f"U2-000{i}", "", None, settings.UPLOAD_TXT_SECTION.format(n=i), "upload", "notes.txt") for i in (1, 2, 3)]
        self.assertEqual(self.where(item("Part 1", "U2-0001", "U2-0002", "U2-0003"), txt), "notes.txt [1-3]",
                         "a text upload's 'part N' labels are not sections")
        md = [src("U3-0001", "", None, "Iceberg notes > Snapshots", "upload", "iceberg.md")]
        self.assertEqual(self.where(item("Snapshots", "U3-0001"), md), "iceberg.md · Iceberg notes")

    def test_review_item_has_nothing(self):
        self.assertEqual(self.where(item("Review and quiz", review=True), []), "")


class Questions(unittest.TestCase):
    def test_a_question_is_offered_once(self):
        plan = plan_of(session(1, ["What is a star schema?", "What is OLAP?"]),
                       session(2, ["what is a  STAR schema", "What is a fact table?"]),
                       session(3, ["What is OLAP"]))
        before = copy.deepcopy(plan)
        shown = study_plan.distinct_questions(plan)
        self.assertEqual(shown, {1: ["What is a star schema?", "What is OLAP?"], 2: ["What is a fact table?"], 3: []})
        self.assertEqual(plan, before, "display only: the plan is not changed")

    def test_download_repeats_no_question(self):
        plan = plan_of(session(1, ["What is a star schema?"]), session(2, ["What is a star schema?", "What is a fact table?"]))
        text = study_plan.to_markdown(plan)
        self.assertEqual(text.count("What is a star schema?"), 1)
        self.assertIn("What is a fact table?", text)


class RealCoursePlans(unittest.TestCase):
    """Real retrieval and the real plan structure; the writer is faked and repeats a question in every session."""

    def test_no_long_citation_lists_and_no_repeated_question(self):
        import test_study_plan
        from src.core.rag import RagPipeline
        pipeline = RagPipeline()
        writer = test_study_plan.fake_writer(lambda n: ["What is a data warehouse?", f"Question for session {n}?"])
        checked = 0
        for text in ("I have 3 hours to study data warehousing", "plan 90 minutes on data pipelines",
                     "I have 2 hours to study SQL joins", "plan 2 hours on kafka"):
            routed = intent.route(text, clean=pipeline.search_text, use_classifier=False)
            result = pipeline.plan_for(routed.plan_request, model="deepseek-flash", routed=routed)
            self.assertIsNotNone(result.plan_call, text)
            with mock.patch.object(llm, "cloud_complete", writer), mock.patch.object(llm, "_api_key", lambda p: "fake"):
                plan = result.plan_call()
            before = json.dumps(plan, sort_keys=True, default=str)
            sources = sources_of(result.chunks)
            by_id = {s["chunk_id"]: s for s in sources}
            numbers = {cid: n for n, cid in enumerate(plan_view.numbering(plan)["cited_ids"], 1)}
            for s in plan["sessions"]:
                for it in s["items"]:
                    where = plan_view.where_to_read(it, by_id, numbers)
                    self.assertNotRegex(where, LONG_LIST, (text, it["title"]))
                    if it["chunk_ids"]:
                        self.assertTrue(where, (text, it["title"]))
                        checked += 1
            shown = [q.lower() for qs in study_plan.distinct_questions(plan).values() for q in qs]
            self.assertEqual(len(shown), len(set(shown)), text)
            self.assertEqual(json.dumps(plan, sort_keys=True, default=str), before, "display changed the plan")
        self.assertGreater(checked, 10)


class Card(unittest.TestCase):
    """The plan card on the Study plan page, drawn from a plan kept in session state."""

    def test_card_lines_questions_and_sources(self):
        sources = [src(f"S04-{i:04d}", page=400 + i, section="8.5 Data Warehousing") for i in range(1, 15)]
        ids = [s["chunk_id"] for s in sources]
        plan = plan_of(session(1, ["What is a star schema?", "What is OLAP?"], item("Data Warehousing", *ids[:10])),
                       session(2, ["What is a star schema?", "What is a fact table with a very long question that wraps onto two "
                                   "lines on a phone screen?"], item("Data Lakes", *ids[10:])))
        at = AppTest.from_file(PLAN_PAGE, default_timeout=120)
        at.session_state["plan_page"] = {"plan": plan, "sources": sources, "key": "plan_page_1", "model": "deepseek-flash"}
        at.run()
        self.assertFalse(at.exception, at.exception)
        lines = [m.value for m in at.markdown if m.value.startswith("- ")]
        s04 = f"[OpenStax - Introduction to Computer Science]({settings.TOPICS_SOURCE_INFO['S04']['url']})"
        self.assertIn(f"- Data Warehousing · 10 min · {s04} · pp. 401-410", lines)
        self.assertIn(f"- Data Lakes · 10 min · {s04} · pp. 411-414", lines)
        self.assertFalse([l for l in lines if LONG_LIST.search(l)], lines)
        asked = [b.label for b in at.button if b.key and re.match(r"plan_page_1_s\d+_q\d+$", b.key)]
        self.assertEqual(asked.count("What is a star schema?"), 1, asked)
        self.assertEqual(len(asked), 3, "session 2 shows one fewer question; nothing is added")
        cited = [e.label for e in at.expander if e.label.startswith("[")]
        self.assertEqual(len(cited), 14, "the numbered Sources list still has every cited chunk")
        self.assertTrue(cited[0].startswith("[1] "))

    def test_question_buttons_sit_in_the_left_aligned_container(self):
        css = (ROOT / "src" / "app" / "theme.css").read_text(encoding="utf-8")
        self.assertRegex(css, r'\[class\*="st-key-ui_planq_"\][^{]*button p \{[^}]*text-align: left')
        source = (ROOT / "src" / "app" / "plan_view.py").read_text(encoding="utf-8")
        self.assertIn('st.container(key=f"ui_planq_{key}_s{s[\'n\']}")', source)


class Reading(unittest.TestCase):
    """Reading a sub-topic inside the app (display only, 2026-12-08)."""

    def test_gate_lists_all_seven_sources(self):
        """Author, 2026-12-22: S03 and S06 added, every source is supervisor-approved."""
        self.assertEqual(set(settings.PLAN_READ_TEXT_SOURCES), set(settings.SOURCES))
        for sid in settings.SOURCES:
            self.assertTrue(plan_view.text_allowed(src(f"{sid}-0001")), sid)
        self.assertTrue(plan_view.text_allowed(src("U1-0001", kind="upload", file="notes.md")))

    def test_every_passage_names_and_links_its_source(self):
        slides = {**src("S03-0001", name="Big Data Platforms", page=40, section="Spark"), "text": "SLIDE TEXT"}
        notes = {**src("S06-0001", name="DE Zoomcamp", section="06-batch > Spark", kind="course_notes"), "text": "NOTES TEXT"}
        at = self._card(plan_of(session(1, [], item("Spark", "S03-0001", "S06-0001"))), [slides, notes])
        read = next(e for e in at.expander if e.label == settings.PLAN_READ_EXPANDER)
        heads = [m.value for m in read.markdown if m.value.startswith("**[")]
        for head, name, sid in zip(heads, ("Big Data Platforms", "DE Zoomcamp"), ("S03", "S06"), strict=True):
            self.assertIn(f"[{name}]({settings.TOPICS_SOURCE_INFO[sid]['url']})", head)
        shown = " ".join(m.value for m in [*read.markdown, *read.text])
        self.assertTrue("SLIDE TEXT" in shown and "NOTES TEXT" in shown, shown)

    def test_every_source_has_a_free_link(self):
        for sid, info in settings.TOPICS_SOURCE_INFO.items():
            self.assertTrue(info["url"].startswith("https://"), sid)

    def test_upload_names_are_never_links(self):
        chunk = src("U1-0003", kind="upload", file="notes.pdf", page=4, section="p. 4")
        got = plan_view.where_to_read(item("Part 1: pages 1-4", "U1-0003"), {"U1-0003": chunk}, {"U1-0003": 1}, link=True)
        self.assertNotIn("](", got)
        self.assertEqual(plan_view.where_to_read(item("x", "S04-0001"), {"S04-0001": src("S04-0001", page=3)}, {"S04-0001": 1}),
                         "OpenStax - Introduction to Computer Science · p. 3", "link is off by default (the Markdown download)")

    def _card(self, plan, sources):
        at = AppTest.from_file(PLAN_PAGE, default_timeout=120)
        at.session_state["plan_page"] = {"plan": plan, "sources": sources, "key": "plan_page_1", "model": "deepseek-flash"}
        at.run()
        self.assertFalse(at.exception, at.exception)
        return at

    def test_read_this_part_shows_the_items_own_text_in_order(self):
        a = {**src("S04-0001", page=410, section="8.5 Data Warehousing"), "text": "ALPHA text of the first excerpt"}
        b = {**src("S04-0002", page=411, section="8.5 Data Warehousing"), "text": "BETA text of the second excerpt"}
        c = {**src("S05-0009", name="Data Engineering Wiki", section="Concepts > Data Lake", kind="wiki"), "text": "GAMMA wiki"}
        plan = plan_of(session(1, [], item("Data Warehousing", "S04-0002", "S04-0001"), item("Data Lake", "S05-0009")))
        at = self._card(plan, [a, b, c])
        reads = [e for e in at.expander if e.label == settings.PLAN_READ_EXPANDER]
        self.assertEqual(len(reads), 2, "one per sub-topic")
        # PDF text is reflowed into Markdown since 2026-12-15 (excerpts.pdf_markdown), so the bodies are the Markdown
        # elements that are not the "**[n]** source" heads.
        first = [m.value for m in reads[0].markdown if not m.value.startswith("**[")]
        self.assertEqual(first, ["BETA text of the second excerpt", "ALPHA text of the first excerpt"],
                         "the item's own chunks, numbered [1], [2] in order of first citation")
        self.assertNotIn("GAMMA wiki", first)
        heads = [m.value for m in reads[0].markdown if m.value.startswith("**[")]
        self.assertTrue(heads[0].startswith("**[1]** ") and "page 411" in heads[0], heads)
        notes = " ".join(c.value for c in reads[0].caption)
        self.assertIn("CC BY-NC-SA 4.0", notes)
        self.assertIn("Excerpts as extracted", notes)
        self.assertIn(settings.PLAN_READ_LABEL, [c.value for c in at.caption])

    @mock.patch.object(settings, "PLAN_READ_TEXT_SOURCES", ("S01", "S02", "S04", "S05", "S07"))
    def test_gated_sources_show_only_a_link(self):
        h = {**src("S03-0004", name="Big Data Platforms", page=12, section="Spark"), "text": "HELSINKI SECRET TEXT"}
        z = {**src("S06-0100", name="DE Zoomcamp", section="05-batch > Spark", kind="course_notes"), "text": "ZOOMCAMP TEXT"}
        plan = plan_of(session(1, [], item("Spark", "S03-0004", "S06-0100")))
        at = self._card(plan, [h, z])
        read = next(e for e in at.expander if e.label == settings.PLAN_READ_EXPANDER)
        self.assertEqual([t.value for t in read.text], [])
        self.assertEqual([c.value for c in read.code], [])
        notes = " ".join(c.value for c in read.caption)
        self.assertIn(settings.TOPICS_SOURCE_INFO["S03"]["url"], notes)
        self.assertIn(settings.TOPICS_SOURCE_INFO["S06"]["url"], notes)
        self.assertNotIn("Excerpts as extracted", notes, "no licence line for text that is not shown")
        # the full Sources list is unchanged (it already showed every excerpt before this feature)
        self.assertEqual(len([e for e in at.expander if e.label.startswith("[")]), 2)

    def test_upload_part_shows_the_students_own_text(self):
        u = {**src("U1-0002", kind="upload", file="my_notes.md", section="Joins"), "text": "# Joins\n\nMY OWN NOTES ON JOINS"}
        plan = plan_of(session(1, [], item("Joins", "U1-0002")))
        at = self._card(plan, [u])
        read = next(e for e in at.expander if e.label == settings.PLAN_READ_EXPANDER)
        # a .md upload is drawn as formatted Markdown (src/app/excerpts.py): its heading as a bold line, not "# Joins"
        self.assertIn("**Joins**\n\nMY OWN NOTES ON JOINS", [m.value for m in read.markdown])
        self.assertIn("my\_notes.md", " ".join(c.value for c in read.caption))
        line = next(m.value for m in at.markdown if m.value.startswith("- Joins"))
        self.assertNotIn("](", line)

    def test_expanders_start_collapsed(self):
        source = (ROOT / "src" / "app" / "plan_view.py").read_text(encoding="utf-8")
        self.assertIn("st.expander(settings.PLAN_READ_EXPANDER)", source)     # expanded defaults to False


if __name__ == "__main__":
    unittest.main(verbosity=2)

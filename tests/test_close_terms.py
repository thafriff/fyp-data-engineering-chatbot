"""
Offline tests of the close-term check (author, 2026-12-06: "data leak" meant "data lake"): the reviewed table
config/close_terms.json, src/core/close_terms.py, the auto step in RagPipeline.search_text and the table-driven suggestions.
The behaviour cases themselves are in evaluation/close_terms_cases.json (hashed before the code; run
evaluation/close_terms_eval.py).

Real retrieval; no model is called. Run from the project root:  venv\\Scripts\\python tests\\test_close_terms.py
"""

import hashlib
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation" / "notebook04"))
sys.stdout.reconfigure(encoding="utf-8")
os.environ["HF_HUB_OFFLINE"] = "1"

from config import settings  # noqa: E402
from src.core import close_terms, course_terms, intent, llm  # noqa: E402
from src.core.retriever import RetrievedChunk  # noqa: E402


class Table(unittest.TestCase):
    """The reviewed table is the one hashed with the test cases, and every row obeys the approved rules."""

    def test_table_is_the_reviewed_one(self):
        recorded = dict(reversed(line.split(maxsplit=1)) for line in
                        (ROOT / "evaluation" / "close_terms_cases.sha256").read_text(encoding="utf-8").splitlines())
        digest = hashlib.sha256(settings.CLOSE_TERMS_FILE.read_bytes()).hexdigest()
        self.assertEqual(recorded["*config/close_terms.json"], digest)

    def test_rows(self):
        rows = close_terms.table()["rows"]
        self.assertEqual({r["action"] for r in rows}, {"auto", "suggest"})
        self.assertEqual(len({r["typed"] for r in rows}), len(rows))                # one meaning per typed text
        for r in rows:
            self.assertNotEqual(r["typed"].lower(), r["term"].lower())
            if " " not in r["typed"] and r["typed"] != "skema":
                self.assertFalse(course_terms.is_course_term(r["typed"]), r)          # a course word is never corrected

    def test_authors_decisions(self):
        rows = {(r["typed"], r["term"]): r["action"] for r in close_terms.table()["rows"]}
        self.assertEqual(rows[("cash", "cache")], "suggest")
        self.assertEqual(rows[("skema", "schema")], "auto")
        self.assertEqual(rows[("data leak", "data lake")], "suggest")
        self.assertEqual(rows[("data lack", "data lake")], "suggest")
        for gone in [("cash", "cast"), ("loud", "cloud"), ("loud", "load"), ("lack", "lake"), ("staying", "staging"),
                     ("spark session", "sparksession"), ("with column", "withcolumn"), ("data set", "dataset"), ("date time", "datetime")]:
            self.assertNotIn(gone, rows)
        for kept in ["loud storage", "loud services", "dbt loud", "google loud", "full loud"]:
            self.assertIn(kept, {t for t, _ in rows})

    def test_authors_protected_pairs_are_listed(self):
        pairs = close_terms.protected()
        for a, b in [("etl", "elt"), ("olap", "oltp"), ("batch", "stream"), ("fact", "dimension"), ("star", "snowflake"),
                     ("data lake", "data lakehouse")]:
            self.assertIn(frozenset((a, b)), pairs)
        self.assertEqual(len(pairs), 52)


class AutoStep(unittest.TestCase):
    def test_apply_auto(self):
        self.assertEqual(close_terms.apply_auto("star scheme vs snow flake"),
                         ("star schema vs snowflake", [("star scheme", "star schema"), ("snow flake", "snowflake")]))
        self.assertEqual(close_terms.apply_auto("explain data where house")[0], "explain data warehouse")   # longest row wins
        self.assertEqual(close_terms.apply_auto("what is a Pipe  Line")[0], "what is a pipeline")         # any case, any spaces
        self.assertEqual(close_terms.apply_auto("what is a pipe-line"), ("what is a pipe-line", []))       # hyphenated: left alone
        for text in ["what is ELT", "olap vs oltp", "data lake vs data lakehouse", "what is a data leak", "how to write a quarry"]:
            self.assertEqual(close_terms.apply_auto(text), (text, []), text)

    def test_suggest_rows_respect_guard_words(self):
        self.assertEqual([r["term"] for r in close_terms.suggest_rows("what is data leak", "what is data leak")], ["data lake"])
        self.assertEqual(close_terms.suggest_rows("how do I prevent a data leak", "how do I prevent a data leak"), [])
        self.assertEqual(close_terms.suggest_rows("what is a pyramid scheme", "what is a pyramid scheme"), [])

    def test_hint_pairs_need_every_term_in_the_excerpts(self):
        pairs = [("star scheme", "star schema")]
        self.assertEqual(close_terms.hint_pairs(pairs, ["A Star Schema has a fact table."]), pairs)
        self.assertEqual(close_terms.hint_pairs(pairs, ["A fact table."]), [])
        self.assertIn('"star scheme" is probably a typo for "star schema"', llm.spelling_hint(pairs))


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.core.rag import RagPipeline
        cls.pipeline = RagPipeline()

    def ask(self, message):
        seen = {}

        def fake_stream(question, chunks, model=None, corrections=None, **kw):
            seen["messages"] = llm.build_messages(question, chunks, corrections=corrections)
            return iter(["ANSWERED"])

        with mock.patch.object(intent, "classify", lambda m: "REAL_QUESTION"), \
             mock.patch.object(llm, "stream_generate", fake_stream):
            result = self.pipeline.answer(message, model=settings.DEV_LLM_MODEL)
            "".join(result.answer_stream)
        return result, seen.get("messages")

    def test_auto_fix_answers_and_tells_the_model(self):
        result, messages = self.ask("star scheme vs snow flake")
        self.assertFalse(result.used_fallback)
        self.assertEqual(result.search_query, "star schema vs snowflake")
        user = messages[1]["content"]
        self.assertIn("Student question: star scheme vs snow flake\n", user)               # the question is sent as typed
        self.assertIn('Assuming you mean star schema', user)

    def test_fix_kept_only_when_the_score_rises(self):
        # "big query" -> "bigquery" scores lower in this question (0.781 vs 0.794), so the student's text is searched.
        self.assertEqual(self.pipeline.search_text("how to load data into big query"), "how to load data into big query")

    def test_switch_off(self):
        with mock.patch.object(settings, "CLOSE_TERMS_ENABLED", False):
            self.assertEqual(self.pipeline.search_text("what is a pipe line"), "what is a pipe line")
        self.assertEqual(self.pipeline.search_text("what is a pipe line"), "what is a pipeline")

    def test_suggestion_from_the_table_and_guarded(self):
        self.assertEqual(self.ask("how to write a quarry")[0].suggestion, "how to write a query")
        self.assertIsNone(self.ask("how do I prevent a data leak")[0].suggestion)

    def test_all_110_frozen_items_search_and_prompt_unchanged(self):
        if not settings.NB04_CONTEXTS_FILE.exists():
            self.skipTest("contexts.json is Git ignored and absent in this checkout")
        import freeze_contexts
        items = json.loads(settings.NB04_CONTEXTS_FILE.read_text(encoding="utf-8"))["items"]
        self.assertEqual(len(items), 110)
        for item in items:
            self.assertEqual(self.pipeline.search_text(item["text"]), item["search_query"], item["id"])
            self.assertEqual(close_terms.apply_auto(item["text"])[1], [], item["id"])
            chunks = [RetrievedChunk(**c) for c in item["chunks"]]
            messages = llm.build_messages(item["text"], chunks, corrections=freeze_contexts.corrections_for(item, item["chunks"]))
            self.assertEqual(freeze_contexts.prompt_sha256(messages), item["prompt_sha256"], item["id"])


if __name__ == "__main__":
    unittest.main(verbosity=2)

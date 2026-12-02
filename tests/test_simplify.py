"""
Offline tests of three fixes from the author's own test of the app (2026-12-01):

1. "like just a simple sentence" after an answer fell back ("I could not find this"): it is now a follow-up (no topic word of its
   own), searched together with the earlier question.
2. Asking for a simpler answer gave a long list again: such a message now gets settings.SIMPLIFY_INSTRUCTION (at most 3 short plain
   sentences, no list or table), an app-layer line only; coach mode wins, and it replaces the comparison format.
3. A reference to a chunk the model was not given stayed in the answer with a technical note: it is now removed from the shown
   answer, and the note is in plain words.

Run from the project root:  venv\\Scripts\\python tests\\test_simplify.py
"""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
os.environ["HF_HUB_OFFLINE"] = "1"

from config import settings  # noqa: E402
from src.core import answer_format, citations, conversation, intent, llm  # noqa: E402

FOLLOW_UPS = ["like just a simple sentence", "explain it simpler", "make it shorter", "in one sentence please",
              "can you simplify that", "summarise it in a line", "eli5", "explain like im 5", "in simple words"]
SIMPLIFY = FOLLOW_UPS + ["i mean simple sentence for the web scrapping", "explain ETL in simple terms", "what is OLAP, briefly",
                         "give me a one-liner on dbt", "tldr of star schema"]
NOT_SIMPLIFY = ["What is a simple query?", "What are summary statistics?", "What is a star schema?", "how do I make a pipeline",
                "What is the difference between ETL and ELT?", "write the complete SQL query for my assignment"]


class FollowUps(unittest.TestCase):
    def test_requests_for_a_simpler_version_refer_back(self):
        for text in FOLLOW_UPS:
            self.assertTrue(conversation.refers_back(text), (text, conversation.topic_words(text)))

    def test_questions_with_their_own_topic_do_not(self):
        for text in ("i mean simple sentence for the web scrapping", "what is Kafka", "how do I make a pipeline",
                     "what is a simple query in SQL"):
            self.assertFalse(conversation.refers_back(text), text)


class Detection(unittest.TestCase):
    def test_simplify_requests(self):
        for text in SIMPLIFY:
            self.assertTrue(answer_format.detect_simplify(text), text)

    def test_not_simplify(self):
        for text in NOT_SIMPLIFY:
            self.assertFalse(answer_format.detect_simplify(text), text)

    def test_none_of_the_100_evaluation_questions_is_a_simplify_request(self):
        questions = json.loads((ROOT / "evaluation" / "test_questions.json").read_text(encoding="utf-8"))
        items = questions["questions"] if isinstance(questions, dict) else questions
        hits = [q["id"] for q in items if answer_format.detect_simplify(q["question"])]
        self.assertEqual(hits, [])

    def test_switch_turns_it_off(self):
        with mock.patch.object(settings, "SIMPLIFY_ENABLED", False):
            self.assertFalse(answer_format.detect_simplify("explain it simpler"))


class Instruction(unittest.TestCase):
    BASE = [{"role": "system", "content": "S"}, {"role": "user", "content": "Q"}]

    def texts(self, **flags):
        return answer_format.app_transform(**flags)(self.BASE)[-1]["content"]

    def test_simplify_adds_its_line_once(self):
        self.assertEqual(self.texts(simplify=True).count(settings.SIMPLIFY_INSTRUCTION), 1)

    def test_coach_wins_and_simplify_replaces_the_comparison_format(self):
        coach = self.texts(coach=True, simplify=True)
        self.assertNotIn(settings.SIMPLIFY_INSTRUCTION, coach)
        both = self.texts(comparison=True, simplify=True)
        self.assertIn(settings.SIMPLIFY_INSTRUCTION, both)
        self.assertNotIn(settings.COMPARISON_FORMAT_INSTRUCTION, both)

    def test_without_it_nothing_changes(self):
        self.assertEqual(self.texts(), self.texts(simplify=False))
        self.assertNotIn(settings.SIMPLIFY_INSTRUCTION, self.texts(comparison=True))

    def test_the_line_counts_as_app_instruction_text_if_an_answer_copies_it(self):
        self.assertTrue(conversation.contains_app_instruction("Sure. " + settings.SIMPLIFY_INSTRUCTION))


class Pipeline(unittest.TestCase):
    """The author's conversation: an answer, then "like just a simple sentence" (real retrieval, faked model)."""

    @classmethod
    def setUpClass(cls):
        from src.core.rag import RagPipeline
        cls.pipeline = RagPipeline()

    def test_the_follow_up_is_answered_short_instead_of_falling_back(self):
        seen = {}

        def fake_stream(question, chunks, model=None, **kwargs):
            seen["messages"] = kwargs["transform"](llm.build_messages(question, chunks)) if kwargs.get("transform") else None
            yield f"Short answer [{chunks[0].chunk_id}]."

        with mock.patch.object(llm, "stream_generate", fake_stream), \
                mock.patch.object(intent, "classify", lambda message: "REAL_QUESTION"):
            chat = conversation.Conversation()
            first = self.pipeline.answer("what is web scraping?", model=settings.DEV_LLM_MODEL, conversation=chat)
            chat.record(first, "".join(first.answer_stream))
            second = self.pipeline.answer("like just a simple sentence", model=settings.DEV_LLM_MODEL, conversation=chat)
            "".join(second.answer_stream)
        self.assertFalse(second.used_fallback)
        self.assertEqual(second.search_mode, "combined")
        self.assertIn(settings.SIMPLIFY_INSTRUCTION, seen["messages"][-1]["content"])


class OutsideReferences(unittest.TestCase):
    def test_a_reference_the_model_was_not_given_is_removed(self):
        text = "Kafka is a log [S06-0896]. Topics hold events [1] and [S06-0896, 2]."
        self.assertEqual(citations.drop_outside(text, ["S06-0896"]), "Kafka is a log. Topics hold events [1] and [2].")
        self.assertEqual(citations.drop_outside(text, []), text)

    def test_the_note_is_plain(self):
        note = settings.DEV_CITATION_MSG_OUTSIDE.format(ids="S06-0896")
        self.assertNotIn("S06-0896", note)
        self.assertIn("removed", note)


if __name__ == "__main__":
    unittest.main(verbosity=1)

"""
Offline tests of casual small talk (author, 2026-12-02): after an answer, "hehe thank youuu" and "hehe thanks bbg" got the course
fallback. Small talk now ignores laughter and friendly address words and collapses stretched letters; the knowledge boundary is
unchanged (a message with a real question in it still goes to retrieval, and no model writes these replies).

The cases were written and hashed BEFORE the rule code: evaluation/smalltalk_cases.json (sha256 in evaluation/smalltalk_cases.sha256).

Run from the project root:  venv\\Scripts\\python tests\\test_smalltalk_casual.py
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
sys.stdout.reconfigure(encoding="utf-8")
os.environ["HF_HUB_OFFLINE"] = "1"

from config import settings  # noqa: E402
from src.core import conversation, intent, llm  # noqa: E402

CASES_FILE = ROOT / "evaluation" / "smalltalk_cases.json"
HASH_FILE = ROOT / "evaluation" / "smalltalk_cases.sha256"
CASES = json.loads(CASES_FILE.read_text(encoding="utf-8"))


class CaseFile(unittest.TestCase):
    def test_the_case_file_is_unchanged_since_it_was_hashed(self):
        expected = HASH_FILE.read_text(encoding="utf-8").split()[0]
        self.assertEqual(hashlib.sha256(CASES_FILE.read_bytes()).hexdigest(), expected)


class Kinds(unittest.TestCase):
    def check(self, part):
        misses = [(c["id"], c["message"], intent.small_talk_kind(c["message"]), c["category"]) for c in CASES[part]
                  if intent.small_talk_kind(c["message"]) != c["category"]]
        self.assertEqual(misses, [])

    def test_design_cases(self):
        self.check("design")

    def test_held_out_cases(self):
        self.check("held_out")

    def test_messages_with_a_real_question_stay_questions(self):
        leaks = [(c["id"], c["message"]) for c in CASES["must_stay_question"] if intent.fixed_reply(c["message"])]
        self.assertEqual(leaks, [])

    def test_no_evaluation_question_is_small_talk(self):
        data = json.loads((ROOT / "evaluation" / "test_questions.json").read_text(encoding="utf-8"))
        items = data["questions"] if isinstance(data, dict) else data
        self.assertEqual([q["id"] for q in items if intent.small_talk_kind(q["question"])], [])

    def test_emoji_and_plain_words(self):
        self.assertEqual(intent.small_talk_kind("😂😂"), "laughter")
        self.assertEqual(intent.small_talk_kind("hi"), "greeting")        # not laughter
        self.assertIsNone(intent.small_talk_kind("bro"))                  # only an address word: not small talk
        self.assertIsNone(intent.small_talk_kind("?"))
        self.assertEqual(intent.fixed_reply("?").kind, "unclear")


class Replies(unittest.TestCase):
    def test_every_kind_has_replies_and_they_take_turns(self):
        self.assertEqual(set(settings.SMALL_TALK_PATTERNS) | {"laughter"}, set(settings.SMALL_TALK_RESPONSES))
        replies = settings.SMALL_TALK_RESPONSES["thanks"]
        seen = [intent.fixed_reply("thanks").reply for _ in range(len(replies))]
        self.assertEqual(sorted(seen), sorted(replies))

    def test_a_malay_thanks_gets_sama_sama(self):
        self.assertTrue(intent.fixed_reply("terima kasih").reply.startswith("Sama-sama!"))

    def test_no_reply_names_a_chunk_or_an_outside_answer(self):
        for replies in settings.SMALL_TALK_RESPONSES.values():
            for reply in replies:
                self.assertNotRegex(reply, r"\[S0\d-\d{4}\]")


class InAConversation(unittest.TestCase):
    """The author's case: an answer, then "hehe thanks bbg" -> a friendly reply, no retrieval, no fallback."""

    @classmethod
    def setUpClass(cls):
        from src.core.rag import RagPipeline
        cls.pipeline = RagPipeline()

    def test_thanks_after_an_answer_is_small_talk(self):
        def fake_stream(question, chunks, model=None, **kwargs):
            yield f"An answer [{chunks[0].chunk_id}]."

        with mock.patch.object(llm, "stream_generate", fake_stream), \
                mock.patch.object(intent, "classify", lambda message: "REAL_QUESTION"):
            chat = conversation.Conversation()
            first = self.pipeline.answer("what is data engineering", model=settings.DEV_LLM_MODEL, conversation=chat)
            chat.record(first, "".join(first.answer_stream))
            for message in ("hehe thanks bbg", "hehe thankyouuuu", "hehe thank youuu"):
                result = self.pipeline.answer(message, model=settings.DEV_LLM_MODEL, conversation=chat)
                self.assertEqual(result.intent, "small_talk", message)
                self.assertFalse(result.used_fallback, message)
            follow = self.pipeline.answer("thanks bro but what about elt", model=settings.DEV_LLM_MODEL, conversation=chat)
            self.assertEqual(follow.intent, "question")


if __name__ == "__main__":
    unittest.main(verbosity=1)

"""
Offline tests of the friendly nudge and the Malay/Manglish stress words (author, 2026-12-02).

1. A short casual message that retrieval cannot match ("bestnya", "omg finally") gets a rotating friendly line instead of the course
   fallback (Malay lines for a Malay message); short real questions and off-topic requests still get the fallback.
2. Malay/Manglish stress words ("penat la", "pening", "nak give up") get the emotional reply by rule, with no classifier call.

Cases written and hashed BEFORE the code: evaluation/nudge_cases.json (sha256 in evaluation/nudge_cases.sha256). The real retrieval
runs; the classifier and the model are replaced by fakes that fail the test if they are called where they should not be.

Run from the project root:  venv\\Scripts\\python tests\\test_nudge.py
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

CASES_FILE = ROOT / "evaluation" / "nudge_cases.json"
CASES = json.loads(CASES_FILE.read_text(encoding="utf-8"))
NUDGES = {lang: set(lines) for lang, lines in settings.NUDGE_RESPONSES.items()}


def no_classifier(message):
    raise AssertionError(f"the classifier was called for {message!r}")


def real_question(message):
    return "REAL_QUESTION"          # what the real classifier says for off-topic requests since the 2026-11-24 fix


def fake_stream(question, chunks, model=None, **kwargs):
    yield f"An answer [{chunks[0].chunk_id}]."


class CaseFile(unittest.TestCase):
    def test_the_case_file_is_unchanged_since_it_was_hashed(self):
        expected = (ROOT / "evaluation" / "nudge_cases.sha256").read_text(encoding="utf-8").split()[0]
        self.assertEqual(hashlib.sha256(CASES_FILE.read_bytes()).hexdigest(), expected)


class Cases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.core.rag import RagPipeline
        cls.pipeline = RagPipeline()

    def ask(self, message, classifier=real_question, in_conversation=True):
        """The message as the app sends it: inside a conversation after one answered question, or alone."""
        with mock.patch.object(llm, "stream_generate", fake_stream), mock.patch.object(intent, "classify", classifier):
            chat = None
            if in_conversation:
                chat = conversation.Conversation()
                first = self.pipeline.answer("what is data engineering", model=settings.DEV_LLM_MODEL, conversation=chat)
                chat.record(first, "".join(first.answer_stream))
            result = self.pipeline.answer(message, model=settings.DEV_LLM_MODEL, conversation=chat)
            return result, "".join(result.answer_stream)

    def test_friendly_messages_never_get_the_fallback(self):
        for in_conversation in (True, False):
            for case in CASES["friendly"]:
                result, text = self.ask(case["message"], in_conversation=in_conversation)
                self.assertFalse(result.used_fallback, (case, in_conversation))
                self.assertIn(result.intent, ("small_talk", "nudge"), (case, in_conversation, text))
                if result.intent == "nudge":
                    self.assertIn(text, NUDGES[case["lang"]], case)

    def test_malay_stress_words_get_the_emotional_reply_without_the_classifier(self):
        for in_conversation in (True, False):
            for case in CASES["emotional"]:
                result, text = self.ask(case["message"], classifier=no_classifier, in_conversation=in_conversation)
                self.assertEqual(result.intent, "emotional", (case, in_conversation))
                self.assertTrue(text.startswith(settings.EMOTIONAL_RESPONSES[case["label"]]), case)

    def test_short_questions_still_get_the_fallback(self):
        for in_conversation in (True, False):
            for case in CASES["fallback_short_question"]:
                result, text = self.ask(case["message"], in_conversation=in_conversation)
                self.assertTrue(result.used_fallback, (case, in_conversation, result.intent, text))
                self.assertEqual(text, settings.FALLBACK_MESSAGE)

    def test_off_topic_messages_are_still_refused(self):
        for in_conversation in (True, False):
            for case in CASES["refused_offtopic"]:
                result, text = self.ask(case["message"], in_conversation=in_conversation)
                self.assertTrue(result.used_fallback, (case, in_conversation, result.intent, text))
                self.assertEqual(text, settings.FALLBACK_MESSAGE)

    def test_none_of_the_100_evaluation_questions_changes_route(self):
        expected = CASES["evaluation_routes"]["all_100"]
        data = json.loads((ROOT / "evaluation" / "test_questions.json").read_text(encoding="utf-8"))
        items = data["questions"] if isinstance(data, dict) else data
        with mock.patch.object(intent, "classify", no_classifier):
            changed = [q["id"] for q in items
                       if [(r := intent.route(q["question"], top_score=self.pipeline._top_score,
                                              clean=self.pipeline.search_text)).kind, r.path] != expected]
        self.assertEqual(changed, [])
        self.assertEqual([q["id"] for q in items if intent.nudge_reply(q["question"])], [])


class Rules(unittest.TestCase):
    def test_nudge_lines_take_turns_and_answer_nothing(self):
        seen = {intent.nudge_reply("omg finally") for _ in settings.NUDGE_RESPONSES["en"]}
        self.assertEqual(seen, NUDGES["en"])
        for lines in settings.NUDGE_RESPONSES.values():
            for line in lines:
                self.assertNotIn(settings.FALLBACK_MESSAGE, line)
                self.assertNotRegex(line, r"\[S0\d-\d{4}\]")

    def test_switch_off_restores_the_fallback(self):
        with mock.patch.object(settings, "NUDGE_ENABLED", False):
            self.assertIsNone(intent.nudge_reply("bestnya"))

    def test_a_topic_in_a_stress_message_still_gets_its_offer(self):
        reply = intent.route("pening la dengan sql joins", top_score=lambda m: 0.5)
        self.assertEqual(reply.kind, "emotional")
        self.assertIn("SQL", reply.reply)

    def test_a_stress_word_close_to_course_content_is_still_a_question(self):
        self.assertEqual(intent.route("pening", top_score=lambda m: 0.8).kind, "question")


if __name__ == "__main__":
    unittest.main(verbosity=1)

"""
Offline tests of the pure refer-back rescue (author's bug report, 2026-12-05).

"what is olap" was answered (top-1 0.708), then "simpler please" got the course fallback: the follow-up was searched combined
("what is olap simpler please", 0.679), below the 0.70 threshold. A follow-up with no topic word of its own is now searched again
with the earlier topic alone. Real retrieval; the model is a fake that cites the first chunk.

Run from the project root:  venv\\Scripts\\python tests\\test_referback_rescue.py
"""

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


def fake_stream(question, chunks, model=None, **kwargs):
    yield f"An answer [{chunks[0].chunk_id}]."


def real_question(message):
    return "REAL_QUESTION"      # what the real classifier said for "apa itu data pipeline" in the author's chat


class ReferBackRescue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.core.rag import RagPipeline
        cls.pipeline = RagPipeline()

    def chat(self, *messages):
        """Send the messages in one conversation; return the results."""
        chat, results = conversation.Conversation(), []
        with mock.patch.object(llm, "stream_generate", fake_stream), mock.patch.object(intent, "classify", real_question):
            for message in messages:
                result = self.pipeline.answer(message, model=settings.DEV_LLM_MODEL, conversation=chat)
                chat.record(result, "".join(result.answer_stream))
                results.append(result)
        return results

    def test_the_authors_case(self):
        first, second = self.chat("what is olap", "simpler please")
        self.assertFalse(first.used_fallback)
        self.assertFalse(second.used_fallback)
        self.assertEqual(second.search_mode, "combined")
        self.assertEqual([c.chunk_id for c in second.chunks], [c.chunk_id for c in first.chunks])

    def test_other_refer_backs_after_olap(self):
        for follow_up in ("explain like im 5", "why do we need it", "give me an example", "explain that again"):
            first, second = self.chat("what is olap", follow_up)
            self.assertFalse(second.used_fallback, follow_up)

    def test_a_follow_up_with_its_own_off_topic_words_is_not_rescued(self):
        _, second = self.chat("what is olap", "what is it like in paris")
        self.assertTrue(second.used_fallback)

    def test_malay_simplify_follow_ups(self):
        """Author's test, 2026-12-05: "simple sikit la" got the nudge ("la" counted as a topic word, and the spelling corrector
        turned "senang" into "penang", "pendek" into "pended")."""
        from src.core import answer_format
        for follow_up in ("simple sikit la", "pendek sikit la", "senang sikit boleh", "mudah sikit", "ringkas sikit", "ringkaskan"):
            _, second = self.chat("apa itu data pipeline", follow_up)
            self.assertEqual((second.intent, second.used_fallback, second.search_mode), ("question", False, "combined"), follow_up)
            self.assertTrue(answer_format.detect_simplify(follow_up), follow_up)
        for follow_up in ("tak faham la", "bagi contoh sikit"):
            _, second = self.chat("apa itu data pipeline", follow_up)
            self.assertFalse(second.used_fallback, follow_up)

    def test_follow_up_words_are_not_spell_corrected(self):
        self.assertEqual(self.pipeline.search_text("senang sikit boleh"), "senang sikit boleh")
        self.assertEqual(self.pipeline.search_text("pendek sikit la"), "pendek sikit la")

    def test_malay_refer_backs_with_common_words(self):
        """Author's test, 2026-12-05: "maaf saya tak faham cuba explain lagi" fell back ("maaf", "saya", "cuba" counted as topic words)."""
        for follow_up in ("maaf saya tak faham cuba explain lagi", "sorry tak faham", "boleh explain balik", "cuba terangkan semula",
                          "saya masih tak faham", "bagi example sikit"):
            _, second = self.chat("what is a data pipeline", follow_up)
            self.assertEqual((second.used_fallback, second.search_mode), (False, "combined"), follow_up)
        _, second = self.chat("what is a data pipeline", "bestnya")       # casual words stay topic words: still the nudge
        self.assertEqual(second.intent, "nudge")
        _, second = self.chat("what is a data pipeline", "penat la")
        self.assertEqual(second.intent, "emotional")

    def test_malay_first_questions_are_answered(self):
        """"apa itu etl" fell back as a first message; the Malay opener and connector words become English in the search text."""
        cases = {"apa itu etl": "what is etl", "apa itu olap": "what is olap", "apa beza etl dengan elt": "difference between etl and elt",
                 "kenapa kita perlu data cleaning": "why we need data cleaning", "macam mana nak buat data pipeline": "how to make data pipeline",
                 "camne nak load data dalam bigquery": "how to load data in bigquery"}
        for message, search in cases.items():
            self.assertEqual(self.pipeline.search_text(message), search)
            (result,) = self.chat(message)
            self.assertFalse(result.used_fallback, message)
        for message in ("apa itu fotosintesis", "nasi lemak sedap dekat mana"):
            (result,) = self.chat(message)
            self.assertTrue(result.used_fallback, message)

    def test_english_words_are_not_touched(self):
        for text in ("what is redundant data", "pandas dataframe", "standard deviation", "what is a data warehouse"):
            self.assertEqual(self.pipeline.search_text(text), text)

    def test_casual_example_requests_stay_on_the_topic(self):
        """Author's test, 2026-12-05: "can you please gimme an example" after a data lake answer was searched alone ("gimme" was a
        topic word) and the model gave an unrelated CAP-theorem example."""
        for follow_up in ("can you please gimme an example", "gimme an example bro", "got example ah", "go deeper", "continue",
                          "another example pls"):
            first, second = self.chat("what is a data lake", follow_up)
            self.assertEqual((second.used_fallback, second.search_mode), (False, "combined"), follow_up)
            self.assertEqual(second.chunks[0].chunk_id, first.chunks[0].chunk_id, follow_up)
        _, second = self.chat("what is a data lake", "what about the weather today")
        self.assertTrue(second.used_fallback)

    def test_switch_off(self):
        with mock.patch.object(settings, "FOLLOWUP_REFERBACK_RESCUE_ENABLED", False):
            _, second = self.chat("what is olap", "simpler please")
        self.assertTrue(second.used_fallback)


if __name__ == "__main__":
    unittest.main(verbosity=2)

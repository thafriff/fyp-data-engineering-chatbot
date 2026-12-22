"""
Offline tests for the 3-sentence stop (author's bug, 2026-12-22: "simpler" gave four paragraphs from qwen3.5:2b, which followed the
frozen prompt's "150 to 250 words" instead of the simplify line). NOTHING HERE CALLS A MODEL.

Run from the project root:  venv\\Scripts\\python tests\\test_simplify_offline.py
"""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")
os.environ["HF_HUB_OFFLINE"] = "1"

from config import settings  # noqa: E402
from src.core import conversation, intent, llm  # noqa: E402
from src.core.answer_format import first_sentences  # noqa: E402

LONG = ("A pipeline moves data [S05-0001]. It has two types, e.g. Kafka streams and version 3.5 batches [S05-0001]. It takes input "
        "and gives output. [S05-0002] For example, it reads a file [S05-0002].\n\nIn summary, it is a workflow.")
SHORT = LONG[:LONG.index(" For example")]

# (what the model writes, what is shown)
CASES = [(LONG, SHORT),
         ("One. Two! Three? Four.", "One. Two! Three?"),
         ("Only one sentence [S05-0001].", "Only one sentence [S05-0001]."),
         ("In simple terms:\n- It moves data\n- It cleans data\n- It stores data\n- It checks data",
          "In simple terms:\n- It moves data\n- It cleans data\n- It stores data"),
         ("Steps:\n1. Read the file.\n2. Clean it.\n3. Store it.\n4. Check it.", "Steps:\n1. Read the file.\n2. Clean it.\n3. Store it."),
         (settings.FALLBACK_MESSAGE, settings.FALLBACK_MESSAGE)]


class Cutting(unittest.TestCase):
    def test_every_case_whole_and_in_small_pieces(self):
        for text, shown in CASES:
            for size in (1, 3, 7, len(text)):
                pieces = [text[i:i + size] for i in range(0, len(text), size)]
                self.assertEqual("".join(first_sentences(iter(pieces), 3)), shown, (size, text))

    def test_the_model_is_stopped_early(self):
        closed = []

        def stream():
            try:
                yield from ("One. ", "Two. ", "Three. ", "Four. ", "Five. ")
                closed.append("ran to the end")
            finally:
                closed.append("closed")
        self.assertEqual("".join(first_sentences(stream(), 3)), "One. Two. Three.")
        self.assertEqual(closed, ["closed"])


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.core.rag import RagPipeline
        cls.pipeline = RagPipeline()

    def ask(self, *messages):
        """The shown answers of one offline chat whose model always writes the long answer."""
        chat, shown = conversation.Conversation(), []
        with (mock.patch.object(llm, "stream_generate", lambda *a, **k: iter([LONG])),
              mock.patch.object(intent, "classify", lambda message: "REAL_QUESTION"),
              mock.patch.object(conversation, "history_answer_problem", lambda *a: None)):
            for message in messages:
                result = self.pipeline.answer(message, model=settings.DEV_LLM_MODEL, conversation=chat)
                shown.append("".join(result.answer_stream))
                chat.record(result, shown[-1])
        return shown

    def test_only_the_simpler_answer_is_cut(self):
        self.assertEqual(self.ask("What is a data pipeline?", "simpler"), [LONG, SHORT])
        self.assertEqual(self.ask("what is a star schema in simple terms"), [SHORT])


if __name__ == "__main__":
    unittest.main(verbosity=2)

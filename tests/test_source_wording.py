"""
Offline tests for source_wording.py (author, 2026-12-22: "the course materials" sounds as if the student gave them) and for a student's
file whose own words the app did not know ("what is nlp" was searched as "what is nap"). NOTHING HERE CALLS A MODEL.

Run from the project root:  venv\\Scripts\\python tests\\test_source_wording.py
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
from src.core import intent, llm  # noqa: E402
from src.core.source_wording import clean, clean_stream  # noqa: E402
from src.core.uploads import UploadIndex  # noqa: E402

CASES = [
    ("The course materials highlight that NLP deals with new words [U1-0004].", "NLP deals with new words [U1-0004]."),
    ("It is fast [S05-0001]. The course materials also explicitly state that the star schema is simple.",
     "It is fast [S05-0001]. The star schema is simple."),
    ("According to the course materials, OLTP is fast.", "OLTP is fast."),
    ("Based on the provided course material, **OLAP** is slow.", "**OLAP** is slow."),
    ("As described in the course materials, it moves data.", "It moves data."),
    ("Additionally, the course materials note that it is cheap.", "Additionally, it is cheap."),
    ("While the course materials suggest that X is best, Y works.", "While X is best, Y works."),
    ("To achieve this, the course materials suggest using NLTK.", "To achieve this, the sources suggest using NLTK."),
    ("The course materials list four libraries.", "The sources list four libraries."),
    ("The course material lists four libraries.", "The source text lists four libraries."),
    ("These differ based on the provided excerpts: speed.", "These differ based on the sources: speed."),
    (settings.FALLBACK_MESSAGE, settings.FALLBACK_MESSAGE),
    ("Use this:\n```sql\n-- the course materials highlight that x\nSELECT 1;\n```\nThe course materials show that it works.",
     "Use this:\n```sql\n-- the course materials highlight that x\nSELECT 1;\n```\nIt works."),
    ("A pipeline moves course data. Materials are listed below.", "A pipeline moves course data. Materials are listed below."),
]

NOTES = ("# Natural Language Processing (NLP)\n\nNatural Language Processing (NLP) is the study of how computers understand human language.\n\n"
         "# Stages\n\nThe stages of NLP are lexical analysis, syntactic analysis and semantic analysis of a sentence.\n").encode()


class Wording(unittest.TestCase):
    def test_every_case_whole_and_streamed(self):
        for text, shown in CASES:
            self.assertEqual(clean(text), shown)
            long, long_shown = "It is a start. " * 12 + text + " It ends here." * 12, "It is a start. " * 12 + shown + " It ends here." * 12
            for size in (1, 4, 11, 60):
                for given, wanted in ((text, shown), (long, long_shown)):
                    pieces = [given[i:i + size] for i in range(0, len(given), size)]
                    self.assertEqual("".join(clean_stream(iter(pieces))), wanted, size)

    def test_a_long_answer_still_appears_while_it_is_written(self):
        given = iter(["A pipeline moves data. "] * 30)
        next(clean_stream(given))
        self.assertGreater(len(list(given)), 20)

    def test_off_switch(self):
        with mock.patch.object(settings, "SOURCE_WORDING_ENABLED", False):
            self.assertEqual(clean(CASES[0][0]), CASES[0][0])


class YourFile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.core.rag import RagPipeline
        cls.pipeline = RagPipeline()
        cls.uploads = UploadIndex()
        cls.uploads.add("nlp.md", NOTES, cls.pipeline.course.encode_passages)
        cls.session = cls.pipeline.with_uploads(cls.uploads)

    def ask(self, pipeline, message, model="qwen3.5:2b"):
        written = "The course materials highlight that it is fun [U1-0001]."
        cloud = llm.CloudAnswer(written, 1, 1, 0, 0.1, 0, 0.0, 0.0)
        with (mock.patch.object(llm, "stream_generate", lambda *a, **k: iter([written])), mock.patch.object(llm, "cloud_generate", lambda *a, **k: cloud),
              mock.patch.object(intent, "classify", lambda m: "REAL_QUESTION")):
            result = pipeline.answer(message, model=model)
            return result, result.cloud_call().text if result.cloud_call else "".join(result.answer_stream)

    def test_a_short_form_from_the_file_is_answered_from_it(self):
        for message in ("what is nlp", "What is NLP?"):
            result, _ = self.ask(self.session, message)
            self.assertFalse(result.used_fallback, message)
            self.assertEqual(result.chunks[0].source_type, "upload")

    def test_without_the_file_nothing_changes(self):
        self.assertTrue(self.ask(self.pipeline, "what is nlp")[0].used_fallback)
        self.assertEqual(self.pipeline.search_text("what is nlp"), "what is nap")
        self.assertTrue(self.ask(self.session, "what is the capital of france")[0].used_fallback)

    def test_a_typo_is_still_fixed_with_a_file(self):
        self.assertEqual(self.session.search_text("what is a data wharehouse"), "what is a data warehouse")

    def test_all_models_are_cleaned(self):
        for model in settings.DEV_STUDENT_MODELS:
            self.assertEqual(self.ask(self.session, "what is nlp", model)[1], "It is fun [U1-0001].", model)


if __name__ == "__main__":
    unittest.main(verbosity=2)

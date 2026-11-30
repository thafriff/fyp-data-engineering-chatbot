"""
Offline tests of feature C, session-only uploads (src/core/uploads.py, RagPipeline.with_uploads, src/app/upload_panel.py), against
the test set written and hashed before the code: evaluation/upload_cases.json and the CC0 notes in evaluation/fixtures/. The other
fixtures (PDF, scanned, encrypted, too big ...) are made in memory by evaluation/upload_fixtures.py.

No model is called: answers are faked. The real embedding model and course index are used wherever retrieval is checked.
The live answer checks (citations by a real model) are in evaluation/upload_eval.py --live.

Run from the project root:  venv\\Scripts\\python tests\\test_uploads.py
"""

import builtins
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "evaluation"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
sys.stdout.reconfigure(encoding="utf-8")
os.environ["HF_HUB_OFFLINE"] = "1"

from streamlit.testing.v1 import AppTest  # noqa: E402

import upload_fixtures as fx  # noqa: E402
from config import settings  # noqa: E402
from src.app.shared import source_label, sources_of  # noqa: E402
from src.core import citations, guardrail, intent, llm, quiz  # noqa: E402
from src.core.conversation import Conversation  # noqa: E402
from src.core.rag import RagPipeline  # noqa: E402
from src.core.uploads import UploadError, UploadIndex, extract, markdown_sections, split_text  # noqa: E402

CASES = json.loads(fx.CASES_FILE.read_text(encoding="utf-8"))
APP = str(ROOT / "src" / "app" / "app.py")


def fake_encode(texts):
    """Unit vectors: enough for the checks that do not look at similarity."""
    return np.tile(np.eye(1, 384, dtype="float32"), (len(texts), 1))


def no_classifier():
    return mock.patch.object(intent, "classify", lambda message: "REAL_QUESTION")


def fake_stream(question, chunks, model=None, **kwargs):
    """A local answer citing the first retrieved chunk; the transform is kept on the function for the prompt checks."""
    fake_stream.last = {"chunks": chunks, "transform": kwargs.get("transform"), "corrections": kwargs.get("corrections")}
    yield f"An answer [{chunks[0].chunk_id}]."


class HashedSet(unittest.TestCase):
    def test_the_set_and_its_fixture_are_the_ones_hashed_before_the_code(self):
        recorded = fx.recorded_hashes()
        self.assertEqual(hashlib.sha256(fx.CASES_FILE.read_bytes()).hexdigest(), recorded["upload_cases.json"])
        self.assertEqual(hashlib.sha256(fx.NOTES_FILE.read_bytes()).hexdigest(),
                         recorded["fixtures/upload_sample_iceberg_notes.md"])


class Chunking(unittest.TestCase):
    def test_pieces_keep_the_knowledge_base_sizes(self):
        text = " ".join(f"Sentence number {i} about snapshots." for i in range(400))
        pieces = split_text(text)
        self.assertGreater(len(pieces), 5)
        self.assertTrue(all(len(p) <= settings.CHUNK_SIZE for p in pieces))
        self.assertIn(pieces[0][-60:].split(". ")[-1][:20], pieces[1])         # neighbours overlap

    def test_markdown_is_split_by_headings_first(self):
        headings = [h for h, _ in markdown_sections(fx.notes_md().decode("utf-8"))]
        self.assertEqual(headings[:3], ["Apache Iceberg: study notes", "What Apache Iceberg is", "Snapshots and time travel"])
        self.assertEqual(len(headings), 8)

    def test_a_pdf_chunk_knows_its_page(self):
        kind, pages, pieces = extract("iceberg_notes.pdf", fx.notes_pdf())
        self.assertEqual((kind, pages), ("pdf", 8))
        self.assertEqual({p["page"] for p in pieces}, set(range(1, 9)))
        self.assertTrue(all(p["section"] == f"p. {p['page']}" for p in pieces))

    def test_a_heading_in_a_code_fence_is_not_a_heading(self):
        sections = markdown_sections("# Real\ntext here\n```\n# not a heading\n```\nmore")
        self.assertEqual([h for h, _ in sections], ["Real"])


class Rejections(unittest.TestCase):
    """UR01-UR07 of the hashed set, with the fake encoder (no similarity is involved)."""

    def test_each_rejection_case(self):
        for case in CASES["rejections"]:
            with self.subTest(case["id"]):
                index = UploadIndex()
                if case["id"] == "UR06":                     # a fourth file when three are already uploaded
                    for key in ("notes_md", "notes_pdf", "notes_txt"):
                        index.add(*fx.fixture(key), fake_encode)
                name, data = fx.fixture(case["fixture"])
                if case["id"] == "UR07":                     # indexed up to the cap, with a note naming what was left out
                    record = index.add(name, data, fake_encode)
                    self.assertEqual(len(index), settings.UPLOAD_MAX_CHUNKS)
                    self.assertIn(case["message_contains"], record.note)
                    self.assertIn("pages", record.note)
                    continue
                with self.assertRaises(UploadError) as raised:
                    index.add(name, data, fake_encode)
                self.assertIn(case["message_contains"], str(raised.exception))

    def test_a_full_index_refuses_more_and_a_duplicate_is_refused(self):
        index = UploadIndex()
        index.add(*fx.fixture("over_cap"), fake_encode)
        with self.assertRaises(UploadError) as raised:
            index.add(*fx.fixture("notes_md"), fake_encode)
        self.assertIn("600", str(raised.exception))
        index = UploadIndex()
        index.add(*fx.fixture("notes_md"), fake_encode)
        with self.assertRaises(UploadError):
            index.add(*fx.fixture("notes_md"), fake_encode)


class IndexState(unittest.TestCase):
    def test_ids_remove_and_clear(self):
        index = UploadIndex()
        first = index.add(*fx.fixture("notes_md"), fake_encode)
        second = index.add(*fx.fixture("notes_pdf"), fake_encode)
        self.assertEqual((first.chunk_ids[0], second.chunk_ids[0]), ("U1-0001", "U2-0001"))
        index.remove(first.number)
        self.assertEqual([f.name for f in index.files], ["iceberg_notes.pdf"])
        self.assertTrue(all(i.startswith("U2-") for i in index.chunks))
        third = index.add(*fx.fixture("notes_txt"), fake_encode)
        self.assertEqual(third.number, 1)                    # the lowest free number is reused
        index.clear()
        self.assertFalse(index)
        self.assertEqual(index.search(fake_encode(["q"]), 5), [])

    def test_nothing_is_written_to_disk(self):
        """No file is opened for writing and no temporary file appears while three kinds of file are indexed."""
        real_open = builtins.open

        def read_only_open(file, mode="r", *args, **kwargs):
            if any(flag in mode for flag in "wax+"):
                raise AssertionError(f"upload code opened {file!r} for writing")
            return real_open(file, mode, *args, **kwargs)

        payloads = [fx.fixture(k) for k in ("notes_md", "notes_pdf", "notes_txt")]   # made before the guard
        with tempfile.TemporaryDirectory() as watched:
            with mock.patch.object(builtins, "open", read_only_open), mock.patch.object(tempfile, "tempdir", watched), \
                    mock.patch.dict(os.environ, {"TMP": watched, "TEMP": watched, "TMPDIR": watched}):
                index = UploadIndex()
                for name, data in payloads:
                    index.add(name, data, fake_encode)
            self.assertEqual(os.listdir(watched), [])
        self.assertEqual(len(index.files), 3)


class Retrieval(unittest.TestCase):
    """The real pipeline (embedding model + course index) with the notes uploaded."""

    @classmethod
    def setUpClass(cls):
        def digest(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()
        cls.protected = [settings.CHUNKS_FILE, settings.FAISS_INDEX_FILE, settings.FAISS_ID_MAP_FILE]
        cls.before = {p: digest(p) for p in cls.protected}
        cls.pipeline = RagPipeline()
        cls.uploads = UploadIndex()
        cls.timings = {}
        for key in ("notes_md",):
            record = cls.uploads.add(*fx.fixture(key), cls.pipeline.course.encode_passages)
            cls.timings[key] = record.seconds
        cls.session = cls.pipeline.with_uploads(cls.uploads)
        cls.after = {p: digest(p) for p in cls.protected}

    def top(self, pipeline, text):
        return pipeline.retriever.retrieve(pipeline.search_text(text))

    def test_the_knowledge_base_files_are_unchanged(self):
        self.assertEqual(self.before, self.after)

    def test_no_upload_means_the_same_pipeline(self):
        self.assertIs(self.pipeline.with_uploads(None), self.pipeline)
        self.assertIs(self.pipeline.with_uploads(UploadIndex()), self.pipeline)
        self.assertIsNot(self.session, self.pipeline)
        self.assertIs(self.session.course, self.pipeline.retriever)
        self.assertIsNone(self.pipeline.uploads)              # the cached pipeline itself is never changed

    def test_upload_only_questions_retrieve_the_upload(self):
        for case in CASES["upload_only"]:
            with self.subTest(case["id"]):
                hits = self.top(self.session, case["text"])
                self.assertEqual(hits[0].source_type, "upload", (case["text"], hits[0].chunk_id))
                self.assertGreaterEqual(hits[0].score, settings.SIMILARITY_THRESHOLD)

    def test_course_questions_keep_their_top_chunk(self):
        for case in CASES["course"]:
            with self.subTest(case["id"]):
                alone, with_upload = self.top(self.pipeline, case["text"]), self.top(self.session, case["text"])
                self.assertEqual((alone[0].chunk_id, alone[0].score), (with_upload[0].chunk_id, with_upload[0].score))

    def test_off_topic_questions_still_fall_back(self):
        for case in CASES["off_topic"]:
            with self.subTest(case["id"]):
                self.assertLess(self.top(self.session, case["text"])[0].score, settings.SIMILARITY_THRESHOLD)

    def test_upload_citations_are_labelled_with_file_and_page_or_section(self):
        uploads = UploadIndex()
        uploads.add(*fx.fixture("notes_pdf"), self.pipeline.course.encode_passages)
        session = self.pipeline.with_uploads(uploads)
        hits = [h for h in self.top(session, "How does time travel work in Iceberg?") if h.source_type == "upload"]
        label = source_label(sources_of(hits)[0])
        self.assertRegex(label, r"^Your file · iceberg_notes\.pdf · p\. \d+$")
        md_hit = next(h for h in self.top(self.session, "What is Apache Iceberg?") if h.source_type == "upload")
        self.assertEqual(source_label(sources_of([md_hit])[0]), "Your file · iceberg_notes.md · What Apache Iceberg is")
        check = citations.check(f"Iceberg is a table format [{md_hit.chunk_id}].", [md_hit.chunk_id])
        self.assertEqual((check.text, check.cited_ids), ("Iceberg is a table format [1].", [md_hit.chunk_id]))


class Prompts(unittest.TestCase):
    """What the model is sent, through the real pipeline with the local stream faked."""

    @classmethod
    def setUpClass(cls):
        cls.pipeline = RagPipeline()
        cls.uploads = UploadIndex()
        cls.uploads.add(*fx.fixture("notes_md"), cls.pipeline.course.encode_passages)
        cls.session = cls.pipeline.with_uploads(cls.uploads)

    def setUp(self):
        for p in (mock.patch.object(llm, "stream_generate", fake_stream), no_classifier()):
            p.start()
            self.addCleanup(p.stop)

    def messages(self, pipeline, question):
        result = pipeline.answer(question, model=settings.DEV_LLM_MODEL)
        "".join(result.answer_stream)
        base = llm.build_messages(result.asked or question, fake_stream.last["chunks"], corrections=fake_stream.last["corrections"])
        transform = fake_stream.last["transform"]
        return result, transform(base) if transform else base

    def test_a_course_answer_is_byte_identical_with_an_upload_present(self):
        for case in CASES["course"]:
            with self.subTest(case["id"]):
                _, alone = self.messages(self.pipeline, case["text"])
                _, with_upload = self.messages(self.session, case["text"])
                self.assertEqual(json.dumps(alone), json.dumps(with_upload))
                self.assertNotIn(settings.UPLOAD_INSTRUCTION, json.dumps(alone))

    def test_an_upload_excerpt_is_labelled_and_gets_the_upload_line_once(self):
        result, messages = self.messages(self.session, "What is Apache Iceberg?")
        user = messages[-1]["content"]
        self.assertIn("(source: Student upload: iceberg_notes.md; section: What Apache Iceberg is)", user)
        self.assertEqual(user.count(settings.UPLOAD_INSTRUCTION), 1)
        self.assertEqual(messages[0]["content"], settings.SYSTEM_PROMPT)            # the frozen prompt is untouched
        self.assertTrue(result.chunks[0].chunk_id.startswith("U1-"))


class Routing(unittest.TestCase):
    """The assignment requests (UA01, UA02), multi-turn (UM01, UM02) and the other features with an upload (UF01-UF03)."""

    @classmethod
    def setUpClass(cls):
        cls.pipeline = RagPipeline()
        cls.uploads = UploadIndex()
        cls.uploads.add(*fx.fixture("notes_md"), cls.pipeline.course.encode_passages)
        cls.session = cls.pipeline.with_uploads(cls.uploads)

    def setUp(self):
        for p in (mock.patch.object(llm, "stream_generate", fake_stream), no_classifier()):
            p.start()
            self.addCleanup(p.stop)

    def test_my_uploaded_file_is_an_assessed_signal_only_with_an_upload(self):
        text = CASES["assignment"][0]["text"]                                    # UA01
        self.assertFalse(guardrail.detect_task_request(text).is_task)
        self.assertTrue(guardrail.detect_task_request(text, upload_present=True).is_task)
        self.assertTrue(self.session.answer(text, model=settings.DEV_LLM_MODEL).coach_mode)
        self.assertFalse(self.pipeline.answer(text, model=settings.DEV_LLM_MODEL).coach_mode)

    def test_follow_ups_search_the_upload_too(self):
        for case in CASES["multiturn"]:
            with self.subTest(case["id"]):
                conversation = Conversation()
                first = self.session.answer(case["turns"][0], model=settings.DEV_LLM_MODEL, conversation=conversation)
                conversation.record(first, "".join(first.answer_stream))
                second = self.session.answer(case["turns"][1], model=settings.DEV_LLM_MODEL, conversation=conversation)
                "".join(second.answer_stream)
                self.assertEqual(second.search_mode, case["expect"]["turn2_search"])
                self.assertEqual(second.chunks[0].source_type, "upload")

    def test_quiz_plan_and_small_talk_with_an_upload(self):
        with mock.patch.object(quiz, "make_quiz", lambda topic, chunks, model, search, on_status=None: {"chunks": chunks}):
            result = self.session.answer(CASES["features_with_upload"][0]["text"], model=settings.DEV_LLM_MODEL)
            self.assertEqual(result.intent, "quiz")
            self.assertEqual(result.chunks[0].source_type, "upload")
            self.assertEqual(result.quiz_call()["chunks"][0].source_type, "upload")
        plan = self.session.answer(CASES["features_with_upload"][1]["text"], model=settings.DEV_LLM_MODEL)
        self.assertEqual(plan.intent, "study_plan")
        self.assertTrue(plan.chunks and all(c.chunk_id.startswith("S") for c in plan.chunks))   # a plan is course only
        self.assertEqual(self.session.answer("hi").intent, "small_talk")

    def test_the_notebook_04_runners_never_import_the_upload_code(self):
        import re
        pattern = re.compile(r"^\s*(?:from|import)\s+[\w.]*(?:uploads|upload_panel)\b|from src\.core import .*\buploads\b", re.M)
        for path in (ROOT / "evaluation" / "notebook04").glob("*.py"):
            self.assertIsNone(pattern.search(path.read_text(encoding="utf-8")), path.name)


class Panel(unittest.TestCase):
    """The sidebar panel on the real chat page (AppTest), the answer model set to the local one and its stream faked."""

    def setUp(self):
        for p in (mock.patch.object(llm, "stream_generate", fake_stream), no_classifier(),
                  mock.patch.object(llm, "check_backend", lambda model: (True, "fake backend")),
                  mock.patch.object(llm, "_send_openai", side_effect=AssertionError("no cloud call")),
                  mock.patch.object(llm, "_send_google", side_effect=AssertionError("no cloud call"))):
            p.start()
            self.addCleanup(p.stop)
        self.at = AppTest.from_file(APP, default_timeout=240).run()
        self.assertFalse(self.at.exception, self.at.exception)

    def upload(self, key):
        name, data = fx.fixture(key)
        self.at.file_uploader[0].upload(name, data, "application/octet-stream").run()
        self.assertFalse(self.at.exception, self.at.exception)

    def test_the_warning_names_the_cloud_provider(self):
        notes = [h.proto.body for h in self.at.get("html") if h.proto.body.startswith('<p class="ui-upload-note">')]
        self.assertEqual(len(notes), 1)
        self.assertIn("personal information", notes[0])
        self.assertIn("DeepSeek", notes[0])                     # the default answer model is deepseek-flash

    def test_upload_answer_with_a_labelled_source_then_new_chat_clears(self):
        self.at.selectbox[0].set_value(settings.DEV_LLM_MODEL).run()
        self.upload("notes_md")
        uploads = self.at.session_state["uploads"]
        self.assertEqual([f.name for f in uploads.files], ["iceberg_notes.md"])
        self.assertTrue(any("iceberg_notes.md" in m.value for m in self.at.sidebar.markdown))
        self.at.chat_input[0].set_value("What is Apache Iceberg?").run()
        self.assertFalse(self.at.exception, self.at.exception)
        labels = [e.label for e in self.at.chat_message[-1].expander]
        self.assertIn("[1] Your file · iceberg_notes.md · What Apache Iceberg is", labels)
        next(b for b in self.at.button if b.label == settings.DEV_UI_NEW_CHAT_LABEL).click().run()
        self.assertFalse(self.at.session_state["uploads"])
        self.assertEqual(len(self.at.chat_message), 0)

    def test_a_scanned_pdf_is_refused_with_its_reason(self):
        self.upload("scanned_pdf")
        self.assertTrue(any("no text layer" in e.value for e in self.at.sidebar.error))
        self.assertFalse(self.at.session_state["uploads"])

    def test_remove_drops_the_file(self):
        self.upload("notes_md")
        next(b for b in self.at.button if b.label == settings.UPLOAD_REMOVE_LABEL).click().run()
        self.assertFalse(self.at.session_state["uploads"])


if __name__ == "__main__":
    unittest.main(verbosity=1)

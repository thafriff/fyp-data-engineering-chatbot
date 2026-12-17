"""Tests for evaluation/notebook04b/run_preference.py. Every model call is a fake: nothing here calls Ollama or a paid API.

Run: venv\\Scripts\\python evaluation\\notebook04b\\test_run_preference.py
"""

import json
import sys
import tempfile
import unittest
import zipfile
from collections import Counter
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import settings  # noqa: E402
import run_preference as rp  # noqa: E402

RAW_PRESENT = all((settings.NB04_RAW_DIR / f"{m}.json").exists() for m in settings.NB04B_CANDIDATES)


def good_reply(scores=(5, 4, 3, 2, 1), best="A", reason="It gives a worked example of the join"):
    """A valid rater reply as JSON text."""
    data = {letter: {"reason": f"{reason} {letter}", "score": s} for letter, s in zip(settings.NB04B_LETTERS, scores)}
    data["best"] = best
    return json.dumps(data)


class FakeCall:
    """Stands in for call_ollama: returns the queued replies in turn (the last one repeats) and counts the calls."""
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), 0

    def __call__(self, model, messages):
        self.calls += 1
        text = self.replies[min(self.calls, len(self.replies)) - 1]
        return text, {"prompt_tokens": 3000, "output_tokens": 300, "done_reason": "stop"}


class Settings(unittest.TestCase):
    def test_rater_models_avoid_candidate_and_judge_families(self):
        banned = ("gpt", "o1", "o3", "o4", "gemma", "gemini", "claude", "deepseek")
        for model in settings.NB04B_RATER_MODELS:
            self.assertFalse(model.lower().startswith(banned), model)
        families = [m.split(":")[0][:4] for m in settings.NB04B_RATER_MODELS]
        self.assertEqual(families, ["llam", "mini", "phi4", "qwen"])

    def test_sixteen_raters(self):
        ids = [r["id"] for r in rp.raters()]
        self.assertEqual(len(ids), 16)
        self.assertEqual(len(set(ids)), 16)
        self.assertEqual(set(settings.NB04B_PERSONAS), {"weak", "average", "strong", "non_native"})

    def test_outputs_are_outside_notebook04(self):
        for path in (settings.NB04B_DIR, settings.NB04B_RATINGS_FILE, settings.NB04B_PILOT_DIR, settings.NB04B_SUMMARY_FILE):
            self.assertNotIn(settings.NB04_DIR, Path(path).parents)
            self.assertNotEqual(Path(path), settings.NB04_DIR)


class Sample(unittest.TestCase):
    def setUp(self):
        self.questions = rp.load_questions()

    def test_ten_of_each_type_no_repeats_and_seeded(self):
        sample = rp.make_sample(self.questions)
        self.assertEqual(Counter(q["type"] for q in sample), Counter(settings.NB04B_SAMPLE_PER_TYPE))
        self.assertEqual(len({q["id"] for q in sample}), 30)
        for q in sample:
            self.assertEqual(self.questions[q["id"]]["type"], q["type"])
        self.assertEqual(sample, rp.make_sample(self.questions))

    def test_saved_sample_matches_the_seed(self):
        if not settings.NB04B_SAMPLE_FILE.exists():
            self.skipTest("prepare has not been run")
        self.assertEqual(rp.sample_ids(), [q["id"] for q in rp.make_sample(self.questions)])

    def test_author_orders_are_permutations(self):
        orders = rp.author_orders(rp.make_sample(self.questions))
        self.assertEqual(len(orders), 30)
        for models in orders.values():
            self.assertEqual(sorted(models), sorted(settings.NB04B_CANDIDATES))
        self.assertGreater(len({tuple(m) for m in orders.values()}), 10)

    def test_rater_order_is_seeded_and_differs_between_raters(self):
        first = rp.rater_order("llama3.2:3b|weak", "Q05")
        self.assertEqual(first, rp.rater_order("llama3.2:3b|weak", "Q05"))
        self.assertEqual(sorted(first), sorted(settings.NB04B_CANDIDATES))
        orders = {tuple(rp.rater_order(r["id"], "Q05")) for r in rp.raters()}
        self.assertGreater(len(orders), 5)


class Prompt(unittest.TestCase):
    def test_no_model_name_in_messages(self):
        messages = rp.build_messages("weak", "What is ETL?", ["one", "two", "three", "four", "five"])
        text = json.dumps(messages).lower()
        for name in ("deepseek", "gemini", "gpt", "claude", "gemma"):
            self.assertNotIn(name, text)
        self.assertIn("Answer E:", messages[1]["content"])
        self.assertIn("step-by-step", messages[0]["content"])
        self.assertIn("from 1 to 5 for how much it would help you learn this topic", messages[1]["content"])

    def test_schema_requires_every_letter_and_best(self):
        schema = rp.reply_schema()
        self.assertEqual(schema["required"], ["A", "B", "C", "D", "E", "best"])
        self.assertEqual(schema["properties"]["A"]["properties"]["score"]["enum"], [1, 2, 3, 4, 5])


class ParseReply(unittest.TestCase):
    def test_good_reply(self):
        rating, error = rp.parse_reply(good_reply())
        self.assertIsNone(error)
        self.assertEqual(rating["scores"]["A"], 5)
        self.assertEqual(rating["best"], "A")

    def test_reason_line_breaks_become_spaces(self):
        rating, _ = rp.parse_reply(good_reply(reason="two\nlines"))
        self.assertEqual(rating["reasons"]["A"], "two lines A")

    def test_bad_replies(self):
        cases = ["not json", "[1, 2]", json.dumps({"A": {"reason": "x", "score": 5}}),
                 good_reply(scores=(6, 4, 3, 2, 1)), good_reply(scores=(True, 4, 3, 2, 1)),
                 good_reply(scores=("4", 4, 3, 2, 1)), good_reply(best="F"), json.dumps({**json.loads(good_reply()), "C": {"reason": " ", "score": 3}}),
                 good_reply(reason="x" * (settings.NB04B_REASON_MAX_CHARS + 1))]
        for text in cases:
            rating, error = rp.parse_reply(text)
            self.assertIsNone(rating, text[:60])
            self.assertTrue(error)


@unittest.skipUnless(RAW_PRESENT, "notebook 04 raw answers are Git ignored and not present")
class Runs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.questions, self.answers = rp.load_questions(), rp.load_answers()
        self.rater = rp.raters()[0]

    def tearDown(self):
        self.tmp.cleanup()

    def test_answers_are_loaded_for_every_candidate(self):
        self.assertEqual(set(self.answers), set(settings.NB04B_CANDIDATES))
        for model in settings.NB04B_CANDIDATES:
            self.assertEqual(len(self.answers[model]), settings.NB04_EXPECTED_QUESTIONS)

    def test_retry_after_a_bad_reply_and_log_it(self):
        call = FakeCall("oops", good_reply())
        record = rp.rate_one(self.rater, "Q05", self.questions["Q05"], self.answers, self.dir / "f.jsonl", call=call)
        self.assertEqual(record["attempts"], 2)
        failures = rp.read_jsonl(self.dir / "f.jsonl")
        self.assertEqual(len(failures), 1)
        self.assertFalse(failures[0]["final"])

    def test_scores_are_mapped_back_to_models(self):
        record = rp.rate_one(self.rater, "Q05", self.questions["Q05"], self.answers, self.dir / "f.jsonl",
                             call=FakeCall(good_reply(best="B")))
        order = rp.rater_order(self.rater["id"], "Q05")
        self.assertEqual(record["ratings"][order[0]]["score"], 5)
        self.assertEqual(record["ratings"][order[4]]["score"], 1)
        self.assertEqual(record["best_model"], order[1])
        self.assertFalse(record["best_is_top"])
        self.assertTrue(record["context_ok"])

    def test_gives_up_after_the_retries(self):
        call = FakeCall("oops")
        record = rp.rate_one(self.rater, "Q05", self.questions["Q05"], self.answers, self.dir / "f.jsonl", call=call)
        self.assertIsNone(record)
        self.assertEqual(call.calls, settings.NB04B_MAX_RETRIES + 1)
        failures = rp.read_jsonl(self.dir / "f.jsonl")
        self.assertEqual([f["final"] for f in failures], [False, False, True])

    def test_run_saves_each_rating_and_resumes(self):
        call = FakeCall(good_reply())
        ratings = rp.run(["Q05"], self.dir / "r.jsonl", self.dir / "f.jsonl", call=call, log=lambda *_: None)
        self.assertEqual(len(ratings), 16)
        self.assertEqual(call.calls, 16)
        again = FakeCall(good_reply())
        rp.run(["Q05"], self.dir / "r.jsonl", self.dir / "f.jsonl", call=again, log=lambda *_: None)
        self.assertEqual(again.calls, 0)

    def test_stops_when_bad_replies_pass_five_percent(self):
        # Every pair needs one retry: 1 bad reply per 2 attempts = 50%, so the run stops once 20 attempts exist.
        replies = iter(["oops", good_reply()] * 100)
        call = lambda model, messages: (next(replies), {"prompt_tokens": 1, "done_reason": "stop"})
        with self.assertRaises(rp.FailureRateStop):
            rp.run(["Q05", "Q13"], self.dir / "r.jsonl", self.dir / "f.jsonl", call=call, log=lambda *_: None)
        bad, attempts, rate = rp.failure_rate(self.dir / "r.jsonl", self.dir / "f.jsonl")
        self.assertEqual(attempts, settings.NB04B_FAILURE_STOP_MIN_ATTEMPTS)
        self.assertEqual(rate, 0.5)

    def test_one_early_bad_reply_does_not_stop(self):
        replies = iter(["oops"] + [good_reply()] * 100)
        call = lambda model, messages: (next(replies), {"prompt_tokens": 1, "done_reason": "stop"})
        ratings = rp.run(["Q05", "Q13"], self.dir / "r.jsonl", self.dir / "f.jsonl", call=call, log=lambda *_: None)
        self.assertEqual(len(ratings), 32)          # 1 bad in 33 attempts = 3%

    def test_full_run_rates_q02_and_q06_first(self):
        if not settings.NB04B_SAMPLE_FILE.exists():
            self.skipTest("prepare has not been run")
        first, rest = rp.full_order()
        self.assertEqual(first, ["Q02", "Q06"])
        self.assertEqual(len(first + rest), 30)
        self.assertEqual(set(first + rest), set(rp.sample_ids()))

    def test_run_does_not_write_notebook04_files(self):
        before = {p: p.stat().st_mtime for p in settings.NB04_RAW_DIR.glob("*.json")}
        rp.run(["Q05"], self.dir / "r.jsonl", self.dir / "f.jsonl", call=FakeCall(good_reply()), log=lambda *_: None)
        self.assertEqual(before, {p: p.stat().st_mtime for p in settings.NB04_RAW_DIR.glob("*.json")})

    def test_pilot_report_and_persona_flag(self):
        fixed = list(settings.NB04B_CANDIDATES)   # one A-E order for every rater, so one reply = the same ratings
        with mock.patch.object(rp, "rater_order", lambda rater_id, qid: fixed):
            rp.run(["Q05", "Q13"], self.dir / "r.jsonl", self.dir / "f.jsonl", call=FakeCall(good_reply()),
                   log=lambda *_: None)
        report = rp.pilot_report(rp.read_jsonl(self.dir / "r.jsonl"), [], ["Q05", "Q13"], 30)
        self.assertEqual(report["ratings"], 32)
        self.assertEqual(report["json_failures"]["bad_replies"], 0)
        # The same reply for every persona: every model must be flagged as ignoring the personas.
        self.assertTrue(all(v["ignores_personas"] for v in report["persona_check"].values()))

    def test_persona_check_passes_when_personas_differ(self):
        def call(model, messages):
            persona = next(p for p, text in settings.NB04B_PERSONAS.items() if text in messages[0]["content"])
            scores = {"weak": (5, 4, 3, 2, 1), "average": (4, 4, 3, 2, 1), "strong": (1, 2, 3, 4, 5),
                      "non_native": (3, 3, 3, 2, 1)}[persona]
            return good_reply(scores=scores, reason=f"{persona} view"), {"prompt_tokens": 1, "done_reason": "stop"}
        rp.run(["Q05"], self.dir / "r.jsonl", self.dir / "f.jsonl", call=call, log=lambda *_: None)
        check = rp.persona_check(rp.read_jsonl(self.dir / "r.jsonl"), ["Q05"])
        self.assertFalse(any(v["ignores_personas"] for v in check.values()))


@unittest.skipUnless(RAW_PRESENT, "notebook 04 raw answers are Git ignored and not present")
class AuthorSheet(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "sheet.xlsx"
        self.questions, self.answers = rp.load_questions(), rp.load_answers()
        self.sample = rp.make_sample(self.questions)[:3]
        self.orders = rp.author_orders(self.sample)
        rp.write_author_sheet(self.sample, self.questions, self.answers, self.orders, self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_blank_sheet_reads_back_empty(self):
        sheet = rp.read_author_sheet(self.path)
        self.assertEqual(list(sheet), [q["id"] for q in self.sample])
        for item in sheet.values():
            self.assertEqual(item["scores"], {letter: None for letter in settings.NB04B_LETTERS})
            self.assertIsNone(item["best"])

    def test_no_model_name_in_the_sheet(self):
        with zipfile.ZipFile(self.path) as book:
            text = " ".join(book.read(n).decode("utf-8", "ignore") for n in book.namelist()).lower()
        for name in ("deepseek", "gemini", "gpt-4o", "claude", "sonnet", "gemma"):
            self.assertNotIn(name, text)

    def test_never_overwrites(self):
        with self.assertRaises(FileExistsError):
            rp.write_author_sheet(self.sample, self.questions, self.answers, self.orders, self.path)

    def test_filled_sheet_is_read(self):
        import xlsxwriter
        filled = Path(self.tmp.name) / "filled.xlsx"
        book = xlsxwriter.Workbook(str(filled))
        ws = book.add_worksheet("Rating")
        ws.write_row(0, 0, ["Question ID", "Question", "Answer", "Answer text", "Score (1-5)", "Best answer (A-E)", "Note"])
        for i, letter in enumerate(settings.NB04B_LETTERS):
            ws.write(1 + i, 2, letter)
            ws.write_number(1 + i, 4, 5 - i)
        ws.write(1, 0, "Q05")
        ws.write(1, 5, "b")
        ws.write(1, 6, "clearest")
        book.close()
        sheet = rp.read_author_sheet(filled)
        self.assertEqual(sheet["Q05"]["scores"], {"A": 5, "B": 4, "C": 3, "D": 2, "E": 1})
        self.assertEqual(sheet["Q05"]["best"], "B")
        self.assertEqual(sheet["Q05"]["note"], "clearest")


if __name__ == "__main__":
    unittest.main()

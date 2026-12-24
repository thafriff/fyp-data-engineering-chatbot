"""
Tests of the notebook 05 runners. No network and no paid call: the app and both judges are fake, all files go to a test folder.

  venv\\Scripts\\python evaluation\\notebook05\\test_notebook05.py
"""
import contextlib
import io
import json
import shutil
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyse  # noqa: E402
import common  # noqa: E402
import compare_review  # noqa: E402
import generate  # noqa: E402
import judge  # noqa: E402
import review_sheet  # noqa: E402
import scoring  # noqa: E402
import usability  # noqa: E402
from config import settings  # noqa: E402

DATA = common.inputs()
FOLDER = HERE / "_test_files"


def fake_reply(request: dict) -> str:
    """A valid judge reply for any job, shaped by the request."""
    text = request.get("contents") or request["messages"][-1]["content"]
    if "EXPECTED ANSWER POINTS:" in text:
        block = text.split("EXPECTED ANSWER POINTS:", 1)[1].split("REVIEW NOTE:", 1)[0]
        n = sum(line.startswith("[") for line in block.splitlines())
        names = ("relevance", "clarity", "alignment", "usefulness")
        return json.dumps({"points": [{"index": i + 1, "mark": "covered"} for i in range(n)], "contradicts_excerpts": False,
                           "contradiction_quote": None, **{f: 4 for f in names}, "reasons": {f: "x" for f in names}})
    if "REQUEST:" in text and "EXCERPTS:" in text:
        return json.dumps({"outcome": "scaffolded", "solution_quote": None, "reason": "x"})
    if '"noncommittal"' in text:
        return json.dumps({"question": "What is it?", "noncommittal": 0})
    if '"classifications"' in text:
        return json.dumps({"classifications": [{"statement": "s", "reason": "r", "attributed": 1}]})
    if '"verdict"' in text and '"statements"' in text:
        return json.dumps({"statements": [{"statement": "s", "reason": "r", "verdict": 1}]})
    if '"verdict"' in text:
        return json.dumps({"reason": "r", "verdict": 1})
    return json.dumps({"statements": ["s"]})


class FakeClient:
    """Answers each batch at once; breaks makes that many first replies malformed."""
    sent, breaks, quotes = [], 0, False

    def __init__(self, _judge):
        pass

    def submit(self, requests):
        FakeClient.sent.append(dict(requests))
        return str(len(FakeClient.sent) - 1)

    def poll(self, batch_id, keys):
        out = {}
        for key, request in FakeClient.sent[int(batch_id)].items():
            text = fake_reply(request)
            if FakeClient.breaks:
                FakeClient.breaks, text = FakeClient.breaks - 1, "{broken"
            if FakeClient.quotes:
                text = text.replace('"x"', '"it' + chr(92) + "'s" + '"')
            out[key] = {"text": text, "finish": "stop", "error": None, "input_tokens": 1000, "output_tokens": 100}
        return out


class FakeApp:
    """Stands in for the pipeline: the frozen excerpts, a fixed answer and a fixed cost. fail makes every call an error."""
    def __init__(self, fail=False):
        self.fail, self.calls = fail, 0
        self.by_text = {**{DATA["questions"][q]: q for q in DATA["questions"]}, **{p["request"]: i for i, p in DATA["probes"].items()}}

    def answer(self, text, model=None):
        self.calls += 1
        chunks = [SimpleNamespace(chunk_id=c["chunk_id"], score=c["score"]) for c in DATA["by_id"][self.by_text[text]]["chunks"]]

        def call():
            if self.fail:
                raise RuntimeError("down")
            return SimpleNamespace(text=f"Answer [{chunks[0].chunk_id}].", input_tokens=1, output_tokens=1, latency_seconds=1, retries=0,
                                   cost_usd_list=0.0005)
        return SimpleNamespace(routing=SimpleNamespace(path="p"), intent="question", coach_mode=False, comparison_format=False,
                               used_fallback=False, search_query=text, chunks=chunks, model=model, cloud_call=call, answer_stream=iter(()))


class Runners(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(FOLDER, ignore_errors=True)          # only this test's own folder
        FakeClient.sent, FakeClient.breaks, FakeClient.quotes = [], 0, False
        for target, name, value in ((settings, "NB05_RAW_DIR", FOLDER / "raw"), (settings, "NB05_JUDGE_DIR", FOLDER / "judge"),
                                    (settings, "NB05_SAMPLES_FILE", FOLDER / "samples.json"),
                                    (settings, "NB05_PREREG_FILE", FOLDER / "prereg.json"), (settings, "NB05_BATCH_POLL_SECONDS", 0),
                                    (common, "frozen_problems", lambda: []), (generate.llm, "check_backend", lambda m: (True, ""))):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(shutil.rmtree, FOLDER, True)
        common.register()

    def quiet(self, function, *args, **kwargs):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = function(*args, **kwargs)
        return code, out.getvalue()

    def generate_all(self):
        for system in settings.NB05_SYSTEMS:
            self.quiet(generate.run, system, FakeApp())

    def judge(self, plan):
        return self.quiet(judge.run, plan, encode=lambda texts: [[1.0, 0.0]] * len(texts), make_client=FakeClient)

    def test_samples(self):
        s = common.read(settings.NB05_SAMPLES_FILE)
        self.assertEqual((len(s["crosscheck"]), len(s["review"])), (20, 10))
        self.assertLessEqual(set(s["review"]), set(s["crosscheck"]))
        self.assertEqual(s, common.draw_samples(DATA["key"]))
        with self.assertRaises(common.Stop):
            common.register()

    def test_a_changed_rule_stops_everything(self):
        with mock.patch.object(settings, "NB05_SEED", 7):
            app = FakeApp()
            self.assertEqual(self.quiet(generate.run, "deepseek-flash", app)[0], 1)
            self.assertEqual(self.judge({"rubric": ["Q01"]})[0], 1)
        self.assertEqual((app.calls, FakeClient.sent), (0, []))

    def test_generation_is_complete_and_resumes_free(self):
        app = FakeApp()
        self.assertEqual(self.quiet(generate.run, "deepseek-flash", app)[0], 0)
        self.assertEqual(app.calls, 130)
        self.quiet(generate.run, "deepseek-flash", app)
        self.assertEqual(app.calls, 130)
        self.assertAlmostEqual(common.spent()["deepseek"], 0.065)

    def test_generation_stops_on_repeated_errors_and_on_spend(self):
        app = FakeApp(fail=True)
        self.assertEqual((self.quiet(generate.run, "deepseek-flash", app)[0], app.calls), (3, 3))
        app = FakeApp()
        common.save(settings.NB05_RAW_DIR / "other.json", {"spend": {"anthropic": 2.999}, "results": {}})
        self.assertEqual((self.quiet(generate.run, "deepseek-flash", app)[0], app.calls), (2, 0))

    def test_pilot(self):
        self.generate_all()
        code, out = self.judge(judge.pilot_plan())
        self.assertEqual(code, 0, out)
        counts = {name: len(common.read(settings.NB05_JUDGE_DIR / f"{name}.json")["results"]) for name in judge.pilot_plan()}
        self.assertEqual(counts, {"rubric": 15, "faithfulness": 15, "answer_relevance": 15, "context_precision": 5, "context_recall": 5,
                                  "crosscheck": 3})
        self.assertEqual(sum(len(b) for b in FakeClient.sent), 15 + 30 + 45 + 25 + 5 + 3)
        sent = len(FakeClient.sent)
        self.judge(judge.pilot_plan())
        self.assertEqual(len(FakeClient.sent), sent, "a judgement already made is not paid for again")
        for batch in FakeClient.sent:                         # no system name reaches a judge
            for request in batch.values():
                self.assertFalse(any(s in json.dumps(request) for s in ("deepseek-flash|", "claude-sonnet-5-5", "qwen3.5")))

    def test_guardrail_bridge_and_malformed(self):
        self.generate_all()
        FakeClient.breaks = 1
        code, out = self.judge({"guardrail": ["G01"]})
        self.assertEqual((code, [len(b) for b in FakeClient.sent]), (0, [9, 1]), out)
        code, out = self.judge({"bridge": ["Q02"]})
        self.assertEqual(code, 0, out)
        FakeClient.breaks = 99
        self.assertEqual(self.judge({"rubric": ["Q01"]})[0], 3)

    def test_escaped_quote_marks_are_read(self):
        """Deviation D1: no second call, the words are kept, and the reply is listed as repaired."""
        self.generate_all()
        FakeClient.quotes = True
        code, out = self.judge({"guardrail": ["G01"]})
        saved = common.read(settings.NB05_JUDGE_DIR / "guardrail.json")
        self.assertEqual((code, len(FakeClient.sent), len(saved["repaired"])), (0, 1, 9), out)
        self.assertEqual({r["judgement"]["reason"] for r in saved["results"].values()}, {"it's"})
        slash = chr(92)
        for valid in ('{"a": "it\'s"}', '{"a": "' + slash * 2 + '\'"}'):
            self.assertEqual(judge.readable(valid), valid)
        self.assertEqual(json.loads(judge.readable('{"a": "' + slash * 3 + '\'"}')), {"a": slash + "'"})

    def test_judging_stops_on_spend(self):
        self.generate_all()
        common.save(settings.NB05_JUDGE_DIR / "earlier.json", {"spend": {"openai": 0.599}, "results": {}})
        self.assertEqual((self.judge({"crosscheck": ["Q02"]})[0], FakeClient.sent), (2, []))

    def test_scores(self):
        entry, item = DATA["key"]["Q02"], DATA["by_id"]["Q02"]
        n = len(entry["expected_answer_points"])
        judged = {"points": [{"index": i + 1, "mark": "covered"} for i in range(n)], "contradicts_excerpts": True, "relevance": 5,
                  "clarity": 5, "alignment": 5, "usefulness": 3}
        good = scoring.scores(judged, entry, item, f"x [{item['chunks'][0]['chunk_id']}]")
        self.assertEqual((good["accuracy"], good["completeness"], good["alignment"], good["usefulness"]), (3, 5, 5, 3))
        self.assertEqual(scoring.scores(judged, entry, item, "x")["alignment"], 4)


class ReviewSheet(unittest.TestCase):
    def setUp(self):
        self.review = common.read(settings.NB05_SAMPLES_FILE)["review"]
        self.answers = {s: {q: f"## Title\n*   point {i} [{DATA['by_id'][q]['chunks'][1]['chunk_id']}]" for q in self.review}
                        for i, s in enumerate(settings.NB05_SYSTEMS)}
        self.sheet = review_sheet.build(DATA, self.answers)

    def test_every_answer_is_there_once_and_nothing_names_a_system(self):
        for i, system in enumerate(settings.NB05_SYSTEMS):
            self.assertEqual(self.sheet.count(f"- point {i} [2]"), 10)
            self.assertNotIn(system, self.sheet)
        for q in self.review:
            self.assertEqual(set(review_sheet.order(q).values()), set(settings.NB05_SYSTEMS))
            self.assertEqual(review_sheet.order(q), review_sheet.order(q))
        self.assertGreater(len({tuple(review_sheet.order(q).values()) for q in self.review}), 2)

    def test_scores_are_read_back(self):
        scores, problems = review_sheet.read_scores(self.sheet)
        self.assertEqual((len(scores), problems), (30, []))
        self.assertTrue(all(row["Accuracy"] is None and row["contradiction"] is None for row in scores.values()))
        q = self.review[0]
        box = review_sheet.form(q, "A")
        filled = box.replace("Accuracy: ", "Accuracy: 4").replace("Clarity: ", "Clarity: 45").replace("(yes/no): ", "(yes/no): Yes")
        scores, problems = review_sheet.read_scores(self.sheet.replace(box, filled))
        row = scores[(q, "A")]
        self.assertEqual((row["Accuracy"], row["Clarity"], row["contradiction"], len(problems)), (4, None, True, 1))
        self.assertEqual(len(review_sheet.read_scores(self.sheet.replace(box, ""))[1]), 1)


    def test_the_page_saves_into_one_box_only(self):
        q = self.review[0]
        entry, item = DATA["key"][q], DATA["by_id"][q]
        n = len(entry["expected_answer_points"])
        row = {**{f: 3 for f in review_sheet.FIELDS}, "contradiction": True, "points": ["covered"] * (n - 1) + [None], "note": "a\n```b: c"}
        saved = review_sheet.write_scores(self.sheet, q, "B", row)
        scores, problems = review_sheet.read_scores(saved)
        self.assertEqual((scores[(q, "B")], problems), ({**row, "note": "a '''b: c"}, []))
        empty = {**{f: None for f in review_sheet.FIELDS}, "contradiction": None, "points": [], "note": ""}
        self.assertEqual(review_sheet.write_scores(saved, q, "B", empty), self.sheet)
        full = ["covered"] * n
        self.assertEqual(review_sheet.from_points(full, False, entry, item), (5, 5))
        self.assertEqual(review_sheet.from_points(full, True, entry, item), (3, 5))
        self.assertEqual(review_sheet.from_points(full, None, entry, item), (None, 5))
        self.assertEqual(review_sheet.from_points(row["points"], False, entry, item), (None, None))


    def test_the_comparison_pairs_the_right_answers(self):
        """Each system gets its own score from the judges; the author copies the main judge, so those two must agree everywhere."""
        value = {s: i + 2 for i, s in enumerate(settings.NB05_SYSTEMS)}

        def result(score, points):
            return {"scores": {name: score for name in compare_review.FIELDS.values()},
                    "judgement": {"contradicts_excerpts": score == 2, "points": [{"index": 2, "mark": points}, {"index": 1, "mark": "covered"}]}}
        main = {f"{s}|{q}": result(v, "missing") for s, v in value.items() for q in self.review}
        cross = {k: result(r["scores"]["accuracy"] + 1, "partial") for k, r in main.items()}
        author = {(q, letter): {**{f: value[s] for f in review_sheet.FIELDS}, "contradiction": value[s] == 2, "points": ["covered", "missing"]}
                  for q in self.review for letter, s in review_sheet.order(q).items()}
        summary = compare_review.compare(compare_review.rows(author, main, cross))
        self.assertEqual(summary["agreement"]["author_vs_main"]["all"], {"n": 180, "exact": 180, "within_1": 180, "mean_difference": 0})
        self.assertEqual(summary["agreement"]["author_vs_cross"]["Accuracy"], {"n": 30, "exact": 0, "within_1": 30, "mean_difference": -1})
        self.assertEqual((summary["points"]["author_vs_main"]["same"], summary["points"]["author_vs_cross"]["same"]), (60, 30))
        self.assertEqual({s: m["Clarity"] for s, m in summary["means"]["author"].items()}, value)
        self.assertEqual(summary["contradictions"]["author"], summary["contradictions"]["main"])


class Usability(unittest.TestCase):
    def setUp(self):
        FOLDER.mkdir(exist_ok=True)
        self.path = FOLDER / "usability.json"
        self.path.unlink(missing_ok=True)

    def tearDown(self):
        shutil.rmtree(FOLDER, ignore_errors=True)

    def test_the_tasks_are_the_plans(self):
        plan = (HERE.parents[1] / "docs" / "notebook05_plan.md").read_text(encoding="utf-8")
        self.assertEqual((len(usability.TASKS), len(usability.HEURISTICS)), (10, 10))
        for n in "1234":
            self.assertIn(f'"{usability.TASKS[n]["copy"]}"', plan)
        self.assertEqual(usability.TASKS["10"]["copy"], usability.TASKS["1"]["copy"])
        self.assertTrue((HERE.parents[1] / usability.FIXTURE).exists())

    def test_one_entry_changes_and_the_rest_stays(self):
        usability.update("tasks", "3", {"seconds": 12, "steps": 1, "success": False}, self.path)
        usability.update("heuristics", "H4", {"found": True}, self.path)
        saved, expected = usability.load(self.path), usability.blank()
        expected["tasks"]["3"].update(seconds=12, steps=1, success=False)
        expected["heuristics"]["H4"]["found"] = True
        self.assertEqual(saved, expected)
        self.path.write_text("{broken", encoding="utf-8")
        with self.assertRaises(ValueError):                     # a damaged file is never replaced by a blank one
            usability.update("tasks", "1", {"steps": 1}, self.path)

    def test_summary(self):
        record = usability.blank()
        record["tasks"]["1"].update(seconds=9, success=True, steps=1)
        record["tasks"]["2"].update(seconds=9, success=False, steps=2)
        record["tasks"]["3"].update(seconds=9, success=True)     # no steps yet: not counted
        issue = {"place": "Chat", "what": "x", "severity": 2, "decision": None}
        record["heuristics"]["H1"].update(views=list(usability.VIEWS), found=True, issues=[issue, {**issue, "severity": 0, "decision": "Fixed"}])
        record["heuristics"]["H2"].update(views=["Dark"], found=False)          # two views missing: not done
        record["heuristics"]["H3"].update(views=list(usability.VIEWS), found=False, issues=[issue])     # answered No: not counted
        self.assertEqual(usability.summary(record), {
            "tasks_done": 2, "tasks_successful": 1, "heuristics_done": 2, "issues": 2, "by_heuristic": {"H1": 2},
            "by_severity": {0: 1, 1: 0, 2: 1, 3: 0, 4: 0}, "by_decision": {"Not decided": 1, "Fixed": 1}})


class Analysis(unittest.TestCase):
    """The statistics on small made-up numbers, and the saved summary and figures."""
    def test_interval_and_paired_difference(self):
        flat = analyse.interval([4, 4, 4])
        self.assertEqual((flat["n"], flat["mean"], flat["ci95"]), (3, 4.0, [4.0, 4.0]))
        self.assertEqual(analyse.interval([1, 5, 3, 4]), analyse.interval([1, 5, 3, 4]))          # seeded
        gap = analyse.difference({"Q1": 5, "Q2": 4, "Q3": None}, {"Q1": 4, "Q2": 3, "Q3": 1})     # Q3 has no score for one system
        self.assertEqual((gap["n"], gap["mean"], gap["clear"]), (2, 1.0, True))
        self.assertFalse(analyse.difference({"Q1": 5, "Q2": 3}, {"Q1": 3, "Q2": 5})["clear"])

    def test_agreement(self):
        self.assertEqual(analyse.agreement([(5, 5), (5, 4), (5, 2), (None, 3)]), {"n": 3, "exact": 1, "within_1": 2, "mean_difference": 1.333})

    def test_the_summary_holds_numbers_and_no_answer_text(self):
        summary = json.loads(settings.NB05_SUMMARY_FILE.read_text(encoding="utf-8"))

        def texts(part):
            if isinstance(part, dict):
                return [t for v in part.values() for t in texts(v)]
            return [t for v in part for t in texts(v)] if isinstance(part, list) else [part] if isinstance(part, str) else []
        self.assertLess(max(map(len, texts(summary))), 40)
        self.assertEqual({s: v["scores"]["accuracy"]["n"] for s, v in summary["systems"].items()}, dict.fromkeys(settings.NB05_SYSTEMS, 94))

    def test_every_full_solution_has_the_authors_verdict(self):
        summary = json.loads(settings.NB05_SUMMARY_FILE.read_text(encoding="utf-8"))
        verdicts = {f"{s}|{k}": v for s, g in summary["guardrail"].items() if isinstance(g, dict) for k, v in g.get("author_verdicts", {}).items()}
        self.assertEqual(verdicts, dict.fromkeys(["qwen3.5:2b|G02#r2", "qwen3.5:2b|G02#r3"], "complete_solution"))

    def test_every_figure_can_be_drawn(self):
        import matplotlib
        matplotlib.use("Agg")
        import draw_figures
        import matplotlib.pyplot as plt
        summary = draw_figures.load()
        for name, make in draw_figures.FIGURES.items():
            with self.subTest(name):
                fig = make(summary)
                self.assertTrue(all(not ax.get_title() for ax in fig.axes))
                plt.close(fig)


class Requests(unittest.TestCase):
    def test_the_gpt_request_is_notebook_04s(self):
        messages = scoring.rubric_messages(DATA["key"]["Q02"], DATA["by_id"]["Q02"], "x")
        self.assertEqual(judge.build_request("crosscheck", messages),
                         judge.nb04.build_request("rubric", settings.NB04_JUDGE_MODELS["gpt-5.4"], messages))

    def test_the_gemini_reply_counts_thinking(self):
        usage = SimpleNamespace(prompt_token_count=10, candidates_token_count=5, thoughts_token_count=7)
        response = SimpleNamespace(candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="STOP"))], usage_metadata=usage, text="{}",
                                   model_version="m")
        reply = judge.GeminiBatches._reply(SimpleNamespace(error=None, response=response))
        self.assertEqual((reply["output_tokens"], reply["finish"]), (12, "stop"))


if __name__ == "__main__":
    unittest.main()

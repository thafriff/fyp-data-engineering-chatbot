"""
Checks "Study plan from your file" (author, 2026-12-08) against evaluation/file_plan_cases.json, written and hashed BEFORE the code
(the hash is checked first). Offline by default: no model is called (the model call fails on purpose, so the template questions are
what a failed call leaves).

    venv\\Scripts\\python evaluation\\file_plan_eval.py           offline: course plans byte-identical, structure, time, too short,
                                                                 guardrail and focus cases, general checks on every plan built
    venv\\Scripts\\python evaluation\\file_plan_eval.py --live    also the registered live runs on deepseek-flash (PAID, about $0.01);
                                                                 saves evaluation/features/runs/file_plan_live.json (Git ignored)

The PDF fixtures are built in memory from the case file's page texts and bookmarks (PyMuPDF); nothing is written to disk.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from unittest import mock

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from config import settings  # noqa: E402
from src.core import file_plan, llm, quiz, study_plan  # noqa: E402
from src.core.rag import RagPipeline  # noqa: E402
from src.core.study_plan import PlanRequest  # noqa: E402
from src.core.uploads import UploadIndex  # noqa: E402

CASES = ROOT / "evaluation" / "file_plan_cases.json"
HASH = ROOT / "evaluation" / "file_plan_cases.sha256"
OUT = ROOT / "evaluation" / "features" / "runs" / "file_plan_live.json"
MODEL = "deepseek-flash"
ID = re.compile(settings.UPLOAD_CHUNK_ID_PATTERN + r"|S\d{2}-\d{4}")


def check_hash() -> None:
    expected = HASH.read_text(encoding="utf-8").split()[0]
    actual = hashlib.sha256(CASES.read_bytes()).hexdigest()
    if actual != expected:
        sys.exit(f"file_plan_cases.json changed after it was hashed ({actual[:8]} != {expected[:8]})")


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()


def pdf_bytes(pages: list[str], toc: list | None) -> bytes:
    """A small text PDF, one page per text, with the bookmarks given."""
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 545, 790), text, fontsize=10)
    if toc:
        document.set_toc(toc)
    data = document.tobytes()
    document.close()
    return data


def file_bytes(spec: dict) -> bytes:
    if "fixture" in spec:
        return (ROOT / spec["fixture"]).read_bytes()
    if "pages" in spec:
        return pdf_bytes(spec["pages"], spec.get("toc"))
    return spec["text"].encode("utf-8")


def no_model(*args, **kwargs):
    raise RuntimeError("offline evaluation: no model call")


def course_prints(pipeline: RagPipeline) -> dict:
    """The same fingerprints as the case file's, on the current code."""
    out = {}
    for topic, req in (("data warehousing", PlanRequest(topic="data warehousing", minutes=180, mode="hours")),
                       ("kafka", PlanRequest(topic="kafka", minutes=45, mode="hours")),
                       ("sql joins", PlanRequest(topic="sql joins", minutes=360, mode="days", days=3, minutes_per_day=120))):
        result = pipeline.plan_for(req, model=MODEL)
        seen = {}

        def fake(model, messages, max_tokens, json_output=False, on_status=None):
            seen["messages"] = messages
            raise RuntimeError("stop")
        with mock.patch.object(llm, "cloud_complete", fake):
            plan = result.plan_call()
        key = f"{topic}|{req.mode}|{req.minutes}"
        structure = {k: plan[k] for k in ("topic", "mode", "days", "minutes_per_day", "budget_minutes", "more_time", "review_minutes",
                                          "chunk_ids", "section_count", "note", "covered_titles")}
        structure["sessions"] = [{k: s[k] for k in ("n", "day", "minutes", "break_after", "items", "checkpoint")}
                                 for s in plan["sessions"]]
        out[key + "|structure"] = digest(structure)
        out[key + "|prompt"] = digest(seen["messages"])
        out[key + "|questions"] = digest([s["questions"] for s in plan["sessions"]])
    return out


def request(case: dict) -> PlanRequest:
    if "days" in case:
        per_day = round(case["hours_per_day"] * 60)
        return PlanRequest(topic="", minutes=case["days"] * per_day, mode="days", days=case["days"], minutes_per_day=per_day,
                           per_day_given=True)
    return PlanRequest(topic="", minutes=case.get("minutes", 120), mode="hours")


def general(plan: dict, own: set[str], budget: int, name: str) -> list[str]:
    """The registered general checks; returns what failed."""
    bad = []
    if any(s["minutes"] > settings.PLAN_SESSION_MINUTES for s in plan["sessions"]):
        bad.append("a session over 45 min")
    if study_plan.total_minutes(plan) > budget:
        bad.append(f"uses {study_plan.total_minutes(plan)} min of {budget}")
    # a sub-topic continued in the next session repeats its chunk IDs, so the order is checked on the first appearance of each
    order = list(dict.fromkeys(i for s in plan["sessions"] for item in s["items"] for i in item["chunk_ids"]))
    if order != sorted(order, key=lambda i: int(i.split("-")[1])) and not plan.get("focus") and not plan["more_time"]:
        bad.append("not in file order")
    if not set(order) <= own:
        bad.append("a chunk from outside the file")
    if any(item.get("review") for s in plan["sessions"] for item in s["items"]):
        bad.append("a review padding item")
    if plan.get("card_title") != settings.FILE_PLAN_CARD_TITLE.format(name=name):
        bad.append("card title")
    return bad


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="also the live runs on deepseek-flash (paid)")
    args = parser.parse_args()
    check_hash()
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    results: dict[str, list[bool]] = {}

    def record(group: str, case_id: str, ok: bool, detail: str = "") -> None:
        results.setdefault(group, []).append(ok)
        print(f"{'ok  ' if ok else 'FAIL'} {group} {case_id} {detail}")

    pipeline = RagPipeline()
    now = course_prints(pipeline)
    for key, value in cases["course_plan_fingerprints"].items():
        record("course_identical", key, now[key] == value, now[key][:8])

    numbers, own, names = {}, {}, {}
    for key, spec in cases["files"].items():          # each file in its own session index (the session cap is 3 files)
        index = UploadIndex()
        made = index.add(spec["name"], file_bytes(spec), pipeline.course.encode_passages)
        numbers[key], own[key], names[key] = (index, made.number), set(made.chunk_ids), spec["name"]

    def prepare(key: str, case: dict, focus: str = "", model: str = MODEL):
        index, number = numbers[key]
        with mock.patch.object(llm, "cloud_complete", no_model):
            return file_plan.prepare(index, number, focus, request(case), model, pipeline.course.encode_query,
                                     pipeline.search_text)

    def titles(key: str) -> list[str]:
        index, number = numbers[key]
        record_ = next(f for f in index.files if f.number == number)
        return [s["title"] for s in file_plan.sections(record_, index.file_chunks(number))]

    built: list[tuple[str, str, dict, int]] = []
    for case in cases["structure_cases"]:
        got = titles(case["file"])
        if "expect_titles" in case:
            ok = got == case["expect_titles"]
        elif case["file"] == "md_notes":
            text = (ROOT / cases["files"]["md_notes"]["fixture"]).read_text(encoding="utf-8")
            from src.core.uploads import markdown_sections
            ok = got == list(dict.fromkeys(h for h, _ in markdown_sections(text) if h))
        else:
            ok = bool(got) and all(re.fullmatch(r"Part \d+", t) for t in got) and len(got) >= 2
        record("structure", case["id"], ok, str(got))

    for case in cases["time_cases"]:
        got = prepare(case["file"], case)
        ok = got.kind == "plan"
        detail = got.kind
        if ok:
            plan = got.plan
            bad = general(plan, own[case["file"]], request(case).minutes, names[case["file"]])
            if case["id"] == "T01":
                bad += [] if (not plan["more_time"] and str(plan["need_minutes"]) in plan["note"]) else ["no honest note"]
            if case["id"] == "T02":
                bad += [] if (len(plan["sessions"]) == 1 and plan["more_time"]) else ["expected 1 session + more time"]
            ok = not bad
            detail = (f"sessions {[s['minutes'] for s in plan['sessions']]} breaks {[s['break_after'] for s in plan['sessions']]} "
                      f"need {plan['need_minutes']} more {len(plan['more_time'])} note {plan['note']!r} {bad}")
            built.append((case["id"], case["file"], plan, request(case).minutes))
        record("time", case["id"], ok, detail)

    for case in cases["too_short_cases"]:
        got = prepare(case["file"], case)
        record("too_short", case["id"], got.kind == "too_short" and got.plan_call is None, f"{got.kind}: {got.message}")

    for case in cases["guardrail_cases"]:
        with mock.patch.object(quiz, "_generate", side_effect=AssertionError("no model call")):
            got = prepare(case["file"], {"minutes": 120}, case["focus"])
        expect = case["expect"]
        ok = got.kind not in ("brief", "task") if expect == "not refused" else got.kind == expect and got.plan_call is None
        record("guardrail", case["id"], ok, got.kind)

    for case in cases["focus_cases"]:
        got = prepare(case["file"], case, case["focus"])
        expect = case["expect"].split(" ")[0]
        ok = got.kind == expect
        detail = got.kind
        if got.kind == "plan":
            covered = [i["title"] for s in got.plan["sessions"] for i in s["items"]]
            ok = ok and set(covered) == {"Stream processing"}
            ok = ok and not general(got.plan, own[case["file"]], case["minutes"], names[case["file"]])
            detail += f" {covered}"
        else:
            detail += f": {got.message}"
        record("focus", case["id"], ok, detail)

    # offline questions and checkpoints: every cited ID is the file's (template questions after the failed model call)
    for case_id, key, plan, budget in built:
        index, number = numbers[key]
        got = prepare(key, {"minutes": budget} if plan["mode"] == "hours" else
                      {"days": plan["days"], "hours_per_day": plan["minutes_per_day"] / 60})
        with mock.patch.object(llm, "cloud_complete", no_model):
            written = got.plan_call()
        record("offline_questions", case_id, set(written["chunk_ids"]) <= own[key],
               f"questions kept {sum(len(s['questions']) for s in written['sessions'])}, errors {len(written['write_errors'])}")

    print()
    for group, oks in results.items():
        print(f"{group}: {sum(oks)}/{len(oks)}")

    if args.live:
        live(cases, prepare, numbers, own, pipeline)


def live(cases: dict, prepare, numbers: dict, own: dict, pipeline: RagPipeline) -> None:
    """The registered live runs: the plan's goals and questions, and (when asked) the first checkpoint quiz. Saved after each run."""
    saved, total = [], 0.0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for run in cases["live"]["runs"]:
        got = prepare(run["file"], run)
        plan = got.plan_call()
        study = [s for s in plan["sessions"] if s["items"]]
        cost = (plan.get("usage") or {}).get("cost_usd_list", 0.0)
        entry = {**run, "sessions": len(study), "questions": [s["questions"] for s in study],
                 "sessions_with_question": sum(bool(s["questions"]) for s in study), "question_stats": plan["question_stats"],
                 "errors": plan["write_errors"], "cost_usd_list": cost}
        if run.get("checkpoint"):
            index, number = numbers[run["file"]]
            from src.app.plan_view import checkpoint_chunks
            n = next(s["n"] for s in plan["sessions"] if s["checkpoint"])
            titles, chunk_ids = checkpoint_chunks(plan, n)
            chunks, call = file_plan.checkpoint(index, number, titles, chunk_ids, MODEL, pipeline.course.encode_query,
                                                pipeline.search_text)
            made = call()
            cited = {i for item in made["items"] for i in item["chunk_ids"]}
            cited |= {i for item in made["items"] for i in ID.findall(item["explanation"])}
            entry.update(checkpoint_questions=len(made["items"]), checkpoint_out_of_file=sorted(cited - own[run["file"]]),
                         checkpoint_cost=made["usage"]["cost_usd_list"], checkpoint_items=made["items"])
            cost += made["usage"]["cost_usd_list"]
        total += cost
        saved.append(entry)
        OUT.write_text(json.dumps({"model": MODEL, "runs": saved, "cost_usd_list": total}, indent=1, ensure_ascii=False),
                       encoding="utf-8")
        print(f"live {run['file']} {run['minutes']} min: {entry['sessions']} sessions, {entry['sessions_with_question']} with a "
              f"kept question, stats {entry['question_stats']}"
              + (f", checkpoint {entry['checkpoint_questions']} questions, out-of-file {entry['checkpoint_out_of_file']}"
                 if run.get("checkpoint") else "") + f", ${cost:.4f}")
    print(f"live total ${total:.4f} at list price")


if __name__ == "__main__":
    main()

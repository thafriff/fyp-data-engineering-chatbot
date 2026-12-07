"""
Checks "Quiz from your file" (author, 2026-12-07) against evaluation/file_quiz_cases.json, written and hashed BEFORE the code (the
hash is checked first). Offline by default: no model is called (the model call is replaced by one that records the prompt and stops).

    venv\\Scripts\\python evaluation\\file_quiz_eval.py           offline: course prompts byte-identical, topic cases (round 1 = the
                                                                 course rule alone, round 2 = with FILE_QUIZ_WORD_RULE), guardrail,
                                                                 every prompt's excerpts from the chosen file only
    venv\\Scripts\\python evaluation\\file_quiz_eval.py --live    also the live runs on deepseek-flash (PAID, about $0.01): the
                                                                 registered runs + F07 and F09; saves evaluation/features/runs/
                                                                 file_quiz_live.json (Git ignored: it holds the file's text in answers)
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from config import settings  # noqa: E402
from src.core import file_quiz, quiz  # noqa: E402
from src.core.rag import RagPipeline  # noqa: E402
from src.core.uploads import UploadIndex  # noqa: E402

CASES = ROOT / "evaluation" / "file_quiz_cases.json"
HASH = ROOT / "evaluation" / "file_quiz_cases.sha256"
OUT = ROOT / "evaluation" / "features" / "runs" / "file_quiz_live.json"
MODEL = "deepseek-flash"


class Stop(Exception):
    """Raised by the recording stand-in for the model call."""


def check_hash() -> None:
    expected = HASH.read_text(encoding="utf-8").split()[0]
    actual = hashlib.sha256(CASES.read_bytes()).hexdigest()
    if actual != expected:
        sys.exit(f"file_quiz_cases.json changed after it was hashed ({actual[:8]} != {expected[:8]})")


def digest(messages) -> str:
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()


def file_bytes(spec: dict) -> bytes:
    return (ROOT / spec["fixture"]).read_bytes() if "fixture" in spec else spec["text"].encode("utf-8")


def sent_messages(call) -> list[dict]:
    """The messages a quiz_call would send on its first attempt (the model is never reached)."""
    seen = []

    def record(messages, model, on_status, max_tokens=None):
        seen.append(messages)
        raise Stop
    with mock.patch.object(quiz, "_generate", record):
        try:
            call()
        except Stop:
            pass
    return seen[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="also run the live quizzes on deepseek-flash (paid)")
    args = parser.parse_args()
    check_hash()
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    results: dict[str, list[bool]] = {}

    def record(group: str, case_id: str, ok: bool, detail: str = "") -> None:
        results.setdefault(group, []).append(ok)
        print(f"{'ok  ' if ok else 'FAIL'} {group} {case_id} {detail}")

    pipeline = RagPipeline()

    # 1. course quizzes byte-identical (fingerprints computed before quiz.py changed)
    prints = cases["course_prompt_fingerprints"]
    for topic, size in (("star schema", 3), ("kafka", 5), ("data quality", 10)):
        result = pipeline.quiz_for_topic(topic, model=MODEL, size=size)
        shape = settings.QUIZ_SIZES[size]
        for label, avoid in (("first", None), ("retry", prints["retry_avoid"])):
            key = f"{topic}|{size}|{label}"
            got = digest(quiz.build_messages(result.quiz_topic, result.chunks, shape["mcq"], shape["short"], avoid))
            record("course_identical", key, got == prints[key], got[:8])
        sent = digest(sent_messages(result.quiz_call))
        record("course_identical", f"{topic}|{size}|sent by make_quiz", sent == prints[f"{topic}|{size}|first"], sent[:8])

    # 2. the files of the session
    uploads = UploadIndex()
    numbers = {key: uploads.add(spec["name"], file_bytes(spec), pipeline.course.encode_passages).number
               for key, spec in cases["files"].items()}
    own = {key: set(next(f for f in uploads.files if f.number == n).chunk_ids) for key, n in numbers.items()}

    def prepare(key: str, topic: str, size: int = 3, model: str = MODEL):
        return file_quiz.prepare(uploads, numbers[key], topic, model, size, pipeline.course.encode_query, pipeline.search_text)

    # 3. topic cases, both rounds
    for round_no, rule in ((1, False), (2, True)):
        with mock.patch.object(settings, "FILE_QUIZ_WORD_RULE", rule):
            for case in cases["topic_cases"]:
                got = prepare(case["file"], case["topic"], case.get("size", 3))
                expect = "quiz" if case["expect"].startswith("quiz") else "not_found"
                ok = got.kind == expect
                detail = f"expected {expect}, got {got.kind}"
                if got.kind == "quiz":
                    ids = [c.chunk_id for c in got.chunks]
                    ok = ok and set(ids) <= own[case["file"]]
                    detail += f" {ids}"
                    if case["expect"] == "quiz_whole_file":
                        everything = sorted(own[case["file"]])
                        ok = ok and ids == sorted(ids) and ids[0] == everything[0] and ids[-1] == everything[-1]
                    messages = sent_messages(got.quiz_call)
                    cited = set(re.findall(settings.UPLOAD_CHUNK_ID_PATTERN + r"|S\d{2}-\d{4}", messages[1]["content"]))
                    ok = ok and cited <= own[case["file"]] and settings.QUIZ_FILE_EXCERPTS_HEADER in messages[1]["content"] \
                        and messages[0]["content"] == settings.QUIZ_FILE_SYSTEM_PROMPT and "Course excerpts" not in messages[1]["content"]
                record(f"topics_round{round_no}", case["id"], ok, detail)

    # 4. grounding search: the chosen file only
    got = prepare("delta", "time travel")
    hits = got.search("How do you read an older version of a table with time travel?") if got.search else []
    record("grounding_search", "F07 file only", bool(hits) and all(h.chunk_id in own["delta"] for h in hits),
           str([h.chunk_id for h in hits]))

    # 5. guardrail
    for spec in cases["guardrail"]["files"]:
        signals = file_quiz.looks_like_brief(file_bytes(spec).decode("utf-8"))
        record("guardrail_files", spec["id"], bool(signals) == spec["refuse"], str(signals))
    brief = UploadIndex()
    spec = cases["guardrail"]["files"][0]
    number = brief.add(spec["name"], file_bytes(spec), pipeline.course.encode_passages).number
    with mock.patch.object(quiz, "_generate", side_effect=AssertionError("no model call for a brief")):
        got = file_quiz.prepare(brief, number, "", MODEL, 3, pipeline.course.encode_query, pipeline.search_text)
    record("guardrail_files", "B01 via prepare: no quiz_call", got.kind == "brief" and got.quiz_call is None, got.message or "")
    for case in cases["guardrail"]["topics"]:
        got = prepare(case["file"], case["topic"])
        record("guardrail_topics", case["id"], (got.kind == "task") == case["refuse"], got.kind)

    print()
    for group, oks in results.items():
        print(f"{group}: {sum(oks)}/{len(oks)}")

    if args.live:
        live(cases, prepare, own)


def live(cases: dict, prepare, own: dict) -> None:
    """The registered live runs (+ F07 two files, F09 short file), saved after every run."""
    runs = [{"file": cases["live"]["file"], **r} for r in cases["live"]["runs"]]
    runs += [{"file": "delta", "topic": "time travel", "size": 3, "case": "F07"},
             {"file": "tiny", "topic": "", "size": 5, "case": "F09"}]
    saved, total = [], 0.0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for run in runs:
        prepared = prepare(run["file"], run["topic"], run["size"])
        entry = {**run, "kind": prepared.kind}
        try:
            made = prepared.quiz_call()
        except quiz.QuizError as error:
            entry.update(error=str(error), usage=error.usage, rounds=error.rounds)
            items = []
        else:
            items = made["items"]
            entry.update(items=items, usage=made["usage"], rounds=made["rounds"], seconds=made["seconds"])
        cited = {i for item in items for i in item["chunk_ids"]}
        cited |= {i for item in items for i in re.findall(settings.UPLOAD_CHUNK_ID_PATTERN + r"|S\d{2}-\d{4}", item["explanation"])}
        entry["questions"] = len(items)
        entry["out_of_file_citations"] = sorted(cited - own[run["file"]])
        cost = (entry.get("usage") or {}).get("cost_usd_list", 0.0)
        total += cost
        saved.append(entry)
        OUT.write_text(json.dumps({"model": MODEL, "runs": saved, "cost_usd_list": total}, indent=1, ensure_ascii=False),
                       encoding="utf-8")
        print(f"live {run.get('case', '')} {run['file']} topic={run['topic']!r} size={run['size']}: {len(items)} questions, "
              f"out-of-file citations {entry['out_of_file_citations']}, ${cost:.4f}" + (f", {entry['error']}" if "error" in entry else ""))
    print(f"live total ${total:.4f} at list price")


if __name__ == "__main__":
    main()

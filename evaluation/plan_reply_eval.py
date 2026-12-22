"""
Runs the locked cases of evaluation/plan_reply_cases.json: the message after "How much time do you have?" or "Which topic?". Real search,
no model call. Run from the project root:  venv\\Scripts\\python evaluation\\plan_reply_eval.py [design|held_out]
"""
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest import mock

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "evaluation")]

import chat_file_eval  # noqa: E402
from src.core import intent, rag  # noqa: E402
from src.core.conversation import Conversation  # noqa: E402

CASES_FILE = ROOT / "evaluation" / "plan_reply_cases.json"


def cases() -> dict:
    """The cases, after checking that the file is the locked one."""
    data = CASES_FILE.read_bytes()
    assert hashlib.sha256(data).hexdigest() == CASES_FILE.with_suffix(".sha256").read_text(encoding="utf-8").split()[0], "cases changed"
    return json.loads(data)


def run(pipeline, uploads, case: dict) -> tuple[bool, str]:
    """(passed, what happened) for one case: the first message, then the reply, in one conversation."""
    session, convo = pipeline.with_uploads(uploads) if case.get("file") else pipeline, Conversation()
    with mock.patch.object(intent, "classify", lambda m: "REAL_QUESTION"):
        session.answer(case["first"], model="deepseek-flash", conversation=convo)
        result = session.answer(case["reply"], model="deepseek-flash", conversation=convo)
    request = result.routing.plan_request if result.routing else None
    if not case["plan"]:
        return request is None, f"{result.intent} {request}"
    ok = request is not None and (request.topic, request.minutes, request.days) == (case["topic"], case["minutes"], case.get("days"))
    return ok, f"{result.intent} {request}"


def main() -> None:
    data, pipeline = cases(), rag.RagPipeline()
    uploads = chat_file_eval.attach(pipeline, chat_file_eval.cases()["files"], ["nlp_notes.md"])
    for part in sys.argv[1:] or ["design", "held_out"]:
        results = [(c, *run(pipeline, uploads, c)) for c in data[part]]
        print(f"{part}: {sum(ok for _, ok, _ in results)}/{len(results)}")
        for case, ok, what in results:
            if not ok:
                print(f"  MISS {case['id']} {case['first']!r} -> {case['reply']!r}: {what}")


if __name__ == "__main__":
    main()

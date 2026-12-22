"""
Runs the locked cases of evaluation/file_wording_cases.json: asking in the chat for a plan or quiz of the attached file. Real search, no
model call. Run from the project root:  venv\\Scripts\\python evaluation\\file_wording_eval.py [design|held_out]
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
from src.core import chat_files, file_plan, file_quiz, intent, rag  # noqa: E402
from src.core.conversation import Conversation  # noqa: E402

CASES_FILE = ROOT / "evaluation" / "file_wording_cases.json"


def cases() -> dict:
    """The cases, after checking that the file is the locked one."""
    data = CASES_FILE.read_bytes()
    assert hashlib.sha256(data).hexdigest() == CASES_FILE.with_suffix(".sha256").read_text(encoding="utf-8").split()[0], "cases changed"
    return json.loads(data)


def got(session, message: str) -> str:
    """plan / plan_time / quiz when the message became one of the WHOLE file, else other. A time question is answered with "2 hours"."""
    topics, convo = [], Conversation()

    def spy(module):
        real = module.prepare
        return mock.patch.object(module, "prepare", lambda i, n, topic, *rest: topics.append(topic) or real(i, n, topic, *rest))

    def ask(text):
        return chat_files.from_file(session, session.answer(text, model="deepseek-flash", conversation=convo), text, "deepseek-flash", convo)
    with mock.patch.object(intent, "classify", lambda m: "REAL_QUESTION"), spy(file_plan), spy(file_quiz):
        result, number = ask(message)
        asked_time = result.intent == "plan_ask_time"
        if asked_time:
            result, number = ask("2 hours")
    if number is None or topics[-1:] != [""]:
        return "other"
    return "quiz" if result.quiz_call else "plan_time" if asked_time else "plan"


def session():
    """The pipeline with the notes attached."""
    pipeline = rag.RagPipeline()
    return pipeline.with_uploads(chat_file_eval.attach(pipeline, chat_file_eval.cases()["files"], ["nlp_notes.md"]))


def main() -> None:
    data, chat = cases(), session()
    for part in sys.argv[1:] or ["design", "held_out"]:
        results = [(message, want, got(chat, message)) for message, want in data[part]]
        print(f"{part}: {sum(want == what for _, want, what in results)}/{len(results)}")
        for message, want, what in results:
            if want != what:
                print(f"  MISS {message!r}: wanted {want}, got {what}")


if __name__ == "__main__":
    main()

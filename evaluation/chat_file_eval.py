"""
Runs the locked cases of evaluation/chat_file_cases.json (quizzes and plans asked for in the chat while a file is attached) with the real
search and no model call. Run from the project root:  venv\\Scripts\\python evaluation\\chat_file_eval.py [design|held_out]
"""
import hashlib
import json
import os
import sys
from pathlib import Path
from unittest import mock

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.core import chat_files, file_plan, file_quiz, intent, rag, uploads  # noqa: E402
from src.core.conversation import Conversation  # noqa: E402

CASES_FILE = ROOT / "evaluation" / "chat_file_cases.json"
MODEL = "deepseek-flash"          # only its name is used (quiz size limits); the calls are never made


def cases() -> dict:
    """The cases, after checking that the file is the one that was locked before the code."""
    data = CASES_FILE.read_bytes()
    expected = CASES_FILE.with_suffix(".sha256").read_text(encoding="utf-8").split()[0]
    assert hashlib.sha256(data).hexdigest() == expected, "chat_file_cases.json was changed"
    return json.loads(data)


def attach(pipeline, files: dict, names: list[str]) -> uploads.UploadIndex:
    """A session's uploads holding the named files of the cases (a fixture path or the text itself)."""
    index = uploads.UploadIndex()
    for name in names:
        text = files[name]
        data = (ROOT / "evaluation" / text).read_bytes() if text.startswith("fixtures/") else text.encode()
        index.add(name, data, pipeline.course.encode_passages)
    return index


def run(pipeline, files: dict, case: dict) -> tuple[bool, str]:
    """(passed, what happened) for one case: made or not, from what, which file, which topic and how many questions."""
    seen = {}

    def spy(module, name):
        """Record the file, topic and size given to file_quiz.prepare / file_plan.prepare."""
        real = getattr(module, name)

        def call(index, number, topic, *rest):
            seen.update(topic=topic, file=next(f.name for f in index.files if f.number == number),
                        size=rest[1] if module is file_quiz else None)
            return real(index, number, topic, *rest)
        return mock.patch.object(module, name, call)
    index = attach(pipeline, files, case.get("files", ["nlp_notes.md"]))
    session = pipeline.with_uploads(index)
    with mock.patch.object(intent, "classify", lambda m: "REAL_QUESTION"), spy(file_quiz, "prepare"), spy(file_plan, "prepare"):
        convo = Conversation()
        result, number = chat_files.from_file(session, session.answer(case["message"], model=MODEL, conversation=convo),
                                              case["message"], MODEL, convo)
    made = "plan" if result.plan_call else "quiz" if result.quiz_call else None
    source = "refused" if made is None else "file" if number is not None else "course"
    ok = source == case["made_from"] and (made is None or made == case["kind"])
    if source == "file" and ok:
        ok = seen["file"] == case["file"] and case["topic"] in (None, seen["topic"]) and case.get("size") in (None, seen["size"])
    said = "" if made else "".join(result.answer_stream)[:90]
    return ok, f"{made} from {source} {seen or ''} {said}"


def main() -> None:
    data, pipeline = cases(), rag.RagPipeline()
    for part in sys.argv[1:] or ["design", "held_out"]:
        results = [(c, *run(pipeline, data["files"], c)) for c in data[part]]
        print(f"{part}: {sum(ok for _, ok, _ in results)}/{len(results)}")
        for case, ok, what in results:
            if not ok:
                print(f"  MISS {case['id']} {case['message']!r}: {what}")


if __name__ == "__main__":
    main()

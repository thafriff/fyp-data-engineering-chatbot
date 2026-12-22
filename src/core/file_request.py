"""
A study plan or quiz asked for FROM THE ATTACHED FILE, in any usual wording (author, 2026-12-23: "make a study plan form my file" got the
fallback, because "form my file" was read as part of the topic and "my file" as a sign of homework).

Runs only when a file is attached, before the ordinary routing (RagPipeline.answer). It finds the words that name the file ("from my
file", "based on the pdf i uploaded", the file's own name), takes them out, and reads what is left:
  "make a study plan"        -> a plan of the whole file
  "10 questions"             -> a quiz of the whole file
  "quiz me on spark"         -> a quiz on spark, from the file
Anything else ("what is in my file", "write the answer to question 2 from my file") returns None and is routed as before. What is left is
still checked by the homework guardrail, and the file itself by file_quiz / file_plan. Settings: FILE_REQUEST_*.
"""
import re
from dataclasses import replace

from config import settings
from src.core import command_typos, guardrail, quiz, study_plan
from src.core.intent import Intent

_FILE = re.compile(settings.FILE_REQUEST_FILE_PATTERN, re.IGNORECASE)
_QUIZ = [re.compile(p, re.IGNORECASE) for p in settings.FILE_REQUEST_QUIZ_PATTERNS]
_QUIZ_WORD = re.compile(r"\b(?:quiz|test|questions?)\b", re.IGNORECASE)
_PLAN_EXTRA = re.compile(r"\b(?:" + "|".join(settings.FILE_REQUEST_PLAN_EXTRA) + r")\b", re.IGNORECASE)


def _without_file(message: str, files: list) -> tuple[str, int] | None:
    """(the message without the words that name the file, the file's number), or None when no file is named. A file named by its own name
    is that file; "my file" is the newest one."""
    number, text = files[-1].number, " ".join(message.split())
    for record in files:
        place = text.lower().find(record.name.lower())
        if place >= 0:
            number = record.number
            text = f"{text[:place]} my file {text[place + len(record.name):]}"
            break
    text = re.sub(r"[\s.?!]+$", "", command_typos.repair(" ".join(text.split())))
    rest, found = _FILE.subn(" ", text, count=1)
    return (" ".join(rest.split()), number) if found else None


def detect(message: str, files: list) -> Intent | None:
    """The routing decision for a plan or quiz of an attached file, else None. files: UploadIndex.files."""
    named = _without_file(message, files) if files else None
    if named is None:
        return None
    rest, number = named
    if guardrail.detect_task_request(_QUIZ_WORD.sub(" ", rest)).is_task:
        return None
    match = next((m for p in _QUIZ if (m := p.fullmatch(rest))), None)
    if match:
        topic = (match.groupdict().get("topic") or "").strip()
        return Intent("quiz", path="file_request", quiz_topic=topic or settings.CHAT_FILE_WHOLE_TOPIC, from_file=number)
    request = study_plan.detect(rest)
    if request is None:
        return None
    topic = " ".join(_PLAN_EXTRA.sub(" ", request.topic).split())
    if not topic:                              # the whole file: called as the message calls it when that reads as a file ("from file")
        as_typed = study_plan.detect(message)
        topic = as_typed.topic if as_typed and quiz.names_the_file(as_typed.topic) else settings.CHAT_FILE_WHOLE_TOPIC
    return Intent("study_plan", path="file_request", plan_request=replace(request, topic=topic, from_file=number))

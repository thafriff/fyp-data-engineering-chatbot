"""
Quiz from your file (author, 2026-12-07; Quiz page only). A quiz made from ONE of the session's uploaded files (feature C) and
nothing else. Cases hashed before this code: evaluation/file_quiz_cases.json (b3575c17...).

- Sources kept apart: the excerpts are that file's chunks only, and the grounding check of every question (quiz.check_item's search)
  searches that file only. No course chunk and no other file can be given to the model or cited.
- Topic optional: a topic is searched in the file with the same cleaned text and the same SIMILARITY_THRESHOLD rule as a course quiz
  (top TOP_K, extra excerpts for bigger sizes only at QUIZ_EXTRA_MIN_SCORE); below it -> "your file doesn't seem to cover this", no
  quiz. No topic -> excerpts spread evenly across the whole file, in file order.
- Guardrail: a file that looks like an assignment, lab sheet or exam paper (looks_like_brief) and a typed topic that asks for a task
  to be done (the chat's task-request check with the upload signals, plus QUIZ_FILE_TASK_PATTERNS) get no quiz and a message saying
  why; no model is called.
- The quiz itself is quiz.make_quiz with source=<file name>: the same checks, attempts, sizes and notes as a course quiz.

Not imported by src/core/rag.py, so the notebook 04/05 runners (which import rag) never load it; course quizzes are unchanged.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from config import settings
from src.core import guardrail, quiz
from src.core.retriever import RetrievedChunk
from src.core.uploads import UploadedFile, UploadIndex

_BRIEF = {kind: re.compile(pattern, re.IGNORECASE) for kind, pattern in settings.QUIZ_FILE_BRIEF_PATTERNS.items()}
_TASK = [re.compile(p, re.IGNORECASE) for p in settings.QUIZ_FILE_TASK_PATTERNS]


@dataclass
class FileQuiz:
    """What the Quiz page needs: kind "quiz" (call quiz_call(on_status) to write and check it), or "brief" / "task" / "not_found"
    with the message to show instead (no model call)."""
    kind: str
    name: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    message: str | None = None
    quiz_call: Callable[..., dict] | None = None
    size_note: str | None = None
    search: Callable[[str], list[RetrievedChunk]] | None = None     # the grounding search of every question: this file only


def brief_signals(text: str) -> list[str]:
    """The kinds of assignment / exam-brief signal in a text (QUIZ_FILE_BRIEF_PATTERNS), in settings order."""
    return [kind for kind, pattern in _BRIEF.items() if pattern.search(text)]


def looks_like_brief(text: str) -> list[str] | None:
    """The signals when a file reads as an assignment, lab sheet or exam paper (at least QUIZ_FILE_BRIEF_MIN_KINDS different kinds),
    else None. One kind alone is common in study notes ("this comes up in the exam", "Exercise 1")."""
    kinds = brief_signals(text)
    return kinds if len(kinds) >= settings.QUIZ_FILE_BRIEF_MIN_KINDS else None


def file_signals(record: UploadedFile, chunks: list[RetrievedChunk]) -> list[str] | None:
    """looks_like_brief for an uploaded file: its Markdown headings, each on its own line, then the text of its parts. The headings
    are read apart because a part's text does not hold them ("# Assignment 1", "## Question 1 (10 marks)"; 2026-12-21)."""
    return looks_like_brief("\n".join([*(record.headings or []), *(c.text for c in chunks)]))


def asks_for_task(topic: str) -> bool:
    """True when a typed topic asks for a task to be done, not a topic to be quizzed on: the chat's task-request check with an upload
    present (GUARDRAIL_UPLOAD_SIGNALS count), or "answer / solve ... question 2" (QUIZ_FILE_TASK_PATTERNS)."""
    return guardrail.detect_task_request(topic, upload_present=True).is_task or any(p.search(topic) for p in _TASK)


def spread(chunks: list[RetrievedChunk], n: int) -> list[RetrievedChunk]:
    """n chunks spaced evenly from the first to the last, in file order (all of them when the file has n or fewer)."""
    if len(chunks) <= n:
        return list(chunks)
    if n == 1:
        return [chunks[0]]
    return [chunks[round(i * (len(chunks) - 1) / (n - 1))] for i in range(n)]


def excerpt_count(size: int) -> int:
    """How many excerpts a quiz of this size is written from (the course quiz's numbers: TOP_K for 3, then QUIZ_SIZES top_k)."""
    return settings.QUIZ_SIZES[size]["top_k"] or settings.TOP_K


def mentions(topic: str, chunk: RetrievedChunk) -> bool:
    """True when every content word of the topic (quiz.content_words: no stop words, plurals folded) is in the chunk's text or
    heading. False for a topic with no content word."""
    words = quiz.content_words(topic)
    return bool(words) and words <= quiz.content_words(f"{chunk.section or ''} {chunk.text}")


def topic_chunks(uploads: UploadIndex, number: int, topic: str, size: int, encode_query: Callable[[str], object],
                 clean: Callable[[str], str]) -> list[RetrievedChunk] | None:
    """The excerpts for a topic in one file, or None when the file does not cover it.
    Covered = the course rule (the best chunk scores at least SIMILARITY_THRESHOLD) OR, round 2 (2026-12-07, after round 1 of the
    hashed cases), at least one chunk mentions every content word of the topic (FILE_QUIZ_WORD_RULE). Why: the 0.70 line was set on
    the course knowledge base with whole questions; a short topic against a student's notes scores lower ("time travel" 0.668 on the
    chunk headed "Snapshots and time travel"), while the off-topic cases score 0.56 and mention none of their words.
    Excerpts: the chunks that mention the topic first, then the rest of the file's best matches; past TOP_K only a mention or a score
    at QUIZ_EXTRA_MIN_SCORE (as for a course quiz)."""
    every = uploads.search_file(encode_query(clean(topic)), number, settings.UPLOAD_MAX_CHUNKS)    # the whole file, best first
    named = [c for c in every if mentions(topic, c)] if settings.FILE_QUIZ_WORD_RULE else []
    if not every or (every[0].score < settings.SIMILARITY_THRESHOLD and not named):
        return None
    ordered = (named + [c for c in every if c not in named])[:excerpt_count(size)]
    return ordered[:settings.TOP_K] + [c for c in ordered[settings.TOP_K:] if c in named or c.score >= settings.QUIZ_EXTRA_MIN_SCORE]


def prepare(uploads: UploadIndex, number: int, topic: str, model: str, size: int,
            encode_query: Callable[[str], object], clean: Callable[[str], str]) -> FileQuiz:
    """Everything before the model call. encode_query(text) embeds a search text (the course retriever's model, as for indexing);
    clean(text) is the pipeline's search-text cleaning (RagPipeline.search_text), the same as a chat question gets."""
    record = next((f for f in uploads.files if f.number == number), None)
    if record is None:
        raise ValueError(f"no uploaded file number {number}")
    name, topic = record.name, (topic or "").strip()
    whole = uploads.file_chunks(number)
    signals = file_signals(record, whole)
    if signals:
        return FileQuiz("brief", name, message=settings.QUIZ_FILE_BRIEF_REFUSED.format(name=name, why=", ".join(signals)))
    if topic and asks_for_task(topic):
        return FileQuiz("task", name, message=settings.QUIZ_FILE_TASK_REFUSED)
    size, size_note = quiz.fit_size(size, model)

    def search(question: str) -> list[RetrievedChunk]:
        """The grounding search of every question: this file only, top TOP_K, as a student message would be searched."""
        return uploads.search_file(encode_query(clean(question)), number, settings.TOP_K)

    if topic:
        chunks = topic_chunks(uploads, number, topic, size, encode_query, clean)
        if chunks is None:
            return FileQuiz("not_found", name, message=settings.QUIZ_FILE_NOT_FOUND.format(name=name, topic=topic))
        prompt_topic = topic
    else:
        chunks = spread(whole, excerpt_count(size))
        prompt_topic = settings.QUIZ_FILE_WHOLE_TOPIC

    def call(on_status=None) -> dict:
        made = quiz.make_quiz(prompt_topic, chunks, model, search, on_status, size=size, source=name)
        made["file_topic"] = topic          # "" = the whole file (the card's intro says which)
        return made

    return FileQuiz("quiz", name, chunks=chunks, quiz_call=call, size_note=size_note, search=search)

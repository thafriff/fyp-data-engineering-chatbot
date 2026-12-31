"""
Study plan from your file (author, 2026-12-08; Study plan page only). A time-boxed plan for ONE of the session's uploaded files
(feature C), built from that file alone. Cases hashed before this code: evaluation/file_plan_cases.json.

- Sub-topics come from the file's own structure, in file order: Markdown headings; a PDF's bookmarks (recorded at upload as
  UploadedFile.outline; chunk IDs and sections unchanged); otherwise "Part N: pages a-b" (PDF) or "Part N" (text), runs of
  FILE_PLAN_PART_CHUNKS consecutive chunks, a last part under PLAN_MIN_SUBTOPIC_MINUTES merged into the one before. No large-font
  heading detection (author, 2026-12-08: too risky for slides). Resource / link-list sections get no time (study_plan.is_resources).
- Time: the course planner's rules (study_plan.session_lengths, need_minutes, allocate, pack): 8 min per chunk, sub-topics 10-45 min,
  sessions up to 45 min, 10-min breaks. No "Review and quiz" padding: a file that needs less than the budget gets a shorter plan and
  the note says how long it needs; a file that needs more puts the rest under "If you have more time".
- Too short (fewer than PLAN_MIN_CHUNKS chunks, or under PLAN_MIN_MINUTES of material): no plan, a quiz from the file is suggested.
- Suggested questions: written from the file's excerpts with the file prompt, kept only if the file-only search finds one of that
  session's own chunks at or above SIMILARITY_THRESHOLD (study_plan.write_session_text with the file search). A part about the
  course or lecture itself is cut off first (answerable). Checkpoints are
  Part A file quizzes on the sessions just covered (checkpoint()).
- Guardrail: Part A's checks (file_quiz.file_signals on the file, file_quiz.asks_for_task on the focus); no model call.

Not imported by src/core/rag.py, so the notebook 04/05 runners never load it; course plans are unchanged.
"""

import dataclasses
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from config import settings
from src.core import file_quiz, quiz, study_plan
from src.core.retriever import RetrievedChunk
from src.core.study_plan import PlanRequest
from src.core.uploads import UploadedFile, UploadIndex


@dataclass
class FilePlan:
    """What the Study plan page needs: kind "plan" (call plan_call(on_status) to write the goals and questions), or "brief", "task",
    "not_found", "too_short" or "limit" with the message to show instead (no model call)."""
    kind: str
    name: str
    message: str | None = None
    chunks: list[RetrievedChunk] = field(default_factory=list)
    plan: dict | None = None
    plan_call: Callable[..., dict] | None = None


# ---------------------------------------------------------------- the file's own structure

def _part_title(n: int, pages: list[int | None]) -> str:
    """ "Part 2: pages 6-11", "Part 3: page 12", or "Part 2" for text."""
    real = [p for p in pages if p]
    if not real:
        return settings.FILE_PLAN_PART.format(n=n)
    a, b = min(real), max(real)
    return settings.FILE_PLAN_PART_PAGES.format(n=n, pages=f"page {a}" if a == b else f"pages {a}-{b}")


def outline_level(outline: list[list]) -> list[tuple[str, int]]:
    """(title, first page) of the bookmarks to use: the top level with at least 2 entries (else the next level down; else the top
    level as it is). Bookmarks without a valid page are ignored. Sorted by page, as the pages run."""
    entries = [(int(level), str(title).strip(), int(page)) for level, title, page, *_ in outline
               if str(title).strip() and int(page) >= 1]
    levels = sorted({e[0] for e in entries})
    chosen = next((lvl for lvl in levels if sum(e[0] == lvl for e in entries) >= 2), levels[0] if levels else None)
    return sorted(((t, p) for lvl, t, p in entries if lvl == chosen), key=lambda e: e[1])


def _runs(chunks: list[RetrievedChunk], by_page: bool) -> list[list[RetrievedChunk]]:
    """Runs of FILE_PLAN_PART_CHUNKS consecutive chunks; a PDF run ends only where a new page starts. A last run that would need
    under PLAN_MIN_SUBTOPIC_MINUTES is merged into the run before it."""
    runs: list[list[RetrievedChunk]] = []
    for c in chunks:
        new_page = not runs or not by_page or c.page != runs[-1][-1].page
        if not runs or (len(runs[-1]) >= settings.FILE_PLAN_PART_CHUNKS and new_page):
            runs.append([c])
        else:
            runs[-1].append(c)
    if len(runs) > 1 and settings.PLAN_MINUTES_PER_CHUNK * len(runs[-1]) < settings.PLAN_MIN_SUBTOPIC_MINUTES:
        runs[-2].extend(runs.pop())
    return runs


def sections(record: UploadedFile, chunks: list[RetrievedChunk]) -> list[dict]:
    """The file's sub-topics in file order: {"title", "chunk_ids", "texts", "kind"} ("heading", "bookmark" or "part")."""
    out: list[dict] = []

    def add(title: str, members: list[RetrievedChunk], kind: str) -> None:
        out.append({"title": title, "chunk_ids": [c.chunk_id for c in members], "texts": [c.text for c in members], "kind": kind})

    headed = record.kind == "md" and any(c.section for c in chunks)
    marks = outline_level(record.outline or []) if record.kind == "pdf" else []
    if headed:
        for c in chunks:                           # consecutive chunks under the same heading form one sub-topic
            title = c.section or settings.FILE_PLAN_UNTITLED
            if out and out[-1]["title"] == title:
                out[-1]["chunk_ids"].append(c.chunk_id)
                out[-1]["texts"].append(c.text)
            else:
                add(title, [c], "heading")
    elif marks:
        first_page = marks[0][1]
        front = settings.FILE_PLAN_FRONT.format(pages="page 1" if first_page <= 2 else f"pages 1-{first_page - 1}")
        for c in chunks:                           # a page belongs to the last bookmark that starts on or before it
            title = next((t for t, p in reversed(marks) if p <= (c.page or 1)), front)
            if out and out[-1]["title"] == title:
                out[-1]["chunk_ids"].append(c.chunk_id)
                out[-1]["texts"].append(c.text)
            else:
                add(title, [c], "bookmark")
    else:
        for n, run in enumerate(_runs(chunks, record.kind == "pdf"), 1):
            add(_part_title(n, [c.page for c in run]), run, "part")
    return [s for s in out if not study_plan.is_resources(s["title"], s["texts"])]


def _groups(record: UploadedFile, parts: list[dict], scores: dict[str, float] | None) -> list[dict]:
    """The sub-topics in the shape study_plan.allocate / pack expect. best = 1.0 for the whole file (so a budget that is too short
    keeps file order), or the best focus score of the sub-topic's chunks."""
    name = settings.UPLOAD_SOURCE_NAME.format(file=record.name)
    return [{"title": s["title"], "parent": "", "source_id": f"U{record.number}", "source_name": name, "difficulty": None,
             "chunk_ids": s["chunk_ids"], "order": i,
             "best": 1.0 if scores is None else max(scores.get(c, 0.0) for c in s["chunk_ids"])} for i, s in enumerate(parts)]


def focus_scores(uploads: UploadIndex, record: UploadedFile, focus: str, encode_query, clean) -> dict[str, float]:
    """The file's chunks that cover a focus, with their scores: Part A's rule (file_quiz): a score at or above SIMILARITY_THRESHOLD,
    or (FILE_QUIZ_WORD_RULE) the chunk mentions every content word of the focus."""
    every = uploads.search_file(encode_query(clean(focus)), record.number, settings.UPLOAD_MAX_CHUNKS)
    return {c.chunk_id: c.score for c in every
            if c.score >= settings.SIMILARITY_THRESHOLD or (settings.FILE_QUIZ_WORD_RULE and file_quiz.mentions(focus, c))}


# ---------------------------------------------------------------- time

def fitted_lengths(budget: int, need: int) -> list[int]:
    """Session lengths for a file that needs `need` study minutes within `budget` (study + breaks): the course rule
    (study_plan.session_lengths) applied to the SMALLEST time whose sessions hold the need, so a short file gets fewer, full sessions
    instead of the whole budget cut off part-way (round 2, 2026-12-08: 85 min in 3 hours gave 38 + 38 + 9 min; now 45 + 40).
    The whole budget's sessions when the file needs more than they hold."""
    for minutes in range(min(need, budget), budget + 1):
        lengths = study_plan.session_lengths(minutes)
        if sum(lengths) >= need:
            return lengths
    return study_plan.session_lengths(budget)


def build(request: PlanRequest, record: UploadedFile, groups: list[dict]) -> dict:
    """The plan's structure, from code only: the course planner's session lengths, allocation and packing over the file's sub-topics
    in file order. Sessions left empty are dropped and a partly filled last session is shortened to what it holds, so a file that
    needs less time than the budget is not padded. The note gives the time the file needs."""
    need = sum(study_plan.need_minutes(g) for g in groups)
    if request.mode == "days":
        lengths, day_of, left = [], [], need
        for day in range(1, request.days + 1):         # whole days while the file needs them; the last day only what is left
            if left <= 0:
                break
            day_lengths = fitted_lengths(request.minutes_per_day, left)
            lengths += day_lengths
            day_of += [day] * len(day_lengths)
            left -= sum(day_lengths)
    else:
        lengths = fitted_lengths(request.minutes, need)
        day_of = [None] * len(lengths)
    placed, more, _spare = study_plan.allocate(groups, sum(lengths))
    packed = [(items, day) for items, day in zip(study_plan.pack(placed, lengths), day_of) if items]
    sessions = []
    for n, (items, day) in enumerate(packed, 1):
        last = n == len(packed)
        last_of_day = request.mode == "days" and (last or packed[n][1] != day)
        checkpoint = last_of_day if request.mode == "days" else (n % settings.PLAN_QUIZ_EVERY_SESSIONS == 0 or last)
        sessions.append({"n": n, "day": day, "minutes": sum(i["minutes"] for i in items),
                         "break_after": 0 if last or last_of_day else settings.PLAN_BREAK_MINUTES, "items": items,
                         "checkpoint": checkpoint, "goal": "", "questions": []})
    used = sum(s["minutes"] for s in sessions)
    note = (settings.FILE_PLAN_NOTE_MORE.format(need=need, used=used) if more
            else settings.FILE_PLAN_NOTE_FITS.format(need=need) if used + sum(s["break_after"] for s in sessions) < request.minutes
            else "")
    return {"topic": request.topic, "mode": request.mode, "days": request.days, "minutes_per_day": request.minutes_per_day,
            "per_day_given": request.per_day_given, "budget_minutes": request.minutes, "sessions": sessions,
            "more_time": [{"title": g["title"], "parent": "", "chunk_ids": g["chunk_ids"]} for g in more],
            "review_minutes": 0, "chunk_ids": [i for g in groups for i in g["chunk_ids"]], "section_count": len(groups),
            "note": note, "covered_titles": [g["title"] for g in groups], "need_minutes": need, "source_file": record.name,
            "card_title": settings.FILE_PLAN_CARD_TITLE.format(name=record.name)}


def limit_problem(request: PlanRequest) -> str | None:
    """A budget outside the planner's limits (the course limits; file wording)."""
    if request.minutes is None or request.minutes < settings.PLAN_MIN_MINUTES:
        return settings.FILE_PLAN_BUDGET_SHORT.format(minutes=request.minutes or 0)
    if (request.mode == "days" and (request.days or 0) > settings.PLAN_MAX_DAYS) or request.minutes > settings.PLAN_MAX_HOURS * 60:
        return settings.FILE_PLAN_BUDGET_LONG.format(max_days=settings.PLAN_MAX_DAYS, max_hours=settings.PLAN_MAX_HOURS)
    return None


# ---------------------------------------------------------------- the whole step

def template(title: str) -> str | None:
    """A fallback suggested question from a sub-topic title: a real heading or bookmark only ("Part 2: pages 6-11" has none)."""
    return None if title.startswith(settings.FILE_PLAN_TEMPLATE_SKIP) else study_plan.template_question(title)


def answerable(question: str) -> str | None:
    """A suggested question without a part about the course or lecture itself, which the file's passages cannot answer (it comes from a
    title slide): "What are X and Y, and why are they studied in a ... course?" -> "What are X and Y?". None when nothing before that
    part is left. Any other question comes back unchanged."""
    parts = re.split(settings.FILE_PLAN_QUESTION_JOIN, question, flags=re.IGNORECASE)
    about = [any(re.search(p, part, re.IGNORECASE) for p in settings.FILE_PLAN_COURSE_PATTERNS) for part in parts]
    if not any(about):
        return question
    kept = parts[:about.index(True)]           # a later part may say "they", so only what comes before is kept
    return " and ".join(kept).rstrip(" ,.;?") + "?" if kept else None


def prepare(uploads: UploadIndex, number: int, focus: str, request: PlanRequest, model: str,
            encode_query: Callable[[str], object], clean: Callable[[str], str]) -> FilePlan:
    """Everything before the model call. request carries the time budget (its topic is replaced here); encode_query and clean are
    the pipeline's, as for a file quiz."""
    record = next((f for f in uploads.files if f.number == number), None)
    if record is None:
        raise ValueError(f"no uploaded file number {number}")
    name, focus = record.name, (focus or "").strip()
    whole = uploads.file_chunks(number)
    signals = file_quiz.file_signals(record, whole)
    if signals:
        return FilePlan("brief", name, message=settings.FILE_PLAN_BRIEF_REFUSED.format(name=name, why=", ".join(signals)))
    if focus and file_quiz.asks_for_task(focus):
        return FilePlan("task", name, message=settings.FILE_PLAN_TASK_REFUSED)
    problem = limit_problem(request)
    if problem:
        return FilePlan("limit", name, message=problem)
    parts = sections(record, whole)
    scores = None
    if focus:
        scores = focus_scores(uploads, record, focus, encode_query, clean)
        if not scores:
            return FilePlan("not_found", name, message=settings.FILE_PLAN_NOT_FOUND.format(name=name, focus=focus))
        parts = [s for s in parts if any(c in scores for c in s["chunk_ids"])]
    chunks_in = sum(len(s["chunk_ids"]) for s in parts)
    reading = settings.PLAN_MINUTES_PER_CHUNK * chunks_in
    if chunks_in < settings.PLAN_MIN_CHUNKS or reading < settings.PLAN_MIN_MINUTES:
        message = (settings.FILE_PLAN_TOO_SHORT_FOCUS.format(name=name, focus=focus, minutes=reading) if focus
                   else settings.FILE_PLAN_TOO_SHORT.format(name=name, minutes=reading))
        return FilePlan("too_short", name, message=message)
    request = dataclasses.replace(request, topic=f"{focus} ({name})" if focus else name)
    plan = build(request, record, _groups(record, parts, scores))
    plan["focus"] = focus
    used = {i for s in plan["sessions"] for item in s["items"] for i in item["chunk_ids"]}
    shown = [uploads.retrieved(i) for i in record.chunk_ids if i in used]

    def search(question: str) -> list[RetrievedChunk]:
        """The grounding search of every suggested question: this file only, top TOP_K, as a student message would be searched."""
        return uploads.search_file(encode_query(clean(question)), number, settings.TOP_K)

    def call(on_status=None) -> dict:
        return study_plan.write_session_text(plan, model, search, lambda cid: uploads.chunks[cid]["text"], on_status,
                                             system_prompt=settings.FILE_PLAN_SYSTEM_PROMPT,
                                             instruction=settings.FILE_PLAN_INSTRUCTION, template=template,
                                             tidy=answerable)

    return FilePlan("plan", name, chunks=shown, plan=plan, plan_call=call)


def checkpoint(uploads: UploadIndex, number: int, titles: str, chunk_ids: list[str], model: str,
               encode_query: Callable[[str], object], clean: Callable[[str], str]) -> tuple[list[RetrievedChunk], Callable[..., dict]]:
    """A file plan's quiz checkpoint: a Part A file quiz (size 3) on the chunks of the sessions just covered, grounded in this file
    only. Returns (the excerpts, the quiz_call)."""
    record = next(f for f in uploads.files if f.number == number)
    chunks = [uploads.retrieved(i) for i in chunk_ids if i in uploads.chunks][:settings.TOP_K]

    def search(question: str) -> list[RetrievedChunk]:
        return uploads.search_file(encode_query(clean(question)), number, settings.TOP_K)

    def call(on_status=None) -> dict:
        made = quiz.make_quiz(titles, chunks, model, search, on_status, source=record.name)
        made["file_topic"] = titles
        return made

    return chunks, call

"""
Quizzes and study plans asked for IN THE CHAT, made from the student's attached file (author, 2026-12-22: "gimme a study plan for nlp
2 hours" with an NLP PDF attached was refused, because chat quizzes and plans used the course only).

The course comes first. A file is used only when
  - the message asks for it from the file ("quiz me on this pdf", "a study plan from my file", "quiz me on spark from my notes";
    file_request.py): the whole file, or that topic in it, or
  - the course does not cover the topic and the file does, or
  - the course had to guess another topic (result.assumed) although the topic, as typed, is in the file.
The work is done by file_quiz.py and file_plan.py, as on the Quiz and Study plan pages: the same checks, limits and refusals (an
assignment or exam paper is still refused), and every question is grounded in that file only.

Used by the chat page (src/app/app.py) after RagPipeline.answer. rag.py does not import it, so the notebook runners never load it, and
without an attached file nothing here runs.
"""
from dataclasses import replace

from config import settings
from src.core import file_plan, file_quiz, quiz

def best_file(pipeline, topic: str, by_word: bool = False) -> int | None:
    """The number of the attached file that covers the topic best, by the file quiz's own rule (file_quiz.topic_chunks), or None.
    by_word: only a file whose text has the words of the topic counts, not one that is merely similar."""
    found = []
    for record in pipeline.uploads.files:
        chunks = file_quiz.topic_chunks(pipeline.uploads, record.number, topic, settings.QUIZ_DEFAULT_SIZE,
                                        pipeline.course.encode_query, pipeline.search_text)
        if chunks:
            named = any(file_quiz.mentions(topic, c) for c in chunks)
            if named or not by_word:
                found.append((named, max(c.score for c in chunks), record.number))
    return max(found)[2] if found else None


def from_file(pipeline, result, question: str, model: str, conversation=None):
    """(the result to show, the file's number) when this quiz or plan should come from an attached file, else (result, None).
    result is what RagPipeline.answer gave for the message; question is the message, read again for the number of questions."""
    request = result.routing.plan_request if result.intent in ("study_plan", "plan_declined") and result.routing else None
    if not pipeline.has_uploads or not (request or (result.intent == "quiz" and (result.quiz_call or result.used_fallback))):
        return result, None
    topic = (request.topic if request else result.routing.quiz_topic or result.quiz_topic) or ""
    made = result.plan_call or result.quiz_call
    asked_from = request.from_file if request else result.routing.from_file
    if result.routing.path == "quiz_followup" and conversation is not None:
        asked_from = conversation.quiz_file                       # "i want 5 questions" after a quiz from a file: that file again
    if asked_from is not None and any(f.number == asked_from for f in pipeline.uploads.files):
        number, topic = asked_from, "" if quiz.names_the_file(topic) else topic
    elif quiz.names_the_file(topic):
        number, topic = pipeline.uploads.files[-1].number, ""
    elif made and not result.assumed:
        if conversation is not None:
            conversation.quiz_file = None
        return result, None                                       # the course covers it
    else:
        number = best_file(pipeline, topic, by_word=bool(made))
        if number is None:
            return result, None
    if request:
        prepared = file_plan.prepare(pipeline.uploads, number, topic, request, model, pipeline.course.encode_query,
                                     pipeline.search_text)
        call, note = prepared.plan_call, None
    else:
        asked = quiz.requested_size(question) or quiz.follow_up_size(question)
        size, note = quiz.fit_size(quiz.size_for(asked), model, asked)
        prepared = file_quiz.prepare(pipeline.uploads, number, topic, model, size, pipeline.course.encode_query, pipeline.search_text)
        call = prepared.quiz_call
    if call is None:                                              # a brief, a task, too short, a limit: said plainly, no model call
        return replace(result, chunks=[], answer_stream=iter([prepared.message]), used_fallback=True, suggestion=None, assumed=None,
                       plan_call=None, quiz_call=None, model=None), None
    if conversation is not None:                                  # "i want 5 questions" after it is about this quiz again
        conversation.quiz_topic = None if request else (topic or settings.CHAT_FILE_WHOLE_TOPIC)
        conversation.quiz_file = None if request else number
    return replace(result, chunks=prepared.chunks, used_fallback=False, suggestion=None, assumed=None, model=model, size_note=note,
                   intent="study_plan" if request else "quiz", plan_call=call if request else None,
                   quiz_call=None if request else call), number

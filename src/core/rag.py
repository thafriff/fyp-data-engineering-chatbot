"""
RAG pipeline: question -> intent check -> search text (leading greetings removed, then spelling corrected) -> retrieve
chunks -> relevance check -> generate answer.

Multi-turn chat (conversation.py) is optional: answer(question) with no conversation is the single-turn pipeline, unchanged, and
the first message of a conversation is answered exactly the same way. Notebook 04 never passes a conversation.

This is the only entry point the user interface calls, so the UI never contains retrieval or prompt logic.
"""

import copy
import dataclasses
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from config import settings
from src.core import answer_format, intent, llm, quiz, study_plan
from src.core import conversation as conversation_rules
from src.core import close_terms, command_typos, course_terms, file_request, rescue, source_wording, suggest
from src.core.conversation import Conversation
from src.core.intent import Intent
from src.core.retriever import RetrievedChunk, Retriever
from src.core.search_text import is_british_variant, is_common_word, remove_leading, spelling_corrections
from src.core.spelling import WORD, SpellCorrector
from src.core.uploads import SessionRetriever, UploadIndex


@dataclass
class RagResult:
    """What the interface needs to show one answer."""
    chunks: list[RetrievedChunk]      # the retrieved chunks (shown as sources); empty if retrieval was skipped
    answer_stream: Iterator[str]      # the answer, piece by piece
    used_fallback: bool               # True if nothing relevant was found and the LLM was not called
    intent: str = "question"          # "small_talk", "unclear", "emotional" or "question" (src/core/intent.py)
    routing: Intent | None = None     # full routing decision (path taken, raw classifier label)
    model: str | None = None          # local model that generated the answer; None if no LLM answer was made
    search_query: str | None = None   # text actually embedded for the search (spelling-corrected); None if no search
    cloud_call: Callable[..., llm.CloudAnswer] | None = None   # for a cloud model: call it with on_status to get the answer
    coach_mode: bool = False          # True when the message was a task request and the answer is scaffolding (guardrail.py)
    comparison_format: bool = False   # True when the comparison format instruction was appended (answer_format.py)
    # Multi-turn chat (conversation.py). Single-turn values: "alone", 0, None, the question itself, the search text.
    search_mode: str | None = None    # "alone" or "combined" (with the earlier topic); None if no search
    history_exchanges: int = 0        # earlier exchanges sent to the model with this message
    resolved_question: str | None = None   # an accepted topic offer's starter question ("yes" -> "What is SQL?")
    asked: str | None = None          # the question actually answered (resolved_question, or the message as typed)
    topic_text: str | None = None     # what a later refer-back follow-up is combined with
    regenerated: str | None = None    # set when an answer made with history was regenerated without it, and why
    # Quiz me (feature B): call quiz_call(on_status) to write and check the quiz (quiz.make_quiz); quiz_topic is what it is about.
    quiz_call: Callable[..., dict] | None = None
    quiz_topic: str | None = None
    # Study plan (feature A): call plan_call(on_status) to write the goals and questions (study_plan.write_session_text).
    plan_call: Callable[..., dict] | None = None
    suggestion: str | None = None     # after a fallback: the question with real-word slips fixed (close-term table), if that is answered (suggest.py)
    assumed: str | None = None        # quiz / study plan: the 'Assuming you mean ...' note when the topic's typo was fixed (topic_fix)
    size_note: str | None = None      # quiz: one line when the size made differs from the one asked (rounded, or the local model's cap)


class RagPipeline:
    """Holds the retriever (loaded once) and answers questions."""

    uploads: UploadIndex | None = None   # this session's uploads (feature C); a class default, so a pipeline made without __init__
                                         # (as some tests do) has none

    def __init__(self, retriever: Retriever | None = None):
        """Create the pipeline; loading the retriever takes a few seconds (embedding model + index)."""
        self.retriever = retriever or Retriever()
        self._course = self.retriever     # the course knowledge base alone: study plans use only this (feature C)
        self.speller = SpellCorrector() if settings.SPELL_CORRECTION_ENABLED else None

    def with_uploads(self, uploads: UploadIndex | None) -> "RagPipeline":
        """This pipeline for one browser session's uploads (feature C). With no upload it returns the pipeline itself, so nothing
        changes and every prompt stays byte-identical. Otherwise a shallow copy whose retriever searches the course index and the
        uploads together (uploads.SessionRetriever); the cached pipeline shared by all sessions is never changed."""
        if not settings.UPLOADS_ENABLED or not uploads:
            return self
        session = copy.copy(self)
        session._course = self.course
        session.retriever = SessionRetriever(self.course, uploads)
        session.uploads = uploads
        return session

    @property
    def course(self):
        """The course retriever alone (without this session's uploads)."""
        return self.__dict__.get("_course") or self.retriever

    @property
    def has_uploads(self) -> bool:
        return bool(self.uploads)

    def _top_score(self, message: str) -> float:
        """Top-1 course similarity of a message (embedding search only, no LLM); used by the intent router's emotional
        override. It searches the same cleaned text as retrieval, so a greeting cannot pull a course question under the
        override line ("hi what is olap" scores 0.694 raw, 0.708 cleaned)."""
        chunks = self.retriever.retrieve(self.search_text(message), top_k=1)
        return chunks[0].score if chunks else 0.0

    def search_text(self, question: str) -> str:
        """THE function that builds the text embedded for a search, used by retrieval, the emotional override and
        evaluation/notebook04/freeze_contexts.py: leading greetings and politeness removed, then close terms fixed, then spelling
        corrected. Greetings go first, because the corrector would otherwise change "salam" into "salad"; close terms go before
        the corrector, because it would otherwise turn "skema" into "seems". The question itself, which the model receives, is
        not changed."""
        return self.search_parts(question)[0]

    def _spell(self, text: str) -> str:
        """The text with its spelling corrected; a word that is in the student's own file is right as typed ("nlp", not "nap")."""
        if not self.speller:
            return text
        return self.speller.correct(text, keep=self.uploads.words) if self.has_uploads else self.speller.correct(text)

    def search_parts(self, question: str) -> tuple[str, str, list[tuple[str, str]]]:
        """(search text, text before spelling correction, close-term pairs fixed). The close-term step (close_terms.apply_auto,
        the reviewed table's auto rows: "pipe line" -> "pipeline", "star scheme" -> "star schema") is kept only when the fixed
        text's top-1 score is higher than the unfixed one's; then the pairs feed the model's "Assuming you mean ..." hint. With no
        auto row in the message nothing is searched here and the result is exactly the earlier greeting + spelling text."""
        text = remove_leading(question)
        fixed, pairs = close_terms.apply_auto(text) if settings.CLOSE_TERMS_ENABLED else (text, [])
        if pairs:
            cache = self.__dict__.setdefault("_close_cache", {})
            key = (id(self.retriever), text)
            if key not in cache:
                def top(t: str) -> float:
                    hits = self.retriever.retrieve(self._spell(t), top_k=1)
                    return hits[0].score if hits else 0.0
                cache[key] = top(fixed) > top(text)
            if not cache[key]:
                fixed, pairs = text, []
        return self._spell(fixed), fixed, pairs

    def _needs_rescue(self, search: str, chunks: list) -> float | None:
        """The score a second try must beat, or None when none is needed: 0 for a text that would get the fallback, its own score when
        it passed but still has an unknown word (not with uploads: the word may come from the student's file)."""
        score = chunks[0].score if chunks else 0.0
        if score < settings.SIMILARITY_THRESHOLD:
            return 0.0
        return score if settings.RESCUE_ENABLED and not self.has_uploads and rescue.still_unknown(search) else None

    def _rescue(self, typed: str, beat: float | None = 0.0) -> tuple[str, tuple[str, str]] | None:
        """(the search text, (typed words, course words)) for a badly misspelt text that would get the fallback, or None: the first
        reading of rescue.options whose search passes the threshold and scores above beat ("str chem" -> "star schema")."""
        if not settings.RESCUE_ENABLED or beat is None:
            return None
        for reading, pair in rescue.options(remove_leading(typed)):
            fixed = self._spell(reading)
            score = self._top_score(fixed)
            if score >= settings.SIMILARITY_THRESHOLD and score > beat:
                return fixed, pair
        return None

    def _as_question(self, topic: str, score: float) -> str | None:
        """ "what is olap" for a one-word course term whose own search falls below the threshold, when that question passes; else None."""
        if score >= settings.SIMILARITY_THRESHOLD or " " in topic.strip() or not course_terms.is_course_term(topic.strip()):
            return None
        question = settings.TOPIC_AS_QUESTION.format(topic=topic.strip())
        return question if self._top_score(question) >= settings.SIMILARITY_THRESHOLD else None

    def _stray_word(self, topic: str) -> bool:
        """True for a one-word topic that is nowhere in the course text and falls below the threshold as "what is ...": the word alone
        may still score just above it ("photosynthesis" 0.713, "what is photosynthesis" 0.665; author, 2026-12-22)."""
        word = topic.strip().lower()
        if not WORD.fullmatch(word) or course_terms.is_course_term(word) or course_terms._frequencies()[0][word]:
            return False
        return self._top_score(settings.TOPIC_AS_QUESTION.format(topic=word)) < settings.SIMILARITY_THRESHOLD

    def topic_fix(self, typed: str) -> tuple[str, str | None]:
        """(the topic to make a quiz or plan on, the 'Assuming you mean ...' note or None) for a topic as typed (author, 2026-12-06:
        "quiz me on kfka"). The same handling as a chat question (search_parts: greetings, close terms, spelling). When a REAL typo
        was fixed (a close-term fix, or a spelling change that is not a British spelling or a common word: the chat hint's rules)
        the corrected text is the topic and the note names it; otherwise the topic stays exactly as typed."""
        search, before, close_pairs = self.search_parts(typed)
        typed_words, fixed_words = WORD.findall(before), WORD.findall(search)
        spelled = len(typed_words) == len(fixed_words) and any(
            t.lower() != f.lower() and not is_british_variant(t, f) and not is_common_word(f) for t, f in zip(typed_words, fixed_words))
        if not (close_pairs or spelled):
            return typed, None
        return search, settings.TOPIC_ASSUMED_NOTE.format(topic=search)

    def answer(self, question: str, model: str | None = None, conversation: Conversation | None = None) -> RagResult:
        """Small talk, unclear and emotional input get a fixed reply without retrieval. Real questions (on- or
        off-topic) retrieve the top chunks; if the best one is not similar enough, return the fallback message
        without calling the LLM, otherwise stream the LLM's answer grounded in those chunks.
        model only changes the final answer generation (default settings.DEV_LLM_MODEL); routing is unaffected.
        Greeting removal and spelling correction change the text embedded for the search. The LLM always gets the original
        question; when spelling correction changed a word and the correction appears in the retrieved excerpts, it also gets a
        one-line "Assuming you mean ..." hint (search_text.spelling_corrections).
        conversation: the chat so far (conversation.py), or None for single-turn. The caller records the finished turn with
        conversation.record(result, answer). With None, or an empty conversation, the result is exactly the single-turn one."""
        multi = conversation is not None and settings.MULTITURN_ENABLED
        asked, routed = question, None
        upload_flag = {"upload_present": True} if self.has_uploads else {}     # feature C; no upload: the same call as before
        if multi:
            pending, conversation.pending_offer = conversation.pending_offer, None    # an offer is valid for one message
            waiting, conversation.pending_plan = conversation.pending_plan, None      # so is a plan that waits for its time or topic
            if waiting and (planned := self._completed_plan(waiting, question, model, conversation)):
                return planned
            if pending and conversation_rules.is_affirmative(question):
                asked = pending                                   # "yes" after a topic offer -> its starter question
            elif pending and conversation_rules.is_negative(question):
                declined = Intent("offer_declined", settings.OFFER_DECLINED_RESPONSE, path="offer")
                return RagResult(chunks=[], answer_stream=iter([declined.reply]), used_fallback=False,
                                 intent=declined.kind, routing=declined)
            # "i want 5 question" right after a quiz: a new quiz of that size on the same topic (quiz.follow_up_size).
            elif settings.QUIZ_ENABLED and conversation.quiz_topic and (
                    size := quiz.follow_up_size(command_typos.repair(remove_leading(question)))) is not None:
                return self._quiz("", model, conversation, Intent("quiz", path="quiz_followup", quiz_topic=""), asked=asked,
                                  size=quiz.size_for(size), asked_n=size)
            elif intent.fixed_reply(question) is None and conversation_rules.stays_in_coach(
                    question, self.search_text(question), conversation):
                routed = Intent("question", path="task_request_followup", task=conversation.last().task)
        if routed is None and self.has_uploads:                   # "make a study plan from my file": a plan or quiz of the attached file
            routed = file_request.detect(remove_leading(asked), self.uploads.files)
        if routed is None and multi:
            # A short, not clearly emotional follow-up inside a conversation skips the emotional classifier (path "followup").
            routed = intent.route(asked, top_score=self._top_score, clean=self.search_text,
                                  use_classifier=not conversation_rules.is_short_follow_up(asked, conversation), **upload_flag)
        routed = routed or intent.route(asked, top_score=self._top_score, clean=self.search_text, **upload_flag)
        if routed.kind == "quiz":
            # The router found the topic in the cleaned text; the topic AS TYPED goes through topic_fix, so a fixed typo is noted.
            # The request words are put right first ("quz me on kfka with 5 questons"), so the topic and the size are found.
            request = command_typos.repair(remove_leading(asked))
            typed = quiz.detect(request)
            asked_n = quiz.requested_size(request)
            return self._quiz(typed if typed and routed.from_file is None else routed.quiz_topic, model, conversation if multi else None, routed, asked=asked,
                              size=quiz.size_for(asked_n), asked_n=asked_n)
        if routed.kind == "study_plan":
            if multi:
                conversation.quiz_topic = None                    # "make it 5" after a plan is not about the earlier quiz
            result = self.plan_for(routed.plan_request, model, routed, asked=asked)
            if multi:                                             # "How much time do you have?": the next message may say it
                conversation.pending_plan = study_plan.missing(routed.plan_request, result.intent.removeprefix("plan_"))
            return result
        if routed.kind != "question":
            return RagResult(chunks=[], answer_stream=iter([routed.reply]), used_fallback=False,
                             intent=routed.kind, routing=routed)

        own_search = self.search_text(asked)
        search_mode, search_query, topic_text, rescued = "alone", own_search, own_search, None
        if multi and asked == question:                           # an accepted offer's starter question is searched alone
            if routed.path == "task_request_followup":            # coach follow-up: always with the task's topic
                search_mode, search_query = "combined", f"{conversation.last().topic_text} {own_search}"
                topic_text = conversation.last().topic_text
            else:
                search_mode, search_query, topic_text = conversation_rules.follow_up_search(own_search, conversation)
        resolved = asked if asked != question else None
        chunks = self.retriever.retrieve(search_query)
        # Short-follow-up rescue: searched alone and below the threshold, but every topic word is a course term ("and ELT?")
        # -> search again combined with the earlier topic. "what about the weather today?" is not rescued.
        if (multi and asked == question and search_mode == "alone" and conversation.last() is not None
                and settings.FOLLOWUP_RESCUE_ENABLED and (not chunks or chunks[0].score < settings.SIMILARITY_THRESHOLD)
                and course_terms.all_course_terms(conversation_rules.topic_words(own_search))):
            search_mode = "combined"
            search_query = topic_text = f"{conversation.last().topic_text} {own_search}"
            chunks = self.retriever.retrieve(search_query)
        # Pure refer-back rescue (2026-12-05): "simpler please" adds no topic, but its words dilute the combined search ("what is
        # olap simpler please" 0.679 vs "what is olap" 0.708) -> below the threshold -> fallback after an answered question. When
        # the follow-up has no topic word of its own, search the earlier topic alone, which is what the follow-up is about.
        if (multi and asked == question and search_mode == "combined" and settings.FOLLOWUP_REFERBACK_RESCUE_ENABLED
                and conversation_rules.refers_back(own_search) and (not chunks or chunks[0].score < settings.SIMILARITY_THRESHOLD)):
            search_query = conversation.last().topic_text
            chunks = self.retriever.retrieve(search_query)
        if not chunks or chunks[0].score < settings.SIMILARITY_THRESHOLD:
            # Friendly nudge (2026-12-02): a short casual message ("bestnya") gets a friendly line instead of the fallback; real
            # questions and off-topic requests still get the fallback (intent.nudge_reply). No model call either way.
            nudge = intent.nudge_reply(asked) if asked == question else None
            if nudge:
                nudged = Intent("nudge", nudge, path="nudge")
                return RagResult(chunks=[], answer_stream=iter([nudge]), used_fallback=False, intent="nudge", routing=nudged)
            rescued = self._rescue(asked) if asked == question else None      # badly misspelt: a second try (rescue.py)
            if rescued:
                search_mode, search_query, topic_text, own_search = "alone", rescued[0], rescued[0], rescued[0]
                chunks = self.retriever.retrieve(search_query)
        if not chunks or chunks[0].score < settings.SIMILARITY_THRESHOLD:
            suggestion = suggest.did_you_mean(asked, own_search, self._top_score) if asked == question else None
            return RagResult(chunks=chunks, answer_stream=iter([settings.FALLBACK_MESSAGE]), used_fallback=True,
                             routing=routed, search_query=search_query, search_mode=search_mode,
                             resolved_question=resolved, asked=asked, topic_text=topic_text, suggestion=suggestion)
        if rescued is None and search_mode == "alone" and asked == question:      # answered, but with a word still unknown
            rescued = self._rescue(asked, self._needs_rescue(own_search, chunks))
            if rescued:
                search_query = topic_text = own_search = rescued[0]
                chunks = self.retriever.retrieve(search_query)
        model = model or settings.DEV_LLM_MODEL
        excerpts = [c.text for c in chunks]
        _, before_spelling, close_pairs = self.search_parts(asked)
        # Close-term fixes (close_terms.py) join the spelling hint; with none, the call is exactly the earlier one (frozen prompts).
        corrections = (spelling_corrections(before_spelling, own_search, excerpts) + close_terms.hint_pairs(close_pairs, excerpts)
                       if close_pairs else spelling_corrections(asked, own_search, excerpts))
        if rescued:
            corrections = [rescued[1]]                             # "Assuming you mean star schema", as for any other typo
        # Coach mode for a task request (or a coach follow-up): the normal messages are built as usual, then the coach
        # instruction is appended.
        coach = routed.path in ("task_request", "task_request_followup")
        # Comparison format for a question that compares things (read from this message only); coach mode wins.
        # A request for a simpler answer ("explain it simpler", "just a simple sentence"): short and plain; coach mode wins.
        simplify = not coach and answer_format.detect_simplify(asked, command_typos.repair(asked))
        comparison = not coach and not simplify and answer_format.detect_comparison(asked, own_search) is not None
        # Feature C: one app-layer line when an excerpt comes from the student's upload (none without one: byte-identical prompts).
        from_upload = any(getattr(c, "source_type", None) == "upload" for c in chunks)
        # Earlier exchanges that fit the token budget beside this prompt and all its instructions, ONLY for a follow-up (searched
        # combined). A message searched alone is a fresh question and gets exactly the single-turn prompt ([] when single-turn).
        history = []
        if multi and search_mode == "combined":
            base = llm.build_messages(asked, chunks, corrections=corrections)
            without_history = answer_format.app_transform(coach=coach, comparison=comparison, uploads=from_upload, simplify=simplify)
            history = conversation_rules.select_history(conversation, without_history(base) if without_history else base)
        # Every generated answer also gets the opening rule (answer_format.app_transform), before any mode instruction.
        transform = answer_format.app_transform(coach=coach, comparison=comparison, history=history, uploads=from_upload, simplify=simplify)
        extra = {"search_mode": search_mode, "history_exchanges": len(history), "resolved_question": resolved,
                 "asked": asked, "topic_text": topic_text}
        if llm.is_cloud_model(model):      # not streamed: the interface shows the waiting state, then the finished answer
            result = RagResult(chunks=chunks, answer_stream=iter(()), used_fallback=False, routing=routed, model=model,
                               search_query=search_query, coach_mode=coach, comparison_format=comparison,
                               cloud_call=lambda on_status=None: llm.cloud_generate(asked, chunks, model, on_status,
                                                                                    corrections=corrections, transform=transform),
                               **extra)
        else:
            result = RagResult(chunks=chunks,
                               answer_stream=self._local_answer(asked, chunks, model, corrections, transform, simplify),
                               used_fallback=False, routing=routed, model=model, search_query=search_query, coach_mode=coach,
                               comparison_format=comparison, **extra)
        if history:
            self._guard_history_answer(result, asked, chunks, model, corrections, history,
                                       answer_format.app_transform(coach=coach, comparison=comparison, uploads=from_upload, simplify=simplify),
                                       simplify)
        self._plain_sources(result)
        return result

    @staticmethod
    def _plain_sources(result: RagResult) -> None:
        """Every model's answer without "the course materials highlight that ..." (source_wording.py): the last step, on the text only."""
        if result.cloud_call is not None:
            call = result.cloud_call

            def cleaned_call(on_status=None):
                reply = call(on_status)
                reply.text = source_wording.clean(reply.text)
                return reply
            result.cloud_call = cleaned_call
        else:
            result.answer_stream = source_wording.clean_stream(result.answer_stream)

    def course_search(self, question: str) -> list[RetrievedChunk]:
        """The course-only grounding search: a question searched as a student message would be (same cleaning, top TOP_K), on the
        course knowledge base alone. Used by course quizzes, study plan questions and checkpoint quizzes, which never use uploads."""
        return self.course.retrieve(self.search_text(question), top_k=settings.TOP_K)

    def quiz_for_topic(self, topic: str, model: str | None = None, size: int = settings.QUIZ_DEFAULT_SIZE) -> RagResult:
        """A quiz on a named topic, without the chat router (the Quiz page; size from its selector)."""
        return self._quiz(topic, model, None, Intent("quiz", path="quiz", quiz_topic=topic), size=size)

    def quiz_for_chunks(self, topic: str, chunk_ids: list[str], model: str | None = None) -> RagResult:
        """A quiz on given chunks (a study plan's checkpoint: the sessions just covered), without a new search."""
        chunks = [self._chunk(i) for i in chunk_ids[:settings.TOP_K]]
        model = model or settings.DEV_LLM_MODEL
        routed = Intent("quiz", path="quiz", quiz_topic=topic)
        return RagResult(chunks=chunks, answer_stream=iter(()), used_fallback=False, model=model, intent="quiz", routing=routed,
                         quiz_topic=topic, quiz_call=lambda on_status=None: quiz.make_quiz(topic, chunks, model, self.course_search,
                                                                                         on_status))

    def _chunk(self, chunk_id: str) -> RetrievedChunk:
        c = self.course.chunks[chunk_id]
        return RetrievedChunk(chunk_id=c["chunk_id"], score=1.0, text=c["text"], source_id=c["source_id"],
                              source_name=c["source_name"], source_type=c["source_type"], section=c["section"],
                              page=c.get("page"), file=c.get("file"), topic=c.get("topic"))

    def plan_search(self, query: str) -> list[RetrievedChunk]:
        """A study plan's searches: the same cleaned text as a question, with more results (PLAN_RETRIEVE_TOP_K). Course only:
        a plan is built from the course materials, also when the student has uploaded files."""
        return self.course.retrieve(self.search_text(query), top_k=settings.PLAN_RETRIEVE_TOP_K)

    def plan_for(self, request, model: str | None = None, routed: Intent | None = None, asked: str | None = None) -> RagResult:
        """Feature A: a fixed reply for a missing topic or time, a budget outside the limits or the whole field; otherwise search,
        apply the in-scope rule (declined below it), build the structure by code, and return a plan_call that writes the goals and
        suggested questions. Plans are not added to the conversation history."""
        routed = routed or Intent("study_plan", path="study_plan", plan_request=request)
        fixed = study_plan.problem(request)
        if fixed:
            return RagResult(chunks=[], answer_stream=iter([fixed[1]]), used_fallback=False, intent=f"plan_{fixed[0]}",
                             routing=routed)
        # The topic gets the same typo + close-term handling as a chat question (topic_fix; 2026-12-06): "kfka" -> "kafka", noted.
        typed = request.topic
        fixed, assumed = self.topic_fix(typed)
        request = dataclasses.replace(request, topic=fixed)
        chunks = study_plan.gather(request.topic, self.plan_search)
        beat = self._needs_rescue(request.topic, chunks) if study_plan.in_scope(chunks) else 0.0
        if rescued := self._rescue(typed, beat):
            request = dataclasses.replace(request, topic=rescued[0])
            assumed = settings.TOPIC_ASSUMED_NOTE.format(topic=rescued[0])
            chunks = study_plan.gather(request.topic, self.plan_search)
        if not study_plan.in_scope(chunks):
            message = settings.PLAN_DECLINE.format(topic=request.topic, topics=", ".join(settings.TOPIC_DESCRIPTIONS))
            suggestion = self._topic_suggestion(typed, asked) if assumed is None else None
            return RagResult(chunks=[], answer_stream=iter([message]), used_fallback=True, intent="plan_declined", routing=routed,
                             suggestion=suggestion)
        plan = study_plan.build(request, chunks, lambda cid: self.course.chunks[cid]["difficulty"])
        used = {i for s in plan["sessions"] for item in s["items"] for i in item["chunk_ids"]}
        shown = [c for c in chunks if c.chunk_id in used]
        model = model or settings.DEV_LLM_MODEL
        return RagResult(chunks=shown, answer_stream=iter(()), used_fallback=False, model=model, intent="study_plan",
                         routing=routed, search_query=request.topic, assumed=assumed,
                         plan_call=lambda on_status=None: study_plan.write_session_text(
                             plan, model, self.course_search, lambda cid: self.course.chunks[cid]["text"], on_status))

    def _completed_plan(self, waiting, reply: str, model: str | None, conversation: Conversation) -> RagResult | None:
        """The plan when this message is the time or topic the student was just asked for (author, 2026-12-23: "study plan from my
        file", then "2 hours", got the fallback), else None and the message is read as usual. Another kind of request always wins. A
        topic the course does not have is read as usual too, unless a file is attached (chat_files.py looks there)."""
        text = command_typos.repair(remove_leading(reply))
        if (intent.fixed_reply(reply) or conversation_rules.is_negative(reply) or quiz.detect(text) is not None
                or study_plan.detect(text) is not None):
            return None
        request = study_plan.complete(waiting, text)
        if request is None:
            return None
        result = self.plan_for(request, model, asked=reply)
        if result.used_fallback and waiting.minutes is not None and not self.has_uploads:
            return None
        conversation.quiz_topic = None
        conversation.pending_plan = study_plan.missing(request, result.intent.removeprefix("plan_"))
        return result

    def _topic_suggestion(self, topic: str, asked: str | None) -> str | None:
        """ "Did you mean ...?" for a quiz or plan topic that fell back: the topic with close-term rows fixed (suggest.did_you_mean,
        the same rule as a chat question). On a page (asked None) the fixed topic; in the chat the student's message with the topic
        replaced ("quiz me on data leak" -> "quiz me on data lake")."""
        fixed = suggest.did_you_mean(topic, self.search_text(topic), self._top_score) if topic else None
        if not fixed or asked is None:
            return fixed
        swapped = re.sub(re.escape(topic), lambda match: fixed, asked, count=1, flags=re.IGNORECASE)
        return swapped if swapped != asked else None

    def _quiz(self, topic: str, model: str | None, conversation: Conversation | None, routed: Intent,
              asked: str | None = None, size: int = settings.QUIZ_DEFAULT_SIZE, asked_n: int | None = None) -> RagResult:
        """Feature B: resolve the topic (the earlier one for "quiz me on that"), fix a typo in a named topic (topic_fix: the same
        handling as a chat question), retrieve as for a question, apply the same threshold, and return a quiz_call that writes and
        checks the quiz. No topic and no earlier one -> ask for a topic. Below the threshold: the fallback, with the same "Did you
        mean ...?" suggestion as a chat question (a full chat message when asked is given, else the topic, for the Quiz page)."""
        resolved = quiz.resolve_topic(topic or "", conversation)
        if resolved is None:
            ask = Intent("quiz_ask", settings.QUIZ_ASK_TOPIC, path="quiz")
            return RagResult(chunks=[], answer_stream=iter([ask.reply]), used_fallback=False, intent=ask.kind, routing=ask)
        assumed, resolved_from_topic = None, resolved == topic
        if resolved_from_topic:                     # a named topic (not the earlier one of the conversation)
            resolved, assumed = self.topic_fix(topic)
        model = model or settings.DEV_LLM_MODEL
        size, size_note = quiz.fit_size(size, model, asked_n)
        search = self.search_text(resolved)
        chunks = self._quiz_chunks(search, size)
        if question := self._as_question(search, chunks[0].score if chunks else 0.0):
            search, chunks = question, self._quiz_chunks(question, size)
        if resolved_from_topic and (rescued := self._rescue(topic, self._needs_rescue(search, chunks))):
            resolved = search = rescued[0]                         # "str chem": a second try (rescue.py)
            assumed = settings.TOPIC_ASSUMED_NOTE.format(topic=resolved)
            chunks = self._quiz_chunks(search, size)
        common = {"routing": routed, "search_query": search, "quiz_topic": resolved, "intent": "quiz", "asked": resolved,
                  "topic_text": search}
        if not chunks or chunks[0].score < settings.SIMILARITY_THRESHOLD or self._stray_word(resolved):
            suggestion = self._topic_suggestion(topic, asked) if assumed is None and resolved == topic else None
            return RagResult(chunks=chunks, answer_stream=iter([settings.FALLBACK_MESSAGE]), used_fallback=True,
                             suggestion=suggestion, **common)
        if conversation is not None:
            conversation.quiz_topic = resolved                    # quizzes are not in the history: remembered for "i want 5 questions"
        return RagResult(chunks=chunks, answer_stream=iter(()), used_fallback=False, model=model, assumed=assumed,
                         size_note=size_note,
                         quiz_call=lambda on_status=None: quiz.make_quiz(resolved, chunks, model, self.course_search, on_status,
                                                                         size=size),
                         **common)

    def _quiz_chunks(self, search: str, size: int) -> list:
        """The excerpts a quiz is written from. Size 3: exactly a question's search (top TOP_K), as before. Bigger sizes search
        more (QUIZ_SIZES top_k) and keep the extra excerpts past TOP_K only at or above QUIZ_EXTRA_MIN_SCORE.
        COURSE ONLY (author, 2026-12-08): a course quiz, in the chat or on the Quiz page, never mixes in the session's uploads (the
        excerpts and the grounding search use self.course); a quiz from a file is made on the Quiz page only (file_quiz.py). With no
        upload self.course is self.retriever, so nothing changes."""
        top_k = settings.QUIZ_SIZES[size]["top_k"]
        if top_k is None:
            return self.course.retrieve(search)
        found = self.course.retrieve(search, top_k=top_k)
        return found[:settings.TOP_K] + [c for c in found[settings.TOP_K:] if c.score >= settings.QUIZ_EXTRA_MIN_SCORE]

    @staticmethod
    def _local_answer(asked: str, chunks: list, model: str, corrections, transform, simplify: bool):
        """The offline model's answer stream; a request for a simpler answer is stopped after SIMPLIFY_LOCAL_MAX_SENTENCES, because
        the small model does not keep to the simplify line by itself."""
        stream = llm.stream_generate(asked, chunks, model=model, corrections=corrections, transform=transform)
        return answer_format.first_sentences(stream, settings.SIMPLIFY_LOCAL_MAX_SENTENCES) if simplify else stream

    @staticmethod
    def _guard_history_answer(result: RagResult, asked: str, chunks: list, model: str, corrections, history: list,
                              without_history, simplify: bool = False) -> None:
        """Safety net for an answer made WITH history: it is checked when complete, and if it repeats an earlier answer or
        contains app-layer instruction text (conversation.history_answer_problem) it is generated ONCE more without history;
        result.regenerated records why. A local answer is therefore shown when complete instead of streamed."""
        if result.cloud_call is not None:
            first_call = result.cloud_call

            def guarded_cloud(on_status=None):
                first = first_call(on_status)
                problem = conversation_rules.history_answer_problem(first.text, history)
                if not problem:
                    return first
                result.regenerated = problem
                return llm.cloud_generate(asked, chunks, model, on_status, corrections=corrections, transform=without_history)
            result.cloud_call = guarded_cloud
            return
        first_stream = result.answer_stream

        def guarded_stream():
            answer = "".join(first_stream)
            problem = conversation_rules.history_answer_problem(answer, history)
            if problem:
                result.regenerated = problem
                answer = "".join(RagPipeline._local_answer(asked, chunks, model, corrections, without_history, simplify))
            yield answer
        result.answer_stream = guarded_stream()

"""
Streamlit chat interface (DEV PROTOTYPE).

A minimal page to talk to the knowledge base: one text box, the chat history, and the sources behind each
answer. All retrieval and generation happens in src/core (rag.py); this file only displays things.
Citations are renumbered for display after an answer is complete (src/core/citations.py); the model's own text is unchanged.

Launch from the project root:  venv\\Scripts\\streamlit run src\\app\\app.py
"""

import sys
from pathlib import Path

# Make the project root importable (config/ and src/) when Streamlit runs this file directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from config import settings
from src.app import attachments, chat_history, landing, plan_view, quiz_view, ui
from src.app.shared import (ask_in_chat, checkpoint_quiz_maker, file_checkpoint_quiz_maker, load_pipeline, show_cited_sources,
                             show_reply_info, show_retrieved, sources_of)
from src.core import chat_files, citations, diagrams, guardrail, llm, quiz

st.set_page_config(page_title="Data Engineering Course Assistant", page_icon=ui.PAGE_ICON)

# The design system (src/app/theme.css, tokens in settings.UI_TOKENS) and the dark-theme bold rule (src/app/styles.py); display only.
ui.apply_theme()

# The DECA landing page comes first in a new browser session (settings.LANDING_ENABLED); its buttons lead back here.
if landing.should_show():
    landing.show()
    st.stop()


def show_session_counts(slot) -> None:
    """Sidebar tally of citation problems over the model answers in this chat."""
    counts = citations.session_counts([m["citations"] for m in st.session_state.messages if m.get("citations")])
    if counts["answers_checked"]:
        plural = "" if counts["answers_checked"] == 1 else "s"
        slot.caption(f"Citation check, {counts['answers_checked']} model answer{plural} in this chat: "
                     f"{counts['outside_set']} cited material not given to the model · {counts['malformed']} had a "
                     f"malformed citation · {counts['no_citation']} cited no course material")


def suggestion_button(question: str, key: str) -> None:
    """"Did you mean: ...?" under a fallback; a click sends the suggested question as if typed (like a starter prompt)."""
    st.button(settings.SUGGEST_LABEL.format(question=question), key=key, icon=":material/lightbulb:",
              on_click=ask_in_chat, args=(question,))


def model_label(model: str, technical: bool) -> str:
    """The dropdown text for a model: plain words in the student view (settings.DEV_STUDENT_MODELS), its group and technical name in
    Developer mode (technical). st.selectbox has no option groups, so the group is a prefix."""
    if not technical:
        return settings.DEV_STUDENT_MODELS[model]
    group = settings.DEV_MODEL_GROUP_CLOUD if llm.is_cloud_model(model) else settings.DEV_MODEL_GROUP_LOCAL
    return f"{group} · {model}"


def start_new_chat() -> None:
    """New chat: the chat being left is kept in the sidebar list (session only, src/app/chat_history.py), then an empty chat with
    an empty conversation starts; the session's uploads are cleared, as before (feature C)."""
    chat_history.new_chat(st.session_state)
    attachments.clear()


def stop_answer() -> None:
    """The Stop button: the click itself ends the running script, so only the note has to be saved."""
    chat_history.stop_answer(st.session_state)


# Messages and the multi-turn memory of the chat in use (src/core/conversation.py), plus the session's kept chats.
chat_history.ensure(st.session_state)

# ---------------------------------------------------------------- sidebar
ui.sidebar_nav("Chat")
with st.sidebar:
    ui.section("Answer model")
    dev = ui.dev_info()
    model_options = (settings.DEV_LLM_MODEL_OPTIONS + list(settings.DEV_CLOUD_MODELS) if dev
                     else list(settings.DEV_STUDENT_MODELS))
    # The default is the model selected in notebook 04 (settings.DEV_DEFAULT_ANSWER_MODEL), so it survives a restart.
    default_model = settings.DEV_DEFAULT_ANSWER_MODEL if settings.DEV_DEFAULT_ANSWER_MODEL in model_options else settings.DEV_LLM_MODEL
    # The choice is kept when the student visits another page or uses the Developer mode switch. Each mode has its own list (key),
    # because the two show the same model under different names.
    model_key = "ui_answer_model_dev" if dev else "ui_answer_model"
    if st.session_state.get(model_key) not in model_options:
        kept = st.session_state.get("answer_model")
        st.session_state[model_key] = kept if kept in model_options else default_model
    selected_model = st.selectbox("Answer model", model_options, key=model_key, format_func=lambda m: model_label(m, dev),
                                  label_visibility="collapsed")     # the section label above names it; screen readers still get it
    st.session_state.answer_model = selected_model      # the Quiz and Study plan pages use the same model
    backend_ok, backend_message = llm.check_backend(selected_model)
    ui.status_line(backend_ok, backend_message)
    st.button(settings.DEV_UI_NEW_CHAT_LABEL, icon=":material/add:", type="primary", width="stretch", on_click=start_new_chat)
    chat_history.sidebar_list()                       # Recent chats (this session): reopen or remove a kept chat
    citation_counts_slot = None
    if dev:
        with st.expander("System details", icon=":material/tune:"):
            st.caption(f"New answers are generated by **{selected_model}**. Default: {settings.DEV_DEFAULT_ANSWER_MODEL}, the model "
                       f"selected in notebook 04; offline model: {settings.DEV_LLM_MODEL}. Each reply shows the model that wrote it.")
            st.caption(f"Intent classifier: {settings.DEV_LLM_MODEL} · retrieval: {settings.EMBEDDING_MODEL} · "
                       f"top {settings.TOP_K} chunks · fallback below similarity {settings.SIMILARITY_THRESHOLD}")
            st.caption(settings.DEV_UI_HISTORY_CAPTION.format(n=settings.HISTORY_MAX_EXCHANGES))
            citation_counts_slot = st.empty()      # filled at the end of the page, so it includes an answer written in this run

# ---------------------------------------------------------------- back to the study plan (author, 2026-12-07)
# A study plan's "Ask the chatbot" question opened the chat: offer the way back at the top. The plan itself stays in session state
# (plan_page), so the Study plan page shows it exactly as the student left it. The container is always drawn (empty otherwise), so
# the elements below keep their positions between runs.
# A plan made in this chat (2026-12-22) gets a link back to the session the student was at (plan_view.back_link).
# Not shown when the newest answer has its own plan buttons (plan_view.show_step), or is about to get them.
plan_back_slot = st.container(key="ui_plan_back")
with plan_back_slot:
    chat_link = plan_view.back_link(st.session_state.messages)
    if plan_view.has_step(st.session_state.messages) or st.session_state.get(plan_view.ASKED):
        pass
    elif chat_link and (not st.session_state.get("plan_return")
                      or (st.session_state.get(plan_view.SPOT) or ("",))[0] in {m.get("plan_key") for m in st.session_state.messages}):
        st.html(chat_link)
    elif st.session_state.get("plan_return") and (st.session_state.get("plan_page") or {}).get("plan"):
        if st.button(settings.UI_PLAN_BACK_LABEL, key="plan_back", icon=":material/arrow_back:", type="tertiary"):
            st.switch_page(settings.UI_PLAN_BACK_PAGE)

# ---------------------------------------------------------------- empty chat: hero and starter prompts
hero_slot = st.empty()                 # cleared as soon as a question arrives, so it never sits above the first exchange
showing_hero = not st.session_state.messages
if not showing_hero:
    # Inside the same slot as the hero (2026-12-06): drawn as its own element it shifted every message down one place, so while
    # the next answer was being made the student's new question bubble briefly showed the previous answer's leftover caption and
    # "retrieved material" box (Streamlit reuses elements by position until the run finishes).
    with hero_slot.container():
        ui.screen_reader_heading("Data Engineering Course Assistant")
else:
    with hero_slot.container():
        ui.hero()
        ui.starters(ask_in_chat)       # a starter is sent like a study plan's suggested question (pending_question)

# ---------------------------------------------------------------- history
step_slot = None                       # the plan buttons under the newest answer; cleared when a new question arrives
for index, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        if message["role"] == "user":                 # where an already asked plan question leads to
            plan_view.message_spot(st.session_state.messages, index)
        if message.get("files"):                      # files attached in the chat box with this message (feature C)
            attachments.sent_chips(message["files"])
        if "upload_lines" in message:                 # what happened to them: indexed, cut at the cap, or refused and why
            attachments.show_lines(message["upload_lines"], message.get("upload_hint", False))
            continue
        if message.get("assumed"):                    # a quiz / plan topic whose typo was fixed: "Assuming you mean kafka."
            st.markdown(message["assumed"])
        if message.get("size_note"):                  # a quiz size rounded, or 10 asked of the offline model
            st.markdown(message["size_note"])
        if message.get("plan"):                       # a study plan card (feature A): rendered from its saved state
            maker = (checkpoint_quiz_maker(message.get("model") or selected_model) if message.get("file") is None else
                     file_checkpoint_quiz_maker(message.get("model") or selected_model, message["file"]))
            plan_view.render(message["plan"], message["sources"], message["plan_key"], maker, ask_in_chat)
            show_reply_info(message.get("model"), usage=message.get("usage"))
            continue
        if message.get("quiz"):                       # a quiz card (feature B): rendered from its saved state
            quiz_view.render(message["quiz"], message["sources"], message["quiz_key"])
            show_reply_info(message.get("model"), usage=message.get("usage"))
            continue
        if message.get("stopped"):
            st.caption(f":material/stop_circle: {message['content']}")
        elif message.get("failed"):
            st.error(ui.plain(message["content"]))
        else:
            if message.get("coach_mode"):
                st.info(settings.GUARDRAIL_UI_NOTE)
            if message["content"] or not message.get("files"):     # a message with only files has no text
                st.markdown(message["content"])
            if message.get("followup") and ui.dev_info():
                st.caption(settings.DEV_UI_FOLLOWUP_NOTE)
            if message.get("regenerated") and ui.dev_info():
                st.caption(settings.DEV_UI_REGENERATED_NOTE.format(
                    reason=settings.DEV_UI_REGENERATED_REASONS.get(message["regenerated"], message["regenerated"])))
            if message.get("suggestion"):              # "Did you mean ...?" after a fallback (src/core/suggest.py)
                suggestion_button(message["suggestion"], f"suggest_{index}")
            if message.get("plan_step"):
                newest = index == len(st.session_state.messages) - 1
                slot = st.empty()
                step_slot = slot if newest else step_slot
                with slot.container():
                    plan_view.show_step(message["plan_step"], st.session_state.messages, index, ask_in_chat, newest)
            if message["role"] == "assistant":
                show_reply_info(message.get("model"), message.get("used_fallback", False), message.get("usage"))
            if message["role"] == "assistant" and message.get("model"):
                ui.listen_placeholder(f"listen_{index}")
            if message.get("citations"):
                show_cited_sources(message["sources"], message["citations"])
        if message.get("sources"):
            show_retrieved(message["sources"], message["used_fallback"])

# ---------------------------------------------------------------- new question, and files attached in the chat box (feature C)
# Above the chat box: the warning and this session's files as chips (filled at the end of the run, src/app/attachments.py).
attach_slot = st.bottom.empty() if settings.UPLOADS_ENABLED else None
stop_slot = st.bottom.empty()          # the Stop button, only while an answer is being written
submitted = st.chat_input(settings.UI_CHAT_PLACEHOLDER, **attachments.chat_input_options())     # with a paperclip for files
text, files = attachments.split(submitted)
pending = st.session_state.pop("pending_question", None)     # a suggested question or a starter prompt, sent as if typed
question = text or pending
if llm.is_cloud_model(selected_model):        # privacy note under the input, in cloud mode only (author, 2026-11-28)
    st.bottom.caption(settings.DEV_CLOUD_PRIVACY_NOTE.format(host=llm.cloud_host(selected_model)))
if question or files:
    if showing_hero:
        hero_slot.empty()
    if step_slot is not None:
        plan_view.leave_step(step_slot, st.session_state.messages[-1]["plan_step"], st.session_state.messages)
    # A question clicked in a study plan, and which one it was; a follow-up on it ("simpler") keeps the last one's buttons.
    plan_step = plan_view.take_step(pending if not text else None)
    last_step = st.session_state.messages[-1].get("plan_step") if st.session_state.messages else None
    attached = attachments.sent(files)
    st.session_state.messages.append({"role": "user", "content": question or "", **({"files": attached} if files else {})})
    with st.chat_message("user"):
        if plan_step:                         # its button in the plan is a link to this place from now on
            st.html(f'<span id="{plan_view.message_anchor(len(st.session_state.messages) - 1)}" class="ui-plan-spot ui-msg-spot"></span>')
        if files:
            attachments.sent_chips(attached)
        if question:
            st.markdown(question)
        if pending and not text:              # clicked, maybe far up in a study plan: bring the new question into view
            ui.scroll_here(f"asked-{len(st.session_state.messages)}")
if files:                                     # index them first (progress bar), so the question below can already use them
    with st.chat_message("assistant"):
        lines = attachments.index(files, load_pipeline)
        attachments.show_lines(lines, hint=not question)
    st.session_state.messages.append({"role": "assistant", "content": "", "upload_lines": lines, "upload_hint": not question})
if question:
    with st.chat_message("assistant"):
        if not backend_ok:
            st.error(ui.plain(backend_message))
        else:
            ui.stop_button(stop_slot, stop_answer)
            # The cached pipeline, searching this session's uploads too (feature C); with no upload it is the cached pipeline itself.
            pipeline = load_pipeline().with_uploads(attachments.session_uploads())
            answer_slot = st.empty()          # the typing indicator, then the raw answer, then the version with numbered citations
            answer_slot.html(ui.typing_html("Searching the course materials..."))
            result = pipeline.answer(question, model=selected_model, conversation=st.session_state.conversation)
            # A quiz or plan the course does not cover, but an attached file does: made from the file (its card says so).
            result, from_file = chat_files.from_file(pipeline, result, question, selected_model, st.session_state.conversation)
            usage, failed = None, False
            if result.quiz_call:              # Quiz me (feature B): write and check the quiz, then show it as a card
                try:
                    if llm.is_cloud_model(result.model):
                        made = result.quiz_call(ui.typing(answer_slot))
                    else:
                        answer_slot.html(ui.typing_html(settings.QUIZ_WAITING_LOCAL))
                        made = ui.interruptible(result.quiz_call, answer_slot, settings.QUIZ_WAITING_LOCAL)
                except (llm.CloudError, quiz.QuizError) as error:
                    st.session_state.messages.append({"role": "assistant", "content": str(error), "failed": True})
                else:
                    st.session_state.messages.append({
                        "role": "assistant", "content": f"Quiz: {made['topic']}", "quiz": made,
                        "quiz_key": chat_history.card_key(st.session_state, "quiz", len(st.session_state.messages)),
                        "sources": sources_of(result.chunks),
                        "model": result.model, "usage": made["usage"], "used_fallback": False, "assumed": result.assumed,
                        "size_note": result.size_note})
                st.rerun()                    # shown from the history, so the card keeps its state; quizzes are not in the history
            if result.plan_call:              # Study plan (feature A): the structure is built; write the goals and questions
                try:
                    if llm.is_cloud_model(result.model):
                        plan = result.plan_call(ui.typing(answer_slot))
                    else:
                        answer_slot.html(ui.typing_html(settings.PLAN_WAITING_LOCAL))
                        plan = ui.interruptible(result.plan_call, answer_slot, settings.PLAN_WAITING_LOCAL)
                except Exception as error:     # write_session_text falls back to template questions; this is a last resort
                    st.session_state.messages.append({"role": "assistant", "content": f"Could not write the plan: {error}",
                                                      "failed": True})
                else:
                    st.session_state.messages.append({
                        "role": "assistant", "content": f"Study plan: {plan['topic']}", "plan": plan,
                        "plan_key": chat_history.card_key(st.session_state, "plan", len(st.session_state.messages)),
                        "sources": sources_of(result.chunks),
                        "model": result.model, "usage": plan.get("usage") and {**plan["usage"], "reasoning_tokens": 0, "retries": 0,
                                                                               "retry_wait_seconds": 0},
                        "assumed": result.assumed, "file": from_file})
                st.rerun()                    # shown from the history; plans are not in the conversation history
            if result.cloud_call:             # a cloud answer is not streamed: show the waiting state until it is ready
                try:
                    cloud = result.cloud_call(ui.typing(answer_slot))
                except llm.CloudError as error:
                    answer, failed = str(error), True
                else:
                    answer = cloud.text
                    usage = {"input_tokens": cloud.input_tokens, "output_tokens": cloud.output_tokens,
                             "reasoning_tokens": cloud.reasoning_tokens, "cost_usd_list": cloud.cost_usd_list,
                             "latency_seconds": cloud.latency_seconds, "retries": cloud.retries,
                             "retry_wait_seconds": cloud.retry_wait_seconds}
                answer_slot.empty()
            else:
                answer_slot.html(ui.typing_html(settings.UI_TYPING_LOCAL))     # dots until the first words arrive
                received: list[str] = []         # the answer as written; while streaming, Mermaid is shown as code (diagrams.py)
                stream = ui.first_piece_interruptible(iter(result.answer_stream), answer_slot, settings.UI_TYPING_LOCAL)
                answer_slot.write_stream(diagrams.hold_while_streaming(stream, received))   # same slot: replaced below
                answer = "".join(received)
            stop_slot.empty()                 # the answer is here: nothing left to stop
            sources = sources_of(result.chunks)
            # Coach mode (a task request): cap any long code block, whatever the model did with the instruction.
            if result.coach_mode and not failed:
                answer, _ = guardrail.cap_code_blocks(answer)
            # Only a model's answer has citations to check; fixed replies, the fallback and a failed call have none.
            check = citations.check(answer, [s["chunk_id"] for s in sources]) if result.model and not failed else None
            shown = check.text if check else answer
            if check:                         # a reference to a chunk the model was not given points nowhere: not shown
                shown = citations.drop_outside(shown, check.outside_set)
            diagram_ids: list[str] = []       # a drawn Mermaid diagram: captioned with its excerpt, or shown as code if unsourced
            if not failed:
                shown, diagram_ids = diagrams.label(shown, sources, check.cited_ids if check else [])
            cited = {**check.to_dict(), "diagram_ids": diagram_ids} if check else None
            if failed:
                answer_slot.error(ui.plain(answer))
            else:
                with answer_slot.container():
                    if result.coach_mode:
                        st.info(settings.GUARDRAIL_UI_NOTE)
                    st.markdown(shown)
                    if result.search_mode == "combined" and ui.dev_info():
                        st.caption(settings.DEV_UI_FOLLOWUP_NOTE)
                    if result.regenerated and ui.dev_info():
                        st.caption(settings.DEV_UI_REGENERATED_NOTE.format(
                            reason=settings.DEV_UI_REGENERATED_REASONS.get(result.regenerated, result.regenerated)))
                if result.suggestion:
                    suggestion_button(result.suggestion, f"suggest_{len(st.session_state.messages)}")
            plan_step = plan_step or (last_step if result.search_mode == "combined" else None)
            plan_view.show_step(plan_step, st.session_state.messages, len(st.session_state.messages), ask_in_chat)
            if not failed:
                show_reply_info(result.model, result.used_fallback, usage)
            if result.model and not failed:
                ui.listen_placeholder(f"listen_{len(st.session_state.messages)}")    # the index this answer gets in the history
            if check:
                show_cited_sources(sources, cited)
            if sources:                       # small talk / unclear input skips retrieval: nothing to show
                show_retrieved(sources, result.used_fallback)
            st.session_state.messages.append({"role": "assistant", "content": shown, "raw_answer": answer,
                                              "model": result.model, "sources": sources,
                                              "used_fallback": result.used_fallback, "usage": usage, "failed": failed,
                                              "citations": cited,
                                              "coach_mode": result.coach_mode,
                                              "followup": result.search_mode == "combined",
                                              "regenerated": result.regenerated, "suggestion": result.suggestion,
                                              "plan_step": plan_step})
            # Multi-turn: remember the finished turn (the answer as shown, code already capped in coach mode).
            st.session_state.conversation.record(result, answer, failed=failed)

if question and not chat_link and not st.session_state.get("plan_return") and not plan_view.has_step(st.session_state.messages):
    late_link = plan_view.back_link(st.session_state.messages)     # the first message after a plan: the way back is needed from now on
    if late_link:
        plan_back_slot.html(late_link)
if citation_counts_slot is not None:                # Developer mode only
    show_session_counts(citation_counts_slot)
if attach_slot is not None:
    attachments.above_input(attach_slot, selected_model)

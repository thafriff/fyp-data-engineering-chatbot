"""
"Quiz" page (feature B): inputs around the same quiz function as the chat command "quiz me on <topic>" (RagPipeline.quiz_for_topic
and src/core/quiz.py), so both behave identically. It uses the answer model picked in the chat sidebar (default deepseek-flash).
UI only: no retrieval or prompt logic here.

QUIZ FROM YOUR FILE (author, 2026-12-07): an upload button on this page shares the chat's session files; when a file is there,
"Quiz from" offers Course materials (the default) or each file. Course materials = the course knowledge base ONLY (no upload is mixed
in); a file = that file only (src/core/file_quiz.py), with an optional topic. With no file there is no selector and the course quiz is
called exactly as before.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from config import settings  # noqa: E402
from src.app import attachments, quiz_view, ui  # noqa: E402
from src.app.shared import answer_model, load_pipeline, show_reply_info, sources_of  # noqa: E402
from src.core import file_quiz, llm, quiz  # noqa: E402

COURSE = "course"


def retry_with(topic: str) -> None:
    """A clicked "Did you mean ...?" suggestion: make the quiz on that topic on the next run."""
    st.session_state.quiz_page_retry = topic


def quiz_source() -> str | int:
    """COURSE, or the number of the session file to quiz from. The "Quiz from" choice is drawn only when the session has a file."""
    files = attachments.session_uploads().files
    if not files:
        st.session_state.pop("quiz_from", None)
        return COURSE
    options = [COURSE] + [f.number for f in files]
    if st.session_state.get("quiz_from") not in options:        # its file was removed (or New chat): back to the course
        st.session_state["quiz_from"] = COURSE
    names = {f.number: f.name for f in files}
    return st.radio(settings.QUIZ_FROM_LABEL, options, key="quiz_from", horizontal=True,
                    format_func=lambda o: settings.QUIZ_FROM_COURSE if o == COURSE else names[o])


def make(call, chunks, model: str, slot, **extra) -> None:
    """Run a quiz_call with the typing indicator and a Stop button, and keep the result (or the error) for the card."""
    try:
        cloud = llm.is_cloud_model(model)
        made = ui.stoppable(call, slot, lambda: ui.note_stopped("quiz"), settings.UI_TYPING_LOCAL if cloud else settings.QUIZ_WAITING_LOCAL, cloud, pinned=True)
    except (llm.CloudError, quiz.QuizError) as error:
        st.session_state.quiz_page = {"error": str(error)}
    else:
        count = st.session_state.get("quiz_page_count", 0) + 1
        st.session_state.quiz_page_count = count
        st.session_state.quiz_page = {"quiz": made, "sources": sources_of(chunks), "key": f"quiz_page_{count}", "model": model,
                                      **extra}


def main() -> None:
    st.set_page_config(page_title=settings.QUIZ_PAGE_TITLE, page_icon=ui.PAGE_ICON)
    ui.apply_theme()
    ui.sidebar_nav(settings.QUIZ_PAGE_TITLE)
    ui.page_header(settings.UI_PAGE_EYEBROWS["quiz"], settings.QUIZ_PAGE_TITLE, settings.UI_QUIZ_SUBTITLE)
    model = answer_model()
    ui.model_note(model)
    if llm.is_cloud_model(model):
        st.caption(settings.DEV_CLOUD_PRIVACY_NOTE.format(host=llm.cloud_host(model)))
    with st.container(border=True, key="quiz_inputs"):        # no form: a topic button fills the box at once
        source = quiz_source()
        if source == COURSE:
            topic = ui.topic_picker("quiz", "e.g. star schema, SQL joins, Kafka topics")
        else:
            topic = st.text_input(settings.QUIZ_FILE_TOPIC_LABEL, key="quiz_file_topic", placeholder="e.g. time travel",
                                  help=settings.QUIZ_FILE_TOPIC_HELP)
        st.segmented_control(settings.QUIZ_SIZE_LABEL, list(settings.QUIZ_SIZES), key="quiz_page_size", help=settings.QUIZ_SIZE_HELP,
                             **ui.remembered("quiz_page_size", default=settings.QUIZ_DEFAULT_SIZE))
        ui.keep("quiz_page_size")
        asked = st.button("Make a quiz", type="primary", icon=":material/quiz:")
        ui.show_stopped("quiz")
    attachments.page_upload("quiz", model, load_pipeline, settings.QUIZ_UPLOAD_LABEL)
    size = st.session_state.get("quiz_page_size") or settings.QUIZ_DEFAULT_SIZE    # deselected -> the default
    if asked and source != COURSE:      # a quiz from one of the session's files; the topic may be empty (= the whole file)
        pipeline = load_pipeline().with_uploads(attachments.session_uploads())
        prepared = file_quiz.prepare(attachments.session_uploads(), source, topic or "", model, size,
                                     pipeline.course.encode_query, pipeline.search_text)
        if prepared.quiz_call is None:                # a brief, a task or a topic the file does not cover: no model call
            st.session_state.quiz_page = {"message": prepared.message, "refused": prepared.kind in ("brief", "task")}
        else:
            slot = st.empty()
            make(prepared.quiz_call, prepared.chunks, model, slot, size_note=prepared.size_note)
            slot.empty()
        asked = False
    if asked and not topic:
        st.info(settings.UI_TOPIC_MISSING)
    retry = st.session_state.pop("quiz_page_retry", None)     # a "Did you mean ...?" topic was clicked
    if retry:
        topic, asked = retry, True
    if asked and topic.strip():         # (typo handling for the topic happens in quiz_for_topic, as before)
        pipeline = load_pipeline()      # the course knowledge base only: an uploaded file is quizzed only when it is chosen
        result = pipeline.quiz_for_topic(topic.strip(), model=model, size=size)
        slot = st.empty()
        if result.quiz_call is None:          # below the relevance threshold: the course fallback, no quiz
            st.session_state.quiz_page = {"message": settings.FALLBACK_MESSAGE, "suggestion": result.suggestion}
        else:
            make(result.quiz_call, result.chunks, model, slot, assumed=result.assumed, size_note=result.size_note)
        slot.empty()
    shown = st.session_state.get("quiz_page")
    if not shown:
        ui.steps(settings.UI_QUIZ_STEPS)
        return
    if shown.get("refused"):                  # a brief or a task: said plainly, no quiz
        st.warning(shown["message"], icon=":material/block:")
    elif shown.get("message"):
        st.info(shown["message"])
        if shown.get("suggestion"):            # "Did you mean ...?" (the same close-term table as the chat)
            st.button(settings.SUGGEST_LABEL.format(question=shown["suggestion"]), key="quiz_page_suggest",
                      icon=":material/lightbulb:", on_click=retry_with, args=(shown["suggestion"],))
    elif shown.get("error"):
        st.error(ui.plain(shown["error"]))
    else:
        if shown.get("assumed"):               # the topic's typo was fixed: "Assuming you mean kafka."
            st.markdown(shown["assumed"])
        if shown.get("size_note"):             # 10 asked of the offline model -> 5, said in one line
            st.markdown(shown["size_note"])
        quiz_view.render(shown["quiz"], shown["sources"], shown["key"])
        show_reply_info(shown["model"], usage=shown["quiz"].get("usage"))


if __name__ == "__main__":       # Streamlit runs a page as __main__
    main()

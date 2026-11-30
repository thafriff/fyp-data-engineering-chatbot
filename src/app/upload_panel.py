"""
The "Your materials" panel in the chat sidebar (feature C, session-only uploads; approved by the supervisor on 2026-11-30).

Display only: the checks, extraction, chunking and embedding are in src/core/uploads.py. The panel shows the warning (the right to
use the material, no personal information, session only, and in cloud mode which provider receives the matching parts), the
uploader (PDF, TXT, MD; up to 3 files of 10 MB), a progress bar while a file is indexed, the result or the reason a file was
refused, and each indexed file with a Remove button.

The session's UploadIndex lives in st.session_state["uploads"]: never on disk, gone after New chat (clear) or an app restart. After
each batch of files the uploader gets a new key, so it is empty again and a file is never indexed twice.
"""

from collections.abc import Callable
from html import escape

import streamlit as st

from config import settings
from src.app import ui
from src.core import llm
from src.core.uploads import UploadError, UploadIndex


def session_uploads() -> UploadIndex:
    """This browser session's uploads (an empty index until the student adds a file)."""
    return st.session_state.setdefault("uploads", UploadIndex())


def clear() -> None:
    """New chat: forget every upload and any message about them, and show an empty uploader."""
    session_uploads().clear()
    st.session_state.pop("upload_messages", None)
    st.session_state.upload_widget = st.session_state.get("upload_widget", 0) + 1


def warning(model: str) -> str:
    """The text above the uploader; in cloud mode it names the provider that receives the matching parts of a file."""
    if llm.is_cloud_model(model):
        return settings.UPLOAD_WARNING + settings.UPLOAD_WARNING_CLOUD.format(host=llm.cloud_host(model))
    return settings.UPLOAD_WARNING + settings.UPLOAD_WARNING_LOCAL


def panel(model: str, load_pipeline: Callable) -> None:
    """The whole panel. load_pipeline() gives the cached pipeline, whose embedding model indexes the files."""
    uploads = session_uploads()
    ui.section(settings.UPLOAD_TITLE)
    with st.container(key="ui_uploads"):
        st.html(f'<p class="ui-upload-note">{escape(warning(model))}</p>')
        files = st.file_uploader(settings.UPLOAD_WIDGET_LABEL, type=list(settings.UPLOAD_TYPES), accept_multiple_files=True,
                                 key=f"upload_widget_{st.session_state.get('upload_widget', 0)}", help=settings.UPLOAD_WIDGET_HELP,
                                 max_upload_size=settings.UPLOAD_MAX_MB, label_visibility="collapsed",
                                 disabled=len(uploads.files) >= settings.UPLOAD_MAX_FILES)
        if files:
            _index(files, uploads, load_pipeline)
        for kind, text in st.session_state.get("upload_messages", []):
            if kind == "error":
                st.error(text, icon=":material/block:")
            elif kind == "warning":
                st.warning(text, icon=":material/content_cut:")
            else:
                st.caption(f":material/check_circle: {text}")
        for record in list(uploads.files):
            name, action = st.columns([4, 1.2], vertical_alignment="center")
            name.markdown(f":material/description: {settings.UPLOAD_FILE_ROW.format(name=record.name, chunks=len(record.chunk_ids))}")
            if action.button(settings.UPLOAD_REMOVE_LABEL, key=f"upload_remove_{record.number}", type="tertiary",
                             help=f"Remove {record.name} from this session"):
                uploads.remove(record.number)
                st.session_state.upload_messages = []
                st.rerun()


def _index(files, uploads: UploadIndex, load_pipeline: Callable) -> None:
    """Index each new file with a progress bar, keep a line about each for the next run, then empty the uploader."""
    encode = load_pipeline().course.encode_passages
    messages = []
    for file in files:
        bar = st.progress(0.0, text=settings.UPLOAD_PROGRESS.format(name=file.name, done=0, total="..."))

        def progress(done: int, total: int, name: str = file.name) -> None:
            bar.progress(done / total, text=settings.UPLOAD_PROGRESS.format(name=name, done=done, total=total))

        try:
            record = uploads.add(file.name, file.getvalue(), encode, progress=progress)
        except UploadError as error:
            messages.append(("error", str(error)))
        else:
            messages.append(("done", settings.UPLOAD_DONE.format(name=record.name, chunks=len(record.chunk_ids),
                                                                 seconds=record.seconds)))
            if record.note:
                messages.append(("warning", record.note))
        finally:
            bar.empty()
    st.session_state.upload_messages = messages
    st.session_state.upload_widget = st.session_state.get("upload_widget", 0) + 1
    st.rerun()

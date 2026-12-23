"""
Files attached in the chat box (feature C, session-only uploads; approved by the supervisor on 2026-11-30).

REDESIGNED 2026-12-01 (author): the attach button is st.chat_input's own file support, a paperclip inside the chat box as in a chat
app, instead of the "Your materials" panel in the sidebar. Only the interface moved: the checks, extraction, chunking, embedding,
limits and refusal messages are src/core/uploads.py, unchanged.

Display only. This module:
- gives st.chat_input its file options (PDF, TXT or MD; several files per message; 10 MB each, which the browser checks too);
- splits a sent message into its text and its files;
- indexes the files of a sent message with a progress bar and returns one line per file (indexed, cut at the 600-part cap, or
  refused and why);
- shows a sent message's files as chips in the student's bubble, and the line about each file under it;
- above the chat box: the warning (the right to use the material, no personal information, this session only, and in cloud mode
  which provider receives the matching parts), shown while a file is being attached (theme.css), and the session's files as chips
  (name, size and an x that removes the file).

A file is read once, in memory, when its message is sent (Streamlit drops it from its in-memory file store as it is read), and
indexed into the session's UploadIndex in st.session_state["uploads"]: never on disk, gone after New chat (clear), the chip's x or an
app restart.
"""

from collections.abc import Callable
from html import escape

import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile as StreamlitFile

from config import settings
from src.core import llm
from src.core.uploads import UploadError, UploadIndex


def session_uploads() -> UploadIndex:
    """This browser session's uploads (an empty index until the student attaches a file)."""
    return st.session_state.setdefault("uploads", UploadIndex())


def clear() -> None:
    """New chat: forget every upload."""
    session_uploads().clear()


def warning(model: str) -> str:
    """The warning shown while a file is attached; in cloud mode it names the provider that receives the matching parts of a file."""
    if llm.is_cloud_model(model):
        return settings.UPLOAD_WARNING + settings.UPLOAD_WARNING_CLOUD.format(host=llm.cloud_host(model))
    return settings.UPLOAD_WARNING + settings.UPLOAD_WARNING_LOCAL


def chat_input_options() -> dict:
    """The keyword arguments that give st.chat_input its attach button (none when uploads are switched off)."""
    if not settings.UPLOADS_ENABLED:
        return {}
    return {"accept_file": "multiple", "file_type": list(settings.UPLOAD_TYPES), "max_upload_size": settings.UPLOAD_MAX_MB}


def split(submitted) -> tuple[str | None, list]:
    """(text, files) of what st.chat_input returned: a plain string without file support, a ChatInputValue with it, None when
    nothing was sent. Empty text is None, so a message with only files asks nothing."""
    if submitted is None:
        return None, []
    if isinstance(submitted, str):
        return submitted or None, []
    return submitted.text or None, [f for f in submitted.files if isinstance(f, StreamlitFile)]


def size_text(size_bytes: int) -> str:
    """A file size as a chip shows it: 812 B, 4.2 KB, 3.1 MB."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"


def sent(files: list) -> list[dict]:
    """What the chat history keeps about a message's files: name and size only, never the content."""
    return [{"name": f.name, "size": f.size} for f in files]


def _chip_html(name: str, size_bytes: int, title: str | None = None) -> str:
    tip = f' title="{escape(title)}"' if title else ""
    return (f'<span class="ui-file-chip"{tip}><span class="ui-file-glyph" aria-hidden="true"></span>'
            f'<span class="ui-file-name">{escape(name)}</span><span class="ui-file-size">{escape(size_text(size_bytes))}</span></span>')


def sent_chips(files: list[dict]) -> None:
    """A sent message's files as chips in the student's bubble (a record of what was attached; removing a file later keeps it)."""
    items = "".join(f"<li>{_chip_html(f['name'], f['size'])}</li>" for f in files)
    st.html(f'<ul class="ui-sent-files" aria-label="{escape(settings.UPLOAD_SENT_LABEL)}">{items}</ul>')


def index(files: list, load_pipeline: Callable) -> list[tuple[str, str]]:
    """Index each file of a sent message with a progress bar; one (kind, text) line per outcome: "done", "warning" (indexed up to the
    cap) or "error" (refused, with the reason). load_pipeline() gives the cached pipeline, whose embedding model indexes the files."""
    encode = load_pipeline().course.encode_passages
    uploads = session_uploads()
    lines = []
    for file in files:
        bar = st.progress(0.0, text=settings.UPLOAD_PROGRESS.format(name=file.name, done=0, total="..."))

        def progress(done: int, total: int, name: str = file.name) -> None:
            bar.progress(done / total, text=settings.UPLOAD_PROGRESS.format(name=name, done=done, total=total))

        try:
            record = uploads.add(file.name, file.getvalue(), encode, progress=progress)
        except UploadError as error:
            lines.append(("error", str(error)))
        else:
            lines.append(("done", settings.UPLOAD_DONE.format(name=record.name, chunks=len(record.chunk_ids), seconds=record.seconds)))
            if record.note:
                lines.append(("warning", record.note))
        finally:
            bar.empty()
    return lines


def show_lines(lines: list[tuple[str, str]], hint: bool) -> None:
    """The line about each file of a sent message; hint=True (the message had no question) adds what to do next."""
    for kind, text in lines:
        if kind == "error":
            st.error(text, icon=":material/block:")
        elif kind == "warning":
            st.warning(text, icon=":material/content_cut:")
        else:
            st.caption(f":material/check_circle: {text}")
    if hint and any(kind == "done" for kind, _ in lines):
        st.caption(settings.UPLOAD_ASK_HINT)


def _remove(number: int) -> None:
    session_uploads().remove(number)


def above_input(slot, model: str) -> None:
    """Above the chat box (slot = a placeholder in st.bottom made before st.chat_input): the warning, which theme.css shows only
    while a file is being attached, the note about a refused file (the same way), and one chip per file of this session with an x that
    removes it. Filled at the end of the run, so it already shows the files indexed in this run."""
    uploads = session_uploads()
    with slot.container(key="ui_attach"):
        st.html(f'<p class="ui-attach-note" aria-live="polite">{escape(warning(model))}</p>'
                f'<p class="ui-attach-error">{escape(settings.UPLOAD_REFUSED_NOTE)}</p>')     # shown by theme.css for a refused file
        if not uploads.files:
            return
        with st.container(key="ui_attached", horizontal=True, vertical_alignment="center"):
            for record in uploads.files:
                with st.container(key=f"ui_filechip_{record.number}", horizontal=True, vertical_alignment="center", gap=None,
                                  width="content"):
                    title = settings.UPLOAD_CHIP_TITLE.format(name=record.name, chunks=len(record.chunk_ids))
                    st.html(_chip_html(record.name, record.size_bytes, title), width="content")
                    st.button(settings.UPLOAD_REMOVE_LABEL.format(name=record.name), key=f"ui_fileremove_{record.number}",
                              type="tertiary", on_click=_remove, args=(record.number,))


# ---------------------------------------------------------------- an upload button on a page (Quiz page; author, 2026-12-07)

def page_upload(prefix: str, model: str, load_pipeline: Callable, label: str) -> None:
    """An upload button on a page other than the chat, for the SAME session files (st.session_state["uploads"]): a file added here
    shows in the chat, and a file attached in the chat shows here. Same types, 10 MB limit, checks and messages (index), the same
    warning (warning(model)) under it, and the session's files as chips with an x. After indexing, the uploader is replaced by a
    fresh empty one (a new key), so a file is never indexed twice."""
    if not settings.UPLOADS_ENABLED:
        return
    count = st.session_state.get(f"{prefix}_upload_n", 0)
    files = st.file_uploader(label, type=list(settings.UPLOAD_TYPES), accept_multiple_files=True, key=f"{prefix}_upload_{count}",
                             max_upload_size=settings.UPLOAD_MAX_MB)
    st.caption(f":material/shield: {warning(model)}")
    if files:
        st.session_state[f"{prefix}_upload_lines"] = index(files, load_pipeline)
        st.session_state[f"{prefix}_upload_n"] = count + 1
        st.rerun()
    lines = st.session_state.pop(f"{prefix}_upload_lines", None)
    if lines:
        show_lines(lines, hint=False)
    page_chips(prefix)


def page_chips(prefix: str) -> None:
    """The session's files as chips (name, size, x to remove), as above the chat box."""
    uploads = session_uploads()
    if not uploads.files:
        return
    with st.container(key=f"ui_attached_{prefix}", horizontal=True, vertical_alignment="center"):
        for record in uploads.files:
            with st.container(key=f"ui_filechip_{prefix}_{record.number}", horizontal=True, vertical_alignment="center", gap=None,
                              width="content"):
                title = settings.UPLOAD_CHIP_TITLE.format(name=record.name, chunks=len(record.chunk_ids))
                st.html(_chip_html(record.name, record.size_bytes, title), width="content")
                st.button(settings.UPLOAD_REMOVE_LABEL.format(name=record.name), key=f"ui_fileremove_{prefix}_{record.number}",
                          type="tertiary", on_click=_remove, args=(record.number,))

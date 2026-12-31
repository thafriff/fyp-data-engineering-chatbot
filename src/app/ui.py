"""
Shared interface components for every page (redesign, 2026-11-28): the theme, the sidebar brand and navigation, page headers, the
empty-chat hero and starter prompts, the typing indicator, the status line and the placeholders for the features planned next.

Display only: no retrieval, prompt, routing or model logic lives here. Texts and colours are in config/settings.py (UI_*); the CSS is
src/app/theme.css. Every piece of HTML that shows a value escapes it first.
"""

import threading
from collections.abc import Callable, Iterable, Iterator
from html import escape
from itertools import chain
from pathlib import Path

import streamlit as st
from streamlit.errors import StreamlitAPIException

from config import settings
from src.app import styles

# The browser-tab icon of every page: the Course Assistant emblem (src/app/static/favicon.png, the drawing in src/app/assets.py).
PAGE_ICON = str(Path(__file__).with_name("static") / "favicon.png")


def is_dark() -> bool:
    """The student's choice of the sidebar "Dark mode" switch for this browser session (dark until switched off)."""
    return st.session_state.get("ui_dark", True)


def apply_theme() -> None:
    """Inject the design system CSS for the chosen mode and, in dark mode, the bold rule. Call once per page, right after
    st.set_page_config."""
    mode = "dark" if is_dark() else "light"
    st.html(styles.design_css(mode=mode))
    bold = styles.dark_bold_css(mode)
    if bold:
        st.html(bold)


def _remember_theme() -> None:
    st.session_state.ui_dark = st.session_state.ui_dark_switch


def theme_toggle() -> None:
    """The "Dark mode" switch. Its choice lives in session state (ui_dark), so it stays the same on every page of the session; the
    switch itself is re-set from that choice before it is drawn, because Streamlit forgets a widget that a page does not draw."""
    st.session_state.setdefault("ui_dark", True)
    st.session_state.ui_dark_switch = st.session_state.ui_dark
    st.toggle(settings.UI_THEME_TOGGLE_LABEL, key="ui_dark_switch", on_change=_remember_theme, help=settings.UI_THEME_TOGGLE_HELP)


def dev_info() -> bool:
    """True when technical details are shown (the sidebar's "Developer mode" switch; settings.SHOW_DEV_INFO until it is used)."""
    return st.session_state.get("ui_dev", settings.SHOW_DEV_INFO)


def _remember_dev() -> None:
    st.session_state.ui_dev = st.session_state.ui_dev_switch


def dev_toggle() -> None:
    """The "Developer mode" switch, kept across pages in the same way as the Dark mode switch."""
    st.session_state.ui_dev_switch = dev_info()
    st.toggle(settings.UI_DEV_TOGGLE_LABEL, key="ui_dev_switch", on_change=_remember_dev, help=settings.UI_DEV_TOGGLE_HELP)


def developer_only() -> None:
    """Called first by a page in settings.UI_DEV_ONLY_PAGES: with Developer mode off the page is not drawn and Chat opens instead (its link
    was opened, or the switch was turned off on it). The session, so also the chat, is kept; the landing page does not come in between."""
    if dev_info():
        return
    st.session_state["ui_entered"] = True
    try:
        st.switch_page("app.py")
    except StreamlitAPIException:          # the page runs without the app's entry point (tests): there is no Chat page to open
        st.stop()


def plain(text: str) -> str:
    """A waiting line or an error message with the technical model names in plain words, unless Developer mode is on."""
    if not dev_info():
        for model, name in settings.DEV_STUDENT_MODEL_NAMES.items():
            text = text.replace(model, name)
    return text


def _slug(label: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in label.lower())


def sidebar_nav(current: str) -> None:
    """The sidebar brand, the page links (st.page_link keeps the session, so the picked model and the chat survive a page
    change) and the Dark mode and Developer mode switches. In the student view the pages in settings.UI_ABOUT_PAGES come last, under
    "About this project", and those in settings.UI_DEV_ONLY_PAGES are left out. current is the label of the page being shown; it is
    highlighted. When a page file runs on its own (the unit tests run each page directly), the other pages cannot be resolved and the
    links are left out.
    Drawing it also marks the session as past the landing page (src/app/landing.py), so "Chat" from another page opens the chat."""
    st.session_state["ui_entered"] = True
    with st.sidebar:
        st.html(
            '<div class="ui-brand">'
            '<span class="ui-mark" aria-hidden="true"></span>'
            '<span class="ui-brand-text">'
            f'<span class="ui-brand-eyebrow">{escape(settings.UI_BRAND_EYEBROW)}</span>'
            f'<span class="ui-brand-name">{escape(settings.UI_BRAND_NAME)}</span>'
            + (f'<span class="ui-badge">{escape(settings.UI_BRAND_BADGE)}</span>' if settings.UI_BRAND_BADGE else "")
            +             "</span></div>")
        section("Navigate")
        about = () if dev_info() else settings.UI_ABOUT_PAGES
        shown = [entry for entry in settings.UI_NAV if dev_info() or entry[1] not in settings.UI_DEV_ONLY_PAGES]
        about = tuple(label for _, label, _ in shown if label in about)          # none left: no "About this project" heading
        for page, label, icon in sorted(shown, key=lambda entry: entry[1] in about):      # stable: the rest keep their order
            if about and label == about[0]:
                section(settings.UI_ABOUT_LABEL)
            key = "ui_nav_current" if label == current else f"ui_nav_{_slug(label)}"
            with st.container(key=key):
                try:
                    st.page_link(page, label=label, icon=icon)
                except StreamlitAPIException:      # the page runs without the app's entry point (tests): no links
                    break
        with st.container(key="ui_theme_switch"):
            theme_toggle()
            dev_toggle()


def section(label: str) -> None:
    """A small uppercase section label (sidebar groups, the starter prompts)."""
    st.html(f'<p class="ui-section">{escape(label)}</p>')


def model_note(model: str) -> None:
    """On the Quiz and Study plan pages: which answer model those pages use (it is picked on the Chat page). Developer mode only."""
    if not dev_info():
        return
    st.markdown(settings.UI_OTHER_PAGE_MODEL_NOTE.format(model=model))


def status_line(ok: bool, message: str) -> None:
    """The backend status under the model picker: a quiet line with a green dot when it works (Developer mode only), a red error box when it does not."""
    if ok and not dev_info():
        return
    if ok:
        st.html(f'<div class="ui-status" role="status"><span class="ui-dot" aria-hidden="true"></span>'
                f"<span>{escape(message)}</span></div>")
    else:
        st.error(plain(message))


def page_header(eyebrow: str, title: str, subtitle: str) -> None:
    """Eyebrow, title (st.title, so the page keeps its one heading) and a caption."""
    st.html(f'<p class="ui-eyebrow ui-rise">{escape(eyebrow)}</p>')
    st.title(title)
    st.caption(subtitle)


def screen_reader_heading(text: str) -> None:
    """A page heading that only screen readers see (the chat in conversation shows no title, the sidebar names the app)."""
    st.html(f'<h1 style="position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap">'
            f"{escape(text)}</h1>")


# ---------------------------------------------------------------- empty chat


def hero() -> None:
    """The empty chat: the animated emblem, the headline and the eight course topics."""
    before, accent, after = settings.UI_HERO_TITLE
    topics = "".join(f"<li>{escape(t)}</li>" for t in settings.UI_HERO_TOPICS)
    st.html(
        '<section class="ui-hero" aria-labelledby="ui-hero-title">'
        '<div class="ui-hero-glow" aria-hidden="true"></div>'
        '<div class="ui-hero-emblem" aria-hidden="true"><span class="ui-ring ui-ring-a"></span><span class="ui-ring ui-ring-b"></span>'
        '<span class="ui-hero-mark"></span></div>'
        f'<p class="ui-eyebrow">{escape(settings.UI_HERO_EYEBROW)}</p>'
        f'<h1 id="ui-hero-title" class="ui-hero-title">{escape(before)}<em>{escape(accent)}</em>{escape(after)}</h1>'
        f'<p class="ui-hero-sub">{escape(settings.UI_HERO_SUBTITLE)}</p>'
        f'<ul class="ui-topics" aria-label="Course topics">{topics}</ul>'
        "</section>")


def starters(send: Callable[[str], None]) -> None:
    """Four starter prompts as cards; a click sends the prompt to the chat exactly as if it had been typed (send = ask_in_chat)."""
    with st.container(key="ui_starters"):
        st.html(f'<p class="ui-section ui-starters-label">{escape(settings.UI_STARTERS_LABEL)}</p>')
        cards = list(settings.UI_STARTERS)
        for row in range(0, len(cards), 2):
            for column, (kicker, prompt, icon) in zip(st.columns(2), cards[row:row + 2]):
                column.button(f"**{kicker}** {prompt}", icon=icon, key=f"ui_starter_{row}_{_slug(kicker)}", width="stretch",
                              on_click=send, args=(prompt,))


# ---------------------------------------------------------------- waiting and placeholders


def typing_html(text: str) -> str:
    """Three gold dots and a status line, announced politely to screen readers."""
    return (f'<div class="ui-typing" role="status" aria-live="polite"><span class="ui-dots" aria-hidden="true"><i></i><i></i><i></i>'
            f"</span><span>{escape(text)}</span></div>")


def typing(slot) -> Callable[[str], None]:
    """An on_status callback for the cloud calls: each status line replaces the previous one in slot as a typing indicator."""
    return lambda text: slot.html(typing_html(plain(text)))


def interruptible(work: Callable, slot, text: str):
    """Run work() in a background thread and return its result, redrawing the typing indicator in slot meanwhile: Streamlit acts on a
    click (Stop, New chat, another page) only when the script draws something, and an offline call can be silent for a minute. After a
    click the thread cannot be killed; its result is ignored. work must not call Streamlit."""
    outcome: dict = {}

    def run() -> None:
        try:
            outcome["value"] = work()
        except BaseException as error:      # raised again below, on the page's own thread
            outcome["error"] = error

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    while True:
        thread.join(settings.UI_STOP_TICK_SECONDS)
        if not thread.is_alive():
            break
        slot.html(typing_html(text))
    if "error" in outcome:
        raise outcome["error"]
    return outcome["value"]


def first_piece_interruptible(stream: Iterator[str], slot, text: str) -> Iterator[str]:
    """The same stream, after waiting for its first piece in a way that a click can interrupt (the pieces after it are drawn one by
    one, so they can be interrupted anyway)."""
    first = interruptible(lambda: next(stream, None), slot, text)
    return iter(()) if first is None else chain([first], stream)


def stop_button(slot, on_click: Callable[[], None]) -> None:
    """The Stop button (slot = a placeholder: above the chat box, or see stoppable); the caller empties the slot when the answer is ready."""
    with slot.container(key="ui_stop", horizontal=True, horizontal_alignment="center"):
        st.button(settings.UI_STOP_LABEL, key="ui_stop_button", icon=":material/stop_circle:", help=settings.UI_STOP_HELP, on_click=on_click)


def stoppable(call: Callable, slot, on_stop: Callable[[], None], waiting: str, cloud: bool = False, pinned: bool = False):
    """Run a quiz or plan call with the typing indicator in slot and a Stop button, and return its result. pinned: the button sits at the
    bottom of the screen (a page's indicator is often below the visible part), else under the indicator. cloud: the call reports its own
    waiting line every second (typing); otherwise it runs in a thread under the line `waiting`."""
    slot.html(typing_html(waiting))
    stop_slot = st.bottom.empty() if pinned else st.empty()
    stop_button(stop_slot, on_stop)
    try:
        made = call(typing(slot)) if cloud else interruptible(call, slot, waiting)
    except Exception:                  # a failed call: the page shows the error (a click is not an Exception and ends the script)
        stop_slot.empty()
        raise
    stop_slot.empty()
    return made


def note_stopped(page: str) -> None:
    """The Stop button of a page: say so on the next run. What the page showed before stays."""
    st.session_state[f"ui_stopped_{page}"] = True


def show_stopped(page: str) -> None:
    """The line about a stopped quiz or plan, shown once. Its place is always drawn, so the old line goes at once on the next try."""
    slot = st.empty()
    if st.session_state.pop(f"ui_stopped_{page}", False):
        slot.caption(f":material/stop_circle: {settings.UI_STOPPED_PAGE_NOTE}")


def listen_placeholder(key: str) -> None:
    """Where the Read aloud button (feature D) will go under an answer: shown disabled, with a tooltip saying it is coming."""
    if settings.UI_COMING_SOON:
        st.button(settings.UI_LISTEN_LABEL, icon=":material/volume_up:", disabled=True, help=settings.UI_LISTEN_HELP, key=key,
                  type="tertiary")


# ---------------------------------------------------------------- page pieces


def remembered(key: str, **default) -> dict:
    """Keep a page's input as the student left it when they visit another page and come back (Streamlit forgets the value of a
    widget that is not drawn). Call before drawing the widget with key=key and **remembered(key, value=...): the saved value is put
    back, and the default is passed only when there is no value yet (passing both makes Streamlit warn). Then call keep(key)."""
    saved = f"_kept_{key}"
    if key not in st.session_state and saved in st.session_state:
        st.session_state[key] = st.session_state[saved]
    return {} if key in st.session_state else default


def keep(key: str) -> None:
    """Save the widget's current value (see remembered)."""
    st.session_state[f"_kept_{key}"] = st.session_state.get(key)


def _topic_picked(prefix: str) -> None:
    """A topic button was clicked: put its topic in the text box (a click on the chosen button again clears both)."""
    label = st.session_state.get(f"{prefix}_topic_pick")
    st.session_state[f"{prefix}_topic_text"] = settings.UI_TOPIC_BUTTONS.get(label, "") if label else ""
    keep(f"{prefix}_topic_pick")
    keep(f"{prefix}_topic_text")


def _topic_typed(prefix: str) -> None:
    """The box was edited: a button stays chosen only while the box still holds its topic."""
    label = st.session_state.get(f"{prefix}_topic_pick")
    if label and settings.UI_TOPIC_BUTTONS.get(label) != st.session_state.get(f"{prefix}_topic_text"):
        st.session_state[f"{prefix}_topic_pick"] = None
    keep(f"{prefix}_topic_pick")
    keep(f"{prefix}_topic_text")


def topic_picker(prefix: str, placeholder: str) -> str:
    """The topic input of the Study plan and Quiz pages: the 8 knowledge-base topics as buttons (one click fills the topic) and a
    smaller box "or type a narrower topic". Returns the topic to use (the box's text; typo handling happens later, as before)."""
    pick, text = f"{prefix}_topic_pick", f"{prefix}_topic_text"
    with st.container(key=f"ui_topics_{prefix}"):
        st.pills(settings.UI_TOPIC_BUTTONS_LABEL, list(settings.UI_TOPIC_BUTTONS), key=pick, on_change=_topic_picked, args=(prefix,),
                 **remembered(pick, default=None))
        st.text_input(settings.UI_TOPIC_TEXT_LABEL, key=text, placeholder=placeholder, on_change=_topic_typed, args=(prefix,),
                      **remembered(text, value=""))
    keep(pick)
    keep(text)
    return (st.session_state.get(text) or "").strip()



def steps(items: Iterable[tuple[str, str]]) -> None:
    """A row of numbered cards that says what a page does (shown before the student has made anything)."""
    cards = "".join(f'<div class="ui-step"><i>{n:02d}</i><b>{escape(title)}</b><span>{escape(text)}</span></div>'
                    for n, (title, text) in enumerate(items, 1))
    st.html(f'<div class="ui-steps">{cards}</div>')


def plan_header(topic: str, chips: Iterable[str]) -> None:
    """The study plan card's header: a "Study plan" eyebrow, the topic as its title and the time budget as quiet chips."""
    title = topic[:1].upper() + topic[1:]
    items = "".join(f"<li>{escape(c)}</li>" for c in chips)
    st.html(f'<div class="ui-plan-head"><p class="ui-eyebrow">{escape(settings.UI_PLAN_EYEBROW)}</p>'
            f'<h3 class="ui-plan-title">{escape(title)}</h3><ul class="ui-chips" aria-label="Plan length">{items}</ul></div>')


def kpis(tiles: Iterable[dict]) -> None:
    """Headline numbers as tiles. Each tile: label, value, note, optional swatch colour (a model's identity colour) and win flag."""
    html = []
    for t in tiles:
        swatch = (f'<span class="ui-kpi-swatch" style="background:{escape(t["swatch"])}" aria-hidden="true"></span>'
                  if t.get("swatch") else "")
        html.append(f'<div class="ui-kpi{" ui-kpi-win" if t.get("win") else ""}"><div class="ui-kpi-label">{escape(t["label"])}</div>'
                    f'<div class="ui-kpi-value">{swatch}{escape(t["value"])}</div><div class="ui-kpi-note">{escape(t["note"])}</div></div>')
    st.html(f'<div class="ui-kpis">{"".join(html)}</div>')


def open_here(name: str) -> None:
    """Open the page at this place: for the chat opened from the Study plan page at an earlier question (2026-12-23). Streamlit scrolls a
    chat to its end while it loads, so the place is held for two seconds, or until the student scrolls. Fixed script text, as below."""
    st.html(f'''<span id="{name}" class="ui-msg-spot"></span><script>(() => {{
  const go = () => document.getElementById("{name}")?.closest("[data-testid=stChatMessage]")?.scrollIntoView({{block: "start"}});
  const timer = setInterval(go, 100);
  const stop = () => clearInterval(timer);
  ["wheel", "touchstart", "mousedown", "keydown"].forEach((kind) => window.addEventListener(kind, stop, {{once: true, passive: true}}));
  setTimeout(stop, 2000);
}})();</script>''', unsafe_allow_javascript=True)


def scroll_here(name: str) -> None:
    """Scroll the page to this place, once. For a question that was CLICKED (author, 2026-12-22): Streamlit follows new messages only when
    the page is already at the bottom, and a study plan's question is clicked far above it. name must be new for every use, so the
    browser runs the script again. The script is fixed text; it never contains anything the student typed."""
    st.html(f'<span id="{name}" class="ui-msg-spot"></span><script>requestAnimationFrame(() => document.getElementById("{name}")'
            f'?.closest("[data-testid=stChatMessage]")?.scrollIntoView({{block: "start"}}));</script>', unsafe_allow_javascript=True)

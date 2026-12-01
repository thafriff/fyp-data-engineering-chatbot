"""
"Topics & sources" page (author, 2026-12-01): a read-only guide to what the chatbot knows, for students and for the author.

Four views: Topics (one card per topic with its keywords, difficulty mix, sources and example questions; a click on an example opens
it in Chat like a starter card), Sources (one card per source with its licence, the part used, a link and attribution), Browse (a
source, then a section, then its text with the label answers use) and Search (section titles and keywords, plain text match).

UI only, and READ-ONLY: the data comes from src/core/catalog.py, which reads data/chunks/chunks.json and config/settings.py. This page
never loads the embedding model or the index and never calls a model or any network service. The chunk text is shown inside the app
only; screenshots of it stay local (docs/screenshots/capture.py PRIVATE).
"""

import sys
from html import escape
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402
from streamlit.errors import StreamlitAPIException  # noqa: E402

from config import settings  # noqa: E402
from src.app import ui  # noqa: E402
from src.app.shared import ask_in_chat, source_label  # noqa: E402
from src.core import catalog  # noqa: E402

VIEW_KEY, SOURCE_KEY, SECTION_KEY, QUERY_KEY = "topics_view", "topics_source", "topics_section", "topics_query"


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text.lower())


def _chips(items, cls: str = "") -> str:
    return f'<ul class="ui-chips {cls}">' + "".join(f"<li>{escape(i)}</li>" for i in items) + "</ul>"


def _difficulty_html(mix: dict) -> str:
    """A thin bar in three shades of gold (beginner, intermediate, advanced) and a legend with the percentages, so the mix never
    depends on colour alone."""
    total = sum(mix.values()) or 1
    shares = {level: round(100 * n / total) for level, n in mix.items()}
    bar = "".join(f'<span class="ui-diff-{level}" style="width:{100 * n / total:.1f}%"></span>' for level, n in mix.items() if n)
    legend = "".join(f'<li><i class="ui-diff-{level}" aria-hidden="true"></i>{escape(settings.TOPICS_DIFFICULTY_LABELS[level])} '
                     f"{shares[level]}%</li>" for level in mix)
    words = ", ".join(f"{shares[level]}% {level}" for level in mix)
    return (f'<div class="ui-diff" role="img" aria-label="Difficulty: {escape(words)}">{bar}</div>'
            f'<ul class="ui-diff-legend">{legend}</ul>')


# ---------------------------------------------------------------- views


def topics_view() -> None:
    """One card per topic, two per row (one on a phone); each example question is a button that opens it in Chat."""
    cards = catalog.topic_cards()
    for start in range(0, len(cards), 2):
        for column, card in zip(st.columns(2), cards[start:start + 2]):
            with column.container(border=True, key=f"ui_tcard_{_slug(card['topic'])}"):
                sources = ", ".join(f"{short} ({n})" for _, short, n in card["sources"][:3])
                more = len(card["sources"]) - 3
                st.html(
                    f'<div class="ui-card-head"><h3 class="ui-card-title">{escape(card["topic"])}</h3>'
                    f'<span class="ui-card-count">{card["parts"]:,} parts</span></div>'
                    f'<p class="ui-card-text">{escape(card["plain"])}</p>'
                    f'<p class="ui-card-label">Top keywords</p>{_chips(card["keywords"], "ui-chips-small")}'
                    f'<p class="ui-card-label">Difficulty</p>{_difficulty_html(card["difficulty"])}'
                    f'<p class="ui-card-label">Mostly from</p><p class="ui-card-text ui-card-small">{escape(sources)}'
                    f'{escape(f" and {more} more") if more > 0 else ""}</p>'
                    f'<p class="ui-card-label">Try asking</p>')
                for i, question in enumerate(card["examples"]):
                    st.button(question, key=f"topics_ask_{_slug(card['topic'])}_{i}", on_click=ask_in_chat, args=(question,),
                              icon=":material/forum:")


def sources_view() -> None:
    """One card per source: what it is, its licence, the part used, a link to the original and the attribution to give."""
    cards = catalog.source_cards()
    for start in range(0, len(cards), 2):
        for column, card in zip(st.columns(2), cards[start:start + 2]):
            with column.container(border=True, key=f"ui_scard_{card['id'].lower()}"):
                st.html(
                    f'<div class="ui-card-head"><h3 class="ui-card-title">{escape(card["short"])}</h3>'
                    f'<span class="ui-card-count">{escape(card["id"])}</span></div>'
                    f'<p class="ui-card-text ui-card-small">{escape(card["name"])}</p>'
                    f'{_chips(card["types"], "ui-chips-small")}'
                    f'<dl class="ui-facts"><dt>Licence</dt><dd>{escape(card["licence"])}</dd>'
                    f'<dt>Part used</dt><dd>{escape(card["part"])}</dd>'
                    f'<dt>Size</dt><dd>{card["parts"]:,} parts in {card["sections"]:,} '
                    f'section{"s" if card["sections"] != 1 else ""}</dd>'
                    f'<dt>Main topics</dt><dd>{escape(", ".join(card["topics"]))}</dd></dl>'
                    f'<p class="ui-card-label">Attribution</p><p class="ui-card-text ui-card-small">{escape(card["attribution"])}</p>'
                    f'<p class="ui-card-link"><a href="{escape(card["url"])}" target="_blank" rel="noopener noreferrer">'
                    f'Open the original<span class="ui-sr"> ({escape(card["short"])}, opens in a new tab)</span></a></p>')


def _reset_section() -> None:
    st.session_state.pop(SECTION_KEY, None)


def browse_view() -> None:
    """A source, then one of its sections, then the section's text, each part labelled as in an answer's sources."""
    st.caption(settings.TOPICS_BROWSE_HELP)
    names = {sid: f"{sid} · {settings.TOPICS_SOURCE_INFO[sid]['short']}" for sid in settings.SOURCES}
    st.session_state.setdefault(SOURCE_KEY, next(iter(settings.SOURCES)))
    sid = st.selectbox("Source", list(names), format_func=names.get, key=SOURCE_KEY, on_change=_reset_section)
    titles = catalog.sections(sid)
    if st.session_state.get(SECTION_KEY) not in titles:
        st.session_state[SECTION_KEY] = titles[0]
    section = st.selectbox(f"Section ({len(titles):,} in this source)", titles, key=SECTION_KEY)
    parts = catalog.section_chunks(sid, section)
    st.caption(f"{len(parts)} part{'s' if len(parts) != 1 else ''} · the label is the one the chatbot's Sources list uses")
    for row in parts:
        with st.container(border=True, key=f"ui_chunk_{row['chunk_id']}"):
            st.markdown(f"**[{row['chunk_id']}]** {source_label(row)}")
            if row["source_type"] == "code":
                st.code(row["text"], language=None, wrap_lines=True)
            else:                             # plain text, so a markdown heading in a part cannot turn into page layout
                st.text(row["text"])
            st.caption(f"{row['topic']} · {settings.TOPICS_DIFFICULTY_LABELS[row['difficulty']]} · keywords: "
                       f"{', '.join(row.get('keywords') or []) or 'none'}")


def _open(sid: str, section: str) -> None:
    """A search result's Open button: show that section in Browse."""
    st.session_state[VIEW_KEY] = "Browse"
    st.session_state[SOURCE_KEY] = sid
    st.session_state[SECTION_KEY] = section


def search_view() -> None:
    """Sections whose title or keywords contain the typed words, each with an Open button that shows it in Browse."""
    query = st.text_input("Search sections and keywords", placeholder=settings.TOPICS_SEARCH_PLACEHOLDER, key=QUERY_KEY,
                          help=settings.TOPICS_SEARCH_HELP)
    if not query.strip():
        st.caption(settings.TOPICS_SEARCH_HELP)
        return
    results = catalog.search(query)
    shown = f"the first {len(results)}" if len(results) == settings.TOPICS_SEARCH_MAX_RESULTS else str(len(results))
    st.caption(f"{shown} matching section{'s' if len(results) != 1 else ''}" if results else
               "No section title or keyword matches. Try a shorter word.")
    for n, hit in enumerate(results):
        with st.container(border=True, key=f"ui_hit_{n}"):
            text, action = st.columns([5, 1.3], vertical_alignment="center")
            keywords = _chips(hit["keywords"], "ui-chips-small") if hit["keywords"] else ""
            text.html(f'<p class="ui-hit-title">{escape(hit["section"])}</p>'
                      f'<p class="ui-card-text ui-card-small">{escape(hit["source_id"])} · '
                      f'{escape(settings.TOPICS_SOURCE_INFO[hit["source_id"]]["short"])} · {escape(hit["topic"])} · '
                      f'{hit["parts"]} part{"s" if hit["parts"] != 1 else ""}</p>{keywords}')
            action.button("Open", key=f"topics_open_{n}", on_click=_open, args=(hit["source_id"], hit["section"]),
                          icon=":material/menu_book:", width="stretch")


VIEWS = {"Topics": topics_view, "Sources": sources_view, "Browse": browse_view, "Search": search_view}


def main() -> None:
    st.set_page_config(page_title=settings.TOPICS_PAGE_TITLE, page_icon=ui.PAGE_ICON)
    ui.apply_theme()
    ui.sidebar_nav(settings.TOPICS_PAGE_TITLE)
    ui.page_header(settings.TOPICS_PAGE_EYEBROW, settings.TOPICS_PAGE_TITLE, settings.TOPICS_PAGE_SUBTITLE)
    rows = catalog.chunks()
    ui.kpis([{"label": "Parts of text", "value": f"{len(rows):,}", "note": "what answers are built from"},
             {"label": "Sources", "value": str(len(settings.SOURCES)), "note": "open textbooks, notes and a wiki"},
             {"label": "Topics", "value": str(len(settings.TOPICS)), "note": "plus \"Other\" for general material"}])
    st.session_state.setdefault(VIEW_KEY, settings.TOPICS_PAGE_VIEWS[0])
    with st.container(key="ui_topics_views"):
        view = st.segmented_control("Show", settings.TOPICS_PAGE_VIEWS, key=VIEW_KEY, label_visibility="collapsed")
    VIEWS.get(view or settings.TOPICS_PAGE_VIEWS[0])()
    with st.container(key="ui_not_covered"):
        st.html(f'<p class="ui-card-label">{escape(settings.TOPICS_NOT_COVERED_TITLE)}</p>'
                f'<p class="ui-card-text">{escape(settings.TOPICS_NOT_COVERED)}</p>')
    if st.session_state.get("pending_question"):       # an example question was clicked: answer it in the chat
        try:
            st.switch_page("app.py")
        except StreamlitAPIException:                    # the page runs without the app's entry point (tests)
            pass


if __name__ == "__main__":       # Streamlit runs a page as __main__
    main()

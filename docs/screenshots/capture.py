"""
Screenshots of every page of the running Streamlit app, for the report's before/after record of the frontend redesign (2026-11-28).

It drives the app that is already running (default http://localhost:8501) in the installed Microsoft Edge through Playwright. Playwright is
NOT a project dependency: run this from a separate tools environment, e.g.

    py -3 -m venv <tools-venv> && <tools-venv>\\Scripts\\python -m pip install playwright==1.49.1
    <tools-venv>\\Scripts\\python docs\\screenshots\\capture.py --out docs\\screenshots\\before

Populated states use the OFFLINE model (qwen3.5:2b through Ollama), picked in the chat sidebar, so no paid API is called. The model's
answers differ from run to run. Source expanders are left closed. One browser tab is used throughout and pages are opened from the
sidebar, so the Streamlit session (and the picked model) is kept between pages.

KEPT OUT OF GIT (author's decision, 2026-11-30): a screenshot that shows an answer, a quiz, a plan or other course text can copy the
licensed course materials word for word (the committed what-is-OLAP answers did, in runs of 44-58 characters). Those shots (PRIVATE
below) are written to docs/screenshots/local/<before|after>/, which is Git-ignored; only UI shots without answer text are committed.
"""

import argparse
import re
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

LOCAL_OPTION = "Local (Ollama) · qwen3.5:2b"
DESKTOP = {"width": 1440, "height": 900}
MOBILE = {"width": 390, "height": 844}
SLOW = 420_000          # ms: the offline model can take a few minutes for a quiz or a plan on a 4 GB GPU
# Shots that show answer, quiz, plan or course text: saved under docs/screenshots/local/ (Git-ignored), never committed.
PRIVATE = {"02_chat_answer", "03_chat_quiz", "05_study_plan_result", "07_quiz_result", "07b_quiz_marked", "12_light_chat",
           "15_light_study_plan", "17_light_quiz", "21_chat_upload_answer", "25_topics_browse"}
# The file attached in the chat box for the upload shots (feature C): the CC0 notes of the upload test set, attached as iceberg_notes.md.
NOTES = Path(__file__).resolve().parents[2] / "evaluation" / "fixtures" / "upload_sample_iceberg_notes.md"


def wait_idle(page: Page, quiet_seconds: float = 1.5, timeout: float = 420) -> None:
    """Wait until Streamlit has stopped running the script (no status widget) for quiet_seconds."""
    start, quiet_since = time.time(), None
    while time.time() - start < timeout:
        running = page.locator('[data-testid="stStatusWidget"]').count() > 0
        if running:
            quiet_since = None
        elif quiet_since is None:
            quiet_since = time.time()
        elif time.time() - quiet_since >= quiet_seconds:
            return
        time.sleep(0.25)
    raise TimeoutError("the app did not finish running")


def full_height(page: Page) -> int:
    """The height of the scrolling main area, so a screenshot can show the whole page (Streamlit scrolls inside stMain)."""
    return page.evaluate("""() => Math.max(...['[data-testid="stMain"]', '[data-testid="stAppViewContainer"]',
        '[data-testid="stMainBlockContainer"]'].map(s => document.querySelector(s)).filter(Boolean)
        .map(e => e.scrollHeight), document.documentElement.scrollHeight)""")


def shot(page: Page, out: Path, name: str, full: bool = False) -> None:
    """Save one screenshot; full=True grows the viewport to the page's height first, then restores it. A PRIVATE shot goes to the
    Git-ignored docs/screenshots/local/<name of out>/ instead of out."""
    if name in PRIVATE:
        out = out.parent / "local" / out.name
    out.mkdir(parents=True, exist_ok=True)
    size = page.viewport_size
    if full:
        page.set_viewport_size({"width": size["width"], "height": max(size["height"], full_height(page) + 320)})
        page.evaluate("""() => ['[data-testid="stMain"]', '[data-testid="stAppViewContainer"]']
            .map(s => document.querySelector(s)).filter(Boolean).forEach(e => e.scrollTo(0, 0))""")
        time.sleep(1.0)
    page.screenshot(path=str(out / f"{name}.png"))
    print("saved", out / f"{name}.png")
    if full:
        page.set_viewport_size(size)
        time.sleep(0.5)


def open_page(page: Page, names: tuple[str, ...]) -> None:
    """Open a page from the sidebar navigation by its link text (the first name that exists), keeping the session."""
    sidebar = page.locator('[data-testid="stSidebar"]')
    for name in names:
        link = sidebar.get_by_role("link", name=re.compile(re.escape(name) + "$"))   # an icon's ligature text may come first
        if link.count():
            link.first.click()
            time.sleep(1.0)
            wait_idle(page)
            return
    raise LookupError(f"no sidebar link named any of {names}")


def pick_local_model(page: Page) -> None:
    """Choose the offline model in the chat sidebar's Answer model selectbox."""
    page.locator('[data-testid="stSidebar"] [data-testid="stSelectbox"]').first.click()
    page.get_by_role("option", name=LOCAL_OPTION).click()
    wait_idle(page)


def ask(page: Page, text: str, done_text: str) -> None:
    """Type a chat message, send it and wait until done_text appears and the app is idle."""
    box = page.get_by_test_id("stChatInputTextArea")
    box.fill(text)
    box.press("Enter")
    page.get_by_text(done_text, exact=False).last.wait_for(timeout=SLOW)
    wait_idle(page)


def attach(page: Page) -> None:
    """Attach the notes with the chat box's paperclip (st.chat_input's file input) and wait for its chip; the mouse is moved away,
    so the warning shows because a file is waiting, not because the paperclip is hovered."""
    page.get_by_test_id("stChatInputFileUploadButton").locator("input[type=file]").set_input_files(
        {"name": "iceberg_notes.md", "mimeType": "text/markdown", "buffer": NOTES.read_bytes()})
    page.get_by_test_id("stFileChip").first.wait_for(timeout=30_000)
    page.mouse.move(5, 5)
    time.sleep(1.0)


def send_attached(page: Page) -> None:
    """Send the attached file with no question and wait until it is indexed."""
    page.get_by_test_id("stChatInputSubmitButton").click()
    page.get_by_text("parts indexed", exact=False).first.wait_for(timeout=120_000)
    wait_idle(page)
    page.mouse.move(5, 5)
    time.sleep(0.5)


def new_chat(page: Page) -> None:
    page.get_by_role("button", name="New chat").click()
    wait_idle(page)


def topics_view(page: Page, name: str) -> None:
    """Switch the Topics & sources page to one of its views (the segmented control at the top)."""
    page.locator(".st-key-ui_topics_views").get_by_role("radio", name=name, exact=True).click()     # st.segmented_control
    time.sleep(0.8)
    wait_idle(page)


def topics_page(page: Page, out: Path) -> None:
    """The Topics & sources page: Topics, Sources and a search (UI only: titles, keywords, licences), then a section opened from the
    search in Browse, which shows course text and is therefore PRIVATE (local only)."""
    open_page(page, ("Topics & sources",))
    shot(page, out, "22_topics", full=True)
    topics_view(page, "Sources")
    shot(page, out, "23_topics_sources", full=True)
    topics_view(page, "Search")
    page.get_by_label("Search sections and keywords", exact=True).fill("star schema")
    page.keyboard.press("Enter")
    time.sleep(0.8)
    wait_idle(page)
    shot(page, out, "24_topics_search", full=True)
    page.get_by_role("button", name="Open").first.click()
    time.sleep(0.8)
    wait_idle(page)
    shot(page, out, "25_topics_browse", full=True)
    topics_view(page, "Topics")


def light_empty_pages(browser, args, want) -> None:
    """Light mode before anything is asked (no answer text, so these can be committed): the chat, Study plan and Quiz pages."""
    context = browser.new_context(viewport=DESKTOP, color_scheme="dark", device_scale_factor=1.5)
    page = context.new_page()
    page.goto(args.url)
    page.get_by_test_id("stChatInput").wait_for(timeout=180_000)
    wait_idle(page)
    page.locator('[data-testid="stSidebar"]').get_by_text("Dark mode", exact=True).click()
    time.sleep(1.0)
    wait_idle(page)
    if want("chat"):
        shot(page, args.out, "11_light_chat_empty")
    if want("attach"):
        attach(page)
        send_attached(page)
        shot(page, args.out, "13_light_chat_attached")
    if want("topics"):
        open_page(page, ("Topics & sources",))
        shot(page, args.out, "26_light_topics", full=True)
    for step, names, name in (("plan", ("Study plan",), "14_light_study_plan_empty"), ("quiz", ("Quiz",), "16_light_quiz_empty")):
        if want(step):
            open_page(page, names)
            shot(page, args.out, name)
    context.close()


def answer_quiz(page: Page) -> None:
    """Answer the quiz on the page: the first option of every multiple-choice question, a short text for the short answer, then
    Check answers. The marks are whatever the model's key says; the point is the marked card's look."""
    for radio in page.locator('[data-testid="stRadio"]').all():
        radio.locator('[role="radiogroup"] label').first.click()
        time.sleep(0.3)
    boxes = page.get_by_placeholder("Write your answer, then compare it with the model answer.")
    if boxes.count():
        boxes.first.fill("It keeps the facts in one table and the descriptions in smaller tables around it.")
    page.get_by_role("button", name="Check answers").click()
    page.get_by_text("Multiple choice:", exact=False).first.wait_for(timeout=60_000)
    wait_idle(page)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--url", default="http://localhost:8501")
    parser.add_argument("--only", nargs="*", help="capture only these steps (names below)")
    parser.add_argument("--answer-quiz", action="store_true", help="also answer the Quiz page's quiz and capture the marked card")
    parser.add_argument("--light", action="store_true", help="also capture the pages in light mode (empty, then with content)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    wanted = set(args.only or [])

    def want(step: str) -> bool:
        return not wanted or step in wanted

    with sync_playwright() as p:
        # Edge's new headless mode, passed as an argument: Playwright's default headless switch closed Edge at once on this laptop.
        browser = p.chromium.launch(channel="msedge", headless=False, args=["--headless=new"])
        context = browser.new_context(viewport=DESKTOP, color_scheme="dark", device_scale_factor=1.5)
        page = context.new_page()
        page.goto(args.url)
        page.get_by_test_id("stChatInput").wait_for(timeout=180_000)
        wait_idle(page)
        if want("chat"):
            shot(page, args.out, "01_chat_empty")
        if want("attach"):                 # feature C: a file waiting in the chat box (the warning shows), then sent
            attach(page)
            shot(page, args.out, "19_chat_attach_warning")
            send_attached(page)
            shot(page, args.out, "20_chat_attached")
        if args.light:
            light_empty_pages(browser, args, want)
        pick_local_model(page)
        if want("attach"):                 # a question about the attached file; its answer is course-like text: local only
            ask(page, "What is Apache Iceberg?", "Generated by qwen3.5:2b")
            shot(page, args.out, "21_chat_upload_answer", full=True)
            new_chat(page)
        if want("chat"):
            ask(page, "what is OLAP?", "Generated by qwen3.5:2b")
            shot(page, args.out, "02_chat_answer", full=True)
        if want("chatquiz"):
            ask(page, "quiz me on star schema", "Check answers")
            shot(page, args.out, "03_chat_quiz", full=True)
        if want("plan"):
            open_page(page, ("Study plan",))
            shot(page, args.out, "04_study_plan_empty")
            page.get_by_label("Topic").fill("data warehousing")
            page.get_by_role("button", name="Make a plan").click()
            page.get_by_text("Session 1", exact=False).first.wait_for(timeout=SLOW)
            wait_idle(page)
            shot(page, args.out, "05_study_plan_result", full=True)
        if want("quiz"):
            open_page(page, ("Quiz",))
            shot(page, args.out, "06_quiz_empty")
            page.get_by_label("Topic").fill("star schema")
            page.get_by_role("button", name="Make a quiz").click()
            page.get_by_role("button", name="Check answers").wait_for(timeout=SLOW)
            wait_idle(page)
            shot(page, args.out, "07_quiz_result", full=True)
            if args.answer_quiz:
                answer_quiz(page)
                shot(page, args.out, "07b_quiz_marked", full=True)
        if want("comparison"):
            open_page(page, ("Model comparison",))
            page.get_by_text("Winner under the decision rule", exact=False).wait_for(timeout=60_000)
            time.sleep(2.0)                      # the Altair charts draw after the page settles
            shot(page, args.out, "08_model_comparison", full=True)
        if want("topics"):                 # the read-only Topics & sources page (2026-12-01)
            topics_page(page, args.out)
        if args.light:
            # The sidebar's Dark mode switch off, then the same pages again: the session keeps the chat, the plan and the quiz.
            page.locator('[data-testid="stSidebar"]').get_by_text("Dark mode", exact=True).click()
            time.sleep(1.0)
            wait_idle(page)
            for step, names, name in (("comparison", ("Model comparison",), "18_light_model_comparison"),
                                      ("quiz", ("Quiz",), "17_light_quiz"), ("plan", ("Study plan",), "15_light_study_plan"),
                                      ("chat", ("Chat",), "12_light_chat")):
                if want(step):
                    open_page(page, names)
                    time.sleep(2.0 if step == "comparison" else 0.5)
                    shot(page, args.out, name, full=True)
        context.close()

        if want("mobile"):
            mobile = browser.new_context(viewport=MOBILE, color_scheme="dark", device_scale_factor=2, is_mobile=True, has_touch=True)
            page = mobile.new_page()
            page.goto(args.url)
            page.get_by_test_id("stChatInput").wait_for(timeout=180_000)
            wait_idle(page)
            shot(page, args.out, "09_chat_mobile")
            if want("attach"):
                attach(page)
                shot(page, args.out, "10_chat_mobile_attach")
            if want("topics"):
                page.goto(args.url.rstrip("/") + "/Topics_and_sources")
                page.locator(".st-key-ui_topics_views").wait_for(timeout=180_000)
                wait_idle(page)
                shot(page, args.out, "27_topics_mobile")
            mobile.close()
        browser.close()


if __name__ == "__main__":
    main()

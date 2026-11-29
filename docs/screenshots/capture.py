"""
Screenshots of every page of the running Streamlit app, for the report's before/after record of the frontend redesign (2026-11-28).

It drives the app that is already running (default http://localhost:8501) in the installed Microsoft Edge through Playwright. Playwright is
NOT a project dependency: run this from a separate tools environment, e.g.

    py -3 -m venv <tools-venv> && <tools-venv>\\Scripts\\python -m pip install playwright==1.49.1
    <tools-venv>\\Scripts\\python docs\\screenshots\\capture.py --out docs\\screenshots\\before

Populated states use the OFFLINE model (qwen3.5:2b through Ollama), picked in the chat sidebar, so no paid API is called. The model's
answers differ from run to run. Source expanders are left closed, so no course excerpt text appears in an image. One browser tab is used
throughout and pages are opened from the sidebar, so the Streamlit session (and the picked model) is kept between pages.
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
    """Save one screenshot; full=True grows the viewport to the page's height first, then restores it."""
    size = page.viewport_size
    if full:
        page.set_viewport_size({"width": size["width"], "height": max(size["height"], full_height(page) + 320)})
        page.evaluate("""() => ['[data-testid="stMain"]', '[data-testid="stAppViewContainer"]']
            .map(s => document.querySelector(s)).filter(Boolean).forEach(e => e.scrollTo(0, 0))""")
        time.sleep(1.0)
    page.screenshot(path=str(out / f"{name}.png"))
    print("saved", name)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--url", default="http://localhost:8501")
    parser.add_argument("--only", nargs="*", help="capture only these steps (names below)")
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
        pick_local_model(page)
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
        if want("comparison"):
            open_page(page, ("Model comparison",))
            page.get_by_text("Winner under the decision rule", exact=False).wait_for(timeout=60_000)
            time.sleep(2.0)                      # the Altair charts draw after the page settles
            shot(page, args.out, "08_model_comparison", full=True)
        context.close()

        if want("mobile"):
            mobile = browser.new_context(viewport=MOBILE, color_scheme="dark", device_scale_factor=2, is_mobile=True, has_touch=True)
            page = mobile.new_page()
            page.goto(args.url)
            page.get_by_test_id("stChatInput").wait_for(timeout=180_000)
            wait_idle(page)
            shot(page, args.out, "09_chat_mobile")
            mobile.close()
        browser.close()


if __name__ == "__main__":
    main()

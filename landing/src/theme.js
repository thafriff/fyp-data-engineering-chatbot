// Light / dark mode of the landing page. The page starts dark, like the app; the header button switches it (style.css has the colours).
// The two canvases cannot read CSS colours by themselves, so pipeline.js and plates3d.js ask here and redraw on a change.

const root = document.documentElement;
const listeners = [];

export const isLight = () => root.dataset.theme === "light";
export const onTheme = (fn) => listeners.push(fn);

export function initTheme(button) {
  button.addEventListener("click", () => {
    if (isLight()) delete root.dataset.theme;
    else root.dataset.theme = "light";
    button.setAttribute("aria-label", isLight() ? "Switch to dark mode" : "Switch to light mode");
    listeners.forEach((fn) => fn());
  });
}

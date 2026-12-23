// DECA landing page: wires the sections together. The feature pipeline (pipeline.js) and the 3D logo (plates3d.js) have their own files;
// everything else (header, numbers, topics, model bars, example chat, feature drawer) is set up here from data.js.

import { APP_URL, STATS, TOPICS, MODELS, SOURCES } from "./data.js";
import { initPipeline } from "./pipeline.js";
import { initIntro, initHow } from "./plates3d.js";
import { panelHTML, fitPanel } from "./panels.js";
import { initTheme, isLight } from "./theme.js";

const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const $ = (id) => document.getElementById(id);

initTheme($("themeSwitch"));

// every "Open DECA" button goes to the chatbot
document.querySelectorAll("[data-app]").forEach((a) => { a.href = APP_URL; a.dataset.go = "chat"; });

// Inside the chatbot (the Streamlit app shows this page first, in a frame): a link to the app presses the app's own hidden
// button for that page instead (src/app/landing.py), so the browser stays in the same app session. Each page has a second button
// for light mode, so the app opens in the design chosen here.
if (window.DECA_EMBED)
  document.addEventListener("click", (e) => {
    const a = e.target.closest("a[data-go]");
    if (!a) return;
    const button = window.parent.document.querySelector(`.st-key-landing_go_${a.dataset.go}${isLight() ? "_light" : ""} button`);
    if (!button) return;
    e.preventDefault();
    button.click();
  });

// header: compact with a glass background once the page has scrolled
const top = $("top");
const onScroll = () => top.classList.toggle("scrolled", window.scrollY > 24);
window.addEventListener("scroll", onScroll, { passive: true });
onScroll();

// in-page links glide instead of jumping
document.querySelectorAll('a[href^="#"]').forEach((a) =>
  a.addEventListener("click", (e) => {
    const target = document.querySelector(a.getAttribute("href"));
    if (!target) return;
    e.preventDefault();
    target.scrollIntoView({ behavior: reduced ? "auto" : "smooth" });
  }),
);

// run `fn` once, the first time `el` comes into view
function onceVisible(el, fn, threshold = 0.3) {
  const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) { io.disconnect(); fn(); } }, { threshold });
  io.observe(el);
}

// ---------------------------------------------------------------- section reveal
document.querySelectorAll(".reveal").forEach((el) => onceVisible(el, () => el.classList.add("in"), 0.12));

// ---------------------------------------------------------------- numbers that count up
const stats = $("stats");
stats.innerHTML = STATS.map((s) => `<li><b data-to="${s.value}">${reduced ? s.value.toLocaleString("en-US") : 0}</b><span>${s.label}</span></li>`).join("");
if (!reduced)
  onceVisible(stats, () => {
    const els = [...stats.querySelectorAll("b")];
    const t0 = performance.now(), dur = 1600;
    const tick = (now) => {
      const k = Math.min(1, (now - t0) / dur), e = 1 - Math.pow(1 - k, 4);
      els.forEach((b) => (b.textContent = Math.round(Number(b.dataset.to) * e).toLocaleString("en-US")));
      if (k < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  });

// ---------------------------------------------------------------- topics
$("topicList").innerHTML = TOPICS.map((t, i) => `
  <li class="topic" tabindex="0">
    <span class="topic-n">${String(i + 1).padStart(2, "0")}</span>
    <div><h3>${t.name}</h3><p>${t.text}</p><span class="ask">Try: “${t.ask}”</span></div>
    <span class="topic-count">${t.n} passages</span>
  </li>`).join("");

// ---------------------------------------------------------------- model comparison bars (the axis starts at 0.80, stated on the page)
const LO = 0.8, HI = 1.0, pct = (v) => (((v - LO) / (HI - LO)) * 100).toFixed(2);
const bars = $("bars");
bars.innerHTML = MODELS.map((m) => `
  <div class="bar${m.selected ? " sel" : ""}" role="listitem"
       aria-label="${m.name}: ${m.score.toFixed(3)}, 95% interval ${m.lo.toFixed(3)} to ${m.hi.toFixed(3)}${m.selected ? ", selected" : ""}">
    <span class="bar-name">${m.name}${m.selected ? "<small>DECA uses this</small>" : ""}</span>
    <span class="bar-track" aria-hidden="true">
      <span class="bar-fill" data-w="${pct(m.score) / 100}"></span>
      <span class="bar-ci" style="left:${pct(m.lo)}%;width:${(pct(m.hi) - pct(m.lo)).toFixed(2)}%"></span>
    </span>
    <span class="bar-val" aria-hidden="true">${m.score.toFixed(3)}</span>
  </div>`).join("") + `<div class="bar bar-axis" aria-hidden="true"><span></span><span class="axis">${[0.8, 0.85, 0.9, 0.95, 1].map((v) => `<i style="left:${pct(v)}%">${v.toFixed(2)}</i>`).join("")}</span><span></span></div>`;
const fillBars = () => {
  bars.classList.add("in");
  bars.querySelectorAll(".bar-fill").forEach((f, i) => {
    f.style.transitionDelay = `${i * 90}ms`;
    f.style.transform = `scaleX(${f.dataset.w})`;
  });
};
reduced ? fillBars() : onceVisible(bars, fillBars);

// ---------------------------------------------------------------- footer sources
$("sourceList").innerHTML = SOURCES.map(([name, licence]) => `<li>${name}<span>${licence}</span></li>`).join("");

// ---------------------------------------------------------------- example chat: the question and answer type themselves in
const Q = "what is a data lake?";
const A = [
  "A data lake is a storage place that keeps raw data in its original form, structured or not, until it is needed ", "[1]",
  ". Unlike a data warehouse, the data does not have to fit a fixed schema before it is loaded ", "[2]", ".",
];
function demo() {
  const q = $("demoQ"), a = $("demoA"), cites = $("demoCites");
  if (reduced) {
    q.textContent = Q;
    a.innerHTML = A.map((p) => (p.startsWith("[") ? `<span class="c">${p}</span>` : p)).join("");
    cites.classList.add("on");
    return;
  }
  const caret = '<span class="caret"></span>';
  let i = 0;
  const typeQ = () => {
    q.innerHTML = Q.slice(0, ++i) + caret;
    if (i < Q.length) setTimeout(typeQ, 45 + Math.random() * 40);
    else { q.textContent = Q; setTimeout(typeA, 650); }
  };
  let part = 0, ch = 0, html = "";
  const typeA = () => {
    const p = A[part];
    if (p.startsWith("[")) { html += `<span class="c">${p}</span>`; part++; ch = 0; }
    else { ch++; if (ch >= p.length) { html += p; part++; ch = 0; } }
    const partial = part < A.length && !A[part].startsWith("[") ? A[part].slice(0, ch) : "";
    a.innerHTML = html + partial + (part < A.length ? caret : "");
    if (part < A.length) setTimeout(typeA, 14);
    else setTimeout(() => cites.classList.add("on"), 300);
  };
  typeQ();
}
onceVisible($("chatCard"), demo, 0.5);

// ---------------------------------------------------------------- feature drawer
const drawer = $("drawer"), scrim = $("scrim"), plate = $("dPlate");
let opener = null, closeTimer = 0;

function openDrawer(f, from) {
  clearTimeout(closeTimer);
  opener = document.activeElement && document.activeElement !== document.body ? document.activeElement : from;
  $("dLabel").textContent = f.kicker;
  $("dTitle").textContent = f.name;
  $("dDesc").textContent = f.desc;
  $("dHow").innerHTML = f.how.map((h) => `<li>${h}</li>`).join("");
  $("dLink").href = APP_URL + f.path;
  $("dLink").dataset.go = f.key;
  plate.innerHTML = `<div class="panel">${panelHTML(f)}</div>`;
  fitPanel(plate.firstElementChild, plate.firstElementChild.clientWidth);
  scrim.hidden = false;
  drawer.setAttribute("aria-hidden", "false");
  drawer.inert = false;
  document.body.style.overflow = "hidden";
  requestAnimationFrame(() => {
    scrim.classList.add("on");
    drawer.classList.add("on");
    $("dClose").focus({ preventScroll: true });
  });
}

function closeDrawer() {
  if (!drawer.classList.contains("on")) return;
  scrim.classList.remove("on");
  drawer.classList.remove("on");
  drawer.setAttribute("aria-hidden", "true");
  drawer.inert = true;
  document.body.style.overflow = "";
  closeTimer = setTimeout(() => (scrim.hidden = true), reduced ? 0 : 600);
  opener?.focus?.({ preventScroll: true });
}

drawer.inert = true;
$("dClose").addEventListener("click", closeDrawer);
scrim.addEventListener("click", closeDrawer);
window.addEventListener("keydown", (e) => {
  if (!drawer.classList.contains("on")) return;
  if (e.key === "Escape") closeDrawer();
  if (e.key === "Tab") {                                  // keep keyboard focus inside the drawer while it is open
    const f = [...drawer.querySelectorAll("button, a[href]")];
    const first = f[0], last = f[f.length - 1];
    if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
  }
});

// the mock screen in the drawer tilts a little towards the pointer
if (!reduced)
  plate.addEventListener("pointermove", (e) => {
    const r = plate.getBoundingClientRect();
    const x = (e.clientX - r.left) / r.width - 0.5, y = (e.clientY - r.top) / r.height - 0.5;
    const p = plate.firstElementChild;
    if (p) p.style.transform = `rotateY(${(x * 10).toFixed(2)}deg) rotateX(${(-y * 10).toFixed(2)}deg)`;
  });

// ---------------------------------------------------------------- the moving parts
initPipeline({ onOpen: openDrawer, reduced });
initIntro({ reduced });
initHow({ reduced });

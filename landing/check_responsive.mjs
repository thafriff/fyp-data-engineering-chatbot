// Responsive check for the landing page: opens it in headless Edge/Chrome at many window sizes and measures, per section, whether
// text sits under the header, leaves the screen, overlaps its neighbours or is cut off. No packages needed (Node 22+ has WebSocket).
//
//   node landing/check_responsive.mjs [url] [--shots <folder>] [--only 1536x690,390x844] [--light]
//
// Default url: the packed page the app shows (src/app/landing.html). Exit code 1 when any size has a problem.

import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { availableParallelism, tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const option = (name) => { const i = args.indexOf(name); return i < 0 ? null : args.splice(i, 2)[1]; };
const light = args.includes("--light") && args.splice(args.indexOf("--light"), 1).length > 0;      // check the light design
const shots = option("--shots"), only = option("--only")?.split(",");
const url = args[0] || pathToFileURL(path.join(HERE, "..", "src", "app", "landing.html")).href;

// CSS pixels, browser bars already taken off where it matters. A 1920x1080 laptop at 125% scaling is 1536x690 inside Chrome.
const SIZES = [
  [320, 568], [360, 640], [375, 667], [390, 844], [430, 932],                       // phones, upright
  [568, 320], [667, 375], [844, 390], [932, 430],                                   // phones, sideways
  [600, 960], [768, 1024], [820, 1180], [1024, 1366],                               // tablets, upright
  [1024, 768], [1180, 820], [1366, 1024],                                           // tablets, sideways
  [700, 600], [861, 700], [960, 540], [1000, 900], [1200, 1600],                    // resized windows
  [1097, 500], [1280, 560], [1280, 600], [1280, 720], [1366, 625], [1440, 760], [1536, 690], [1536, 730],   // laptops
  [1707, 790], [1920, 945], [1920, 1080], [2560, 1300], [3440, 1300], [3840, 2000], // monitors
].filter(([w, h]) => !only || only.includes(`${w}x${h}`));

const BROWSERS = [
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "/usr/bin/google-chrome", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
];
const exe = BROWSERS.find(existsSync);
if (!exe) { console.error("No Edge or Chrome found"); process.exit(2); }

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---------------------------------------------------------------- runs inside the page
const PAGE = `(() => {
  const vis = (el) => { if (!el) return false; const s = getComputedStyle(el), r = el.getBoundingClientRect(); return s.display !== "none" && s.visibility !== "hidden" && r.width > 1 && r.height > 1; };
  const box = (el) => el.getBoundingClientRect();
  const hit = (a, b, m = 0) => a.left < b.right - m && b.left < a.right - m && a.top < b.bottom - m && b.top < a.bottom - m;
  const kids = (el) => { const rs = [...el.children].filter(vis).map(box); return { left: Math.min(...rs.map(r => r.left)), right: Math.max(...rs.map(r => r.right)), top: Math.min(...rs.map(r => r.top)), bottom: Math.max(...rs.map(r => r.bottom)) }; };
  const q = (s) => document.querySelector(s);
  const W = innerWidth, H = innerHeight, f = Math.round;
  const head = () => box(q(".top")).bottom;
  const inside = (name, r, out, top = head()) => {
    if (r.top < top - 1) out.push(name + " goes " + f(top - r.top) + "px under the header");
    if (r.bottom > H + 1) out.push(name + " ends " + f(r.bottom - H) + "px below the screen");
    if (r.left < -1 || r.right > W + 1) out.push(name + " leaves the screen sideways");
  };
  window.__check = {
    header() {
      const out = [], parts = [q(".brand"), q(".nav"), q(".theme"), q(".top > .btn")].filter(vis).map(box);
      parts.forEach((r, i) => { if (r.right > W + 1) out.push("header too wide"); if (i && hit(parts[i - 1], r)) out.push("header items overlap"); });
      return out;
    },
    intro() {
      const out = [], copy = q(".intro-copy"), r = kids(copy), cue = q(".scroll-cue");
      inside("intro text", r, out);
      if (vis(cue)) for (const c of copy.querySelectorAll(".lead, .actions > *")) if (hit(box(c), box(cue))) { out.push("intro text overlaps SCROLL"); break; }
      const n = [...document.querySelectorAll(".display .line")].map((l) => f(box(l).height / parseFloat(getComputedStyle(l).fontSize)));
      if (n.some((v) => v > 1)) out.push("heading lines wrap (" + n.join("+") + " rows)");
      return out;
    },
    features() {
      const out = [], copy = q(".copy"), r = kids(copy), mark = q(".caption"), item = q(".item.active .panel");
      inside("feature text", r, out);
      if (hit(r, kids(q(".pager")))) out.push("feature text overlaps the dots");
      if (box(mark).top < head() - 1) out.push("caption under the header by " + f(head() - box(mark).top) + "px");
      if (item) {
        const p = box(item), cover = Math.min(p.right, r.right) - Math.max(p.left, r.left), down = Math.min(p.bottom, r.bottom) - Math.max(p.top, r.top);
        if (cover > 4 && down > 4) out.push("feature panel overlaps the text by " + f(cover) + "x" + f(down));
        if (p.bottom > H + 1) out.push("feature panel ends below the screen");
      }
      const t = box(q("#fTitle")); if (t.right > W + 1) out.push("feature title too wide");
      return out;
    },
    how() {
      const out = [], pinned = getComputedStyle(q(".how .stage")).position === "sticky";
      if (pinned) inside("how-it-answers text", kids(q(".how-copy")), out);
      const h = q("#howTitle"), rows = f(box(h).height / parseFloat(getComputedStyle(h).lineHeight));
      if (W > 860 && rows > 2) out.push("how-it-answers heading has " + rows + " rows");
      return out;
    },
    drawer() {
      const out = [], d = q("#drawer");
      {
        const wide = [...d.querySelectorAll("*")].filter((e) => !e.closest(".panel-body") && box(e).right > box(d).right + 1).map((e) => e.className || e.id || e.tagName);
        if (wide.length) out.push("drawer content too wide (" + wide.slice(0, 3).join(", ") + ")");
      }
      const words = document.createRange(); words.selectNodeContents(q("#dTitle"));
      if (hit(words.getBoundingClientRect(), box(q("#dClose")))) out.push("drawer title under the close button");
      const plate = box(q("#dPlate")), mock = box(q("#dPlate .panel-body"));
      if (mock.left < plate.left - 1 || mock.right > plate.right + 1 || mock.top < plate.top - 1 || mock.bottom > plate.bottom + 1) out.push("drawer picture does not fit its frame");
      return out;
    },
    // every piece of text on the page: inside the screen's width and not cut off by its own box
    text() {
      const out = new Set();
      for (const el of document.querySelectorAll("main *, footer *")) {
        if (!el.childNodes.length || ![...el.childNodes].some((n) => n.nodeType === 3 && n.data.trim())) continue;
        if (el.closest(".items, .caption, .wordmark, .layer-tags, .scroll-cue, .mask, [aria-hidden=true]") || !vis(el)) continue;
        const range = document.createRange(); range.selectNodeContents(el); const r = range.getBoundingClientRect();
        const name = (el.className && typeof el.className === "string" ? "." + el.className.split(" ")[0] : el.tagName) + " '" + el.textContent.trim().slice(0, 24) + "'";
        if (r.right > W + 1 || r.left < -1) out.add(name + " leaves the screen sideways");
        const s = getComputedStyle(el);
        if (s.overflowY === "hidden" && el.scrollHeight > el.clientHeight + 2 && s.opacity !== "0") out.add(name + " is cut off");
      }
      return [...out];
    },
  };
  return true;
})()`;

// ---------------------------------------------------------------- browser
// One headless browser, one tab per worker. The 3D logo is switched off unless screenshots are wanted: the text layout is the same without it.
async function openBrowser() {
  const profile = mkdtempSync(path.join(tmpdir(), "deca-check-"));
  const browser = spawn(exe, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run",
    "--hide-scrollbars", "--disable-background-timer-throttling", "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows", shots ? "--enable-unsafe-swiftshader" : "--disable-3d-apis", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
  const wsUrl = await new Promise((ok, bad) => {
    let text = "";
    browser.stderr.on("data", (d) => { text += d; const m = text.match(/ws:\/\/\S+/); if (m) ok(m[0]); });
    setTimeout(() => bad(new Error("browser did not start")), 20000).unref();
  });
  const port = new URL(wsUrl).port;
  const close = async () => {
    tabs[0]?.send("Browser.close");
    await Promise.race([new Promise((r) => browser.once("exit", r)), sleep(3000)]);
    try { rmSync(profile, { recursive: true, force: true, maxRetries: 3, retryDelay: 200 }); } catch { /* a file may still be held */ }
  };
  const tabs = [];
  return { close, tab: async () => { const t = await openTab(port); tabs.push(t); return t; } };
}

async function openTab(port) {
  const target = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" })).json();
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((r) => (ws.onopen = r));
  let id = 0;
  const waiting = new Map();
  ws.onmessage = (e) => { const m = JSON.parse(e.data); if (m.id) { waiting.get(m.id)?.(m); waiting.delete(m.id); } };
  const send = (method, params = {}) => new Promise((r) => { waiting.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
  const run = async (expression) => {
    const m = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (m.result.exceptionDetails) throw new Error(m.result.exceptionDetails.exception?.description || "page error");
    return m.result.result.value;
  };
  const shot = async (name) => {
    if (!shots) return;
    mkdirSync(shots, { recursive: true });
    const m = await send("Page.captureScreenshot", { format: "jpeg", quality: 70 });
    writeFileSync(path.join(shots, `${name}.jpg`), Buffer.from(m.result.data, "base64"));
  };
  await send("Page.enable");
  await send("Emulation.setFocusEmulationEnabled", { enabled: true });      // every tab behaves as the front one
  return { send, run, shot };
}

async function checkSize({ send, run, shot }, w, h) {
  await send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile: false });
  await send("Page.navigate", { url });
  for (let i = 0; i < 100 && !(await run(`document.readyState === "complete" && !!document.querySelector("#pager li")`)); i++) await sleep(50);
  await run("document.fonts.ready.then(() => true)");
  await run(PAGE);
  if (light) await run(`document.querySelector("#themeSwitch").click()`);
  // measuring only: do not paint the costly decoration (it takes no space, so the layout stays the same)
  if (!shots) await run(`document.head.insertAdjacentHTML("beforeend", "<style>.grain, canvas { visibility: hidden !important } * { backdrop-filter: none !important; box-shadow: none !important }</style>")`);
  await sleep(shots ? 1500 : 150);
  const problems = [];
  const add = async (part, note = "") => problems.push(...(await run(`__check.${part}()`)).map((p) => note + p));
  await add("header");
  await add("intro");
  await shot(`${w}x${h}_1intro`);
  for (let i = 0; i < 5; i++) {                             // the features, one feature at a time
    await run(`(() => { const s = document.querySelector("#hero"), t = s.getBoundingClientRect().top + scrollY; scrollTo({ top: t + ${i} / 4 * (s.offsetHeight - document.querySelector("#featureStage").clientHeight), behavior: "instant" }); })()`);
    // wait until the screens have come to rest on this feature and its text has been swapped in
    for (let k = 0; k < 60 && !(await run(`document.querySelectorAll(".item")[${i}].classList.contains("active") && Number(document.querySelector("#idxNow").textContent) === ${i + 1} && !document.querySelector(".copy.swapping")`)); k++) await sleep(50);
    await run(`new Promise((done) => { const el = document.querySelector(".item.active"), t0 = performance.now(); let before = "", same = 0;
      const tick = () => { const now = el.style.transform; const turned = Math.abs(parseFloat((now.match(/rotateY\\((-?[\\d.]+)/) || [])[1] || 0)); same = now === before && turned < 0.01 && document.querySelector(".top").offsetHeight === 68 ? same + 1 : 0; before = now; same >= 6 || performance.now() - t0 > 4000 ? done(true) : setTimeout(tick, 40); }; tick(); })`);
    await add("features", `feature ${i + 1}: `);
    if (i === 0 || i === 4) await shot(`${w}x${h}_2feature${i + 1}`);
  }
  await run(`document.querySelector("#fOpen").click()`);
  await sleep(shots ? 1300 : 850);
  await add("drawer");
  await shot(`${w}x${h}_3drawer`);
  await run(`document.querySelector("#dClose").click()`);
  await run(`(() => { const s = document.querySelector("#how"), t = s.getBoundingClientRect().top + scrollY; scrollTo({ top: t + 0.5 * Math.max(0, s.offsetHeight - innerHeight), behavior: "instant" }); })()`);
  await sleep(shots ? 1000 : 450);                          // the header needs .4 s to shrink
  await add("how");
  await shot(`${w}x${h}_4how`);
  await run(`document.querySelectorAll(".reveal").forEach((e) => { e.style.transition = "none"; e.classList.add("in"); })`);
  if (shots)
    for (const [k, sel] of [".stats", ".demo", ".topics", ".models", ".principles", ".foot"].entries()) {
      await run(`document.querySelector("${sel}").scrollIntoView({ behavior: "instant" })`);
      await sleep(700);
      await shot(`${w}x${h}_5${k}${sel.slice(1)}`);
    }
  await add("text");
  return [...new Set(problems)];
}

let bad = 0;
const queue = [...SIZES].sort((a, b) => b[0] * b[1] - a[0] * a[1]);      // the slowest (largest) first, so the tabs finish together
const browser = await openBrowser();
const worker = async () => {
  const tab = await browser.tab();
  for (let size; (size = queue.shift()); ) {
    const t0 = Date.now(), found = await checkSize(tab, ...size);
    bad += found.length > 0;
    console.log(`${found.length ? "FAIL" : "ok  "} ${size.join("x")} (${((Date.now() - t0) / 1000).toFixed(1)} s)${found.map((p) => "\n       - " + p).join("")}`);
  }
};
try { await Promise.all(Array.from({ length: Math.min(shots ? 4 : Math.max(2, Math.min(8, availableParallelism() / 2 | 0)), SIZES.length) }, worker)); }
finally { await browser.close(); }
console.log(`\n${SIZES.length - bad} of ${SIZES.length} sizes without a problem`);
process.exit(bad ? 1 : 0);

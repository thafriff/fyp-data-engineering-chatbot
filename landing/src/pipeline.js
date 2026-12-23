// The feature pipeline: DECA's five features are screens on a data pipeline. Thin lines bring small records in from the left,
// through the screen in focus, and out on the right. Scrolling through the pinned section slides the screens along the line
// one feature at a time; dragging, the pager and the arrow keys do the same, and it always comes to rest on one feature.
// Page scroll is the single source of truth for the position. Nothing here turns in a circle (it looked like a prize wheel).

import { FEATURES, APP_URL } from "./data.js";
import { panelHTML, fitPanel } from "./panels.js";
import { isStacked, panelCentre, HEAD } from "./layout.js";
import { isLight, onTheme } from "./theme.js";

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
// the background's colours as "red,green,blue": the lines, the dots and the moving records, and the inside of a station
const INK = { dark: { line: "216,180,96", dot: "242,234,219", record: "236,212,154", station: "#13110e" },
  light: { line: "158,118,34", dot: "74,56,24", record: "126,92,20", station: "#fffcf6" } };
const ink = () => (isLight() ? INK.light : INK.dark);
const LANES = 7;            // lines in the pipeline
const GAP = 1.24;           // distance between two screens, in screen widths

export function initPipeline({ onOpen, reduced }) {
  const hero = document.getElementById("hero");
  const stage = document.getElementById("featureStage");
  const lines = document.getElementById("lines");
  const records = document.getElementById("records");
  const itemsEl = document.getElementById("items");
  const mark = stage.querySelector(".caption");
  const readout = document.getElementById("readout");
  const copy = stage.querySelector(".copy");
  const hint = document.getElementById("hint");
  const N = FEATURES.length;

  // ---------------------------------------------------------------- screens with their small labels
  const items = FEATURES.map((f, i) => {
    const el = document.createElement("div");
    el.className = "item";
    el.setAttribute("aria-hidden", "true");
    el.innerHTML = `<div class="reticle"><i></i><i></i><i></i><i></i></div><div class="panel">${panelHTML(f)}</div>`;
    const bits = f.bits.map(([text, x, y, kind], b) => {
      const s = document.createElement("span");
      s.className = `bit ${kind}`;
      s.textContent = text;
      el.appendChild(s);
      return { el: s, x, y, s: 0, v: 0, delay: b * 0.06, wait: 0 };
    });
    itemsEl.appendChild(el);
    el.addEventListener("click", () => {
      if (dragged) return;
      if (i === active) onOpen(f, el);
      else go(i);
    });
    return { el, panel: el.querySelector(".panel"), bits, shown: true };
  });

  // ---------------------------------------------------------------- pager
  const pager = document.getElementById("pager");
  const dots = FEATURES.map((f, i) => {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("aria-label", `${i + 1} of ${N}: ${f.name}`);
    b.addEventListener("click", () => go(i));
    li.appendChild(b);
    pager.appendChild(li);
    return b;
  });
  document.getElementById("idxAll").textContent = String(N).padStart(2, "0");

  // ---------------------------------------------------------------- geometry (recomputed on resize)
  let W = 0, H = 0, dpr = 1, IW = 0, IH = 0, CX = 0, CY = 0, mobile = false;
  const lctx = lines.getContext("2d");
  const rctx = records.getContext("2d");

  function layout() {
    W = stage.clientWidth;
    H = stage.clientHeight;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    mobile = isStacked();
    const above = 46;                                 // room above the screen for its caption
    CX = W * panelCentre(W);
    if (mobile) {
      // the screen fills the space between the header and the text; the text keeps one height for all five features
      copy.style.height = "";
      const text = tallestCopy();
      copy.style.height = `${text}px`;
      const free = copy.offsetTop - 18 - (HEAD + above);
      IW = clamp(Math.min(W * 0.68, free / 0.74), 110, 520);
      IH = IW * 0.74;
      CY = HEAD + above + IH / 2 + Math.max(0, free - IH) * 0.45;
    } else {
      copy.style.height = "";
      const free = H - HEAD - above - 34;
      IW = Math.min(clamp(W * 0.29, 190, Math.max(430, H * 0.62)), free / 0.74);
      IH = IW * 0.74;
      CY = HEAD + above + IH / 2 + (free - IH) * 0.42;
    }
    for (const c of [lines, records]) {
      c.width = Math.round(W * dpr);
      c.height = Math.round(H * dpr);
    }
    for (const it of items) {
      it.el.style.width = `${IW}px`;
      it.el.style.height = `${IH}px`;
      fitPanel(it.panel, IW);
    }
    mark.style.left = `${CX}px`;
    mark.style.top = `${CY - IH / 2 - 36}px`;
    hint.style.left = `${CX}px`;
    drawLines();
    dirty = true;
  }

  // Height of the copy for the feature with the longest text at this width (each one is filled in, measured, then put back).
  function tallestCopy() {
    let tallest = 0;
    for (let i = 0; i < N; i++) { fillCopy(i); tallest = Math.max(tallest, copy.offsetHeight); }
    fillCopy(Math.max(0, active));
    return tallest;
  }

  // Height of one line at x: spread out at the edges of the page, close together where it passes behind the screen.
  function laneY(k, x) {
    const off = (k / (LANES - 1)) * 2 - 1;
    const u = clamp((Math.abs(x - CX) - IW * 0.42) / (Math.max(CX, W - CX) - IW * 0.42), 0, 1);
    const e = u * u * (3 - 2 * u);
    return CY + off * (IH * 0.3 + (Math.max(IH * 0.75, H * 0.44) - IH * 0.3) * e);
  }

  // The still part of the background (a soft light, a faint grid of cells and the lines), drawn only on resize.
  function drawLines() {
    const c = lctx, { line, dot } = ink();
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, W, H);
    const glow = c.createRadialGradient(CX, CY, 0, CX, CY, Math.max(W, H) * 0.5);
    glow.addColorStop(0, `rgba(${line},.10)`);
    glow.addColorStop(1, `rgba(${line},0)`);
    c.fillStyle = glow;
    c.fillRect(0, 0, W, H);
    // a dot at every corner of a table's cells
    c.fillStyle = `rgba(${dot},${isLight() ? 0.13 : 0.075})`;
    const cell = mobile ? 26 : 34;
    for (let y = (CY % cell); y < H; y += cell) for (let x = (CX % cell); x < W; x += cell) c.fillRect(x - 0.75, y - 0.75, 1.5, 1.5);
    c.lineWidth = 1;
    const fade = c.createLinearGradient(0, 0, W, 0), mid = clamp(CX / W, 0.05, 0.95);
    fade.addColorStop(0, `rgba(${line},.10)`);
    fade.addColorStop(mid, `rgba(${line},.42)`);
    fade.addColorStop(1, `rgba(${line},.16)`);
    c.strokeStyle = fade;
    for (let k = 0; k < LANES; k++) {
      c.beginPath();
      for (let x = 0; x <= W + 8; x += 8) x ? c.lineTo(x, laneY(k, x)) : c.moveTo(x, laneY(k, x));
      c.stroke();
    }
  }

  onTheme(() => { drawLines(); dirty = true; });

  // The moving part: stations that slide with the screens, and records that travel along the lines all the time.
  function drawRecords(time, pos) {
    const c = rctx, { record, station } = ink();
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, W, H);
    const step = IW * GAP;
    for (let k = 0; k < LANES; k++) {
      // stations: small open circles, two per screen distance
      const gap = step * 0.5, shift = ((k * 0.37 * gap - pos * step * 0.6) % gap + gap) % gap;
      c.lineWidth = 1.2;
      c.strokeStyle = `rgba(${record},.5)`;
      c.fillStyle = station;
      for (let x = shift; x < W; x += gap) {
        c.beginPath();
        c.arc(x, laneY(k, x), 3, 0, Math.PI * 2);
        c.fill();
        c.stroke();
      }
      // records: a short bright dash with a fading tail, flowing left to right; scrolling pushes them along
      const long = W + 160, tail = mobile ? 34 : 54;
      for (let r = 0; r < 2; r++) {
        const x = ((time * (46 + (k * 13) % 29) + k * 337 + r * long * 0.53 + pos * step * 0.6) % long + long) % long - 80;
        for (let q = 0; q < 6; q++) {
          const x0 = x - (tail * q) / 6, x1 = x - (tail * (q + 1)) / 6;
          c.beginPath();
          c.moveTo(x0, laneY(k, x0));
          c.lineTo(x1, laneY(k, x1));
          c.lineWidth = 2;
          c.strokeStyle = `rgba(${record},${(0.75 * (1 - q / 6)).toFixed(2)})`;
          c.stroke();
        }
      }
    }
  }

  // ---------------------------------------------------------------- scroll <-> position
  const span = () => hero.offsetHeight - stage.clientHeight;
  const heroTop = () => hero.getBoundingClientRect().top + window.scrollY;
  const posFromScroll = () => clamp((window.scrollY - heroTop()) / span(), 0, 1) * (N - 1);
  const pinned = () => {
    const r = hero.getBoundingClientRect();
    return r.top <= 1 && r.bottom >= stage.clientHeight - 1;
  };
  let snapLockUntil = 0;     // no snapping while a scroll we started is still gliding to its feature
  function scrollToPos(p, smooth = true) {
    if (smooth && !reduced) snapLockUntil = performance.now() + 1200;
    window.scrollTo({ top: heroTop() + (clamp(p, 0, N - 1) / (N - 1)) * span(), behavior: smooth && !reduced ? "smooth" : "instant" });
  }
  function go(i) {
    scrollToPos(clamp(i, 0, N - 1));
    hint.classList.add("gone");
  }

  // come to rest on the nearest feature shortly after the scrolling stops
  let snapTimer = 0;
  window.addEventListener("scroll", () => {
    clearTimeout(snapTimer);
    snapTimer = setTimeout(() => {
      if (dragging || !pinned() || performance.now() < snapLockUntil) return;
      const p = posFromScroll();
      if (p > 0.02 && p < N - 1.02 && Math.abs(p - Math.round(p)) > 0.01) scrollToPos(Math.round(p));
    }, 170);
  }, { passive: true });

  // drag to slide; a quick flick carries on to the next feature
  let dragging = false, dragged = false, startX = 0, startPos = 0, lastX = 0, lastT = 0, vel = 0;
  stage.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || e.target.closest("a, button")) return;
    dragging = true;
    dragged = false;
    startX = lastX = e.clientX;
    lastT = performance.now();
    startPos = posFromScroll();
    vel = 0;
  });
  window.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const dx = e.clientX - startX;
    if (!dragged && Math.abs(dx) < 6) return;
    if (!dragged) {
      dragged = true;
      stage.setPointerCapture?.(e.pointerId);
      hint.classList.add("gone");
    }
    const now = performance.now();
    vel = 0.8 * vel + 0.2 * ((e.clientX - lastX) / Math.max(1, now - lastT));
    lastX = e.clientX;
    lastT = now;
    scrollToPos(startPos - dx / (IW * GAP), false);
  });
  const release = () => {
    if (!dragging) return;
    dragging = false;
    if (dragged) {
      const p = posFromScroll() - clamp((vel * 260) / (IW * GAP), -1, 1);     // at most one feature further
      scrollToPos(Math.round(p));
      setTimeout(() => (dragged = false), 0);
    }
  };
  window.addEventListener("pointerup", release);
  window.addEventListener("pointercancel", release);

  // arrow keys while the section is on screen
  window.addEventListener("keydown", (e) => {
    if (!pinned() || e.target.closest?.("input, textarea, [contenteditable], .drawer")) return;
    if (e.key === "ArrowRight") { e.preventDefault(); go(active + 1); }
    if (e.key === "ArrowLeft") { e.preventDefault(); go(active - 1); }
  });

  // ---------------------------------------------------------------- the copy beside the screens
  const fKicker = document.getElementById("fKicker"), fTitle = document.getElementById("fTitle");
  const fDesc = document.getElementById("fDesc"), fChips = document.getElementById("fChips");
  const fLink = document.getElementById("fLink"), idxNow = document.getElementById("idxNow");
  const idxFill = document.getElementById("idxFill");
  document.getElementById("fOpen").addEventListener("click", () => onOpen(FEATURES[active], items[active].el));

  function fillCopy(i) {
    const f = FEATURES[i];
    fKicker.textContent = f.kicker;
    fTitle.textContent = f.name;
    fDesc.textContent = f.desc;
    fChips.innerHTML = f.chips.map((c) => `<li>${c}</li>`).join("");
    fLink.href = APP_URL + f.path;
    fLink.dataset.go = f.key;
    fLink.setAttribute("aria-label", `Open ${f.name} in DECA`);
    idxNow.textContent = String(i + 1).padStart(2, "0");
    idxFill.style.transform = `scaleX(${(i + 1) / N})`;
    dots.forEach((d, k) => d.setAttribute("aria-current", k === i ? "true" : "false"));
  }

  let swapTimer = 0;
  function showFeature(i) {
    clearTimeout(swapTimer);
    if (reduced) { fillCopy(i); readout.textContent = FEATURES[i].readout; return; }
    copy.classList.add("swapping");
    typeOut(FEATURES[i].readout);
    swapTimer = setTimeout(() => {
      fillCopy(i);
      copy.classList.remove("swapping");
      copy.classList.add("entering");
      void copy.offsetWidth;                  // apply the "below" position before animating up
      copy.classList.remove("entering");
    }, 280);
  }

  // the caption is typed out, like a query (shuffling letters looked like a slot machine)
  let typeRaf = 0;
  function typeOut(target) {
    cancelAnimationFrame(typeRaf);
    const t0 = performance.now(), dur = 420;
    const tick = (now) => {
      const k = clamp((now - t0) / dur, 0, 1);
      readout.textContent = target.slice(0, Math.ceil(k * target.length)) || "\u00a0";
      if (k < 1) typeRaf = requestAnimationFrame(tick);
    };
    typeRaf = requestAnimationFrame(tick);
  }

  // ---------------------------------------------------------------- hover: focus brackets and a cursor pill
  const pill = document.createElement("div");
  pill.className = "cursor-pill";
  pill.setAttribute("aria-hidden", "true");
  pill.textContent = "OPEN";
  document.body.appendChild(pill);
  itemsEl.addEventListener("pointermove", (e) => {
    const on = !dragging && e.pointerType === "mouse" && items[active].el.contains(e.target);
    pill.classList.toggle("on", on);
    if (on) pill.style.transform = `translate(${e.clientX + 16}px, ${e.clientY + 14}px)`;
  });
  itemsEl.addEventListener("pointerleave", () => pill.classList.remove("on"));

  // ---------------------------------------------------------------- animation loop
  let posS = posFromScroll(), prev = posS, active = -1, dirty = true, running = false, last = 0;

  function frame(now) {
    if (!running) return;
    const dt = Math.min(0.05, (now - last) / 1000 || 0.016);
    last = now;
    const pos = posFromScroll();
    posS = reduced ? pos : posS + (pos - posS) * (1 - Math.exp(-dt * 11));
    if (Math.abs(pos - posS) < 0.0004) posS = pos;
    const speed = Math.abs(posS - prev) / dt;
    const moved = posS !== prev;
    prev = posS;

    if (!reduced || moved || dirty) drawRecords(reduced ? 0 : now / 1000, posS);

    const now_active = clamp(Math.round(posS), 0, N - 1);
    if (now_active !== active) {
      const first = active === -1;
      active = now_active;
      if (first) { fillCopy(active); readout.textContent = FEATURES[active].readout; } else showFeature(active);
      items.forEach((it, k) => it.el.classList.toggle("active", k === active));
    }
    if (posS > 0.35) hint.classList.add("gone");

    const blur = reduced ? 0 : Math.min(speed * 0.7, 3);
    items.forEach((it, i) => {
      const off = i - posS, d = Math.abs(off);
      // the next screen waits on the right; the last one is gone before it reaches the text
      const op = clamp(off < 0 && !mobile ? 1 - d * 1.9 : 1.9 - d, 0, 1);
      const light = 1 - 0.55 * Math.min(d, 1);       // waiting screens are dimmed, not see-through, so no line shows through them
      if (op <= 0.01) {
        if (it.shown) { it.el.style.visibility = "hidden"; it.shown = false; }
      } else {
        if (!it.shown) { it.el.style.visibility = ""; it.shown = true; }
        if (moved || dirty) {
          const x = CX + off * IW * GAP * (off < 0 && !mobile ? 0.55 : 1) - IW / 2, y = CY - IH / 2;
          const sc = 1 - Math.min(d, 2) * 0.14;
          it.el.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0) perspective(1400px) rotateY(${(clamp(off, -1, 1) * -16).toFixed(2)}deg) scale(${sc.toFixed(3)})`;
          it.el.style.opacity = op.toFixed(3);
          it.el.style.filter = `${light < 0.995 ? (isLight() ? `opacity(${(0.4 + 0.6 * light).toFixed(3)})` : `brightness(${light.toFixed(3)})`) : ""} ${blur > 0.4 ? `blur(${blur.toFixed(1)}px)` : ""}`.trim();
        }
      }
      // the labels slide out from behind the screen once it has settled
      const want = i === active && d < 0.3 ? 1 : 0;
      const small = mobile || IW < 330;             // small screens: two labels on the bottom edge, so they never cover the picture
      it.bits.forEach((b, k) => {
        if (want && b.s < 0.5) { b.wait += dt; if (b.wait < b.delay) return; } else b.wait = 0;
        if (reduced) { b.s = want; b.v = 0; }
        else {
          b.v += (150 * (want - b.s) - 24 * b.v) * dt;       // damped: they glide out without bouncing
          b.s += b.v * dt;
        }
        const s = Math.max(0, b.s);
        const bx = IW / 2 + (small ? (k ? 0.27 : -0.34) : b.x) * IW * s, by = IH / 2 + (small ? 0.5 : b.y) * IH * s;
        b.el.style.transform = `translate(${bx.toFixed(1)}px, ${by.toFixed(1)}px) translate(-50%, -50%) scale(${(0.8 + 0.2 * s).toFixed(3)})`;
        b.el.style.opacity = small && k > 1 ? 0 : clamp(s * 1.4, 0, 1).toFixed(3);
      });
    });
    dirty = false;
    requestAnimationFrame(frame);
  }

  function start() {
    if (running) return;
    running = true;
    last = performance.now();
    requestAnimationFrame(frame);
  }
  new IntersectionObserver(([e]) => (e.isIntersecting ? start() : (running = false))).observe(hero);

  layout();
  window.addEventListener("resize", layout);
  document.fonts?.ready.then(layout);      // text heights change once the real font is in

  return { current: () => FEATURES[active] };
}

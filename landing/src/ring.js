// The Knowledge Ring: DECA's five features sit on the rim of a large engraved disc. Scrolling through the pinned hero
// turns the disc one feature at a time; drag flings it, the pager and arrow keys jump to a feature, and it always comes
// to rest with one feature under the gold index mark. Page scroll is the single source of truth for the ring position.

import { FEATURES, RING_TEXT, RING_SCALE, APP_URL } from "./data.js";
import { panelHTML, fitPanel } from "./panels.js";

const TAU = Math.PI * 2;
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const GLYPHS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789·≤";

export function initRing({ onOpen, reduced }) {
  const hero = document.getElementById("hero");
  const stage = document.getElementById("ringStage");
  const disc = document.getElementById("disc");
  const ring = document.getElementById("ring");
  const itemsEl = document.getElementById("items");
  const mark = stage.querySelector(".index-mark");
  const readout = document.getElementById("readout");
  const copy = stage.querySelector(".copy");
  const hint = document.getElementById("hint");
  const star = document.querySelector(".brand-star");
  const N = FEATURES.length;

  // ---------------------------------------------------------------- items with their flying bits
  const items = FEATURES.map((f, i) => {
    const el = document.createElement("div");
    el.className = "item";
    el.setAttribute("aria-hidden", "true");
    el.innerHTML = `<div class="reticle"><i></i><i></i><i></i><i></i></div><div class="panel">${panelHTML(f)}</div>`;
    const bits = f.bits.map(([text, x, y, rot, kind], b) => {
      const s = document.createElement("span");
      s.className = `bit ${kind}`;
      s.textContent = text;
      el.appendChild(s);
      return { el: s, x, y, rot, s: 0, v: 0, delay: b * 0.06, wait: 0 };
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
  let W = 0, H = 0, dpr = 1, IW = 0, IH = 0, CX = 0, CY = 0, R = 0, RD = 0, STEP = 0, mobile = false;
  const dctx = disc.getContext("2d");
  const rctx = ring.getContext("2d");

  function layout() {
    W = stage.clientWidth;
    H = stage.clientHeight;
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    mobile = W < 861;
    if (mobile) {
      IW = Math.min(W * 0.62, 300);
      IH = IW * 0.74;
      CX = W * 0.5;
      R = W * 1.5;
      var top = H * 0.25;
    } else {
      IW = clamp(W * 0.25, 250, 430);
      IH = IW * 0.74;
      CX = W * 0.6;
      R = Math.max(W * 1.05, 1100);
      var top = H * 0.29;
    }
    CY = top + IH / 2 + R;
    RD = R + IH / 2 + (mobile ? 46 : 70);
    STEP = 2 * Math.asin(Math.min(0.95, (IW * 1.22) / (2 * R)));
    for (const c of [disc, ring]) {
      c.width = Math.round(W * dpr);
      c.height = Math.round(H * dpr);
    }
    for (const it of items) {
      it.el.style.width = `${IW}px`;
      it.el.style.height = `${IH}px`;
      fitPanel(it.panel, IW);
    }
    mark.style.left = `${CX}px`;
    mark.style.top = `${CY - RD - 48}px`;
    drawDisc();
    dirty = true;
  }

  // The disc itself never changes when it turns (its grooves are circles), so it is drawn only on resize.
  function drawDisc() {
    const c = dctx;
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, W, H);
    // a soft gold light where the index mark is
    const glow = c.createRadialGradient(CX, CY - RD, 0, CX, CY - RD, Math.max(W, H) * 0.55);
    glow.addColorStop(0, "rgba(216,180,96,.16)");
    glow.addColorStop(1, "rgba(216,180,96,0)");
    c.fillStyle = glow;
    c.fillRect(0, 0, W, H);
    // the disc face
    c.beginPath();
    c.arc(CX, CY, RD, 0, TAU);
    const face = c.createLinearGradient(0, CY - RD, 0, CY - RD + H);
    face.addColorStop(0, "#1b1813");
    face.addColorStop(0.5, "#120f0c");
    face.addColorStop(1, "#0c0b09");
    c.fillStyle = face;
    c.fill();
    // fine grooves, like a pressed record
    c.lineWidth = 1;
    for (let r = RD - 54, k = 0; r > Math.max(8, RD - H * 1.2); r -= 7, k++) {
      c.beginPath();
      c.arc(CX, CY, r, 0, TAU);
      c.strokeStyle = `rgba(242,234,219,${k % 6 === 0 ? 0.05 : 0.022})`;
      c.stroke();
    }
    // rim: a bright outer edge and an engraved inner line
    c.beginPath();
    c.arc(CX, CY, RD, 0, TAU);
    c.strokeStyle = "rgba(216,180,96,.55)";
    c.lineWidth = 1.5;
    c.stroke();
    c.beginPath();
    c.arc(CX, CY, RD - 44, 0, TAU);
    c.strokeStyle = "rgba(216,180,96,.18)";
    c.lineWidth = 1;
    c.stroke();
  }

  // Ticks and engraved text turn with the ring; only the visible arc is drawn.
  function drawRing(a) {
    const c = rctx;
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    c.clearRect(0, 0, W, H);
    const span = Math.asin(Math.min(1, (Math.max(CX, W - CX) + 40) / RD)) + 0.02;
    const a0 = -Math.PI / 2 - span, a1 = -Math.PI / 2 + span;

    // tick scale on the rim
    const tick = TAU / 720;
    c.lineWidth = 1;
    for (let k = Math.ceil((a0 + a) / tick); k * tick - a <= a1; k++) {
      const t = k * tick - a;
      const major = k % 10 === 0, mid = k % 5 === 0;
      const len = major ? 13 : mid ? 8 : 4;
      const cos = Math.cos(t), sin = Math.sin(t);
      c.beginPath();
      c.moveTo(CX + cos * (RD - 4), CY + sin * (RD - 4));
      c.lineTo(CX + cos * (RD - 4 - len), CY + sin * (RD - 4 - len));
      c.strokeStyle = major ? "rgba(236,212,154,.75)" : "rgba(216,180,96,.35)";
      c.stroke();
    }

    // engraved name around the rim
    engrave(c, RING_TEXT, RD - 31, a, a0, a1, mobile ? 9.5 : 11, "rgba(236,212,154,.62)", 600);
    // the inner scale turns the other way, slower, for depth
    engrave(c, RING_SCALE, R - IH / 2 - 34, -a * 0.5, a0, a1, mobile ? 8.5 : 10, "rgba(242,234,219,.2)", 500);
  }

  function engrave(c, text, radius, a, a0, a1, size, colour, weight) {
    c.font = `${weight} ${size}px "JetBrains Mono", monospace`;
    c.fillStyle = colour;
    c.textAlign = "center";
    c.textBaseline = "middle";
    const cs = (size * 0.95) / radius;          // angle per character (monospace + letter spacing)
    const len = text.length;
    for (let i = Math.ceil((a0 + a) / cs); i * cs - a <= a1; i++) {
      const ch = text[((i % len) + len) % len];
      if (ch === " ") continue;
      const t = i * cs - a;
      c.save();
      c.translate(CX + Math.cos(t) * radius, CY + Math.sin(t) * radius);
      c.rotate(t + Math.PI / 2);
      c.fillText(ch, 0, 0);
      c.restore();
    }
  }

  // ---------------------------------------------------------------- scroll <-> ring position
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

  // drag to turn; a quick flick carries on to the next feature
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
    scrollToPos(startPos - dx / (IW * 1.22), false);
  });
  const release = () => {
    if (!dragging) return;
    dragging = false;
    if (dragged) {
      const p = posFromScroll() - (vel * 260) / (IW * 1.22);
      scrollToPos(Math.round(p));
      setTimeout(() => (dragged = false), 0);
    }
  };
  window.addEventListener("pointerup", release);
  window.addEventListener("pointercancel", release);

  // arrow keys while the ring is on screen
  window.addEventListener("keydown", (e) => {
    if (!pinned() || e.target.closest?.("input, textarea, [contenteditable], .drawer")) return;
    if (e.key === "ArrowRight") { e.preventDefault(); go(active + 1); }
    if (e.key === "ArrowLeft") { e.preventDefault(); go(active - 1); }
  });

  // ---------------------------------------------------------------- the copy beside the ring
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
    scramble(FEATURES[i].readout);
    swapTimer = setTimeout(() => {
      fillCopy(i);
      copy.classList.remove("swapping");
      copy.classList.add("entering");
      void copy.offsetWidth;                  // apply the "below" position before animating up
      copy.classList.remove("entering");
    }, 280);
  }

  // the readout under the index mark shuffles through letters before it settles
  let scrambleRaf = 0;
  function scramble(target) {
    cancelAnimationFrame(scrambleRaf);
    const t0 = performance.now(), dur = 520;
    const tick = (now) => {
      const k = clamp((now - t0) / dur, 0, 1);
      const fixed = Math.floor(k * target.length);
      let s = target.slice(0, fixed);
      for (let j = fixed; j < target.length; j++) s += target[j] === " " ? " " : GLYPHS[(Math.random() * GLYPHS.length) | 0];
      readout.textContent = s;
      if (k < 1) scrambleRaf = requestAnimationFrame(tick);
    };
    scrambleRaf = requestAnimationFrame(tick);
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

    const a = posS * STEP;
    if (moved || dirty) drawRing(a);
    if (star) star.setAttribute("transform", `translate(45 18) rotate(${((a * 3 * 180) / Math.PI).toFixed(2)})`);

    const now_active = clamp(Math.round(posS), 0, N - 1);
    if (now_active !== active) {
      const first = active === -1;
      active = now_active;
      if (first) { fillCopy(active); readout.textContent = FEATURES[active].readout; } else showFeature(active);
      items.forEach((it, k) => it.el.classList.toggle("active", k === active));
    }
    if (posS > 0.35) hint.classList.add("gone");

    const blur = reduced ? 0 : Math.min(speed * 1.1, 5);
    let springing = false;
    items.forEach((it, i) => {
      const d = Math.abs(i - posS);
      const op = clamp(1 - d * 0.44, 0, 1);
      if (op <= 0.01) {
        if (it.shown) { it.el.style.visibility = "hidden"; it.shown = false; }
      } else {
        if (!it.shown) { it.el.style.visibility = ""; it.shown = true; }
        if (moved || dirty) {
          const t = -Math.PI / 2 + (i - posS) * STEP;
          const x = CX + R * Math.cos(t) - IW / 2, y = CY + R * Math.sin(t) - IH / 2;
          const sc = 1 - Math.min(d, 2) * 0.07;
          it.el.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0) rotate(${(t + Math.PI / 2).toFixed(4)}rad) scale(${sc.toFixed(3)})`;
          it.el.style.opacity = op.toFixed(3);
          it.el.style.filter = blur > 0.4 ? `blur(${blur.toFixed(1)}px)` : "";
        }
      }
      // bits spring out of the panel once it settles under the index mark
      const want = i === active && d < 0.3 ? 1 : 0;
      const reach = mobile ? 0.78 : 1;
      it.bits.forEach((b) => {
        if (want && b.s < 0.5) { b.wait += dt; if (b.wait < b.delay) return; } else b.wait = 0;
        if (reduced) { b.s = want; b.v = 0; }
        else {
          b.v += (170 * (want - b.s) - 14 * b.v) * dt;
          b.s += b.v * dt;
        }
        const s = Math.max(0, b.s);
        if (Math.abs(want - b.s) > 0.002 || Math.abs(b.v) > 0.002) springing = true;
        const bx = IW / 2 + b.x * IW * reach * s, by = IH / 2 + b.y * IH * s;
        b.el.style.transform = `translate(${bx.toFixed(1)}px, ${by.toFixed(1)}px) translate(-50%, -50%) rotate(${(b.rot * s).toFixed(1)}deg) scale(${(0.4 + 0.6 * s).toFixed(3)})`;
        b.el.style.opacity = clamp(s * 1.4, 0, 1).toFixed(3);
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
  document.fonts?.ready.then(() => { dirty = true; });

  return { current: () => FEATURES[active] };
}

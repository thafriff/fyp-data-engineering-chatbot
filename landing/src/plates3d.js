// The DECA mark in 3D: three stacked metal plates (bronze, champagne, pale gold) and a four-point star.
// Two scenes use it: the intro, where the logo tilts to a top-down view as you scroll and fades into the features, and
// "How DECA answers", where the plates separate into the three layers (sources, search, answer).
// Each scene renders only while it is on screen. If WebGL is unavailable the page shows the logo image instead.

import * as THREE from "three";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { isStacked, isLarge, panelCentre, HEAD } from "./layout.js";
import { isLight, onTheme } from "./theme.js";

const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const smooth = (a, b, v) => { const t = clamp((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const lerp = (a, b, t) => a + (b - a) * t;

const PLATE_COLOURS = ["#8a6a44", "#c9a86a", "#e6cd94"];   // bottom to top, as in the flat logo
const GAP = 0.42;
const LOGO = 0.58;              // the intro logo's size as a share of the screen's height when the camera is 10 units away

function roundedSquare(size, radius) {
  const s = size / 2, r = radius, shape = new THREE.Shape();
  shape.moveTo(-s + r, -s);
  shape.lineTo(s - r, -s);
  shape.quadraticCurveTo(s, -s, s, -s + r);
  shape.lineTo(s, s - r);
  shape.quadraticCurveTo(s, s, s - r, s);
  shape.lineTo(-s + r, s);
  shape.quadraticCurveTo(-s, s, -s, s - r);
  shape.lineTo(-s, -s + r);
  shape.quadraticCurveTo(-s, -s, -s + r, -s);
  return shape;
}

function starShape(r) {
  const k = r * 0.16, shape = new THREE.Shape();
  shape.moveTo(0, r);
  shape.quadraticCurveTo(k, k, r, 0);
  shape.quadraticCurveTo(k, -k, 0, -r);
  shape.quadraticCurveTo(-k, -k, -r, 0);
  shape.quadraticCurveTo(-k, k, 0, r);
  return shape;
}

// Build the logo: returns the group plus handles to the plates (for separating them) and the star (for spinning it).
function makeLogo() {
  const group = new THREE.Group();
  const geo = new THREE.ExtrudeGeometry(roundedSquare(2, 0.34), {
    depth: 0.14, bevelEnabled: true, bevelThickness: 0.06, bevelSize: 0.06, bevelSegments: 5, curveSegments: 18,
  });
  geo.rotateX(-Math.PI / 2);
  geo.center();
  const plates = PLATE_COLOURS.map((c, i) => {
    const m = new THREE.MeshStandardMaterial({ color: c, metalness: 1, roughness: 0.27, emissive: c, emissiveIntensity: 0 });
    const mesh = new THREE.Mesh(geo, m);
    mesh.position.y = i * GAP;
    mesh.rotation.y = Math.PI / 4;              // the flat logo shows the plates as diamonds
    group.add(mesh);
    return mesh;
  });
  const starGeo = new THREE.ExtrudeGeometry(starShape(0.42), { depth: 0.05, bevelEnabled: true, bevelThickness: 0.03, bevelSize: 0.03, bevelSegments: 3, curveSegments: 14 });
  starGeo.center();
  const star = new THREE.Mesh(starGeo, new THREE.MeshStandardMaterial({ color: "#f6e9c8", metalness: 0.7, roughness: 0.18, emissive: "#8a6a2c", emissiveIntensity: 0.55 }));
  star.position.set(1.15, 1.75, -0.2);
  // light mode: a deeper gold star, because the pale one disappears on the ivory paper
  const colourStar = () => star.material.color.set(isLight() ? "#c08a1e" : "#f6e9c8");
  colourStar();
  onTheme(colourStar);
  group.add(star);
  group.position.y = -GAP;
  return { group, plates, star };
}

function makeRenderer(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: "high-performance" });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  return renderer;
}

function makeScene(renderer) {
  const scene = new THREE.Scene();
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  pmrem.dispose();
  const key = new THREE.DirectionalLight("#ffe2ad", 2.2);
  key.position.set(4, 7, 5);
  const rim = new THREE.DirectionalLight("#d8b460", 1.4);
  rim.position.set(-6, 2, -4);
  scene.add(key, rim);
  return scene;
}

// Run `draw` every frame while `el` is on screen; once otherwise (reduced motion draws only on resize).
function whileVisible(el, draw, reduced) {
  let running = false, raf = 0;
  const loop = (t) => { if (!running) return; draw(t / 1000); raf = requestAnimationFrame(loop); };
  new IntersectionObserver(([e]) => {
    if (e.isIntersecting && !reduced) { if (!running) { running = true; raf = requestAnimationFrame(loop); } }
    else { running = false; cancelAnimationFrame(raf); if (e.isIntersecting) draw(0); }
  }, { rootMargin: "100px" }).observe(el);
}

function noWebGL() {
  document.documentElement.classList.add("no-webgl");
}

// ------------------------------------------------------------------ intro
export function initIntro({ reduced }) {
  const section = document.getElementById("intro");
  const stage = section.querySelector(".stage");
  const canvas = document.getElementById("introGl");
  const copy = section.querySelector(".intro-copy");
  const cue = section.querySelector(".scroll-cue");
  const veil = section.querySelector(".intro-veil");

  // the copy fades and lifts away as the logo tilts (works with or without WebGL)
  const progress = () => {
    const r = section.getBoundingClientRect();
    const span = section.offsetHeight - stage.clientHeight;
    return span > 0 ? clamp(-r.top / span, 0, 1) : 0;
  };
  const updateCopy = (q) => {
    copy.style.opacity = String(1 - smooth(0.04, 0.42, q));
    copy.style.transform = `translateY(${(-q * 120).toFixed(1)}px)`;
    cue.style.opacity = String(1 - smooth(0, 0.06, q));
    veil.style.opacity = String(smooth(0.78, 1, q));
  };

  let renderer;
  try { renderer = makeRenderer(canvas); } catch { noWebGL(); }
  if (!renderer) {
    window.addEventListener("scroll", () => updateCopy(progress()), { passive: true });
    return;
  }
  const scene = makeScene(renderer);
  const { group, plates, star } = makeLogo();
  scene.add(group);
  const camera = new THREE.PerspectiveCamera(28, 1, 0.1, 100);

  // Where the logo rests (fractions of the screen) and how far the camera stands, so the logo fits the space the text leaves free.
  let restX = 0.72, restY = 0.5, restDist = 10, stacked = false;
  function place() {
    stacked = isStacked();
    const copyBox = copy.firstElementChild;
    if (stacked) {
      const from = HEAD, to = copy.offsetTop + copyBox.offsetTop;                   // between the header and the first line of text
      const size = Math.min((to - from) * 0.8, W * 0.62);
      restX = 0.5;
      restY = (from + to) / 2 / H;
      restDist = clamp(10 * (LOGO * H) / Math.max(60, size), 8.5, 60);
    } else {
      const left = Math.max(...[...copy.children].map((c) => c.offsetLeft + c.offsetWidth)) + copy.offsetLeft;
      const free = W - left;                                                       // from the text's right edge to the screen's
      restX = clamp((left + free * 0.5) / W, 0.7, 0.78);
      restY = H < 560 ? (HEAD + H) / 2 / H : isLarge() ? 0.46 : 0.5;
      restDist = clamp(10 * (LOGO * H) / Math.max(60, Math.min(LOGO * H, 2 * (1 - restX) * W * 0.9)), 10, 60);
      if (H < 560) restDist *= 1.15;
    }
  }

  let W = 0, H = 0, mx = 0, my = 0, smx = 0, smy = 0;
  function resize() {
    W = stage.clientWidth; H = stage.clientHeight;
    renderer.setSize(W, H, false);
    camera.aspect = W / H;
    camera.updateProjectionMatrix();
    place();
  }
  resize();
  document.fonts?.ready.then(place);
  window.addEventListener("resize", () => { resize(); draw(0); });
  window.addEventListener("pointermove", (e) => { mx = e.clientX / window.innerWidth - 0.5; my = e.clientY / window.innerHeight - 0.5; }, { passive: true });

  let qs = 0, spin = 0, lastT = null;
  function draw(t) {
    // the idle turn grows by the time since the last frame (capped), never by the time since the page opened:
    // multiplying the page's age by (1 - qs) made scrolling sweep the camera faster the longer the page sat open
    const dt = lastT === null ? 0 : Math.min(0.05, Math.max(0, t - lastT));
    lastT = t;
    const q = progress();
    qs = reduced ? q : qs + (q - qs) * 0.14;
    updateCopy(qs);
    smx += (mx - smx) * 0.06; smy += (my - smy) * 0.06;

    // camera: a three-quarter view that tilts to straight down
    const elev = lerp(0.42, Math.PI / 2 - 0.001, smooth(0.05, 0.9, qs)) - smy * 0.15 * (1 - qs);
    if (!reduced) spin += dt * 0.12 * (1 - qs);
    const azim = Math.PI * 0.12 + spin + smx * 0.35 * (1 - qs);
    const dist = lerp(restDist, Math.max(stacked ? 17 : 12, restDist), qs);
    camera.position.set(Math.cos(elev) * Math.sin(azim) * dist, Math.sin(elev) * dist, Math.cos(elev) * Math.cos(azim) * dist);
    camera.lookAt(0, 0, 0);
    // place the logo on the right on wide screens, above the text on upright phones and tablets, then bring it to the feature screen's place
    const fx = lerp(restX, panelCentre(W), smooth(0.2, 1, qs));
    const fy = lerp(restY, 0.5, smooth(0.2, 1, qs));
    camera.setViewOffset(W, H, -(fx - 0.5) * W, -(fy - 0.5) * H, W, H);

    // the plates gently breathe apart, then close flat as it turns top-down
    const breathe = reduced ? 0 : Math.sin(t * 1.3) * 0.03;
    plates.forEach((p, i) => (p.position.y = i * (GAP + breathe * (1 - qs))));
    group.scale.setScalar(lerp(1, 1.1, smooth(0.4, 1, qs)));
    group.rotation.y = reduced ? 0 : Math.sin(t * 0.4) * 0.05;

    // the star faces the camera and spins
    star.quaternion.copy(camera.quaternion);
    star.rotateZ((reduced ? 0 : t * 0.9) + qs * 4);
    star.material.opacity = 1;
    renderer.render(scene, camera);
  }
  whileVisible(section, draw, reduced);
  onTheme(() => draw(reduced ? 0 : performance.now() / 1000));
  draw(0);
  if (reduced) window.addEventListener("scroll", () => draw(0), { passive: true });
}

// ------------------------------------------------------------------ how DECA answers
export function initHow({ reduced }) {
  const section = document.getElementById("how");
  const stage = section.querySelector(".stage");
  const canvas = document.getElementById("howGl");
  const wrap = canvas.parentElement;
  const steps = [...section.querySelectorAll("#steps li")];
  const tags = [...section.querySelectorAll("[data-tag]")];

  let shown = -1;
  const setStep = (k) => {
    if (k === shown) return;
    shown = k;
    steps.forEach((li, i) => li.classList.toggle("on", i === k));
    tags.forEach((tg) => tg.classList.toggle("on", reduced || Number(tg.dataset.tag) <= k));
  };
  const pinned = () => getComputedStyle(stage).position === "sticky";
  const progress = () => {
    const r = section.getBoundingClientRect();
    if (pinned()) return clamp(-r.top / (section.offsetHeight - stage.clientHeight), 0, 1);
    return clamp((window.innerHeight - r.top) / (window.innerHeight + r.height), 0, 1);  // phones: how far it has passed
  };
  const stepAt = (s, t) => (pinned() ? (s < 0.36 ? 0 : s < 0.68 ? 1 : 2) : Math.floor(t / 2.6) % 3);
  setStep(reduced ? 2 : 0);

  let renderer;
  try { renderer = makeRenderer(canvas); } catch { noWebGL(); }
  if (!renderer) {
    const img = document.createElement("img");
    img.src = "/logo-3d.webp";
    img.alt = "";
    img.style.cssText = "position:absolute;inset:18%;width:64%;margin:auto;border-radius:22%";
    wrap.appendChild(img);
    window.addEventListener("scroll", () => setStep(stepAt(progress(), 0)), { passive: true });
    return;
  }
  const scene = makeScene(renderer);
  const { group, plates, star } = makeLogo();
  scene.add(group);
  const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 100);

  function resize() {
    const w = wrap.clientWidth, h = wrap.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  resize();
  window.addEventListener("resize", () => { resize(); draw(0); });

  let es = 0;
  function draw(t) {
    const s = progress();
    const k = reduced ? 2 : stepAt(s, t);
    setStep(k);
    const e = reduced ? 1 : pinned() ? smooth(0.02, 0.3, s) : smooth(0.1, 0.45, s);
    es = reduced ? e : es + (e - es) * 0.1;

    const dist = wrap.clientWidth < 560 ? 17 : 13;
    const elev = 0.38, azim = Math.PI * 0.12 + (reduced ? 0 : t * 0.15);
    camera.position.set(Math.cos(elev) * Math.sin(azim) * dist, Math.sin(elev) * dist + 0.6, Math.cos(elev) * Math.cos(azim) * dist);
    camera.lookAt(0, 0.4, 0);

    // separate the plates into the three layers; the layer being described glows
    plates.forEach((p, i) => {
      p.position.y = i * lerp(GAP, 1.55, es) - lerp(0, 1.1, es);
      const target = i === k ? 0.1 : 0;
      p.material.emissiveIntensity += (target - p.material.emissiveIntensity) * (reduced ? 1 : 0.12);
    });
    star.position.y = lerp(1.75, 3.0, es);
    star.quaternion.copy(camera.quaternion);
    star.rotateZ(reduced ? 0 : t * 0.9);
    renderer.render(scene, camera);
  }
  whileVisible(section, draw, reduced);
  onTheme(() => draw(reduced ? 0 : performance.now() / 1000));
  draw(0);
}

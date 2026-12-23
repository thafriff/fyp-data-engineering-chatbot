// The small mock screens shown on each screen of the pipeline and in the feature drawer.
// They are drawn at a fixed design size (PANEL_W x PANEL_H) and zoomed to fit, so they look the same at every screen size.
// Every label here describes a real DECA feature; none of it is a real answer from the chatbot.

import { MODELS } from "./data.js";

export const PANEL_W = 380;
export const PANEL_H = 281;

const head = (name) => `<div class="panel-head"><i></i>${name}</div>`;

const MOCKS = {
  chat: () => `
    <div class="mm">
      <span class="mm-q">what is a data lake?</span>
      <div class="mm-line w85"></div>
      <div class="mm-line"></div>
      <div class="mm-line w70"></div>
      <div class="mm-line w55"></div>
      <div><span class="mm-cite">1</span><span class="mm-cite">2</span></div>
    </div>`,
  plan: () => `
    <div class="mm">
      <div class="mm-session"><i></i>Batch vs stream<b>30 min</b></div>
      <div class="mm-break">Break · 10 min</div>
      <div class="mm-session"><i></i>Kafka basics<b>45 min</b></div>
      <div class="mm-break">Break · 10 min</div>
      <div class="mm-session"><i></i>Checkpoint quiz<b>15 min</b></div>
    </div>`,
  quiz: () => `
    <div class="mm">
      <p class="mm-quizq">Which tool is built for event streaming?</p>
      <div class="mm-opt ok">A · Kafka</div>
      <div class="mm-opt">B · dbt</div>
      <div class="mm-opt">C · Terraform</div>
    </div>`,
  topics: () => `
    <div class="mm-topics">
      <svg viewBox="0 0 336 150" aria-hidden="true">
        <g style="stroke: rgb(var(--gold-rgb) / .4)" stroke-width="1" fill="none">
          <path d="M168 76 L44 26 M168 76 L290 24 M168 76 L50 126 M168 76 L286 124 M168 76 L168 140" />
          <circle cx="168" cy="76" r="22" stroke-dasharray="2 4" />
        </g>
        <circle cx="168" cy="76" r="6" style="fill: var(--gold)" />
      </svg>
      <span style="left:6px;top:12px">SQL</span>
      <span style="left:252px;top:10px">ETL / ELT</span>
      <span style="left:4px;top:112px">Pipelines</span>
      <span style="left:226px;top:110px">Warehousing</span>
      <span style="left:132px;top:126px">Big Data</span>
    </div>`,
  models: () => `
    <div class="mm mm-models">
      ${MODELS.map((m) => `
        <div class="mm-bar${m.selected ? " mm-best" : ""}">
          <span>${m.name.split(" (")[0].replace("Claude ", "").replace(" 3.8 Flash", "").replace(" 4 31B", "")}</span>
          <i style="width:${Math.round(((m.score - 0.8) / 0.2) * 100)}%"></i>
          <span>${m.score.toFixed(2)}</span>
        </div>`).join("")}
    </div>`,
};

// The inner HTML of one panel: a header line and the feature's mock screen, wrapped so it can be zoomed as one block.
export function panelHTML(feature) {
  return `<div class="panel-body">${head(feature.name)}${MOCKS[feature.key]()}</div>`;
}

// Zoom a panel's body so its fixed design size fills the given width.
export function fitPanel(panel, width) {
  const body = panel.querySelector(".panel-body");
  if (body) body.style.zoom = String(width / PANEL_W);
}

// Every number and claim on the landing page lives here, so it can be checked against the project in one place.
// Sources: config/settings.py (topics, sources, quiz sizes, plan sessions), data/chunks (passage counts),
// evaluation/notebook04/results_summary.json (model scores). Nothing here is invented.

// Where "Open DECA" points: the Streamlit app (venv\Scripts\streamlit run src\app\app.py).
export const APP_URL = "http://localhost:8501";

// The five features on the Knowledge Ring, in ring order. `path` is the Streamlit page (file name without its number).
export const FEATURES = [
  {
    key: "chat",
    name: "Chat",
    kicker: "Ask the course",
    readout: "TOP 5 PASSAGES",
    path: "/",
    desc: "Ask in your own words, typos and all. DECA searches the course materials, answers from what it finds and numbers every source it used.",
    chips: ["Cited answers", "Follow-ups", "Typo-tolerant"],
    how: [
      "Your question is matched against 2,515 passages from seven open-licensed sources.",
      "The five closest passages go to the AI model, which may answer only from them.",
      "If nothing relevant scores above the threshold, DECA says so instead of guessing.",
    ],
    bits: [["[1]", -0.62, -0.14, -12, "chip"], ["[2]", 0.64, 0.16, 8, "chip"], ["DE Wiki", -0.5, 0.46, 10, "tag"], ["", 0.56, -0.44, 0, "cube"]],
  },
  {
    key: "plan",
    name: "Study plan",
    kicker: "Plan your revision",
    readout: "≤45 MIN SESSIONS",
    path: "/Study_plan",
    desc: "Give it a topic and the time you have. DECA splits it into focused sessions with breaks, goals and questions to ask along the way.",
    chips: ["Your time budget", "Sessions & breaks", "Checkpoint quiz"],
    how: [
      "The topic is broken into parts found in the course materials.",
      "Each session is capped at 45 minutes, with breaks between them.",
      "Every session ends with suggested questions and an optional checkpoint quiz.",
    ],
    bits: [["45 min", -0.64, -0.18, -10, "chip"], ["Break · 10 min", 0.6, 0.12, 6, "tag"], ["Session 2", -0.48, 0.46, 8, "tag"], ["", 0.58, -0.44, 0, "cube"]],
  },
  {
    key: "quiz",
    name: "Quiz",
    kicker: "Test yourself",
    readout: "3 · 5 · 10 QS",
    path: "/Quiz",
    desc: "Pick a topic and a size. Every question is written from the course materials and checked against its source before you see it.",
    chips: ["Multiple choice", "Short answer", "Source-checked"],
    how: [
      "Choose 3, 5 or 10 questions on any course topic.",
      "Each question must point back to the passage it came from, or it is dropped.",
      "Answers come with an explanation and the source to read next.",
    ],
    bits: [["A", -0.62, -0.12, -14, "chip"], ["Correct", 0.62, 0.18, 6, "tag"], ["2 of 3", -0.5, 0.44, 0, "tag"], ["", 0.56, -0.44, 0, "cube"]],
  },
  {
    key: "topics",
    name: "Topics & sources",
    kicker: "See what it knows",
    readout: "7 SOURCES",
    path: "/Topics_and_sources",
    desc: "Browse the eight course topics and the seven open-licensed sources behind every answer, down to the section a passage came from.",
    chips: ["8 topics", "Open-licensed", "Browse & search"],
    how: [
      "Every topic shows its parts, keywords and example questions.",
      "Every source shows its licence and which part of it was used.",
      "Browse any section and read the exact passages DECA can draw on.",
    ],
    bits: [["SQL", -0.62, -0.16, -8, "chip"], ["CC0", 0.62, 0.14, 10, "tag"], ["Big Data", -0.5, 0.46, -6, "tag"], ["", 0.56, -0.44, 0, "cube"]],
  },
  {
    key: "models",
    name: "Model comparison",
    kicker: "Why this AI",
    readout: "5 MODELS",
    path: "/Model_comparison",
    desc: "Five AI models answered the same 100 course questions from the same passages. DeepSeek scored highest across eight criteria, so DECA uses it.",
    chips: ["8 criteria", "100 questions", "95% intervals"],
    how: [
      "Every model got identical questions and identical retrieved passages.",
      "Answers were scored on accuracy, relevance, clarity, alignment and faithfulness, plus speed, cost and ease.",
      "DeepSeek stays first even when speed or cost is left out.",
    ],
    bits: [["0.960", -0.62, -0.14, -10, "chip"], ["8 criteria", 0.62, 0.16, 8, "tag"], ["100 Qs", -0.5, 0.46, 6, "tag"], ["", 0.56, -0.44, 0, "cube"]],
  },
];

// Knowledge-base facts (data/chunks/chunks.json, config/settings.py).
export const STATS = [
  { value: 7, label: "open-licensed sources" },
  { value: 2515, label: "course passages" },
  { value: 8, label: "course topics" },
  { value: 5, label: "AI models compared" },
];

// The eight course topics: plain description (settings.TOPIC_PLAIN), passages labelled with it, one example question.
export const TOPICS = [
  { name: "SQL", text: "Asking databases questions with SQL, and designing tables, keys and the links between them.", n: 404, ask: "What is normalization?" },
  { name: "ETL / ELT", text: "Moving data from where it is made to where it is analysed: extract, transform and load.", n: 101, ask: "What is data ingestion?" },
  { name: "Data Pipelines", text: "Automating the steps data goes through, and running them on a schedule with tools like Kestra and Docker.", n: 290, ask: "What is workflow orchestration?" },
  { name: "Data Cleaning", text: "Fixing messy data: missing values, duplicates, outliers and inconsistent formats.", n: 201, ask: "What is data cleaning?" },
  { name: "Data Processing", text: "Working through large amounts of data in batches or as a stream, with tools like Spark and Kafka.", n: 444, ask: "What is the difference between batch and stream processing?" },
  { name: "Data Quality", text: "Checking that data is accurate, complete, consistent and up to date.", n: 159, ask: "What is data validation?" },
  { name: "Data Warehousing", text: "Storing data for analysis: warehouses, data lakes, star schemas, BigQuery and dbt.", n: 468, ask: "What is a star schema?" },
  { name: "Big Data", text: "Data too big for one machine: the Vs of big data, distributed storage, the cloud and NoSQL.", n: 182, ask: "What are the three Vs of big data?" },
];

// Notebook 04 weighted scores (Table 3.9, frozen weights) with 95% bootstrap intervals.
export const MODELS = [
  { name: "DeepSeek (deepseek-flash)", score: 0.9597, lo: 0.9531, hi: 0.9657, selected: true },
  { name: "Gemini 3.8 Flash", score: 0.9346, lo: 0.9279, hi: 0.9409 },
  { name: "GPT-4o", score: 0.9316, lo: 0.9222, hi: 0.9411 },
  { name: "Claude Sonnet 5.5", score: 0.9128, lo: 0.9068, hi: 0.9186 },
  { name: "Gemma 4 31B", score: 0.8523, lo: 0.8449, hi: 0.859 },
];

// The knowledge base (settings.TOPICS_SOURCE_INFO short names and display licences).
export const SOURCES = [
  ["Database Design (BCcampus)", "CC BY 4.0"],
  ["Principles of Data Science (OpenStax)", "CC BY-NC-SA 4.0"],
  ["Big Data Platforms (Helsinki)", "CC BY-NC-SA 4.0"],
  ["Intro to Computer Science (OpenStax)", "CC BY-NC-SA 4.0"],
  ["Data Engineering Wiki", "CC0 (public domain)"],
  ["DE Zoomcamp (DataTalks.Club)", "Free course materials, used with the supervisor's approval"],
  ["Data Analytics for Public Policy", "CC BY-NC-SA 4.0"],
];

// Text engraved on the ring.
export const RING_TEXT = "DECA · DATA ENGINEERING COURSE ASSISTANT · ANSWERS FROM YOUR COURSE MATERIALS · ";
export const RING_SCALE = "SOURCES · PASSAGES · SEARCH · ANSWER · CITED · ";

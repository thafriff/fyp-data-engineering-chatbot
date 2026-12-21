"""Two report figures for notebook 04, drawn from the SAVED results only (no API call, no result file is changed).

1. judge_agreement_matrix.png: the main judge's Accuracy score against the second judge's, for the 100 cross-check answers.
   Accuracy is computed with run_judging.py's own functions (reachable core points, frozen bands, minus 2 for a contradiction,
   floor 1). Reviews are not applied, the same as the cross-check summary: it compares what the two judges themselves said.
2. criteria_heatmap.png: each model's normalised score on the eight Table 3.9 criteria, with its weighted total.

Each figure is checked against the numbers already in the report; on a mismatch the script prints the difference and saves nothing.
Run: venv\\Scripts\\python evaluation\\notebook04\\make_figures.py
"""
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
for folder in (PROJECT_ROOT, SCRIPT_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

import run_judging  # noqa: E402  (the scoring rule lives there; it is reused, not rewritten)
from config import settings  # noqa: E402

GREY = "#6b6b6b"
CMAP = LinearSegmentedColormap.from_list("report_blue", [settings.NB04_FIGURE_BLUE_LIGHT, settings.NB04_FIGURE_BLUE_DARK])


def _read(path: Path) -> dict:
    """Read one saved JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def _text_colour(value: float, vmin: float, vmax: float) -> str:
    """White text on dark cells, near-black on light ones (by the cell colour's luminance)."""
    r, g, b = to_rgb(CMAP(min(1.0, max(0.0, (value - vmin) / (vmax - vmin)))))
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else "#1a1a1a"


def _grid(ax, rows: int, cols: int) -> None:
    """White lines between cells, no frame, no tick marks."""
    ax.set_xticks(np.arange(cols + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(rows + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def accuracy_pairs() -> list[tuple[int, int]]:
    """(main judge, second judge) Accuracy for every cross-check answer, using run_judging's functions unchanged."""
    key = {a["id"]: a for a in _read(settings.NB04_ANSWER_KEY_FILE)["answers"]}
    # The manifest holds the same frozen top 5 as contexts.json without chunk text; reachable_core_flags reads item["chunks"].
    items = {i["id"]: {"chunks": [{"chunk_id": c} for c in i["chunk_ids"]]} for i in _read(settings.NB04_MANIFEST_FILE)["items"]}
    main = _read(settings.NB04_JUDGE_DIR / "rubric_gpt-5.4.json")["results"]
    second = _read(settings.NB04_JUDGE_DIR / "crosscheck_claude-opus-5-5.json")["results"]

    def score(record: dict) -> int | None:
        judgement = record["judgement"]
        reachable = run_judging.reachable_core_flags(key[record["id"]], items[record["id"]])
        if not any(reachable):
            return None
        return run_judging.accuracy_score(run_judging._marks(judgement), reachable, judgement["contradicts_excerpts"])

    pairs = []
    for answer_key, record in sorted(second.items()):
        if record["error"] or answer_key not in main or main[answer_key]["error"]:
            continue
        a, b = score(main[answer_key]), score(record)
        if a is not None and b is not None:
            pairs.append((a, b))
    return pairs


def agreement_figure(out: Path) -> bool:
    """Figure 1. Returns False (and saves nothing) if the counts differ from the report."""
    pairs = accuracy_pairs()
    n = len(pairs)
    exact = sum(a == b for a, b in pairs)
    within = sum(abs(a - b) <= 1 for a, b in pairs)
    want = settings.NB04_FIGURE_EXPECTED_AGREEMENT
    if (exact, within, n) != (want["exact"], want["within_1"], want["n"]):
        print(f"Agreement figure NOT saved. Files give exact {exact} of {n}, within one {within} of {n}; "
              f"report says exact {want['exact']} of {want['n']}, within one {want['within_1']} of {want['n']}.")
        return False

    matrix = np.zeros((5, 5), dtype=int)          # row 0 = main judge score 5, column 0 = second judge score 1
    for a, b in pairs:
        matrix[5 - a, b - 1] += 1
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    vmax = matrix.max()
    ax.imshow(matrix, cmap=CMAP, vmin=0, vmax=vmax)
    for r in range(5):
        for c in range(5):
            diagonal = (5 - r) == (c + 1)
            ax.text(c, r, str(matrix[r, c]), ha="center", va="center", fontsize=11,
                    fontweight="bold" if diagonal else "normal", color=_text_colour(matrix[r, c], 0, vmax))
    ax.set_xticks(range(5), [str(s) for s in range(1, 6)])
    ax.set_yticks(range(5), [str(s) for s in range(5, 0, -1)])
    _grid(ax, 5, 5)
    ax.set_xlabel("Second judge (claude-opus-5-5) Accuracy score", labelpad=8)
    ax.set_ylabel("Main judge (gpt-5.4) Accuracy score", labelpad=8)
    fig.text(0.5, 0.015, f"Diagonal = same score: {exact} of {n} answers. Every answer within 1 point.",
             ha="center", fontsize=8.5, color=GREY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=settings.NB04_FIGURE_DPI)
    plt.close(fig)
    return True


def criteria_figure(out: Path) -> bool:
    """Figure 2. Returns False (and saves nothing) if the weighted totals differ from the report."""
    rows = {m["model"]: m for m in _read(settings.NB04_RESULTS_SUMMARY_FILE)["models"]}
    order = settings.NB04_FIGURE_MODEL_ORDER
    totals = [round(rows[m]["total"], 4) for m in order]
    if totals != settings.NB04_FIGURE_EXPECTED_TOTALS:
        print(f"Criteria heatmap NOT saved. Files give {totals}; report says {settings.NB04_FIGURE_EXPECTED_TOTALS}.")
        return False

    criteria = settings.NB04_FIGURE_CRITERIA
    values = np.array([[rows[m]["criteria"][c]["normalised"] for c, _ in criteria] for m in order])
    vmin = settings.NB04_FIGURE_HEATMAP_MIN
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.imshow(np.clip(values, vmin, 1.0), cmap=CMAP, vmin=vmin, vmax=1.0, aspect="auto")
    for r in range(values.shape[0]):
        for c in range(values.shape[1]):
            ax.text(c, r, f"{values[r, c]:.2f}", ha="center", va="center", fontsize=9.5,
                    color=_text_colour(max(values[r, c], vmin), vmin, 1.0))
    ax.set_xticks(range(len(criteria)), [label for _, label in criteria], fontsize=9.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(order)), [f"{m} ({t:.4f})" for m, t in zip(order, totals)])
    _grid(ax, values.shape[0], values.shape[1])
    fig.text(0.5, 0.02, "Darker = better (colour starts at 0.50). Weighted total in brackets.",
             ha="center", fontsize=8.5, color=GREY)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=settings.NB04_FIGURE_DPI)
    plt.close(fig)
    return True


def main() -> None:
    """Draw both figures; print the saved paths, or why a figure was not saved."""
    plt.rcParams["font.family"] = settings.NB04_FIGURE_FONT
    folder = settings.NB04_FIGURES_DIR
    folder.mkdir(parents=True, exist_ok=True)
    saved = []
    for name, draw in (("judge_agreement_matrix.png", agreement_figure), ("criteria_heatmap.png", criteria_figure)):
        if draw(folder / name):
            saved.append(folder / name)
    for path in saved:
        print(f"Saved {path.relative_to(PROJECT_ROOT)}")
    if len(saved) < 2:
        sys.exit(1)


if __name__ == "__main__":
    main()

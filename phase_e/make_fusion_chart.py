"""Figure 6 (report): retrieval-method ablation on the 360 development questions, in plain language.

Reads experiments/analysis/step_d1_fusion_ablation.json and writes phase_e/assets/chart_fusion_ablation.png.
Run with a Python that has matplotlib:  python phase_e/make_fusion_chart.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "experiments/analysis/step_d1_fusion_ablation.json").read_text(encoding="utf-8"))

ROWS = [  # (key, label, group)
    ("bm25_only", "Keyword search only (BM25)", "single"),
    ("dense_only", "Meaning search only (Dense)", "single"),
    ("rrf_equal_1.0_1.0", "Both combined, equal weight (RRF 1 : 1)", "combined"),
    ("rrf_weighted_0.3_0.7", "Both combined, more weight on meaning (RRF 0.3 : 0.7)", "chosen"),
    ("rrf_weighted_0.7_0.3", "Both combined, more weight on keywords (RRF 0.7 : 0.3)", "combined"),
    ("hybrid_reranker_top20", "Both combined + re-ranking model", "combined"),
]
COLORS = {"single": "#B8BCC4", "combined": "#7FA7D9", "chosen": "#1F5FAD"}
INK, MUTED = "#1F2328", "#5A6270"

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12})
fig, ax = plt.subplots(figsize=(9.0, 4.6), dpi=300)
labels, values = [], []
for i, (key, label, group) in enumerate(ROWS):
    v = data[key]["hit_rate"] * 100
    y = len(ROWS) - 1 - i
    ax.barh(y, v, height=0.62, color=COLORS[group], edgecolor="white", linewidth=2)
    ax.text(v + 0.8, y, f"{v:.1f}%", va="center", ha="left", color=INK,
            fontsize=12, fontweight="bold" if group == "chosen" else "normal")
    labels.append((y, label, group))
ax.set_yticks([y for y, _, _ in labels])
ax.set_yticklabels([l for _, l, _ in labels], color=INK)
for tick, (_, _, group) in zip(ax.get_yticklabels(), labels):
    if group == "chosen":
        tick.set_fontweight("bold")
ax.set_xlim(0, 85)
ax.set_xticks(range(0, 81, 20))
ax.set_xticklabels([f"{t}%" for t in range(0, 81, 20)], color=MUTED)
ax.set_xlabel("Hit@5: share of questions with a correct page in the top 5", color=INK)
ax.grid(axis="x", color="#E3E6EA", linewidth=0.8)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color("#9AA0A8")
ax.tick_params(axis="y", length=0)

from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=COLORS["single"], label="Single search method"),
                   Patch(color=COLORS["combined"], label="Combined methods"),
                   Patch(color=COLORS["chosen"], label="Selected (used by the advanced systems)")],
          loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, frameon=False, fontsize=10.5)
fig.text(0.01, 0.01, "Development split, 360 questions with known source pages. Combining keyword and meaning search "
         "beats either alone; the re-ranking model did not help.", fontsize=9.5, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 0.93))
out = ROOT / "phase_e/assets/chart_fusion_ablation.png"
fig.savefig(out, facecolor="white")
print(out)

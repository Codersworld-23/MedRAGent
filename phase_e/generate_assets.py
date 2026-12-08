"""Generate 300-DPI mathematical equation blocks and Phase D charts for the End-Sem PPTX."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"

NAVY = "#1B2A4A"
EMERALD = "#18432E"
TEAL = "#2D6A4F"
AMBER = "#B45309"
SLATE = "#64748B"
BG = "#FAF9F5"

ASSETS = Path(__file__).resolve().parent / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def render_retrieval_equations() -> None:
    fig, ax = plt.subplots(figsize=(11.8, 3.6), dpi=300)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.axis("off")

    lines = [
        (r"$\mathbf{1.\ BM25Okapi:}\quad \mathrm{BM25}(q, d) = \sum_{t \in q} \mathrm{IDF}(t) \cdot \frac{f(t, d)\,(k_1 + 1)}{f(t, d) + k_1 \left(1 - b + b\,\frac{|d|}{\mathrm{avgdl}}\right)}$", 0.86),
        (r"$\mathbf{2.\ Cosine\ (FAISS\ IndexFlatIP):}\quad \mathrm{sim}_{\cos}(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{E}(q) \cdot \mathbf{E}(d)}{\|\mathbf{E}(q)\|_2\,\|\mathbf{E}(d)\|_2}$", 0.65),
        (r"$\mathbf{3.\ Weighted\ RRF\ (}k=60\mathbf{):}\quad \mathrm{RRF}(d) = \frac{0.3}{60 + r_{\mathrm{BM25}}(d)} + \frac{0.7}{60 + r_{\mathrm{Dense}}(d)}$", 0.44),
        (r"$\mathbf{4.\ 2\text{-}Level\ Textbook\ Hierarchy:}\quad S_{\mathrm{book}}(B) = \sum_{d \in B \cap C_{100}} \frac{1}{60 + r_{\mathrm{hybrid}}(d)} \quad (\mathrm{top\text{-}}k\ \mathrm{from\ top\text{-}}2\ \mathrm{books})$", 0.24),
        (r"$\mathbf{5.\ CRAG\ Thresholds:}\quad c > 0.70 \Rightarrow \mathrm{CORRECT}\ \mid\ 0.35 \leq c \leq 0.70 \Rightarrow \mathrm{AMBIGUOUS\ (1\ rewrite)}\ \mid\ c < 0.35 \Rightarrow \mathrm{ABSTAIN}$", 0.05),
    ]
    for tex, y in lines:
        ax.text(0.01, y, tex, fontsize=13.5, color="#111827", va="center", ha="left", transform=ax.transAxes)

    fig.tight_layout(pad=0.2)
    fig.savefig(ASSETS / "eq_retrieval.png", dpi=300, facecolor=BG)
    plt.close(fig)


def render_metric_equations() -> None:
    fig, ax = plt.subplots(figsize=(11.8, 2.75), dpi=300)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.axis("off")

    lines = [
        (r"$\mathrm{Hit@5} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}\!\left(|R_5(i) \cap G(i)| > 0\right) \qquad \qquad \mathrm{Recall@5} = \frac{1}{N}\sum_{i=1}^{N} \frac{|R_5(i) \cap G(i)|}{|G(i)|}$", 0.80),
        (r"$\mathrm{MRR} = \frac{1}{N}\sum_{i=1}^{N} \frac{1}{\mathrm{rank}_1(R_5(i) \cap G(i))} \qquad \qquad \mathrm{Macro\text{-}F1} = \frac{1}{3}\sum_{c \in \{\mathrm{yes,no,maybe}\}} \frac{2\,P_c\,R_c}{P_c + R_c}$", 0.48),
        (r"$\mathrm{Lexical\ Faithfulness} = \frac{\#\{\mathrm{sentences\ with\ } \geq 15\% \mathrm{\ non\text{-}stopword\ overlap\ with\ cited\ chunks}\}}{\#\{\mathrm{total\ answer\ sentences}\}}$", 0.16),
    ]
    for tex, y in lines:
        ax.text(0.01, y, tex, fontsize=13.5, color="#111827", va="center", ha="left", transform=ax.transAxes)

    fig.tight_layout(pad=0.2)
    fig.savefig(ASSETS / "eq_metrics.png", dpi=300, facecolor=BG)
    plt.close(fig)


def render_comparison_chart() -> None:
    systems = ["LLM-Only", "BM25", "Dense", "Hybrid\nRRF", "Corrective\n(CRAG)", "Hierar-\nchical", "Iterative", "Agentic\nCtrl"]
    hit5 = [0.0000, 0.6556, 0.6444, 0.7556, 0.6889, 0.6444, 0.6444, 0.6444]
    recall5 = [0.0000, 0.6222, 0.6056, 0.7167, 0.6444, 0.6111, 0.6056, 0.6056]
    mrr = [0.0000, 0.5717, 0.5124, 0.5993, 0.5661, 0.5389, 0.5085, 0.5356]
    faith = [0.0000, 0.6593, 0.6942, 0.6758, 0.3919, 0.7350, 0.7042, 0.5767]

    x = np.arange(len(systems))
    w = 0.20

    fig, ax = plt.subplots(figsize=(11.8, 3.65), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    b1 = ax.bar(x - 1.5 * w, hit5, w, label="Hit@5", color=NAVY)
    b2 = ax.bar(x - 0.5 * w, recall5, w, label="Recall@5", color=EMERALD)
    b3 = ax.bar(x + 0.5 * w, mrr, w, label="MRR", color=TEAL)
    b4 = ax.bar(x + 1.5 * w, faith, w, label="Lex. Faithfulness", color=AMBER)

    ax.set_ylim(0, 0.90)
    ax.set_xticks(x)
    ax.set_xticklabels(systems, fontsize=10, fontweight="bold")
    ax.set_ylabel("Score (0.0 – 1.0)", fontsize=10.5, fontweight="bold", color=NAVY)
    ax.set_title("Phase D Frozen 18-Textbook Evaluation (n = 100, 90 Retrieval-Labeled)", fontsize=12, fontweight="bold", color=NAVY, pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=9.5)

    for bars in (b1, b4):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1E293B")

    fig.tight_layout(pad=0.35)
    fig.savefig(ASSETS / "chart_comparison.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def render_tradeoff_chart() -> None:
    systems = ["Hybrid RRF\n(0.3:0.7)", "Hierarchical\n(2-Level)", "Corrective\n(CRAG)", "Iterative\nRAG", "Agentic\nController"]
    hit5 = [0.7556, 0.6444, 0.6889, 0.6444, 0.6444]
    abstention = [0.01, 0.04, 0.59, 0.01, 0.31]
    latency_s = [4.97, 4.89, 6.58, 9.87, 10.20]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 3.3), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    y = np.arange(len(systems))
    h = 0.34
    ax1.barh(y - h / 2, hit5, h, label="Hit@5", color=NAVY)
    ax1.barh(y + h / 2, abstention, h, label="Abstention Rate", color=AMBER)
    ax1.set_yticks(y)
    ax1.set_yticklabels(systems, fontsize=9.5, fontweight="bold")
    ax1.set_xlim(0, 0.90)
    ax1.invert_yaxis()
    ax1.set_title("Retrieval Hit@5 vs. Abstention Rate", fontsize=11, fontweight="bold", color=NAVY)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="lower right", fontsize=8.5)
    for i, (v1, v2) in enumerate(zip(hit5, abstention)):
        ax1.text(v1 + 0.015, i - h / 2, f"{v1:.3f}", va="center", fontsize=8, fontweight="bold", color=NAVY)
        ax1.text(v2 + 0.015, i + h / 2, f"{v2:.2f}", va="center", fontsize=8, fontweight="bold", color=AMBER)

    bars = ax2.barh(y, latency_s, 0.48, color=[NAVY, EMERALD, TEAL, SLATE, "#334155"])
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(systems))
    ax2.set_xlim(0, 12.2)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean Latency (seconds / query)", fontsize=9.5, fontweight="bold", color=NAVY)
    ax2.set_title("End-to-End Query Latency (Frozen Test)", fontsize=11, fontweight="bold", color=NAVY)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, val in zip(bars, latency_s):
        ax2.text(val + 0.2, bar.get_y() + bar.get_height() / 2, f"{val:.2f} s", va="center", fontsize=8.5, fontweight="bold", color="#1E293B")

    fig.tight_layout(pad=0.45)
    fig.savefig(ASSETS / "chart_tradeoff.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    render_retrieval_equations()
    render_metric_equations()
    render_comparison_chart()
    render_tradeoff_chart()
    print("Generated all 4 assets in", ASSETS)

"""Generate high-readability 300-DPI equations, charts, and architecture diagram for Word & PPTX."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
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
    fig, ax = plt.subplots(figsize=(8.4, 3.45), dpi=300)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.axis("off")

    lines = [
        (r"$\mathbf{1.\ BM25Okapi:}\ \mathrm{BM25}(q, d) = \sum_{t \in q} \mathrm{IDF}(t) \cdot \frac{f(t, d)\,(k_1 + 1)}{f(t, d) + k_1 \left(1 - b + b\,\frac{|d|}{\mathrm{avgdl}}\right)}$", 0.86),
        (r"$\mathbf{2.\ Cosine\ (FAISS\ IndexFlatIP):}\ \mathrm{sim}_{\cos}(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{E}(q) \cdot \mathbf{E}(d)}{\|\mathbf{E}(q)\|_2\,\|\mathbf{E}(d)\|_2}$", 0.65),
        (r"$\mathbf{3.\ Weighted\ RRF\ (}k=60\mathbf{):}\ \mathrm{RRF}(d) = \frac{0.3}{60 + r_{\mathrm{BM25}}(d)} + \frac{0.7}{60 + r_{\mathrm{Dense}}(d)}$", 0.44),
        (r"$\mathbf{4.\ 2\text{-}Level\ Hierarchy:}\ S_{\mathrm{book}}(B) = \sum_{d \in B \cap C_{100}} \frac{1}{r_{\mathrm{hybrid}}(d)}\ (\mathrm{top\text{-}2\ books})$", 0.24),
        (r"$\mathbf{5.\ CRAG:}\ s_{\max} < 0.74 \Rightarrow \mathrm{ABSTAIN}\ \mid\ c_{\max} \geq 0.60 \Rightarrow \mathrm{CORRECT}\ \mid\ \mathrm{otherwise\ one\ re\text{-}retrieval}$", 0.06),
    ]
    for tex, y in lines:
        ax.text(0.01, y, tex, fontsize=11.5, color="#111827", va="center", ha="left", transform=ax.transAxes)

    fig.tight_layout(pad=0.18)
    fig.savefig(ASSETS / "eq_retrieval.png", dpi=300, facecolor=BG)
    plt.close(fig)


def render_metric_equations() -> None:
    fig, ax = plt.subplots(figsize=(8.4, 2.45), dpi=300)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.axis("off")

    lines = [
        (r"$\mathrm{Hit@5} = \frac{1}{N}\sum_{i=1}^{N} \mathbb{I}(|R_5(i) \cap G(i)| > 0) \qquad \mathrm{Recall@5} = \frac{1}{N}\sum_{i=1}^{N} \frac{|R_5(i) \cap G(i)|}{|G(i)|}$", 0.80),
        (r"$\mathrm{MRR} = \frac{1}{N}\sum_{i=1}^{N} \frac{1}{\mathrm{rank}_1(R_5(i) \cap G(i))} \qquad \mathrm{Macro\text{-}F1} = \frac{1}{3}\sum_{c \in \{\mathrm{yes,no,maybe}\}} \frac{2\,P_c\,R_c}{P_c + R_c}$", 0.48),
        (r"$\mathrm{Lexical\ Faithfulness} = \frac{\#\{\mathrm{sentences\ with\ } \geq 15\% \mathrm{\ non\text{-}stopword\ overlap\ with\ cited\ chunks}\}}{\#\{\mathrm{total\ answer\ sentences}\}}$", 0.16),
    ]
    for tex, y in lines:
        ax.text(0.01, y, tex, fontsize=11.5, color="#111827", va="center", ha="left", transform=ax.transAxes)

    fig.tight_layout(pad=0.18)
    fig.savefig(ASSETS / "eq_metrics.png", dpi=300, facecolor=BG)
    plt.close(fig)


def render_comparison_chart() -> None:
    systems = ["LLM-Only", "BM25", "Dense", "Hybrid\nRRF", "Corrective\n(CRAG)", "Hierar-\nchical", "Iterative", "Agentic\nCtrl"]
    hit5 = [0.0000, 0.6556, 0.6444, 0.7556, 0.6889, 0.6444, 0.6444, 0.6444]
    recall5 = [0.0000, 0.6222, 0.6056, 0.7167, 0.6444, 0.6111, 0.6056, 0.6056]
    mrr = [0.0000, 0.5717, 0.5124, 0.5993, 0.5661, 0.5389, 0.5085, 0.5356]
    faith = [0.0000, 0.9325, 0.9188, 0.9324, 0.8256, 0.9432, 0.9241, 0.8303]

    x = np.arange(len(systems))
    w = 0.20

    fig, ax = plt.subplots(figsize=(11.6, 3.45), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    b1 = ax.bar(x - 1.5 * w, hit5, w, label="Hit@5", color=NAVY)
    ax.bar(x - 0.5 * w, recall5, w, label="Recall@5", color=EMERALD)
    ax.bar(x + 0.5 * w, mrr, w, label="MRR", color=TEAL)
    b4 = ax.bar(x + 1.5 * w, faith, w, label="Lex. Faithfulness", color=AMBER)

    ax.set_ylim(0, 1.22)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticks(x)
    ax.set_xticklabels(systems, fontsize=9.5, fontweight="bold")
    ax.tick_params(axis="y", labelsize=9.5)
    ax.set_ylabel("Score (0.0 – 1.0)", fontsize=10, fontweight="bold", color=NAVY)
    ax.set_title("Phase D Frozen 18-Textbook Evaluation (n = 100, 90 Retrieval-Labeled)", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=9)

    for bars in (b1, b4):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1E293B")

    fig.tight_layout(pad=0.35)
    fig.savefig(ASSETS / "chart_comparison.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def render_tradeoff_chart() -> None:
    """RAGChecker claim-level results on the 90 answerable frozen test questions (v3 outputs)."""
    systems = ["LLM-only", "BM25", "Dense", "Hybrid RRF", "Iterative", "Corrective", "Hierarchical", "Agentic Ctrl", "Iterative +\nfact-check"]
    f1 = [17.8, 26.6, 26.3, 27.7, 28.5, 27.2, 24.6, 22.7, 17.6]
    faith = [0.0, 59.2, 64.2, 62.9, 66.1, 68.5, 61.7, 61.8, 85.7]
    hallu = [80.9, 29.3, 25.5, 28.3, 24.4, 23.6, 29.8, 28.8, 9.8]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 3.3), dpi=300, gridspec_kw={"width_ratios": [1.35, 1]})
    fig.patch.set_facecolor("#FFFFFF")

    y = np.arange(len(systems))
    h = 0.38
    ax1.barh(y - h / 2, f1, h, label="Claim F1", color=NAVY)
    ax1.barh(y + h / 2, faith, h, label="Faithfulness", color=TEAL)
    ax1.set_yticks(y)
    ax1.set_yticklabels(systems, fontsize=9.5, fontweight="bold")
    ax1.set_xlim(0, 92)
    ax1.tick_params(axis="x", labelsize=9)
    ax1.invert_yaxis()
    ax1.set_title("Claim F1 and Faithfulness (%)", fontsize=11, fontweight="bold", color=NAVY, pad=22)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, fontsize=9)
    for i, (v1, v2) in enumerate(zip(f1, faith)):
        ax1.text(v1 + 1.0, i - h / 2, f"{v1:.1f}", va="center", fontsize=8, fontweight="bold", color=NAVY)
        ax1.text(v2 + 1.0, i + h / 2, f"{v2:.1f}", va="center", fontsize=8, fontweight="bold", color=TEAL)

    colors = [AMBER] + [SLATE] * 7 + [EMERALD]
    bars = ax2.barh(y, hallu, 0.55, color=colors)
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(systems))
    ax2.set_xlim(0, 95)
    ax2.tick_params(axis="x", labelsize=9)
    ax2.invert_yaxis()
    ax2.set_title("Hallucination (%, lower is better)", fontsize=11, fontweight="bold", color=NAVY, pad=22)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, val in zip(bars, hallu):
        ax2.text(val + 1.2, bar.get_y() + bar.get_height() / 2, f"{val:.1f}", va="center", fontsize=8.5, fontweight="bold", color="#1E293B")

    fig.tight_layout(pad=0.45)
    fig.savefig(ASSETS / "chart_tradeoff.png", dpi=300, facecolor="#FFFFFF")
    plt.close(fig)


def render_architecture_diagram() -> None:
    fig, ax = plt.subplots(figsize=(8.8, 4.4), dpi=300)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#FFFFFF", ec=NAVY, tc=NAVY, sc="#334155"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=tc)
        if sub:
            ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=8.5, color=sc)

    def arrow(x1, y1, x2, y2, label="", lx=None, ly=None):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.6, color=EMERALD))
        if label:
            tx = (x1 + x2) / 2 if lx is None else lx
            ty = (y1 + y2) / 2 if ly is None else ly
            ax.text(tx, ty, label, ha="center", va="center", fontsize=8.5, fontweight="bold", color=EMERALD, bbox=dict(boxstyle="round,pad=0.15", facecolor=BG, edgecolor="none"))

    box(0.20, 3.95, 2.55, 1.0, "18 MBBS Textbooks", "125,847 Chunks + Meta", fc="#EEF2F7", ec=NAVY)
    box(3.30, 4.30, 2.55, 0.78, "BM25Okapi Index", "Lexical Exact Terms", fc="#FFFFFF", ec=NAVY)
    box(3.30, 3.30, 2.55, 0.78, "FAISS IndexFlatIP", "L2-Norm Cosine", fc="#FFFFFF", ec=NAVY)
    arrow(2.82, 4.55, 3.24, 4.68)
    arrow(2.82, 4.20, 3.24, 3.70)

    box(0.20, 1.85, 2.55, 1.0, "User Clinical Query", "Web UI (SSE) / Test", fc="#EFF4F0", ec=EMERALD, tc=EMERALD)
    box(3.30, 1.85, 2.55, 1.0, "RetrievalController", "Intent + <=4 Calls", fc="#1B2A4A", ec=NAVY, tc="#FFFFFF", sc="#E2E8F0")
    arrow(2.82, 2.35, 3.24, 2.35)

    box(3.30, 0.30, 2.55, 0.90, "Out-of-Scope Refusal", "Safe Abstention (0)", fc="#FEF2F2", ec="#991B1B", tc="#991B1B", sc="#7F1D1D")
    arrow(4.58, 1.80, 4.58, 1.26, "out_of_scope", lx=4.58, ly=1.54)

    box(6.60, 4.05, 2.45, 0.88, "Weighted Hybrid RRF", "0.3 BM25 + 0.7 Dense", fc="#EFF4F0", ec=EMERALD, tc=EMERALD)
    box(6.60, 2.85, 2.45, 0.88, "2-Level Hierarchical", "Top-2 Books -> Top-K", fc="#FFFFFF", ec=NAVY)
    box(6.60, 1.65, 2.45, 0.88, "Iterative / CRAG", "Grade + 1 Rewrite", fc="#FFFFFF", ec=NAVY)
    arrow(5.92, 2.60, 6.54, 4.42, "factual", lx=6.18, ly=3.75)
    arrow(5.92, 2.40, 6.54, 3.28)
    arrow(5.92, 2.15, 6.54, 2.08, "multi_hop", lx=6.22, ly=1.90)

    box(9.55, 2.80, 2.25, 1.05, "CRAG Evidence Gate", "sim<0.74 Stop | cov>=0.60 Pass", fc="#18432E", ec=EMERALD, tc="#FFFFFF", sc="#D1FAE5")
    arrow(9.10, 4.45, 9.50, 3.55)
    arrow(9.10, 3.28, 9.50, 3.32)
    arrow(9.10, 2.08, 9.50, 3.10)

    box(9.55, 0.85, 2.25, 1.05, "SubjectiveResponse", "Cited + JSON Audit", fc="#EEF2F7", ec=NAVY)
    arrow(10.68, 2.75, 10.68, 1.96)

    fig.tight_layout(pad=0.15)
    fig.savefig(ASSETS / "arch_workflow.png", dpi=300, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    render_retrieval_equations()
    render_metric_equations()
    render_comparison_chart()
    render_tradeoff_chart()
    render_architecture_diagram()
    print("Regenerated all 5 high-readability assets in", ASSETS)

"""Figures for the v4 project report: architecture flowchart (Figure 2) and fusion/re-ranking ablation (Figure 5).

    python phase_e/report_figures_v4.py
Outputs phase_e/assets/report_v4/{fig2_architecture.png, fig5_fusion_rerank.png} at 300 dpi.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, Polygon, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parent / "assets" / "report_v4"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "stix"

BOX_FC, BOX_EC = "#EEF3F8", "#5B6B7F"
DIA_FC, DIA_EC = "#F6F2E6", "#8C7B4F"
LINE = "#444444"


def architecture() -> None:
    fig = plt.figure(figsize=(6.5, 8.6), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 132)
    ax.axis("off")
    fs = 10.5

    def lane(y0, y1, title):
        ax.add_patch(Rectangle((0.6, y0), 98.8, y1 - y0, fill=False, ec="#8A8A8A", lw=0.9))
        w = 3.0 + 1.22 * len(title)
        ax.add_patch(Polygon([(0.6, y1), (0.6 + w, y1), (0.6 + w, y1 - 3.0), (0.6 + w - 1.2, y1 - 4.2), (0.6, y1 - 4.2)],
                             closed=True, fc="white", ec="#8A8A8A", lw=0.9))
        ax.text(2.0, y1 - 2.1, title, fontsize=fs + 0.5, fontweight="bold", va="center")

    def box(cx, cy, w, h, text, dashed=False):
        ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc=BOX_FC, ec=BOX_EC, lw=1.0,
                               ls="--" if dashed else "-"))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, linespacing=1.15)

    def para(cx, cy, w, h, text):
        s = 2.2
        ax.add_patch(Polygon([(cx - w / 2 + s, cy + h / 2), (cx + w / 2 + s, cy + h / 2), (cx + w / 2 - s, cy - h / 2),
                              (cx - w / 2 - s, cy - h / 2)], closed=True, fc=BOX_FC, ec=BOX_EC, lw=1.0))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs)

    def oval(cx, cy, text, w=13, h=3.4):
        ax.add_patch(Ellipse((cx, cy), w, h, fc="#F1F1F1", ec="#555555", lw=1.0))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs)

    def diamond(cx, cy, w, h, text):
        ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)], closed=True,
                             fc=DIA_FC, ec=DIA_EC, lw=1.0))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, fontweight="bold", linespacing=1.1)

    def line(pts, arrow=True, label=None, lpos=None, ha="left"):
        for (x1, y1), (x2, y2) in zip(pts[:-2], pts[1:-1]):
            ax.plot([x1, x2], [y1, y2], color=LINE, lw=1.0)
        (x1, y1), (x2, y2) = pts[-2], pts[-1]
        if arrow:
            ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8, color=LINE, lw=1.0,
                                         shrinkA=0, shrinkB=0))
        else:
            ax.plot([x1, x2], [y1, y2], color=LINE, lw=1.0)
        if label:
            ax.text(lpos[0], lpos[1], label, fontsize=fs, style="italic", ha=ha, va="center", color="#333333")

    # Step 1
    lane(98.5, 131.4, "Step 1: Scope check")
    oval(50, 128.2, "Start")
    para(50, 123.4, 26, 3.6, "User question")
    line([(50, 126.5), (50, 125.2)])
    box(50, 115.6, 56, 10.0, "Controller applies keyword rules:\nstock price, recipe, code ... → out of scope\n"
                            "compare, mechanism ... → multi-hop\nall other medical questions → factual")
    line([(50, 121.6), (50, 120.6)])
    diamond(50, 106.0, 30, 7.4, "Question\ntype?")
    line([(50, 110.6), (50, 109.7)])
    para(17, 106.0, 16, 3.6, "Refusal")
    line([(35, 106.0), (25.2, 106.0)], label="out of scope", lpos=(26.0, 103.4))
    oval(17, 101.0, "End", w=11, h=3.2)
    line([(17, 104.2), (17, 102.6)])

    # Step 2
    lane(83.0, 97.5, "Step 2: Retrieval (re-ranked)")
    box(38, 88.6, 40, 6.6, "Weighted hybrid RRF (BM25 + dense)\n+ bge-reranker-base, top 5")
    box(80, 88.6, 30, 6.6, "Iterative retrieval, up to 3\nrounds + bge-reranker-base")
    line([(50, 102.3), (50, 91.9)], label="factual", lpos=(51.0, 99.6))
    line([(65, 106.0), (80, 106.0), (80, 91.9)], label="multi-hop", lpos=(66.5, 108.0))
    line([(38, 85.3), (38, 84.0), (50, 84.0)], arrow=False)
    line([(80, 85.3), (80, 84.0), (50, 84.0)], arrow=False)

    # Step 3
    lane(50.0, 82.0, "Step 3: Evidence grading (CRAG)")
    line([(50, 84.0), (50, 77.6)])
    diamond(50, 73.3, 40, 8.6, "Closest chunk\nsimilarity < 0.74?")
    diamond(50, 59.0, 40, 8.6, "One chunk covers ≥ 60%\nof query terms?")
    line([(50, 69.0), (50, 63.3)], label="no", lpos=(51.0, 66.0))
    box(14, 59.0, 20, 6.4, "Add missing terms,\nre-retrieve once")
    line([(30.0, 59.0), (24.0, 59.0)], label="no", lpos=(25.2, 61.0))
    line([(14, 55.8), (14, 52.0), (50, 52.0)], arrow=False, label="merge and continue", lpos=(15.0, 53.4))

    # Step 4
    lane(30.5, 49.0, "Step 4: Score check")
    line([(50, 54.7), (50, 43.8)], label="yes", lpos=(51.0, 51.0))
    diamond(50, 39.6, 40, 8.2, "Best retrieval score\n≥ threshold?")
    para(84, 39.6, 18, 3.8, "Abstain")
    line([(70, 39.6), (74.8, 39.6)], label="no", lpos=(71.0, 41.8))
    line([(70, 73.3), (84, 73.3), (84, 41.5)], label="yes", lpos=(85.0, 62.0))
    oval(84, 34.0, "End", w=11, h=3.2)
    line([(84, 37.7), (84, 35.6)])

    # Step 5 and 6
    lane(0.6, 29.5, "Step 5: Answer")
    line([(50, 35.5), (50, 24.6)], label="yes", lpos=(51.0, 31.5))
    box(50, 21.2, 46, 6.6, "qwen2.5:7b answers from the retrieved\nchunks only (JSON with citations)")
    box(50, 9.0, 60, 7.6, "Step 6 (optional high-safety mode): NLI check removes\nanswer sentences not entailed by the cited chunks",
        dashed=True)
    line([(50, 17.9), (50, 12.8)], label="optional", lpos=(51.0, 15.4))
    oval(88, 21.2, "End", w=11, h=3.2)
    line([(73, 21.2), (82.5, 21.2)])
    fig.savefig(OUT / "fig2_architecture.png", dpi=300, facecolor="white")
    plt.close(fig)


def architecture_horizontal() -> None:
    """Same pipeline as architecture(), drawn left to right with one column per step."""
    fig = plt.figure(figsize=(12.75, 5.4), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 236)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fs = 10

    def lane(x0, x1, title):
        ax.add_patch(Rectangle((x0, 1), x1 - x0, 98, fill=False, ec="#8A8A8A", lw=0.9))
        w = 3.0 + 1.2 * len(title)
        ax.add_patch(Polygon([(x0, 99), (x0 + w, 99), (x0 + w, 95.2), (x0 + w - 1.5, 93.7), (x0, 93.7)],
                             closed=True, fc="white", ec="#8A8A8A", lw=0.9))
        ax.text(x0 + 1.5, 96.4, title, fontsize=fs + 0.5, fontweight="bold", va="center")

    def box(cx, cy, w, h, text, dashed=False):
        ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc=BOX_FC, ec=BOX_EC, lw=1.0,
                               ls="--" if dashed else "-"))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, linespacing=1.2)

    def para(cx, cy, w, h, text):
        s = 2.0
        ax.add_patch(Polygon([(cx - w / 2 + s, cy + h / 2), (cx + w / 2 + s, cy + h / 2), (cx + w / 2 - s, cy - h / 2),
                              (cx - w / 2 - s, cy - h / 2)], closed=True, fc=BOX_FC, ec=BOX_EC, lw=1.0))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs)

    def oval(cx, cy, text, w=14, h=5):
        ax.add_patch(Ellipse((cx, cy), w, h, fc="#F1F1F1", ec="#555555", lw=1.0))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs)

    def diamond(cx, cy, w, h, text):
        ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)], closed=True,
                             fc=DIA_FC, ec=DIA_EC, lw=1.0))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, fontweight="bold", linespacing=1.15)

    def line(pts, arrow=True, label=None, lpos=None, ha="left", va="center"):
        for (x1, y1), (x2, y2) in zip(pts[:-2], pts[1:-1]):
            ax.plot([x1, x2], [y1, y2], color=LINE, lw=1.0)
        (x1, y1), (x2, y2) = pts[-2], pts[-1]
        if arrow:
            ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8, color=LINE, lw=1.0,
                                         shrinkA=0, shrinkB=0))
        else:
            ax.plot([x1, x2], [y1, y2], color=LINE, lw=1.0)
        if label:
            ax.text(lpos[0], lpos[1], label, fontsize=fs, style="italic", ha=ha, va=va, color="#333333",
                    linespacing=1.1)

    # Step 1: scope check (column, top to bottom)
    lane(1, 46.5, "Step 1: Scope check")
    oval(22, 89, "Start")
    para(22, 80.5, 24, 5.5, "User question")
    line([(22, 86.5), (22, 83.25)])
    box(22, 63, 36, 25, "Controller applies\nkeyword rules:\nstock price, recipe, code ...\n→ out of scope\n"
                        "compare, mechanism ...\n→ multi-hop\nother medical → factual")
    line([(22, 77.75), (22, 75.5)])
    diamond(22, 39, 24, 13, "Question\ntype?")
    line([(22, 50.5), (22, 45.5)])
    para(22, 19, 18, 5.5, "Refusal")
    line([(22, 32.5), (22, 21.75)], label="out of scope", lpos=(23.2, 27.5))
    oval(22, 7.5, "End", w=12, h=4.6)
    line([(22, 16.25), (22, 9.8)])
    line([(34, 39), (42, 39), (42, 74), (59, 74)], label="factual", lpos=(47.8, 76.3))
    line([(42, 39), (42, 26), (59, 26)], label="multi-hop", lpos=(47.8, 28.3))

    # Step 2: retrieval
    lane(47.5, 94.5, "Step 2: Retrieval (re-ranked)")
    box(75, 74, 32, 13, "Weighted hybrid RRF\n(BM25 + dense)\n+ bge-reranker-base, top 5")
    box(75, 26, 32, 13, "Iterative retrieval,\nup to 3 rounds\n+ bge-reranker-base")

    # Step 3: evidence grading (CRAG)
    lane(95.5, 147.5, "Step 3: Evidence grading (CRAG)")
    line([(91, 74), (102, 74)])
    line([(91, 26), (98, 26), (98, 74)], arrow=False)
    diamond(122, 74, 40, 15, "Closest chunk\nsimilarity < 0.74?")
    diamond(122, 46, 44, 17, "One chunk covers ≥ 60%\nof query terms?")
    line([(122, 66.5), (122, 54.5)], label="no", lpos=(123.2, 60.5))
    box(122, 21, 30, 10, "Add missing terms,\nre-retrieve once")
    line([(122, 37.5), (122, 26)], label="no", lpos=(123.2, 31.8))
    line([(137, 21), (151, 21), (151, 46)], arrow=False, label="merge and\ncontinue", lpos=(138.2, 16.8), va="top")

    # Step 4: score check
    lane(148.5, 193.5, "Step 4: Score check")
    line([(144, 46), (152, 46), (152, 46), (154, 46)], label="yes", lpos=(139.5, 49.8))
    diamond(173, 46, 38, 18, "Best retrieval score\n≥ threshold?")
    para(173, 74, 18, 5.5, "Abstain")
    line([(142, 74), (163.5, 74)], label="yes", lpos=(138.5, 76.6))
    line([(173, 55), (173, 71.25)], label="no", lpos=(174.2, 63))
    oval(173, 86.5, "End", w=12, h=4.6)
    line([(173, 76.75), (173, 84.2)])

    # Step 5 (and optional Step 6): answer
    lane(194.5, 235, "Step 5: Answer")
    line([(192, 46), (199, 46)], label="yes", lpos=(186.5, 50.6))
    box(215.5, 46, 33, 13, "qwen2.5:7b answers from\nthe retrieved chunks only\n(JSON with citations)")
    oval(215.5, 70, "End", w=12, h=4.6)
    line([(215.5, 52.5), (215.5, 67.7)])
    box(215.5, 19, 37, 19, "Step 6 (optional high-safety\nmode): NLI check removes\nanswer sentences not\n"
                          "entailed by the cited chunks", dashed=True)
    line([(215.5, 39.5), (215.5, 28.5)], label="optional", lpos=(216.7, 34))
    fig.savefig(OUT / "fig2_architecture_horizontal.png", dpi=300, facecolor="white")
    plt.close(fig)


def fusion_chart(out_name: str = "fig5_fusion_rerank.png") -> None:
    rows = [  # label, Hit@5 (360 development questions), group
        ("BM25 only", 66.4, 0),
        ("Dense (nomic-embed-text) only", 65.3, 0),
        ("RRF, equal weights (1 : 1)", 71.4, 1),
        ("RRF, weights 0.3 : 0.7", 71.7, 1),
        ("RRF, weights 0.7 : 0.3", 70.0, 1),
        ("RRF + MiniLM-L6 cross-encoder", 69.7, 2),
        ("RRF + MedCPT cross-encoder", 74.7, 2),
        ("RRF + bge-reranker-base (selected)", 79.2, 3),
    ]
    colors = {0: "#B8BCC4", 1: "#7FA7D9", 2: "#9FB8D8", 3: "#1F5FAD"}
    fig, ax = plt.subplots(figsize=(9.0, 4.6), dpi=300)
    ys = list(range(len(rows)))[::-1]
    for y, (label, v, g) in zip(ys, rows):
        ax.barh(y, v, color=colors[g], height=0.62)
        ax.text(v + 0.8, y, f"{v:.1f}%", va="center", fontsize=13, fontweight="bold" if g == 3 else "normal")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=13)
    for lbl, (_, _, g) in zip(ax.get_yticklabels(), rows):
        if g == 3:
            lbl.set_fontweight("bold")
    ax.set_xlim(0, 88)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=12, color="#555555")
    ax.set_xlabel("Hit@5 on the development split (360 questions)", fontsize=13)
    ax.grid(axis="x", color="#DDDDDD", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#888888")
    ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[k]) for k in (0, 1, 2, 3)]
    fig.legend(handles, ["Single retriever", "Rank fusion", "Fusion + re-ranker", "Selected configuration"],
               loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=4, frameon=False, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / out_name, dpi=300, facecolor="white")
    plt.close(fig)


def phases() -> None:
    """Figure 1: iteration-wise development phases (pixel layout of the original figure, 3206 x 1080)."""
    W_, H_ = 3206, 1080
    fig = plt.figure(figsize=(W_ / 300, H_ / 300), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_)
    ax.set_ylim(H_, 0)
    ax.axis("off")
    from matplotlib.patches import FancyBboxPatch
    font = "DejaVu Sans"
    blue, blue_fc, green, green_fc = "#1F6BC4", "#EAF2FB", "#2E8B4E", "#EAF6EC"
    blue_t, green_t = "#1F4E8C", "#1E6B3A"

    def card(x0, x1, y0, y1, ec, fc, tc, phase, title, sub, result):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=22",
                                    ec=ec, fc=fc, lw=2.4))
        tx = x0 + 38
        ax.text(tx, y0 + 70, phase, fontsize=11.5, fontweight="bold", color=tc, va="center", family=font)
        ax.text(tx, y0 + 122, title, fontsize=9.5, fontweight="bold", color="#1A1A1A", va="center", family=font)
        lines = sub.split("\n")
        for i, s in enumerate(lines):
            ax.text(tx, y0 + 170 + 46 * i, s, fontsize=9, color="#1A1A1A", va="center", family=font)
        div = y0 + 170 + 46 * (len(lines) - 1) + 30
        ax.plot([x0, x1], [div, div], color=ec, lw=1.4)
        for i, s in enumerate(result.split("\n")):
            ax.text(tx, div + 45 + 46 * i, s, fontsize=9, style="italic", color="#1A1A1A", va="center", family=font)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=26, color="#37474F", lw=3.0,
                                     shrinkA=0, shrinkB=0))

    card(435, 1078, 20, 380, blue, blue_fc, blue_t, "Phase 0", "MCQ baseline", "MedQA-US, 1,273 questions",
         "Hybrid RRF 48.63% vs\nLLM-only 45.64%")
    card(1218, 1908, 20, 380, blue, blue_fc, blue_t, "Phase A", "Corpus and benchmark", "18 textbooks, 125,847 chunks",
         "500 questions\n(400 dev / 100 test)")
    card(2050, 2750, 20, 380, blue, blue_fc, blue_t, "Phase B", "Subjective baselines", "LLM-only, BM25, dense, hybrid",
         "Judged scores withdrawn;\nRAGChecker adopted")
    card(2070, 2732, 505, 865, green, green_fc, green_t, "Phase C", "Chunking and indexing", "Chunk size, storage, index",
         "Sentence chunks 3.8× faster;\noriginal chunks kept")
    card(1248, 1930, 505, 865, green, green_fc, green_t, "Phase D", "Advanced retrieval",
         "Hybrid, iterative, hierarchical,\nCRAG, controller, re-ranker", "Re-ranked Hit@5 0.8111")
    card(500, 1108, 505, 865, green, green_fc, green_t, "Phase E", "Evaluation and delivery",
         "RAGChecker, paper-setup\ncomparison, web interface", "Claim F1 31.4 vs paper 25.6")
    arrow(1078, 200, 1218, 200)
    arrow(1908, 200, 2050, 200)
    arrow(2400, 380, 2400, 505)
    arrow(2070, 685, 1930, 685)
    arrow(1248, 685, 1108, 685)
    ax.add_patch(FancyBboxPatch((38, 930), 3112, 92, boxstyle="round,pad=0,rounding_size=22", ec="#111111", fc="white",
                                lw=2.0))
    ax.add_patch(Rectangle((60, 945), 68, 52, fc=blue_fc, ec="none"))
    ax.add_patch(Rectangle((78, 960), 32, 30, fc=blue, ec="none"))
    ax.text(145, 976, "Data and baselines", fontsize=9.5, va="center", family=font)
    ax.add_patch(Rectangle((645, 945), 68, 52, fc=green_fc, ec="none"))
    ax.add_patch(Rectangle((663, 960), 32, 30, fc=green, ec="none"))
    ax.text(730, 976, "Optimisation, advanced retrieval and evaluation", fontsize=9.5, va="center", family=font)
    ax.text(3125, 976, "Each phase freezes its results as the baseline for the next", fontsize=9.5, va="center",
            ha="right", family=font)
    fig.savefig(OUT / "fig1_phases.png", dpi=300, facecolor="white")
    plt.close(fig)


def slide_claim_charts() -> None:
    """Two-panel bar chart for the presentation: hallucination and claim F1 on the 90 answerable test questions."""
    rows = [("LLM-only", 82.3, 17.8, "#A6A6A6"), ("BM25 + Llama 8B\n(paper setup)", 27.9, 25.6, "#7F7F7F"),
            ("Hybrid RRF", 29.3, 29.4, "#3A3A3A"), ("Iterative", 24.9, 31.4, "#C8202F"),
            ("CRAG", 23.4, 25.9, "#3A3A3A"), ("Controller", 24.7, 28.3, "#3A3A3A")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=300)
    for ax, idx, title, best in ((axes[0], 1, "Hallucinated claims (%) — lower is better", "CRAG"),
                                 (axes[1], 2, "Claim F1 (%) — higher is better", "Iterative")):
        ys = list(range(len(rows)))[::-1]
        for y, r in zip(ys, rows):
            color = "#C8202F" if r[0] == best else ("#A6A6A6" if r[0] == "LLM-only" else
                                                     "#7F7F7F" if "paper" in r[0] else "#3A3A3A")
            ax.barh(y, r[idx], color=color, height=0.62)
            ax.text(r[idx] + 1.0, y, f"{r[idx]:.1f}", va="center", fontsize=12)
        ax.set_yticks(ys)
        ax.set_yticklabels([r[0] for r in rows], fontsize=12)
        ax.set_title(title, fontsize=14, pad=10)
        ax.set_xlim(0, (92 if idx == 1 else 38))
        ax.set_xticks([])
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.tight_layout(w_pad=4)
    fig.savefig(OUT / "slide_claim_charts.png", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    architecture_horizontal()
    fusion_chart()
    phases()
    with plt.rc_context({"font.family": "Calibri"}):  # presentation versions match the deck's Calibri text
        fusion_chart("deck_fusion_rerank.png")
        slide_claim_charts()
    print("wrote", OUT)

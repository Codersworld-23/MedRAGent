"""Apply the v4 project status to the Canva deck PDF (text redaction + redraw, matching fonts)."""
import sys
import fitz

SRC, OUT, ASSETS = sys.argv[1], sys.argv[2], sys.argv[3]
FONTS = {"cal": "C:/Windows/Fonts/calibri.ttf", "calb": "C:/Windows/Fonts/calibrib.ttf",
         "cam": "C:/Windows/Fonts/cambria.ttc", "camb": "C:/Windows/Fonts/cambriab.ttf"}
FO = {k: fitz.Font(fontfile=v) for k, v in FONTS.items()}
DARK, GREY, RED = (0x1e / 255,) * 3, (0x6e / 255,) * 3, (0xc8 / 255, 0x20 / 255, 0x2f / 255)
BLACK, WHITE, HDR, SHADE, RULE = (0, 0, 0), (1, 1, 1), (0x1f / 255,) * 3, (0xf2 / 255,) * 3, (0xb8 / 255,) * 3
WARN = []

doc = fitz.open(SRC)


def lines(page):
    out = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            t = "".join(s["text"] for s in l["spans"]).strip()
            if t:
                out.append({"rect": fitz.Rect(l["bbox"]), "text": t, "origin": l["spans"][0]["origin"],
                            "size": l["spans"][0]["size"]})
    return out


class Slide:
    def __init__(self, n):
        self.n, self.p = n, doc[n - 1]
        self.ls = lines(self.p)

    # ---- removal -------------------------------------------------------------------------
    def kill(self, *starts, region=None):
        hits = [l for l in self.ls if any(l["text"].startswith(s) for s in starts)
                and (region is None or fitz.Rect(region).intersects(l["rect"]))]
        if len(hits) < len(starts):
            WARN.append(f"slide {self.n}: matched {len(hits)} of {starts}")
        for l in hits:
            r = fitz.Rect(l["rect"]); r.y0 += 1.5; r.y1 -= 1.5
            self.p.add_redact_annot(r, fill=False)
        return sorted(hits, key=lambda l: (l["rect"].y0, l["rect"].x0))

    def kill_region(self, rect):
        hits = [l for l in self.ls if fitz.Rect(rect).contains(l["rect"].tl + (1, 1))]
        for l in hits:
            self.p.add_redact_annot(l["rect"], fill=False)
        return sorted(hits, key=lambda l: (l["rect"].y0, l["rect"].x0))

    def commit(self):
        self.p.apply_redactions(images=fitz.PDF_REDACT_IMAGE_NONE, graphics=fitz.PDF_REDACT_LINE_ART_NONE)

    def white(self, rect, color=WHITE):
        self.p.draw_rect(fitz.Rect(rect), color=None, fill=color, overlay=True)

    # ---- drawing -------------------------------------------------------------------------
    def layout(self, runs, size, width):
        if isinstance(runs, str):
            runs = [(runs, None, None)]
        words = []
        for text, font, color in runs:
            for i, w in enumerate(text.split(" ")):
                if w:
                    words.append((w, font, color))
        out, cur, curw = [], [], 0.0
        for w, f, c in words:
            ww = FO[f or self.font].text_length(w, size)
            sp = FO[f or self.font].text_length(" ", size) if cur else 0
            if cur and curw + sp + ww > width:
                out.append(cur); cur, curw = [], 0.0; sp = 0
            cur.append((w, f, c, ww)); curw += sp + ww
        if cur:
            out.append(cur)
        return out

    def write(self, x, base, runs, size, font="cal", color=DARK, width=2000, lead=None, align="l", maxlines=None):
        self.font = font
        lead = lead or size * 1.2
        ls = self.layout(runs, size, width)
        if maxlines and len(ls) > maxlines:
            WARN.append(f"slide {self.n}: {len(ls)} lines > {maxlines}: {runs if isinstance(runs, str) else runs[0][0]}")
        for i, ln in enumerate(ls):
            tot = sum(w[3] for w in ln) + sum(FO[w[1] or font].text_length(" ", size) for w in ln[1:])
            cx = x if align == "l" else (x - tot / 2 if align == "c" else x - tot)
            y = base + i * lead
            # merge consecutive words with the same style
            j = 0
            while j < len(ln):
                f, c = ln[j][1] or font, ln[j][2] or color
                k = j
                while k + 1 < len(ln) and (ln[k + 1][1] or font) == f and (ln[k + 1][2] or color) == c:
                    k += 1
                chunk = " ".join(w[0] for w in ln[j:k + 1]) + (" " if k + 1 < len(ln) else "")
                self.p.insert_text((cx, y), chunk, fontname=f, fontfile=FONTS[f], fontsize=size, color=c)
                cx += FO[f].text_length(chunk, size)
                j = k + 1
        return base + (len(ls) - 1) * lead

    def top(self, t, size, font="cal"):  # baseline for a line whose box starts at t
        return t + size * (0.75 if font.startswith("cal") else 0.80)

    def bullets(self, x, base, items, size, width, lead, gap, color=DARK, mark="• ", indent=None):
        ind = indent if indent is not None else FO["cal"].text_length(mark, size)
        y = base
        for it in items:
            self.p.insert_text((x, y), mark.strip(), fontname="cal", fontfile=FONTS["cal"], fontsize=size, color=color)
            y = self.write(x + ind, y, it, size, color=color, width=width - ind, lead=lead) + lead + gap
        return y

    def title(self, text, cx=460):
        old = self.kill("", region=(80, 25, 840, 70))
        self.commit()
        self.write(cx, old[0]["origin"][1], text, 26, font="camb", align="c")

    def table(self, top, hdr_h, row_h, cols, header, rows, size=13, hsize=None, shade=(), styles=None):
        """cols: list of (x, align) where x is left edge for 'l' or centre for 'c'."""
        hsize = hsize or size
        styles = styles or {}
        self.p.draw_rect(fitz.Rect(38, top, 922, top + hdr_h), color=None, fill=HDR, overlay=True)
        for (x, al), h in zip(cols, header):
            hl = h.split("\n")
            y0 = top + hdr_h / 2 - (len(hl) * hsize * 1.1) / 2 + hsize * 0.8
            for i, s in enumerate(hl):
                self.write(x, y0 + i * hsize * 1.1, s, hsize, color=WHITE, align=al)
        y = top + hdr_h
        for ri, row in enumerate(rows):
            if ri in shade:
                self.p.draw_rect(fitz.Rect(38, y, 922, y + row_h), color=None, fill=SHADE, overlay=True)
            for ci, ((x, al), cell) in enumerate(zip(cols, row)):
                font, color = styles.get((ri, ci), styles.get((ri, None), ("cal", DARK)))
                cl = cell.split("\n")
                y0 = y + row_h / 2 - (len(cl) * size * 1.15) / 2 + size * 0.82
                for i, s in enumerate(cl):
                    self.write(x, y0 + i * size * 1.15, s, size, font=font, color=color, align=al)
            if ri not in shade:
                self.p.draw_rect(fitz.Rect(43.2, y + row_h - 0.4, 916.2, y + row_h + 0.35), color=None, fill=RULE,
                                 overlay=True)
            y += row_h
        return y

    def replace_images_in(self, rect):
        for info in self.p.get_image_info(xrefs=True):
            if fitz.Rect(rect).contains(fitz.Rect(info["bbox"])) and info["xref"]:
                self.p.delete_image(info["xref"])


# ================================================================ slide 4: objective 5
s = Slide(4)
old = s.kill("Score every system", "level RAGChecker", "PubMedQA, compare", "published work and ship", "with a retrieval trace")
s.commit()
s.write(650, old[0]["origin"][1], "Score every system with claim-level RAGChecker, compare it with the paper's "
        "setup on our questions and ship a web UI with a retrieval trace.", 17, width=245, lead=20.3, align="c",
        maxlines=5)

# ================================================================ slide 5: Figure 1
s = Slide(5)
s.replace_images_in((40, 90, 662, 322))
s.white((43, 94, 659, 318))
s.p.insert_image(fitz.Rect(43, 94, 659, 318), filename=f"{ASSETS}/fig1_phases.png", keep_proportion=True)

# ================================================================ slide 9: G3 / G4 responses
s = Slide(9)
g3 = s.kill("Out-of-scope controls in the benchmark", "coverage gate and score")
g4 = s.kill("Eight systems on one", "set, one generator", "tests.")
s.commit()
s.write(515, g3[0]["origin"][1], "Out-of-scope controls in the benchmark; a CRAG similarity gate (< 0.74) and "
        "score thresholds trigger abstention.", 17, width=390, lead=20, maxlines=3)
s.write(515, g4[0]["origin"][1], "Six systems on one frozen 100-question test set, one generator (qwen2.5:7b), "
        "the RAGChecker paper's setup reproduced, paired statistical tests.", 17, width=390, lead=20, maxlines=4)

# ================================================================ slide 10: flow bullets
s = Slide(10)
old = s.kill_region((595, 135, 915, 356))
s.commit()
s.bullets(600, old[0]["origin"][1], [
    "Controller classifies the question as out-of-scope, factual or multi-hop.",
    "Factual → equal-weight hybrid RRF; multi-hop → iterative retrieval, up to 3 rounds.",
    "A bge-reranker-base cross-encoder re-ranks the top 20 candidates and keeps the best 5.",
    "CRAG gate: closest-chunk similarity < 0.74 → abstain; one chunk covering ≥ 60% → cited answer; "
    "otherwise one re-retrieval.",
    "Optional fact-check: an NLI model removes sentences the cited chunks do not support.",
], 14, width=312, lead=16.8, gap=6)

# ================================================================ slide 12: fusion paragraph
s = Slide(12)
old = s.kill_region((44, 366, 452, 480))
s.commit()
s.write(47, old[0]["origin"][1], "Reciprocal Rank Fusion + re-ranking", 21, font="calb")
s.write(47, old[1]["origin"][1], "k = 60. Fusion beat both single retrievers on the development split; the "
        "advanced systems re-rank the top 20 equal-weight RRF candidates with bge-reranker-base, and keep the "
        "fusion scores for abstention.", 18, width=400, lead=21, maxlines=5)

# ================================================================ slide 13: CRAG incorrect rule
s = Slide(13)
old = s.kill("collective coverage < 0.35")
s.commit()
s.write(626, old[0]["origin"][1], "closest-chunk similarity < 0.74", 16)

# ================================================================ slide 14: controller steps
s = Slide(14)
r2 = s.kill("Factual→ weighted hybrid", "call counts against")
r3 = s.kill("Compute coverage (Eq. 3.5)", "corrective re-retrieval on AMBIGUOUS")
r5 = s.kill("Prompt llama3.2", "citations, evidence status")
gen = s.kill("One generator for every system", "llama3.2, answering", "supplied passages", "to the retrieved set")
lab = s.kill("equal-weight hybrid weighted", "fusion (advanced)")
s.commit()
s.write(94, r2[0]["origin"][1], "Factual → hybrid (Eq. 3.3), multi-hop → iterative; bge-reranker-base re-ranks "
        "the candidates. Every call counts against the budget of four.", 14, font="calb", width=480, lead=17,
        maxlines=2)
s.write(94, r3[0]["origin"][1], "Abstain if the closest chunk's similarity is below 0.74; otherwise compute "
        "coverage (Eq. 3.5): accept CORRECT, one re-retrieval on AMBIGUOUS.", 14, font="calb", width=480, lead=17,
        maxlines=2)
s.write(94, r5[0]["origin"][1], "Prompt qwen2.5:7b with the retrieved chunks only; return JSON with citations, "
        "evidence status, limitations and an audit of every step.", 14, font="calb", width=480, lead=17, maxlines=2)
s.write(626, gen[0]["origin"][1], "One generator for every system: qwen2.5:7b, answering only from the retrieved "
        "passages. An optional NLI fact-check removes unsupported sentences.", 15, width=268, lead=18, maxlines=5)
s.write(702, lab[0]["origin"][1], "equal-weight hybrid", 15, color=GREY)
s.write(702, lab[1]["origin"][1], "re-ranked (advanced)", 15, color=GREY)

# ================================================================ slide 15: drop PubMedQA row
s = Slide(15)
s.kill("PubMedQA (pqa_labeled)", "100 questions", "External validation", "Yes / no / maybe", region=(40, 378, 920, 416))
s.commit()
s.white((43, 407.5, 917, 411.5))

# ================================================================ slide 16: unit tests
s = Slide(16)
n = s.kill("71", region=(700, 270, 800, 325))
t = s.kill("unit tests: loader", "chunking, CRAG, controller", "RAGChecker metrics", region=(700, 318, 930, 372))
s.commit()
s.write(n[0]["origin"][0], n[0]["origin"][1], "78", 38, font="cam", color=RED)
s.write(717, t[0]["origin"][1], "unit tests: loader, retrievers, chunking, re-ranking, CRAG, controller, "
        "RAGChecker metrics", 14, color=GREY, width=195, lead=16.7, maxlines=4)

# ================================================================ slide 17: not-adopted note
s = Slide(17)
old = s.kill("The passage-level benchmark", "original chunks; moving", "chunks is listed")
s.commit()
s.write(670, old[0]["origin"][1], "Not adopted for answering: on development questions, answer F1 fell from 0.302 "
        "to 0.218 with sentence-aware chunks, so the benchmark keeps the original chunks.", 13, color=GREY,
        width=242, lead=15, maxlines=6)

# ================================================================ slide 18: module table
s = Slide(18)
h = s.kill("Weights 0.3 : 0.7, k = 60")
r = s.kill("ms-marco-MiniLM-L-6-v2")
c = s.kill("Coverage thresholds 0.35")
rr = s.kill("Cross-encoder reranking")
st = s.kill("Stack Python 3.14", "Server-Sent Events")
ui = [l for l in s.ls if l["text"] == "ui/server.py"][0]
s.commit()
s.write(611, h[0]["origin"][1], "Equal weights, k = 60; top 20 to the re-ranker", 12)
s.write(611, r[0]["origin"][1], "bge-reranker-base on the top 20 candidates", 12)
s.write(611, c[0]["origin"][1], "Similarity gate 0.74; single-chunk coverage 0.60", 12)
s.write(279, rr[0]["origin"][1], "Cross-encoder re-ranking", 12)
yb = ui["origin"][1] + 25.6
s.write(49, yb, "src/verify.py", 12)
s.write(279, yb, "Optional sentence-level fact-check", 12)
s.write(611, yb, "DeBERTa-v3 NLI; abstain if no sentence is supported", 12)
s.p.draw_rect(fitz.Rect(43.2, 452.6, 916.2, 453.35), color=None, fill=RULE, overlay=True)
s.write(43, 476, "Stack Python 3.14 · rank-bm25 · faiss-cpu · sentence-transformers · Ollama serving qwen2.5:7b "
        "(generator), llama3.2 (evaluation) and nomic-embed-text locally (no query leaves the machine) · FastAPI + "
        "Server-Sent Events", 13, width=870, lead=15, maxlines=2)

# ================================================================ slide 20: metrics
s = Slide(20)
s.kill("(5.5) Macro-F1 for PubMedQA", "classes.")
s.commit()
s.replace_images_in((580, 280, 820, 350))
s.white((585, 284, 812, 346))
y = s.write(520, 300, [("(5.5) RAGChecker claim-level metrics", "calb", None)], 13)
y = s.write(520, y + 19, [("Overall: ", "calb", None), ("precision, recall, F1", None, None)], 13, width=390)
y = s.write(520, y + 17, [("Retriever: ", "calb", None), ("claim recall, context precision", None, None)], 13,
            width=390)
y = s.write(520, y + 17, [("Generator: ", "calb", None), ("context utilisation, noise sensitivity (relevant / "
                          "irrelevant), hallucination, self-knowledge, faithfulness", None, None)], 13, width=390,
            lead=16)

# ================================================================ slide 22: fusion + re-ranking ablation
s = Slide(22)
fx = s.kill("Fix: prompt corrected", "set, answers rescored")
s.kill_region((440, 92, 925, 470))
s.commit()
s.replace_images_in((440, 92, 925, 470))
s.white((440, 92, 925, 470))
s.write(43, fx[0]["origin"][1], "Fix: prompt corrected, all systems regenerated on the test set, answers rescored "
        "with RAGChecker (5.5).", 14, width=368, lead=16.5, maxlines=2)
s.p.insert_image(fitz.Rect(452, 96, 916, 336), filename=f"{ASSETS}/deck_fusion_rerank.png", keep_proportion=True)
s.write(684, 352, "Figure 6: Fusion and re-ranking ablation, development split (Hit@5)", 12, color=GREY, align="c")
s.write(454, 384, "Every fusion setting beat both single retrievers. A general cross-encoder did not help (0.697); "
        "MedCPT reached 0.747 and bge-reranker-base 0.792 (≈5.9 s per question on the CPU), so bge was adopted "
        "for all advanced systems.", 13, width=455, lead=15.5, maxlines=4)

# ================================================================ slide 23: frozen comparison
s = Slide(23)
s.kill_region((36, 80, 925, 500))
s.title("Frozen comparison of the final systems", cx=441)
s.white((36, 84, 924, 352))
cols = [(49, "l"), (330, "c"), (418, "c"), (506, "c"), (596, "c"), (688, "c"), (786, "c"), (878, "c")]
rows = [
    ["LLM-only (qwen2.5:7b)", "–", "–", "–", "0.0000", "0.0%", "0 / 10", "41.6"],
    ["BM25 + Llama 3.1 8B (paper setup)", "0.6556", "0.6222", "0.5717", "0.8817", "3.3%", "1 / 10", "41.3"],
    ["Hybrid RRF (equal weights)", "0.7556", "0.7167", "0.5993", "0.9083", "1.1%", "3 / 10", "12.8"],
    ["Iterative + re-ranker", "0.8111", "0.7667", "0.7106", "0.9583", "1.1%", "1 / 10", "24.6"],
    ["CRAG + re-ranker", "0.8000", "0.7556", "0.7065", "0.8442", "6.7%", "8 / 10", "17.6"],
    ["Agentic controller + re-ranker", "0.8111", "0.7611", "0.7087", "0.8483", "6.7%", "7 / 10", "20.4"],
]
st = {(4, 6): ("cal", RED), (5, 6): ("cal", RED), (3, 1): ("cal", RED), (5, 1): ("cal", RED)}
end = s.table(85, 40, 29, cols, ["System", "Hit@5", "Recall@5", "MRR", "Lexical faith.", "Abstained",
                                 "Out-of-scope\ndeclined", "Latency (s)"], rows, size=14, hsize=13.5, shade=(3,),
              styles=st)
s.write(480, end + 15, "Table 4: Comparison of the final systems on the frozen test set (100 questions)", 12,
        color=GREY, align="c")
for x, head, body in [
    (43, "Re-ranking leads retrieval", "Iterative + re-ranker reaches Hit@5 0.8111 and MRR 0.7106, 15.6 points "
     "above BM25 in Hit@5."),
    (343, "Safety without over-abstaining", "CRAG and the controller declined 8 and 7 of the 10 out-of-scope "
     "questions, abstaining on only 6.7% of answerable ones."),
    (642, "Faithful citations", "Iterative + re-ranker has the highest lexical citation faithfulness (0.9583) "
     "with 1.1% abstention.")]:
    s.write(x, end + 58, head, 15, font="cam", color=RED)
    s.write(x, end + 78, body, 13, width=272, lead=15, maxlines=3)
s.write(43, end + 150, "Abstained: share of the 90 answerable questions. Latencies were measured on a shared GPU and are "
        "upper bounds; 6 of 600 generations returned errors.", 11, color=GREY)

# ================================================================ slide 24: RAGChecker table
s = Slide(24)
s.kill_region((36, 80, 925, 480))
s.title("Claim-level evaluation with RAGChecker (%)", cx=450)
s.white((36, 84, 924, 404))
cw = (916 - 292) / 11
cols = [(49, "l")] + [(292 + cw * (i + 0.5), "c") for i in range(11)]
hdr = ["System", "Prec.", "Rec.", "F1", "Claim\nrecall", "Context\nprec.", "Context\nutil.", "Noise\nrel. ↓",
       "Noise\nirrel. ↓", "Halluc.\n↓", "Self-\nknow. ↓", "Faith.\n↑"]
rows = [
    ["LLM-only (qwen2.5:7b)", "17.7", "31.4", "17.8", "–", "–", "–", "0.0", "0.0", "82.3", "17.7", "0.0"],
    ["BM25 + Llama 3.1 8B (paper setup)", "27.1", "43.0", "25.6", "42.4", "34.6", "66.4", "28.5", "20.6", "27.9",
     "8.5", "63.6"],
    ["Hybrid RRF", "32.6", "46.2", "29.4", "47.6", "38.9", "65.3", "28.6", "13.9", "29.3", "9.2", "61.5"],
    ["Iterative + re-ranker", "36.8", "45.3", "31.4", "49.3", "40.9", "64.2", "28.2", "15.3", "24.9", "9.5", "65.6"],
    ["CRAG + re-ranker", "30.8", "42.1", "25.9", "48.6", "41.1", "62.5", "32.5", "17.8", "23.4", "7.5", "69.1"],
    ["Controller + re-ranker", "32.9", "43.8", "28.3", "49.3", "41.1", "65.0", "29.4", "17.6", "24.7", "8.0", "67.3"],
    ["Iterative + fact-check", "37.1", "21.9", "16.1", "49.3", "40.9", "32.8", "35.2", "19.0", "14.6", "5.3", "80.1"],
    ["CRAG + fact-check", "31.8", "19.4", "11.7", "48.6", "41.1", "26.9", "42.8", "21.5", "11.9", "3.3", "84.8"],
    ["[7] BM25 + Llama3-8B, BioASQ", "64.1", "34.5", "38.5", "82.1", "39.4", "41.0", "21.6", "5.8", "5.7", "0.5",
     "93.8"],
    ["[7] E5-Mistral + GPT-4, BioASQ", "65.7", "44.0", "46.7", "84.4", "45.2", "50.5", "26.2", "5.9", "2.2", "0.3",
     "97.5"],
]
st = {(8, None): ("cal", GREY), (9, None): ("cal", GREY), (0, 9): ("cal", RED), (3, 3): ("calb", RED),
      (7, 9): ("calb", DARK), (7, 11): ("calb", DARK)}
end = s.table(85, 44, 27, cols, hdr, rows, size=12.5, hsize=12, shade=(3,), styles=st)
s.write(480, end + 15, "Table 5: Claim-level RAGChecker metrics on the 90 answerable test questions (percent)", 12,
        color=GREY, align="c")
s.write(480, end + 33, "Row 2 runs the RAGChecker paper's configuration (BM25 + Llama 3.1 8B) on our questions with "
        "the same extractor and checker, so it is the fair comparison. Rows marked [7] are published BioASQ values "
        "(PubMed corpus, 70B checker), shown for reference only. Our extractor is llama3.2 with a DeBERTa-v3 NLI "
        "checker.", 12, color=GREY, width=860, lead=14, align="c", maxlines=3)

# ================================================================ slide 25: charts and callouts
s = Slide(25)
s.kill_region((36, 80, 925, 495))
s.title("Grounding cuts hallucination and beats the paper's setup", cx=444)
s.replace_images_in((100, 115, 870, 400))
s.white((36, 84, 924, 402))
s.p.insert_image(fitz.Rect(60, 90, 900, 398), filename=f"{ASSETS}/slide_claim_charts.png", keep_proportion=True)
for x, head, col, body in [
    (43, "82.3% → 23.4–29.3%", RED, "hallucinated claims once answers are grounded in the textbooks."),
    (343, "+8.1 to +13.6 F1 points", DARK, "over LLM-only for every RAG system (Wilcoxon + Holm, p ≤ 0.011); "
     "iterative p < 0.001."),
    (642, "Beats the paper's setup", DARK, "Iterative + re-ranker vs BM25 + Llama 3.1 8B: precision +9.7, F1 +5.8, "
     "claim recall +6.9, context precision +6.3 (Holm p ≤ 0.032).")]:
    s.write(x, 425, head, 17, font="cam", color=col)
    s.write(x, 451, body, 13, width=275, lead=15, maxlines=3)

# ================================================================ slide 26: published comparison
s = Slide(26)
s.kill_region((36, 80, 930, 482))
s.title("Comparison with published work", cx=450)
s.replace_images_in((40, 405, 920, 425))
s.white((36, 84, 926, 482))
cols = [(49, "l"), (225, "l"), (351, "l"), (549, "l"), (715, "l")]
rows = [
    ["MedRAG / MIRAGE [2]", "ACL Findings 2024", "MedCorp + RRF / GPT-3.5", "5 MIRAGE tasks (avg.)",
     "71.6% (from 60.7% with CoT)"],
    ["i-MedRAG [3]", "PSB 2025", "MedCorp + iterative / GPT-3.5", "MedQA (USMLE)", "69.68% zero-shot accuracy"],
    ["Self-BioRAG [4]", "Bioinformatics 2024", "Biomedical corpora / 7B–13B", "PubMedQA", "54.6% accuracy"],
    ["CRAG [5]", "arXiv 2024", "Wikipedia + web / T5 evaluator", "PopQA, PubHealth", "Corrective grading baseline"],
    ["MedX.ai Iterative + re-ranker", "This work, 2026", "18 textbooks / qwen2.5:7b", "Frozen subjective test",
     "Hit@5 0.811, Recall@5 0.767"],
    ["MedX.ai Hybrid RRF", "This work, 2026", "DSM-5 / llama3.2", "MedQA-US test (1,273)",
     "48.63% (LLM-only 45.64%)"],
    ["MedX.ai Iterative + re-ranker", "This work, 2026", "18 textbooks / qwen2.5:7b", "Frozen test (RAGChecker)",
     "Claim F1 31.4; halluc. 24.9% (vs 82.3%)"],
]
end = s.table(85, 39, 28.8, cols, ["Method", "Venue / year", "Corpus and backbone", "Benchmark", "Reported result"],
              rows, size=12, shade=(4, 5, 6))
s.write(480, end + 17, "Table 6: Comparison with published medical RAG systems", 12, color=GREY, align="c")
s.write(480, end + 44, "Published systems mostly report multiple-choice accuracy with larger models; MedX.ai reports "
        "retrieval and claim-level quality with a 7B local model, so the figures show the scope of each work, not a "
        "ranking.", 12, color=GREY, width=880, lead=15, align="c", maxlines=2)
s.write(43, end + 100, [("Fair comparison  ", "cal", RED), ("On the same questions with the same checker, MedX.ai "
        "iterative retrieval reaches claim F1 31.4, against 25.6 for the RAGChecker paper's setup (BM25 + Llama 3.1 "
        "8B).", None, None)], 14, width=870, lead=17, maxlines=2)

# ================================================================ slide 27: conclusion
s = Slide(27)
summ = s.kill("MedX.ai grounds llama3.2", "(significant), and grounding")
box = s.kill("A small local model", "policy — although")
s.kill_region((36, 150, 925, 405))
s.commit()
s.white((36, 152, 924, 397.5))
s.write(43, summ[0]["origin"][1], "MedX.ai grounds qwen2.5:7b in 18 MBBS textbooks (125,847 chunks). Retrieval "
        "lifted MedQA-US accuracy from 45.64% to 48.63% (significant), and grounding cut hallucinated claims from "
        "82.3% to 23.4–29.3%.", 16, width=875, lead=18, maxlines=2)
rows = [
    ["Retrieval quality", "Iterative + re-ranker", "Hit@5 0.8111 · Recall@5 0.7667 · MRR 0.7106"],
    ["Claim F1", "Iterative + re-ranker", "31.4 (p < 0.001 vs LLM-only; +5.8 vs paper setup, p = 0.032)"],
    ["Faithfulness and safety", "CRAG · agentic controller", "69.1% · 67.3% faithful; declined 8 and 7 of\n"
     "10 out-of-scope questions"],
    ["Objective accuracy", "Hybrid RRF on MedQA-US", "45.64% → 48.63% (McNemar + Holm, p = 0.020)"],
    ["Efficiency", "Sentence-aware chunking", "3.8× lower median query latency (not adopted:\nanswer F1 0.302 → 0.218)"],
]
s.table(153, 46, 39.4, [(49, "l"), (258, "l"), (517, "l")], ["Criterion", "Best system", "Evidence"], rows,
        size=14.5, hsize=15)
s.write(65, box[0]["origin"][1] - 6, "A local 7B model gives verifiable, textbook-cited answers when combined with "
        "re-ranked retrieval and an abstention policy, and it outperforms the RAGChecker paper's setup on the same "
        "questions, although it remains below published systems that use far larger models.", 16, width=830, lead=19,
        maxlines=3)

# ================================================================ slide 28: limitations
s = Slide(28)
old = s.kill_region((60, 108, 900, 375))
s.commit()
s.bullets(66, old[0]["origin"][1], [
    "The early model-judged scores were withdrawn after they were found to reward defective answers.",
    "RAGChecker here uses a local llama3.2 claim extractor and an NLI checker, and Llama3-8B was reproduced with "
    "Llama 3.1 8B; published BioASQ values use a different corpus and a 70B checker.",
    "Lexical citation faithfulness is a diagnostic; it does not replace clinician review.",
    "Test split only: 90 answerable questions give wide confidence intervals (iterative F1: 25.8–37.2).",
    "The fact-check mode raises faithfulness to 80–85% but roughly halves recall, so it is optional.",
    "The MedQA baseline retrieved from the DSM-5 only, not all 18 textbooks.",
    "MedX.ai is an educational reference aid and must not be used for clinical decisions.",
], 21, width=790, lead=29, gap=0, color=BLACK, mark="•", indent=FO["cal"].text_length("•", 21))

# ================================================================ slide 31: typo
s = Slide(31)
old = s.kill("Princy Garg (23106010)")
s.commit()
s.write(480, old[0]["origin"][1], "Princy Garg (23106010) · Ishita Garg (23106022) · Kiranjot Kaur (23106059)", 18,
        color=(0xd9 / 255,) * 3, align="c")

# commit any pending redactions (slides where commit was called inside title())
for pg in doc:
    if list(pg.annots(types=[fitz.PDF_ANNOT_REDACT])):
        WARN.append(f"pending redactions on page {pg.number + 1}")
doc.subset_fonts()
doc.save(OUT, garbage=4, deflate=True)
print("saved", OUT)
print("\n".join(WARN) or "no warnings")

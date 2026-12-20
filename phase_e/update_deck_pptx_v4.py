"""Apply the v4 project status to the Canva-exported PPTX (in-place text edits + rebuilt tables/figures)."""
import copy
import os
import shutil
import sys
import zipfile

import fitz
from lxml import etree
from PIL import Image

SRC_DIR, OUT, ASSETS = sys.argv[1], sys.argv[2], sys.argv[3]
WORK = SRC_DIR + "_v4"
if os.path.exists(WORK):
    shutil.rmtree(WORK)
shutil.copytree(SRC_DIR, WORK)

NS = {"p": "http://schemas.openxmlformats.org/presentationml/2006/main",
      "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
A, P, R = "{%s}" % NS["a"], "{%s}" % NS["p"], "{%s}" % NS["r"]
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
IMG_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
EMU = 12700
FACES = {"cal": ("Calibri (MS)", False), "calb": ("Calibri (MS) Bold", True), "cam": ("Cambria", False),
         "camb": ("Cambria Bold", True)}
MEASURE = {"cal": fitz.Font(fontfile="C:/Windows/Fonts/calibri.ttf"),
           "calb": fitz.Font(fontfile="C:/Windows/Fonts/calibrib.ttf"),
           "cam": fitz.Font(fontfile="C:/Windows/Fonts/cambria.ttc"),
           "camb": fitz.Font(fontfile="C:/Windows/Fonts/cambriab.ttf")}
DARK, GREY, RED, WHITE, BLACK = "1E1E1E", "6E6E6E", "C8202F", "FFFFFF", "000000"
HDR, SHADE, RULE = "1F1F1F", "F2F2F2", "B8B8B8"
WARN = []

pres = etree.parse(f"{WORK}/ppt/presentation.xml")
prels = etree.parse(f"{WORK}/ppt/_rels/presentation.xml.rels")
rmap = {r.get("Id"): r.get("Target") for r in prels.getroot()}
ORDER = [rmap[s.get(R + "id")] for s in pres.findall(".//p:sldId", NS)]
media_counter = [900]


def E(tag, **attrs):
    pre, name = tag.split(":")
    el = etree.Element("{%s}%s" % (NS[pre], name))
    for k, v in attrs.items():
        el.set(k, str(v))
    return el


def SE(parent, tag, **attrs):
    el = E(tag, **attrs)
    parent.append(el)
    return el


def wrap_count(text, size, width, font="cal"):
    f = MEASURE[font]
    lines, cur = 1, 0.0
    for w in text.split(" "):
        ww = f.text_length(w, size)
        sp = f.text_length(" ", size) if cur else 0
        if cur and cur + sp + ww > width:
            lines += 1
            cur = ww
        else:
            cur += sp + ww
    return lines


class Slide:
    def __init__(self, n):
        self.n = n
        self.path = f"{WORK}/ppt/{ORDER[n - 1]}"
        self.tree = etree.parse(self.path)
        self.tree_root = self.tree.getroot().find(".//p:spTree", NS)
        rp = os.path.join(os.path.dirname(self.path), "_rels", os.path.basename(self.path) + ".rels")
        self.rels_path = rp
        self.rels = etree.parse(rp)
        ids = [int(c.get("id")) for c in self.tree.getroot().iter(P + "cNvPr")]
        self.next_id = max(ids) + 1

    # ------------------------------------------------------------------ lookup
    def shapes(self):
        return [c for c in self.tree_root if etree.QName(c).localname in ("sp", "grpSp", "pic", "graphicFrame",
                                                                           "cxnSp")]

    def name(self, sh):
        return sh.find(".//p:cNvPr", NS).get("name")

    def box(self, sh):
        off, ext = sh.find(".//a:off", NS), sh.find(".//a:ext", NS)
        x, y = int(off.get("x")) / EMU, int(off.get("y")) / EMU
        return x, y, int(ext.get("cx")) / EMU, int(ext.get("cy")) / EMU

    def get(self, name):
        hits = [s for s in self.shapes() if self.name(s) == name]
        if len(hits) != 1:
            raise KeyError(f"slide {self.n}: {name} -> {len(hits)} matches")
        return hits[0]

    def text(self, sh):
        return "".join(t.text or "" for t in sh.iter(A + "t"))

    # ------------------------------------------------------------------ deletion
    def delete(self, *names):
        for nm in names:
            self.tree_root.remove(self.get(nm))

    def delete_where(self, region, kinds=("img", "txt", "empty"), keep=()):
        x0, y0, x1, y1 = region
        for sh in list(self.shapes()):
            if self.name(sh) in keep:
                continue
            try:
                x, y, w, h = self.box(sh)
            except (AttributeError, TypeError):
                continue
            if not (x >= x0 - 0.5 and y >= y0 - 0.5 and x + w <= x1 + 0.5 and y + h <= y1 + 0.5):
                continue
            kind = "img" if sh.find(".//a:blip", NS) is not None else ("txt" if self.text(sh).strip() else "empty")
            if kind in kinds:
                self.tree_root.remove(sh)

    # ------------------------------------------------------------------ in-place edits
    def edit(self, name, paras, width=None, x=None, y=None):
        """paras: list aligned with existing paragraphs; str = new text (keeps that paragraph's first-run style),
        None = keep, '-' = drop. Extra entries clone the last paragraph."""
        sh = self.get(name)
        body = sh.find(".//p:txBody", NS)
        ps = body.findall("a:p", NS)
        for i, new in enumerate(paras):
            if i >= len(ps):
                clone = copy.deepcopy(ps[-1])
                ps[-1].addnext(clone) if i == len(ps) else ps[i - 1].addnext(clone)
                ps = body.findall("a:p", NS)
            p = ps[i]
            if new is None:
                continue
            if new == "-":
                body.remove(p)
                continue
            runs = p.findall("a:r", NS)
            rpr = copy.deepcopy(runs[0].find("a:rPr", NS)) if runs else None
            for c in list(p):
                if etree.QName(c).localname in ("r", "br", "fld"):
                    p.remove(c)
            r = E("a:r")
            if rpr is not None:
                r.append(rpr)
            SE(r, "a:t").text = new
            end = p.find("a:endParaRPr", NS)
            (end.addprevious(r) if end is not None else p.append(r))
        # drop any surplus paragraphs beyond those given when the list ends with '-' handled above
        xfrm_off, xfrm_ext = sh.find(".//a:off", NS), sh.find(".//a:ext", NS)
        if width:
            xfrm_ext.set("cx", str(int(width * EMU)))
        if x is not None:
            xfrm_off.set("x", str(int(x * EMU)))
        if y is not None:
            xfrm_off.set("y", str(int(y * EMU)))
        self.fit_height(sh)
        return sh

    def fit_height(self, sh):
        _, _, w, _ = self.box(sh)
        total = 0.0
        for p in sh.findall(".//a:p", NS):
            t = "".join(x.text or "" for x in p.iter(A + "t"))
            rp = p.find(".//a:rPr", NS)
            size = int(rp.get("sz", "1800")) / 100 if rp is not None else 18
            ln = p.find(".//a:lnSpc/a:spcPts", NS)
            lead = int(ln.get("val")) / 100 if ln is not None else size * 1.2
            face = rp.find("a:latin", NS).get("typeface") if rp is not None and rp.find("a:latin", NS) is not None \
                else "Calibri (MS)"
            key = {"Calibri (MS)": "cal", "Calibri (MS) Bold": "calb", "Cambria": "cam", "Cambria Bold": "camb"}.get(
                face, "cal")
            total += lead * (wrap_count(t, size, w, key) if t.strip() else 1)
        sh.find(".//a:ext", NS).set("cy", str(int(total * EMU)))

    def replace_in(self, name, old, new):
        """Character-level replacement across runs, keeping the style of the run where `old` starts."""
        sh = self.get(name)
        for p in sh.findall(".//a:p", NS):
            ts = [t for t in p.iter(A + "t")]
            full = "".join(t.text or "" for t in ts)
            k = full.find(old)
            if k < 0:
                continue
            pos, start_done, remaining = 0, False, len(old)
            for t in ts:
                s = t.text or ""
                a, b = pos, pos + len(s)
                pos = b
                if b <= k or remaining == 0:
                    continue
                lo = max(k, a) - a
                hi = min(len(s), lo + remaining)
                remaining -= hi - lo
                if not start_done:
                    t.text = s[:lo] + new + s[hi:]
                    start_done = True
                else:
                    t.text = s[:lo] + s[hi:]
            self.fit_height(sh)
            return
        WARN.append(f"slide {self.n}: '{old}' not found in {name}")

    # ------------------------------------------------------------------ new shapes
    def _nv(self, parent, kind, name):
        nv = SE(parent, f"p:nv{kind}Pr")
        SE(nv, "p:cNvPr", id=self.next_id, name=f"{name} {self.next_id}")
        self.next_id += 1
        return nv

    def rect(self, x, y, w, h, fill):
        sp = E("p:sp")
        nv = self._nv(sp, "Sp", "Rectangle")
        SE(nv, "p:cNvSpPr")
        SE(nv, "p:nvPr")
        pr = SE(sp, "p:spPr")
        xf = SE(pr, "a:xfrm")
        SE(xf, "a:off", x=int(x * EMU), y=int(y * EMU))
        SE(xf, "a:ext", cx=int(w * EMU), cy=int(max(h, 0.5) * EMU))
        SE(SE(pr, "a:prstGeom", prst="rect"), "a:avLst")
        SE(SE(pr, "a:solidFill"), "a:srgbClr", val=fill)
        SE(pr, "a:ln").append(E("a:noFill"))
        self.tree_root.append(sp)
        return sp

    def run(self, p, text, size, font, color):
        face, bold = FACES[font]
        r = SE(p, "a:r")
        rp = SE(r, "a:rPr", lang="en-US", sz=int(round(size * 100)))
        if bold:
            rp.set("b", "true")
        SE(SE(rp, "a:solidFill"), "a:srgbClr", val=color)
        for tag in ("latin", "ea", "cs", "sym"):
            SE(rp, f"a:{tag}", typeface=face)
        SE(r, "a:t").text = text

    def textbox(self, x, y, w, paras, size, font="cal", color=DARK, lead=None, align="l", h=None, anchor="t",
                bullet=None, gap=0):
        """paras: list of str or list of (text, font|None, color|None) runs."""
        lead = lead or round(size * 1.2, 2)
        sp = E("p:sp")
        nv = self._nv(sp, "Sp", "TextBox")
        SE(nv, "p:cNvSpPr", txBox="true")
        SE(nv, "p:nvPr")
        pr = SE(sp, "p:spPr")
        xf = SE(pr, "a:xfrm")
        SE(xf, "a:off", x=int(x * EMU), y=int(y * EMU))
        ext = SE(xf, "a:ext", cx=int(w * EMU), cy=0)
        SE(SE(pr, "a:prstGeom", prst="rect"), "a:avLst")
        tb = SE(sp, "p:txBody")
        SE(tb, "a:bodyPr", wrap="square", anchor=anchor, rtlCol="false", tIns=0, lIns=0, bIns=0, rIns=0)
        SE(tb, "a:lstStyle")
        total = 0.0
        for i, para in enumerate(paras):
            runs = [(para, None, None)] if isinstance(para, str) else para
            p = SE(tb, "a:p")
            ppr = SE(p, "a:pPr", algn={"l": "l", "c": "ctr", "r": "r"}[align])
            if bullet:
                ppr.set("marL", str(int(bullet * EMU)))
                ppr.set("indent", str(int(-bullet * EMU)))
            SE(SE(ppr, "a:lnSpc"), "a:spcPts", val=int(round(lead * 100)))
            if gap and i:
                SE(SE(ppr, "a:spcBef"), "a:spcPts", val=int(round(gap * 100)))
            if bullet:
                SE(ppr, "a:buFont", typeface="Arial")
                SE(ppr, "a:buChar", char="•")
            else:
                SE(ppr, "a:buNone")
            for text, f, c in runs:
                self.run(p, text, size, f or font, c or color)
            full = "".join(t for t, _, _ in runs)
            total += lead * wrap_count(full, size, w - (bullet or 0), runs[0][1] or font) + (gap if i else 0)
        ext.set("cy", str(int((h if h else total) * EMU)))
        if h is None:
            SE(tb.find("a:bodyPr", NS), "a:spAutoFit")
        self.tree_root.append(sp)
        return sp

    def text_at(self, x, top, w, paras, size, lead=None, **kw):
        """Place a text box so that the first line's glyph box starts at `top` (PDF-style coordinates)."""
        lead = lead or round(size * 1.2, 2)
        return self.textbox(x, top - (lead - size) / 2, w, paras, size, lead=lead, **kw)

    def picture(self, png, x, y, w, h):
        im = Image.open(png)
        ar = im.width / im.height
        if w / h > ar:
            nw = h * ar
            x, w = x + (w - nw) / 2, nw
        else:
            nh = w / ar
            y, h = y + (h - nh) / 2, nh
        media_counter[0] += 1
        fname = f"image_v4_{media_counter[0]}.png"
        shutil.copy(png, f"{WORK}/ppt/media/{fname}")
        rid = f"rIdV4{media_counter[0]}"
        rel = etree.SubElement(self.rels.getroot(), "{%s}Relationship" % REL_NS)
        rel.set("Id", rid)
        rel.set("Target", f"../media/{fname}")
        rel.set("Type", IMG_REL)
        pic = E("p:pic")
        nv = self._nv(pic, "Pic", "Picture")
        SE(SE(nv, "p:cNvPicPr"), "a:picLocks", noChangeAspect="1")
        SE(nv, "p:nvPr")
        bf = SE(pic, "p:blipFill")
        b = SE(bf, "a:blip")
        b.set(R + "embed", rid)
        SE(SE(bf, "a:stretch"), "a:fillRect")
        pr = SE(pic, "p:spPr")
        xf = SE(pr, "a:xfrm")
        SE(xf, "a:off", x=int(x * EMU), y=int(y * EMU))
        SE(xf, "a:ext", cx=int(w * EMU), cy=int(h * EMU))
        SE(SE(pr, "a:prstGeom", prst="rect"), "a:avLst")
        self.tree_root.append(pic)

    def table(self, top, hdr_h, row_h, cols, header, rows, size=13, hsize=None, shade=(), styles=None):
        """cols: (x_left, width, align). Cells are text boxes centred vertically in their row."""
        hsize = hsize or size
        styles = styles or {}
        self.rect(38, top, 884, hdr_h, HDR)
        for (x, w, al), hd in zip(cols, header):
            self.textbox(x, top, w, hd.split("\n"), hsize, color=WHITE, lead=round(hsize * 1.12, 2), align=al,
                         h=hdr_h, anchor="ctr")
        y = top + hdr_h
        for ri, row in enumerate(rows):
            if ri in shade:
                self.rect(38, y, 884, row_h, SHADE)
            else:
                self.rect(43.2, y + row_h - 0.4, 873, 0.75, RULE)
            for ci, ((x, w, al), cell) in enumerate(zip(cols, row)):
                font, color = styles.get((ri, ci), styles.get((ri, None), ("cal", DARK)))
                self.textbox(x, y, w, cell.split("\n"), size, font=font, color=color, lead=round(size * 1.15, 2),
                             align=al, h=row_h, anchor="ctr")
            y += row_h
        return y

    def save(self):
        self.tree.write(self.path, xml_declaration=True, encoding="UTF-8", standalone=True)
        self.rels.write(self.rels_path, xml_declaration=True, encoding="UTF-8", standalone=True)



def centre(slide, name, cx, w):
    sh = slide.get(name)
    sh.find(".//a:off", NS).set("x", str(int((cx - w / 2) * EMU)))
    sh.find(".//a:ext", NS).set("cx", str(int(w * EMU)))
    for ppr in sh.iter(A + "pPr"):
        ppr.set("algn", "ctr")


def centred_cols(x0, x1, n):
    w = (x1 - x0) / n
    return [(x0 + i * w, w, "c") for i in range(n)]


# ======================================================================= slide 4
s = Slide(4)
s.edit("TextBox 12", [None, "Score every system with claim-level RAGChecker, compare it with the paper's setup on "
                            "our questions and ship a web UI with a retrieval trace."])
s.save()

# ======================================================================= slide 5
s = Slide(5)
s.delete("Group 4")
s.picture(f"{ASSETS}/fig1_phases.png", 43, 94, 616, 224)
s.save()

# ======================================================================= slide 9
s = Slide(9)
s.edit("TextBox 20", ["Out-of-scope controls in the benchmark; a CRAG similarity gate (< 0.74) and score thresholds "
                      "trigger abstention."])
s.edit("TextBox 18", ["Six systems on one frozen 100-question test set, one generator (qwen2.5:7b), the RAGChecker "
                      "paper's setup reproduced, paired statistical tests."], width=400)
s.save()

# ======================================================================= slide 10
s = Slide(10)
s.delete("Group 9")
s.text_at(600, 96, 310, ["How a question flows"], 18, font="cam")
s.text_at(600, 139, 312, [
    "Controller classifies the question as out-of-scope, factual or multi-hop.",
    "Factual → equal-weight hybrid RRF; multi-hop → iterative retrieval, up to 3 rounds.",
    "A bge-reranker-base cross-encoder re-ranks the top 20 candidates and keeps the best 5.",
    "CRAG gate: closest-chunk similarity < 0.74 → abstain; one chunk covering ≥ 60% → cited answer; otherwise "
    "one re-retrieval.",
    "Optional fact-check: an NLI model removes sentences the cited chunks do not support."],
    14, lead=16.8, bullet=12, gap=6)
s.text_at(600, 417, 310, ["Every path ends in a cited answer, a refusal or an abstention."], 15, color=RED, lead=18)
s.save()

# ======================================================================= slide 12
s = Slide(12)
s.edit("TextBox 16", ["Reciprocal Rank Fusion + re-ranking", "k = 60. Fusion beat both single retrievers on the "
                      "development split; the advanced systems re-rank the top 20 equal-weight RRF candidates with "
                      "bge-reranker-base, and keep the fusion scores for abstention."])
s.save()

# ======================================================================= slide 13
s = Slide(13)
s.edit("TextBox 19", ["closest-chunk similarity < 0.74"], width=260)
s.get("TextBox 31").find(".//a:off", NS).set("x", str(int(506 * EMU)))
s.get("TextBox 31").find(".//a:ext", NS).set("cx", str(int(104 * EMU)))
s.save()

# ======================================================================= slide 14
s = Slide(14)
s.edit("TextBox 22", ["Factual → hybrid (Eq. 3.3), multi-hop → iterative; bge-reranker-base re-ranks the candidates. "
                      "Every call counts against the budget of four."], width=485)
s.delete("TextBox 23")
s.edit("TextBox 16", ["Abstain if the closest chunk's similarity is below 0.74; otherwise compute coverage (Eq. 3.5): "
                      "accept CORRECT, one re-retrieval on AMBIGUOUS."], width=485)
s.delete("TextBox 17")
s.edit("TextBox 18", ["Prompt qwen2.5:7b with the retrieved chunks only; return JSON with citations, evidence status, "
                      "limitations and an audit of every step."], width=485)
s.edit("TextBox 25", ["One generator for every system: qwen2.5:7b, answering only from the retrieved passages. An "
                      "optional NLI fact-check removes unsupported sentences."], width=270)
s.edit("TextBox 24", ["equal-weight hybrid", "re-ranked (advanced)"])
for nm in ("TextBox 12", "TextBox 10", "TextBox 8", "TextBox 14"):
    s.get(nm).find(".//a:ext", NS).set("cx", str(int(260 * EMU)))
s.save()

# ======================================================================= slide 15
s = Slide(15)
s.delete("TextBox 17", "TextBox 23", "TextBox 27")
s.edit("TextBox 32", [None, None, "-"])
s.delete_where((40, 404, 920, 414), kinds=("img",))
s.save()

# ======================================================================= slide 16
s = Slide(16)
s.edit("TextBox 24", ["78", "unit tests: loader, retrievers, chunking, re-ranking, CRAG, controller, RAGChecker "
                            "metrics"], width=190)
s.save()

# ======================================================================= slide 17
s = Slide(17)
s.edit("TextBox 53", ["Not adopted for answering: on development questions, answer F1 fell from 0.302 to 0.218 with "
                      "sentence-aware chunks, so the benchmark keeps the original chunks."])
s.save()

# ======================================================================= slide 18
s = Slide(18)
s.delete("TextBox 19", "TextBox 20", "TextBox 21", "TextBox 22")
s.delete_where((36, 80, 925, 432), kinds=("img",))
s.replace_in("TextBox 23", "Ollama serving llama3.2 and nomic-embed-text", "Ollama serving qwen2.5:7b (generator), "
             "llama3.2 (evaluation) and nomic-embed-text")
s.get("TextBox 23").find(".//a:off", NS).set("y", str(int(462 * EMU)))
rows = [
    ["src/data.py", "Loads and validates the 18-textbook corpus and MedQA", "Manifest with per-book SHA-256 checksums"],
    ["src/bm25.py", "BM25Okapi index, persistence and search", "Exact matching of medical terms"],
    ["src/dense.py", "FAISS IndexFlatIP build and search", "Exact cosine search over normalised vectors"],
    ["src/hybrid.py", "Reciprocal Rank Fusion of BM25 and dense lists", "Equal weights, k = 60; top 20 to the re-ranker"],
    ["src/reranker.py", "Cross-encoder re-ranking", "bge-reranker-base on the top 20 candidates"],
    ["src/iterative.py", "Multi-round query expansion and fusion", "Up to 3 rounds; original query weight 1.5"],
    ["src/corrective.py", "Evidence grading, re-retrieval and abstention", "Similarity gate 0.74; single-chunk coverage 0.60"],
    ["src/controller.py", "Intent routing across strategies", "Hard budget of 4 retrieval calls"],
    ["src/subjective.py", "Prompting, JSON response contract, abstention", "Citations restricted to retrieved chunks"],
    ["src/systems.py", "Shared definition of the four advanced systems", "Same code for evaluation and web interface"],
    ["evaluations/ragchecker_eval.py", "RAGChecker claim-level scoring", "llama3.2 claim extraction, DeBERTa NLI checker"],
    ["ui/server.py", "FastAPI server running the evaluated pipelines", "Agentic controller by default; live SSE trace"],
    ["src/verify.py", "Optional sentence-level fact-check", "DeBERTa-v3 NLI; abstain if no sentence is supported"],
]
s.table(85, 36, 25.9, [(49, 225, "l"), (279, 325, "l"), (611, 305, "l")],
        ["Module", "Responsibility", "Key design decision"], rows, size=12, hsize=12)
s.save()

# ======================================================================= slide 20
s = Slide(20)
s.delete("Group 13", "TextBox 26", "TextBox 27")
s.text_at(520, 290, 395, [
    [("(5.5) RAGChecker claim-level metrics", "calb", None)],
    [("Overall: ", "calb", None), ("precision, recall, F1", None, None)],
    [("Retriever: ", "calb", None), ("claim recall, context precision", None, None)],
    [("Generator: ", "calb", None), ("context utilisation, noise sensitivity (relevant / irrelevant), hallucination, "
                                     "self-knowledge, faithfulness", None, None)]], 13, lead=16, gap=2)
s.save()

# ======================================================================= slide 22
s = Slide(22)
centre(s, "TextBox 18", 442, 700)
s.edit("TextBox 21", ["Fix: prompt corrected, all systems regenerated on the test set, answers rescored with "
                      "RAGChecker (5.5)."])
s.delete_where((440, 90, 925, 470), keep=("Freeform 4",))
s.picture(f"{ASSETS}/deck_fusion_rerank.png", 452, 96, 464, 240)
s.text_at(452, 342, 464, ["Figure 6: Fusion and re-ranking ablation, development split (Hit@5)"], 12, color=GREY,
          align="c")
s.text_at(454, 374, 455, ["Every fusion setting beat both single retrievers. A general cross-encoder did not help "
                          "(0.697); MedCPT reached 0.747 and bge-reranker-base 0.792 (≈5.9 s per question on the CPU), "
                          "so bge was adopted for all advanced systems."], 13, lead=15.5)
s.save()

# ======================================================================= slide 23
s = Slide(23)
s.edit("TextBox 13", ["Frozen comparison of the final systems"])
centre(s, "TextBox 13", 441, 700)
s.delete_where((36, 80, 925, 498))
cols = [(49, 230, "l")] + [(c - 45, 90, "c") for c in (330, 418, 506, 596, 688, 786, 878)]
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
s.text_at(43, end + 6, 874, ["Table 4: Comparison of the final systems on the frozen test set (100 questions)"], 12,
          color=GREY, align="c")
for x, head, body in [
    (43, "Re-ranking leads retrieval", "Iterative + re-ranker reaches Hit@5 0.8111 and MRR 0.7106, 15.6 points above "
     "BM25 in Hit@5."),
    (343, "Safety without over-abstaining", "CRAG and the controller declined 8 and 7 of the 10 out-of-scope "
     "questions, abstaining on only 6.7% of answerable ones."),
    (642, "Faithful citations", "Iterative + re-ranker has the highest lexical citation faithfulness (0.9583) with "
     "1.1% abstention.")]:
    s.text_at(x, end + 46, 275, [head], 15, font="cam", color=RED)
    s.text_at(x, end + 68, 275, [body], 13, lead=15)
s.text_at(43, end + 141, 874, ["Abstained: share of the 90 answerable questions. Latencies were measured on a shared "
                               "GPU and are upper bounds; 6 of 600 generations returned errors."], 11, color=GREY)
s.save()

# ======================================================================= slide 24
s = Slide(24)
s.delete_where((36, 80, 935, 480))
cols = [(49, 240, "l")] + centred_cols(292, 916, 11)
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
s.text_at(43, end + 6, 874, ["Table 5: Claim-level RAGChecker metrics on the 90 answerable test questions (percent)"],
          12, color=GREY, align="c")
s.text_at(50, end + 24, 860, ["Row 2 runs the RAGChecker paper's configuration (BM25 + Llama 3.1 8B) on our questions "
                              "with the same extractor and checker, so it is the fair comparison. Rows marked [7] are "
                              "published BioASQ values (PubMed corpus, 70B checker), shown for reference only. Our "
                              "extractor is llama3.2 with a DeBERTa-v3 NLI checker."], 12, color=GREY, lead=14,
          align="c")
s.save()

# ======================================================================= slide 25
s = Slide(25)
s.edit("TextBox 7", ["Grounding cuts hallucination and beats the paper's setup"])
centre(s, "TextBox 7", 444, 780)
s.delete_where((36, 80, 935, 495))
s.picture(f"{ASSETS}/slide_claim_charts.png", 60, 90, 840, 308)
for x, head, col, body in [
    (43, "82.3% → 23.4–29.3%", RED, "hallucinated claims once answers are grounded in the textbooks."),
    (343, "+8.1 to +13.6 F1 points", DARK, "over LLM-only for every RAG system (Wilcoxon + Holm, p ≤ 0.011); "
     "iterative p < 0.001."),
    (642, "Beats the paper's setup", DARK, "Iterative + re-ranker vs BM25 + Llama 3.1 8B: precision +9.7, F1 +5.8, "
     "claim recall +6.9, context precision +6.3 (Holm p ≤ 0.032).")]:
    s.text_at(x, 411, 280, [head], 17, font="cam", color=col)
    s.text_at(x, 441, 278, [body], 13, lead=15)
s.save()

# ======================================================================= slide 26
s = Slide(26)
s.edit("TextBox 11", ["Comparison with published work"])
centre(s, "TextBox 11", 450, 700)
s.delete_where((36, 80, 940, 482))
cols = [(49, 175, "l"), (225, 125, "l"), (351, 195, "l"), (549, 165, "l"), (715, 205, "l")]
rows = [
    ["MedRAG / MIRAGE [2]", "ACL Findings 2024", "MedCorp + RRF / GPT-3.5", "5 MIRAGE tasks (avg.)",
     "71.6% (from 60.7% with CoT)"],
    ["i-MedRAG [3]", "PSB 2025", "MedCorp + iterative / GPT-3.5", "MedQA (USMLE)", "69.68% zero-shot accuracy"],
    ["Self-BioRAG [4]", "Bioinformatics 2024", "Biomedical corpora / 7B–13B", "PubMedQA", "54.6% accuracy"],
    ["CRAG [5]", "arXiv 2024", "Wikipedia + web / T5 evaluator", "PopQA, PubHealth", "Corrective grading baseline"],
    ["MedX.ai Iterative + re-ranker", "This work, 2026", "18 textbooks / qwen2.5:7b", "Frozen subjective test",
     "Hit@5 0.811, Recall@5 0.767"],
    ["MedX.ai Hybrid RRF", "This work, 2026", "DSM-5 / llama3.2", "MedQA-US test (1,273)", "48.63% (LLM-only 45.64%)"],
    ["MedX.ai Iterative + re-ranker", "This work, 2026", "18 textbooks / qwen2.5:7b", "Frozen test (RAGChecker)",
     "Claim F1 31.4; halluc. 24.9% (vs 82.3%)"],
]
end = s.table(85, 39, 28.8, cols, ["Method", "Venue / year", "Corpus and backbone", "Benchmark", "Reported result"],
              rows, size=12, shade=(4, 5, 6))
s.text_at(43, end + 8, 874, ["Table 6: Comparison with published medical RAG systems"], 12, color=GREY, align="c")
s.text_at(40, end + 35, 880, ["Published systems mostly report multiple-choice accuracy with larger models; MedX.ai "
                              "reports retrieval and claim-level quality with a 7B local model, so the figures show the "
                              "scope of each work, not a ranking."], 12, color=GREY, lead=15, align="c")
s.text_at(43, end + 88, 874, [[("Fair comparison  ", None, RED), ("On the same questions with the same checker, "
                               "MedX.ai iterative retrieval reaches claim F1 31.4, against 25.6 for the RAGChecker "
                               "paper's setup (BM25 + Llama 3.1 8B).", None, None)]], 14, lead=17)
s.save()

# ======================================================================= slide 27
s = Slide(27)
s.edit("TextBox 14", ["MedX.ai grounds qwen2.5:7b in 18 MBBS textbooks (125,847 chunks). Retrieval lifted MedQA-US "
                      "accuracy from 45.64% to 48.63% (significant), and grounding cut hallucinated claims from 82.3% "
                      "to 23.4–29.3%."], width=880)
s.edit("TextBox 13", ["A local 7B model gives verifiable, textbook-cited answers when combined with re-ranked "
                      "retrieval and an abstention policy, and it outperforms the RAGChecker paper's setup on the same "
                      "questions, although it remains below published systems that use far larger models."],
       width=830, y=408)
s.delete_where((36, 150, 925, 397), keep=("Freeform 4",))
rows = [
    ["Retrieval quality", "Iterative + re-ranker", "Hit@5 0.8111 · Recall@5 0.7667 · MRR 0.7106"],
    ["Claim F1", "Iterative + re-ranker", "31.4 (p < 0.001 vs LLM-only; +5.8 vs paper setup, p = 0.032)"],
    ["Faithfulness and safety", "CRAG · agentic controller", "69.1% · 67.3% faithful; declined 8 and 7 of\n"
     "10 out-of-scope questions"],
    ["Objective accuracy", "Hybrid RRF on MedQA-US", "45.64% → 48.63% (McNemar + Holm, p = 0.020)"],
    ["Efficiency", "Sentence-aware chunking", "3.8× lower median query latency (not adopted:\nanswer F1 0.302 → 0.218)"],
]
s.table(150, 42, 38, [(49, 205, "l"), (258, 255, "l"), (517, 400, "l")], ["Criterion", "Best system", "Evidence"],
        rows, size=14.5, hsize=15)
s.save()

# ======================================================================= slide 28
s = Slide(28)
s.edit("TextBox 6", [
    "•The early model-judged scores were withdrawn after they were found to reward defective answers.",
    "•RAGChecker here uses a local llama3.2 claim extractor and an NLI checker, and Llama3-8B was reproduced with "
    "Llama 3.1 8B; published BioASQ values use a different corpus and a 70B checker.",
    "•Lexical citation faithfulness is a diagnostic; it does not replace clinician review.",
    "•Test split only: 90 answerable questions give wide confidence intervals (iterative F1: 25.8–37.2).",
    "•The fact-check mode raises faithfulness to 80–85% but roughly halves recall, so it is optional.",
    "•The MedQA baseline retrieved from the DSM-5 only, not all 18 textbooks.",
    "•MedX.ai is an educational reference aid and must not be used for clinical decisions."])
s.save()

# ======================================================================= slide 31
s = Slide(31)
s.replace_in("TextBox 5", "(23106059))", "(23106059)")
s.save()

# ======================================================================= pack
if os.path.exists(OUT):
    os.remove(OUT)
names = []
for root, _, files in os.walk(WORK):
    for f in files:
        full = os.path.join(root, f)
        names.append(os.path.relpath(full, WORK).replace(os.sep, "/"))
names.sort(key=lambda n: (n != "[Content_Types].xml", n))
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for n in names:
        z.write(os.path.join(WORK, n), n)
print("saved", OUT)
print("\n".join(WARN) or "no warnings")

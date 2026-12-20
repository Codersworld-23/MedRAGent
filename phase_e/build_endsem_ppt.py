"""Build the formal 19-slide Times New Roman End-Sem Defense PPTX with equations, charts, and UI screenshot."""

from __future__ import annotations

from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

FONT = "Times New Roman"

BG_IVORY = RGBColor(0xFA, 0xF9, 0xF5)
NAVY = RGBColor(0x1B, 0x2A, 0x4A)
EMERALD = RGBColor(0x18, 0x43, 0x2E)
SAGE_CARD = RGBColor(0xEF, 0xF4, 0xF0)
NAVY_CARD = RGBColor(0xEE, 0xF2, 0xF7)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)
CHARCOAL = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x47, 0x55, 0x69)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

ASSETS = Path(__file__).resolve().parent / "assets"


def set_bg(slide, color: RGBColor = BG_IVORY) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x: float, y: float, w: float, h: float, fill_color: RGBColor, border_color: RGBColor | None = None, rounded: bool = False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(1.0)
    else:
        shp.line.fill.background()
    return shp


def add_header(slide, eyebrow: str, title: str) -> None:
    add_rect(slide, 0, 0, 13.333, 0.96, NAVY)
    add_rect(slide, 0, 0.96, 13.333, 0.05, EMERALD)

    tb_eye = slide.shapes.add_textbox(Inches(0.55), Inches(0.10), Inches(12.2), Inches(0.24))
    p_eye = tb_eye.text_frame.paragraphs[0]
    r_eye = p_eye.add_run()
    r_eye.text = eyebrow.upper()
    r_eye.font.name = FONT
    r_eye.font.size = Pt(10)
    r_eye.font.bold = True
    r_eye.font.color.rgb = RGBColor(0xA7, 0xF3, 0xD0)

    tb_t = slide.shapes.add_textbox(Inches(0.55), Inches(0.32), Inches(12.2), Inches(0.56))
    p_t = tb_t.text_frame.paragraphs[0]
    r_t = p_t.add_run()
    r_t.text = title
    r_t.font.name = FONT
    r_t.font.size = Pt(24)
    r_t.font.bold = True
    r_t.font.color.rgb = WHITE


def add_footer(slide, slide_num: int, total: int = 19) -> None:
    add_rect(slide, 0.55, 7.04, 12.23, 0.015, BORDER)
    tb_l = slide.shapes.add_textbox(Inches(0.55), Inches(7.08), Inches(9.5), Inches(0.3))
    p_l = tb_l.text_frame.paragraphs[0]
    r_l = p_l.add_run()
    r_l.text = "PEC Chandigarh · CSE (Data Science) · 7th Semester Major Capstone (Group 52)"
    r_l.font.name = FONT
    r_l.font.size = Pt(10)
    r_l.font.color.rgb = MUTED

    tb_r = slide.shapes.add_textbox(Inches(10.5), Inches(7.08), Inches(2.28), Inches(0.3))
    p_r = tb_r.text_frame.paragraphs[0]
    p_r.alignment = PP_ALIGN.RIGHT
    r_r = p_r.add_run()
    r_r.text = f"Slide {slide_num} / {total}"
    r_r.font.name = FONT
    r_r.font.size = Pt(10)
    r_r.font.bold = True
    r_r.font.color.rgb = NAVY


def add_bullets(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    items: list[tuple[str, str]],
    font_size: int = 15,
    space_after: int = 10,
) -> None:
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.15

        r_b = p.add_run()
        r_b.text = "• " + lead + (" " if body else "")
        r_b.font.name = FONT
        r_b.font.size = Pt(font_size)
        r_b.font.bold = True
        r_b.font.color.rgb = EMERALD

        if body:
            r_t = p.add_run()
            r_t.text = body
            r_t.font.name = FONT
            r_t.font.size = Pt(font_size)
            r_t.font.color.rgb = CHARCOAL


def add_card_title(slide, x: float, y: float, w: float, title: str, color: RGBColor = NAVY, size: int = 16) -> None:
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(0.34))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.color.rgb = color


def add_table(slide, x: float, y: float, w: float, h: float, headers: list[str], rows: list[list[str]], col_widths: list[float], font_size: int = 11.5) -> None:
    table_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    table = table_shape.table
    for i, cw in enumerate(col_widths):
        table.columns[i].width = Inches(cw)

    for c_idx, head in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = head
        r.font.name = FONT
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for r_idx, row in enumerate(rows):
        bg = WHITE if r_idx % 2 == 0 else SAGE_CARD
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = FONT
            r.font.size = Pt(font_size)
            r.font.bold = c_idx == 0
            r.font.color.rgb = CHARCOAL


def build_deck(out_path: Path) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # SLIDE 1 — Title Page
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, BG_IVORY)
    add_rect(s1, 0, 0, 13.333, 0.22, NAVY)
    add_rect(s1, 0, 0.22, 13.333, 0.06, EMERALD)

    tb_dept = s1.shapes.add_textbox(Inches(0.8), Inches(0.55), Inches(11.7), Inches(0.4))
    p = tb_dept.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "DEPARTMENT OF COMPUTER SCIENCE & ENGINEERING (DATA SCIENCE) · PEC CHANDIGARH"
    r.font.name = FONT
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.color.rgb = EMERALD

    tb_title = s1.shapes.add_textbox(Inches(0.9), Inches(1.18), Inches(11.5), Inches(1.8))
    tf = tb_title.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    r1 = p1.add_run()
    r1.text = "MedX.ai — RAG Based Expert Medical Tool"
    r1.font.name = FONT
    r1.font.size = Pt(40)
    r1.font.bold = True
    r1.font.color.rgb = NAVY

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(8)
    r2 = p2.add_run()
    r2.text = "Hierarchical, Corrective & Agentic Retrieval over 18 Medical Textbooks"
    r2.font.name = FONT
    r2.font.size = Pt(20)
    r2.font.bold = True
    r2.font.color.rgb = EMERALD

    add_rect(s1, 0.9, 3.35, 5.55, 2.55, NAVY_CARD, BORDER, rounded=True)
    add_card_title(s1, 1.15, 3.55, 5.0, "Project & Supervision", NAVY, 16)
    add_bullets(
        s1,
        1.15,
        4.0,
        5.05,
        1.8,
        [
            ("Project Group:", "Major Group 52 (7th Sem Major Capstone)"),
            ("Evaluation:", "End-Sem Defense Presentation"),
            ("Supervisor:", "Dr. Padmavati, Associate Professor, PEC Chandigarh"),
        ],
        font_size=14,
        space_after=8,
    )

    add_rect(s1, 6.88, 3.35, 5.55, 2.55, SAGE_CARD, BORDER, rounded=True)
    add_card_title(s1, 7.13, 3.55, 5.0, "Presented By (Team)", EMERALD, 16)
    add_bullets(
        s1,
        7.13,
        4.0,
        5.05,
        1.8,
        [
            ("Princy Garg:", "23106010 · CSE (Data Science)"),
            ("Ishita Garg:", "23106022 · CSE (Data Science)"),
            ("Kiranjot Kaur:", "23106059 · CSE (Data Science)"),
            ("Rohan Rathour:", "23106006 · CSE (Data Science)"),
        ],
        font_size=14,
        space_after=6,
    )

    tb_sub = s1.shapes.add_textbox(Inches(0.9), Inches(6.25), Inches(11.5), Inches(0.5))
    p_sub = tb_sub.text_frame.paragraphs[0]
    p_sub.alignment = PP_ALIGN.CENTER
    r_sub = p_sub.add_run()
    r_sub.text = "18 Core MBBS Textbooks (125,847 Chunks) · Frozen 500-Q Benchmark · RAGChecker Evaluation · Live Agentic UI"
    r_sub.font.name = FONT
    r_sub.font.size = Pt(13)
    r_sub.font.italic = True
    r_sub.font.color.rgb = MUTED
    add_footer(s1, 1)

    # SLIDE 2 — Table of Contents
    s2 = prs.slides.add_slide(blank)
    set_bg(s2)
    add_header(s2, "MedX.ai · MedRAGent | Agenda", "Table of Contents (10-Minute Defense Roadmap)")
    add_rect(s2, 0.55, 1.25, 12.23, 5.55, WHITE, BORDER, rounded=True)
    add_bullets(
        s2,
        0.85,
        1.52,
        11.6,
        5.0,
        [
            ("Part 1 — Mid-Sem Recap & Foundations (Slides 3–5):", "Mid-Sem vs. End-Sem deliverables, Medical RAG overview, and clinical motivation."),
            ("Part 2 — Problem, Literature & Gaps (Slides 6–8):", "Problem statement, four capstone objectives, key medical RAG papers, and research gaps."),
            ("Part 3 — Dataset, Workflow & Indexing (Slides 9–11):", "18-textbook corpus (125,847 chunks), frozen 500-Q benchmark, PubMedQA, and BM25+FAISS."),
            ("Part 4 — Math, Metrics & Results (Slides 12–16):", "Equations, evaluation metrics, frozen retrieval results, and RAGChecker claim-level results."),
            ("Part 5 — UI, Analysis & Roadmap (Slides 17–19):", "Live agentic web UI, best-model trade-offs, future scope, and references."),
        ],
        font_size=16,
        space_after=16,
    )
    add_footer(s2, 2)

    # SLIDE 3 — Mid-Sem Recap vs End-Sem Contributions
    s3 = prs.slides.add_slide(blank)
    set_bg(s3)
    add_header(s3, "Progress Overview | Phases 0–E", "Mid-Sem Recap vs. End-Sem Contributions")
    add_rect(s3, 0.55, 1.25, 5.95, 5.55, NAVY_CARD, BORDER, rounded=True)
    add_card_title(s3, 0.80, 1.45, 5.45, "Completed by Mid-Sem (Phases 0–B)", NAVY, 17)
    add_bullets(
        s3,
        0.80,
        1.98,
        5.45,
        4.6,
        [
            ("MCQ Baseline (Phase 0):", "Proved RAG beats LLM-only on 1,273 MedQA-US questions using DSM-5."),
            ("Single-Book Baselines (Phase A/B):", "Built initial BM25, Dense, and Hybrid prototypes on DSM-5."),
            ("Track A & B Prototypes:", "Evaluated early hierarchical and iterative prompting on 78 DSM-5 Qs."),
            ("Remaining Mid-Sem Gap:", "Needed 18-book scaling, frozen subjective test set, CRAG safety, and UI."),
        ],
        font_size=14,
        space_after=12,
    )

    add_rect(s3, 6.83, 1.25, 5.95, 5.55, SAGE_CARD, BORDER, rounded=True)
    add_card_title(s3, 7.08, 1.45, 5.45, "Built & Verified for End-Sem (Phases C–E)", EMERALD, 17)
    add_bullets(
        s3,
        7.08,
        1.98,
        5.45,
        4.6,
        [
            ("18-Textbook Corpus (Phase C):", "Indexed 18 MBBS textbooks (125,847 chunks) into BM25 + FAISS stores."),
            ("Frozen Benchmark & Phase D:", "Evaluated 8 systems on 100 frozen test Qs + 360 dev fusion ablations."),
            ("CRAG & Agentic Controller:", "Added 3-way CRAG grading and bounded 4-call RetrievalController."),
            ("Evaluation & UI (Phase E):", "RAGChecker claim-level evaluation, PubMedQA (n=100), live agentic UI."),
        ],
        font_size=14,
        space_after=12,
    )
    add_footer(s3, 3)

    # SLIDE 4 — Introduction
    s4 = prs.slides.add_slide(blank)
    set_bg(s4)
    add_header(s4, "Section 1 · Foundations", "Introduction: Medical RAG & Clinical Question Answering")
    add_rect(s4, 0.55, 1.25, 12.23, 5.55, WHITE, BORDER, rounded=True)
    add_bullets(
        s4,
        0.85,
        1.58,
        11.6,
        4.9,
        [
            ("Parametric LLM Risk:", "Standalone LLMs rely on frozen training weights and hallucinate clinical facts without verifiable citations."),
            ("Medical RAG Grounding:", "Retrieval-Augmented Generation fetches authoritative textbook passages at query time to ground every claim."),
            ("Limits of Flat Vector Search:", "Single-step top-k search misses exact drug terms, scattered multi-chapter facts, and out-of-scope queries."),
            ("MedRAGent Solution:", "Fuses BM25 + FAISS with textbook hierarchy, Corrective RAG grading, and bounded agentic routing."),
        ],
        font_size=16,
        space_after=18,
    )
    add_footer(s4, 4)

    # SLIDE 5 — Motivation
    s5 = prs.slides.add_slide(blank)
    set_bg(s5)
    add_header(s5, "Section 1 · Clinical Need", "Motivation")
    add_rect(s5, 0.55, 1.25, 12.23, 5.55, WHITE, BORDER, rounded=True)
    add_bullets(
        s5,
        0.85,
        1.58,
        11.6,
        4.9,
        [
            ("18+ Massive Reference Books:", "MBBS students navigate 1,000+ page texts (Harrison, Robbins, Katzung, DSM-5) across specialties."),
            ("Rapid Exam & Differential Checks:", "Learners need fast verification of diagnostic criteria and drug contraindications anchored to primary sources."),
            ("Point-of-Care Traceability:", "Clinicians benefit from cited textbook excerpts in seconds rather than manual multi-book lookup."),
            ("Responsible Safety Design:", "Built strictly as an educational aid that abstains on weak evidence—never a clinical substitute."),
        ],
        font_size=16,
        space_after=18,
    )
    add_footer(s5, 5)

    # SLIDE 6 — Objective and Problem Statement
    s6 = prs.slides.add_slide(blank)
    set_bg(s6)
    add_header(s6, "Section 2 · Research Framing", "Objective and Problem Statement")
    add_rect(s6, 0.55, 1.22, 12.23, 1.35, NAVY_CARD, BORDER, rounded=True)
    add_card_title(s6, 0.80, 1.35, 11.7, "Problem Statement", NAVY, 16)
    add_bullets(
        s6,
        0.80,
        1.74,
        11.7,
        0.75,
        [
            ("Core Gap:", "Static flat top-k medical RAG misses scattered multi-book evidence, lacks call budgets, and over-answers out-of-scope queries."),
        ],
        font_size=14.5,
        space_after=4,
    )

    add_rect(s6, 0.55, 2.75, 12.23, 4.05, WHITE, BORDER, rounded=True)
    add_card_title(s6, 0.80, 2.92, 11.7, "Four Measurable Capstone Objectives", EMERALD, 16)
    add_bullets(
        s6,
        0.80,
        3.38,
        11.7,
        3.25,
        [
            ("1. Full-Corpus Indexing:", "Index all 18 core MBBS textbooks (125,847 chunks) into paired BM25 + FAISS vector stores."),
            ("2. Multi-Paradigm Retrieval:", "Benchmark Weighted RRF, 2-Level Hierarchical, Iterative, and Corrective CRAG on a 500-Q subjective set."),
            ("3. Bounded Agentic Safety:", "Enforce a 4-call RetrievalController budget with intent classification and CRAG abstention."),
            ("4. Evaluation & Live UI:", "Score all systems with RAGChecker claim metrics, test PubMedQA (n=100), and ship a live-trace UI."),
        ],
        font_size=14.5,
        space_after=12,
    )
    add_footer(s6, 6)

    # SLIDE 7 — Literature Review
    s7 = prs.slides.add_slide(blank)
    set_bg(s7)
    add_header(s7, "Section 2 · Related Work", "Literature Review")
    add_table(
        s7,
        0.55,
        1.22,
        12.23,
        3.2,
        ["Paper & Venue", "Dataset / Corpus", "Method", "Reported Result", "Key Limitation"],
        [
            ["RAG (Lewis et al., NeurIPS 2020)", "NQ / TriviaQA / FEVER", "DPR dense + BART generator", "SOTA open-domain QA", "General domain; single-step"],
            ["MedRAG / MIRAGE (ACL 2024)", "MedCorp (7,663 Qs)", "BM25 + MedCPT + RRF-4", "GPT-3.5: 60.7% -> 71.6%", "Flat chunks; no abstention"],
            ["i-MedRAG (Xiong et al., 2024)", "MedCorp / MedQA-US", "Iterative follow-up queries", "69.68% zero-shot MedQA", "Unbounded LLM loops"],
            ["Self-BioRAG (Bioinf. 2024)", "Biomedical / PubMedQA", "Self-reflection + retrieval", "54.6% PubMedQA", "Top-10 context adds noise"],
            ["CRAG (2024) & RAPTOR (ICLR 2024)", "PopQA / NarrativeQA", "3-way grading & summary tree", "Beats vanilla RAG", "No clinical safety audit"],
        ],
        [2.65, 2.25, 2.55, 2.25, 2.53],
        font_size=11.5,
    )
    add_rect(s7, 0.55, 4.62, 12.23, 2.18, SAGE_CARD, BORDER, rounded=True)
    add_bullets(
        s7,
        0.80,
        4.78,
        11.7,
        1.9,
        [
            ("Hybrid Fusion Works Best:", "MIRAGE (ACL 2024) showed RRF fusion of sparse + dense retrievers consistently outperforms single models."),
            ("Self-Correction Reduces Noise:", "CRAG and Self-BioRAG prove grading evidence before generation prevents irrelevant chunks from hurting answers."),
            ("MedRAGent Synthesis:", "Combines RRF fusion, textbook hierarchy, and 3-way CRAG grading inside a bounded 4-call controller."),
        ],
        font_size=13.5,
        space_after=8,
    )
    add_footer(s7, 7)

    # SLIDE 8 — Gaps in Research
    s8 = prs.slides.add_slide(blank)
    set_bg(s8)
    add_header(s8, "Section 2 · Research Opportunities", "Gaps in Research")
    add_rect(s8, 0.55, 1.25, 12.23, 5.55, WHITE, BORDER, rounded=True)
    add_bullets(
        s8,
        0.85,
        1.58,
        11.6,
        4.9,
        [
            ("Flat Chunk Blindness:", "Published systems treat 125k+ chunks as one flat pool, ignoring textbook-level medical specialty structure."),
            ("Unbounded Iterative Latency:", "Iterative follow-up RAG loops lack deterministic call budgets and query-complexity routing."),
            ("Missing Out-of-Scope Abstention:", "Standard medical RAG pipelines answer even when evidence is weak or non-medical, risking hallucination."),
            ("MCQ-Heavy Evaluation:", "Prior benchmarks prioritize 4-option MCQs over subjective answers with chunk-level citation faithfulness."),
        ],
        font_size=16,
        space_after=18,
    )
    add_footer(s8, 8)

    # SLIDE 9 — Dataset Overview
    s9 = prs.slides.add_slide(blank)
    set_bg(s9)
    add_header(s9, "Section 3 · Corpora & Benchmarks", "Dataset Overview")
    add_table(
        s9,
        0.55,
        1.22,
        12.23,
        2.5,
        ["Dataset / Corpus", "Size & Composition", "Role in MedRAGent", "Key Annotations"],
        [
            ["18 MBBS Textbooks Corpus", "18 PDFs -> 125,847 chunks", "Primary retrieval knowledge base", "chunk_id, textbook_name, source_file"],
            ["Subjective Dev Split", "400 clinical questions", "Phase C chunking & D.1 RRF tuning", "Gold chunk IDs & reference answers"],
            ["Frozen Subjective Test Split", "100 Qs (90 + 10 controls)", "Paired Phase D eval of all 8 systems", "90 retrieval-labeled + 10 out-of-scope"],
            ["PubMedQA (pqa_labeled)", "100 external clinical Qs", "Phase E.1 out-of-domain generalization", "yes / no / maybe + long_answer"],
        ],
        [2.9, 2.75, 3.45, 3.13],
        font_size=11.5,
    )
    add_rect(s9, 0.55, 3.92, 12.23, 2.88, SAGE_CARD, BORDER, rounded=True)
    add_bullets(
        s9,
        0.80,
        4.12,
        11.7,
        2.5,
        [
            ("18 Core Specialties:", "Covers Harrison, Robbins, Katzung, Gray, DSM-5, Schwartz, Nelson, Williams, Janeway, Alberts, and more."),
            ("Strict Dev/Test Separation:", "Fusion weights and thresholds were tuned on the 400-Q dev set before the frozen 100-Q test run."),
            ("Out-of-Scope Safety Controls:", "10 non-medical control questions test whether systems safely abstain instead of hallucinating."),
        ],
        font_size=14.5,
        space_after=12,
    )
    add_footer(s9, 9)

    # SLIDE 10 — Workflow
    s10 = prs.slides.add_slide(blank)
    set_bg(s10)
    add_header(s10, "Section 3 · Execution Pipeline", "End-to-End System Workflow")
    add_rect(s10, 0.55, 1.25, 12.23, 5.55, WHITE, BORDER, rounded=True)
    add_bullets(
        s10,
        0.85,
        1.52,
        11.6,
        5.0,
        [
            ("1. Intent Classification:", "RetrievalController classifies each query as out_of_scope, multi_hop, or factual."),
            ("2. Dual-Space Encoding:", "Tokenizes the query for BM25Okapi and embeds it as a normalized 768-d nomic-embed-text vector."),
            ("3. Bounded Retrieval (<= 4 Calls):", "Routes factual questions to weighted RRF and multi-hop questions to iterative retrieval, within 4 calls."),
            ("4. CRAG Grading & Refinement:", "Abstains if no textbook passage is close (similarity < 0.74, dev-calibrated); else answers or rewrites once."),
            ("5. Grounded Output & Audit:", "Returns SubjectiveResponse with textbook provenance, evidence_status, and JSON audit log."),
        ],
        font_size=15.5,
        space_after=14,
    )
    add_footer(s10, 10)

    # SLIDE 11 — Data Preprocessing
    s11 = prs.slides.add_slide(blank)
    set_bg(s11)
    add_header(s11, "Section 3 · Data Engineering", "Data Preprocessing & Dual-Index Construction")
    add_rect(s11, 0.55, 1.25, 12.23, 5.55, WHITE, BORDER, rounded=True)
    add_bullets(
        s11,
        0.85,
        1.58,
        11.6,
        4.9,
        [
            ("PDF Parsing & Provenance:", "Segmented 18 textbooks into 125,847 clean chunks with deterministic chunk_id and textbook_name tags."),
            ("Phase C Chunking Ablation:", "Benchmarked 5 chunking variants and ChromaDB vs. FAISS+BM25 for recall, storage, and latency."),
            ("Lexical Index (BM25Okapi):", "Built bm25_full_textbooks.pkl using lowercase alphanumeric tokenization for exact medical term matching."),
            ("Dense Index (FAISS IndexFlatIP):", "Stored L2-normalized nomic-embed-text embeddings so inner product equals exact cosine similarity."),
        ],
        font_size=16,
        space_after=18,
    )
    add_footer(s11, 11)

    # SLIDE 12 — Models Architecture: Introduction
    s12 = prs.slides.add_slide(blank)
    set_bg(s12)
    add_header(s12, "Section 4 · System Paradigms", "Models Architecture: Introduction")
    add_rect(s12, 0.55, 1.25, 12.23, 5.55, WHITE, BORDER, rounded=True)
    add_bullets(
        s12,
        0.85,
        1.52,
        11.6,
        5.0,
        [
            ("Single-Strategy Baselines:", "LLM-only control (llama3.2:latest), BM25 lexical search, and Dense FAISS semantic search."),
            ("Hybrid RRF:", "Equal-weight RRF baseline (k=60); the advanced systems use weighted RRF (BM25 0.3, dense 0.7)."),
            ("2-Level Textbook Hierarchical:", "Ranks parent textbooks from 100 hybrid candidates, then keeps top-k chunks from the top 2 books."),
            ("Iterative & Corrective CRAG:", "Iterative refines multi-round queries; CRAG grades evidence and runs max 1 rewrite or abstains."),
            ("Agentic RetrievalController:", "Deterministically routes factual, multi-hop, and out-of-scope queries under a 4-call budget."),
        ],
        font_size=15.5,
        space_after=14,
    )
    add_footer(s12, 12)

    # SLIDE 13 — Models Architecture: Structure & Implementation (Rendered Math PNG!)
    s13 = prs.slides.add_slide(blank)
    set_bg(s13)
    add_header(s13, "Section 4 · Mathematical Formulations", "Models Architecture: Structure & Implementation")

    add_rect(s13, 0.55, 1.15, 12.23, 3.65, BG_IVORY, BORDER, rounded=True)
    s13.shapes.add_picture(str(ASSETS / "eq_retrieval.png"), Inches(2.45), Inches(1.22), height=Inches(3.5))

    add_rect(s13, 0.55, 4.92, 12.23, 1.92, SAGE_CARD, BORDER, rounded=True)
    add_bullets(
        s13,
        0.80,
        5.04,
        11.7,
        1.7,
        [
            ("Why Weighted RRF (0.3:0.7):", "Beat Cross-Encoder reranking on 360-Q dev ablation (Hit@5 0.717 vs. 0.697 at 5,695.5 ms)."),
            ("Bounded Controller (src/controller.py):", "Uses call_budget = 4 and hybrid_threshold = 0.005 (weighted RRF scores) across all routes."),
            ("Uniform Contract (src/subjective.py):", "All 8 systems emit SubjectiveResponse with citations, evidence_status, and abstention_reason."),
        ],
        font_size=13,
        space_after=6,
    )
    add_footer(s13, 13)

    # SLIDE 14 — Model Evaluation Metrics (Rendered Math PNG!)
    s14 = prs.slides.add_slide(blank)
    set_bg(s14)
    add_header(s14, "Section 4 · Quantitative Framework", "Model Evaluation Metrics")

    add_rect(s14, 0.55, 1.18, 12.23, 2.85, BG_IVORY, BORDER, rounded=True)
    s14.shapes.add_picture(str(ASSETS / "eq_metrics.png"), Inches(2.05), Inches(1.25), height=Inches(2.7))

    add_rect(s14, 0.55, 4.18, 12.23, 2.65, WHITE, BORDER, rounded=True)
    add_bullets(
        s14,
        0.80,
        4.32,
        11.7,
        2.35,
        [
            ("Retrieval Presence & Coverage:", "Hit@5 and Recall@5 evaluate whether gold source chunks appear in top-5 results across 90 labeled Qs."),
            ("Ranking Quality (MRR):", "Rewards placing the first relevant textbook passage at rank 1 rather than lower ranks."),
            ("Claim-Level (RAGChecker, NeurIPS 2024):", "Atomic claims checked by an NLI model give precision, recall, F1, faithfulness, hallucination and self-knowledge."),
        ],
        font_size=14,
        space_after=10,
    )
    add_footer(s14, 14)

    # SLIDE 15 — Model Performance Comparison (Chart + Compact Summary!)
    s15 = prs.slides.add_slide(blank)
    set_bg(s15)
    add_header(s15, "Section 4 · Experimental Results", "Model Performance Comparison (Frozen Test & PubMedQA)")

    add_rect(s15, 0.55, 1.15, 12.23, 3.72, WHITE, BORDER, rounded=True)
    s15.shapes.add_picture(str(ASSETS / "chart_comparison.png"), Inches(0.68), Inches(1.20), width=Inches(11.95))

    add_rect(s15, 0.55, 4.98, 12.23, 1.86, SAGE_CARD, BORDER, rounded=True)
    add_bullets(
        s15,
        0.80,
        5.10,
        11.7,
        1.65,
        [
            ("Hybrid RRF Leads Retrieval:", "Equal-weight RRF: Hit@5 0.7556, Recall@5 0.7167, MRR 0.5993 (+10.0 points Hit@5 over BM25)."),
            ("Advanced Workflows:", "CRAG Hit@5 0.6889 with 14% abstention (was 40%); Hierarchical lexical faithfulness 0.943; Controller 15% abstention."),
            ("External & Literature:", "PubMedQA BM25 baseline: 37.0% acc, 0.9967 faithfulness; vs. MedRAG (71.6%), i-MedRAG (69.68%), Self-BioRAG (54.6%)."),
        ],
        font_size=13,
        space_after=6,
    )
    add_footer(s15, 15)

    # SLIDE 16 — RAGChecker claim-level evaluation
    s16r = prs.slides.add_slide(blank)
    set_bg(s16r)
    add_header(s16r, "Section 4 · Claim-Level Evaluation", "RAGChecker Results vs. Published Systems")
    add_table(
        s16r,
        0.55,
        1.18,
        12.23,
        3.6,
        ["System (90 answerable test Qs)", "Claim F1 ↑", "Faithfulness ↑", "Hallucination ↓", "Self-knowledge ↓", "Out-of-scope declined"],
        [
            ["LLM-only (no retrieval)", "17.8", "0.0", "80.9", "19.1", "0 / 10"],
            ["BM25 RAG", "26.6", "59.2", "29.3", "11.5", "1 / 10"],
            ["Hybrid RRF", "27.7", "62.9", "28.3", "8.8", "0 / 10"],
            ["Iterative RAG (most accurate)", "28.5", "66.1", "24.4", "9.5", "0 / 10"],
            ["Corrective RAG (best balance)", "27.2", "68.5", "23.6", "7.9", "7 / 10"],
            ["Agentic Controller", "22.7", "61.8", "28.8", "9.4", "7 / 10"],
            ["Iterative + fact-check (high-safety)", "17.6", "85.7", "9.8", "4.5", "5 / 10"],
            ["Published: BM25 + Llama3-8B (BioASQ)", "38.5", "93.8", "5.7", "0.5", "–"],
            ["Published: E5-Mistral + GPT-4 (BioASQ)", "46.7", "97.5", "2.2", "0.3", "–"],
        ],
        [4.03, 1.5, 1.6, 1.7, 1.7, 1.7],
        font_size=11,
    )
    add_rect(s16r, 0.55, 4.95, 12.23, 1.9, SAGE_CARD, BORDER, rounded=True)
    add_bullets(
        s16r,
        0.80,
        5.07,
        11.7,
        1.7,
        [
            ("Grounding Works:", "Hallucination falls from 80.9% to 24–30% (9.8% with the fact-check); all 7 RAG pipelines beat LLM-only on F1 (Holm p ≤ 0.035)."),
            ("Dev-Calibrated CRAG:", "F1 14.9 → 27.2 and out-of-scope declines 4 → 7 of 10, while wrongly declining only 8% of answerable questions."),
            ("Published Rows Are Context, Not a Ranking:", "They use GPT-4 / Llama3-70B generators and checkers on BioASQ; MedX.ai runs a 3B model locally on a laptop."),
        ],
        font_size=12.5,
        space_after=5,
    )
    add_footer(s16r, 16)

    # SLIDE 17 — Interactive UI (Real Screenshot + 4 Crisp Bullets!)
    s16 = prs.slides.add_slide(blank)
    set_bg(s16)
    add_header(s16, "Section 5 · Interactive Application", "Interactive UI — Live Agentic Web App")

    # Left: Real UI Screenshot
    add_rect(s16, 0.55, 1.25, 7.35, 4.35, WHITE, BORDER, rounded=True)
    s16.shapes.add_picture(str(ASSETS / "ui_screenshot.jpg"), Inches(0.65), Inches(1.35), width=Inches(7.15))  # 2:1 screenshot of the live UI

    # Right: 4 Crisp 1-2 line Bullets
    add_rect(s16, 8.08, 1.25, 4.70, 5.55, SAGE_CARD, BORDER, rounded=True)
    add_card_title(s16, 8.28, 1.42, 4.30, "Key UI Features (ui/)", EMERALD, 16)
    add_bullets(
        s16,
        8.28,
        1.88,
        4.30,
        4.75,
        [
            ("Same Pipelines as Evaluated:", "FastAPI + SSE server runs src/systems.py, so the demo matches the reported results."),
            ("Agentic Controller by Default:", "Selector also offers CRAG, Iterative, Hierarchical and Hybrid RRF."),
            ("Live Background Trace:", "Streams the agent's intent, route, retrieval calls used and cited passages."),
            ("High-Safety Switch:", "Fact-checks each sentence against the passages, removes unsupported ones and declines if none remain."),
        ],
        font_size=13.5,
        space_after=14,
    )

    add_rect(s16, 0.55, 5.72, 7.35, 1.08, NAVY_CARD, BORDER, rounded=True)
    add_bullets(
        s16,
        0.75,
        5.84,
        6.95,
        0.85,
        [
            ("Live Demo:", "uvicorn ui.server:app → http://127.0.0.1:8000/ (Ollama with llama3.2 and nomic-embed-text)."),
        ],
        font_size=13,
        space_after=4,
    )
    add_footer(s16, 17)

    # SLIDE 18 — Best-Performing Model Analysis (Trade-off Chart + 3 Crisp Bullets!)
    s17 = prs.slides.add_slide(blank)
    set_bg(s17)
    add_header(s17, "Section 5 · Deep-Dive Diagnostics", "Best-Performing Model Analysis")

    add_rect(s17, 0.55, 1.15, 12.23, 3.45, WHITE, BORDER, rounded=True)
    s17.shapes.add_picture(str(ASSETS / "chart_tradeoff.png"), Inches(0.79), Inches(1.20), width=Inches(11.75))

    add_rect(s17, 0.55, 4.75, 12.23, 2.10, SAGE_CARD, BORDER, rounded=True)
    add_bullets(
        s17,
        0.80,
        4.88,
        11.7,
        1.88,
        [
            ("Most Accurate — Iterative RAG:", "Highest claim F1 (28.5) and recall (47.2); best retrieval is equal-weight Hybrid RRF (Hit@5 0.7556)."),
            ("Best Balance — Corrective RAG:", "F1 27.2 with the highest faithfulness (68.5%) and lowest hallucination (23.6%); declines 7 of 10 out-of-scope Qs."),
            ("Safest — High-Safety Mode:", "Fact-check cuts hallucination to 9.8% (faithfulness 85.7%) at the cost of F1 (17.6); offered as a UI switch."),
        ],
        font_size=13.5,
        space_after=8,
    )
    add_footer(s17, 18)

    # SLIDE 19 — Future Scope & References
    s18 = prs.slides.add_slide(blank)
    set_bg(s18)
    add_header(s18, "Section 5 · Roadmap & Citations", "Future Scope, Reproducibility & References")
    add_rect(s18, 0.55, 1.22, 12.23, 2.65, SAGE_CARD, BORDER, rounded=True)
    add_card_title(s18, 0.80, 1.35, 11.7, "Future Scope & Reproducibility Package", EMERALD, 16)
    add_bullets(
        s18,
        0.80,
        1.74,
        11.7,
        2.0,
        [
            ("Smarter Abstention:", "Replace the single 0.74 similarity gate with a learned classifier; 3 of 10 out-of-scope questions are still answered."),
            ("Stronger Evaluation:", "Score the 400-Q dev split, use a larger claim checker, and add clinician review and full PubMedQA runs."),
            ("Reproducibility:", "Pinned requirements.txt, 75 passing pytest tests, frozen v3 outputs, dev calibration data and exact commands."),
        ],
        font_size=13.5,
        space_after=8,
    )

    add_rect(s18, 0.55, 4.05, 12.23, 2.75, WHITE, BORDER, rounded=True)
    add_card_title(s18, 0.80, 4.18, 11.7, "References", NAVY, 16)
    add_bullets(
        s18,
        0.80,
        4.56,
        11.7,
        2.15,
        [
            ("[1]", "P. Lewis et al., 'Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,' NeurIPS, 2020."),
            ("[2]", "G. Xiong et al., 'Benchmarking Retrieval-Augmented Generation for Medicine (MedRAG/MIRAGE),' Findings of ACL, 2024."),
            ("[3]", "G. Xiong et al., 'Improving RAG in Medicine with Iterative Follow-up Questions (i-MedRAG),' arXiv, 2024."),
            ("[4]", "M. Jeong et al., 'Improving Medical Reasoning through Retrieval and Self-Reflection (Self-BioRAG),' Bioinformatics, 2024."),
            ("[5]", "S.-Q. Yan et al., 'Corrective Retrieval Augmented Generation (CRAG),' arXiv, 2024; P. Sarthi et al., 'RAPTOR,' ICLR, 2024."),
            ("[6]", "D. Ru et al., 'RAGChecker: A Fine-grained Framework for Diagnosing Retrieval-Augmented Generation,' NeurIPS, 2024."),
        ],
        font_size=11.5,
        space_after=3,
    )
    add_footer(s18, 19)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "MedRAGent_EndSem_Defense_Group52.pptx"
    build_deck(target)
    print(f"Saved: {target}")

"""Build the formal 18-slide Times New Roman End-Sem Defense PPTX for Major Group 52."""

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
GOLD_SOFT = RGBColor(0xF8, 0xF5, 0xEB)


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


def add_footer(slide, slide_num: int, total: int = 18) -> None:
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
    font_size: int = 14,
    space_after: int = 8,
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


def add_card_title(slide, x: float, y: float, w: float, title: str, color: RGBColor = NAVY, size: int = 15) -> None:
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(0.34))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.color.rgb = color


def add_table(slide, x: float, y: float, w: float, h: float, headers: list[str], rows: list[list[str]], col_widths: list[float], font_size: int = 11) -> None:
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

    tb_title = s1.shapes.add_textbox(Inches(0.9), Inches(1.2), Inches(11.5), Inches(1.8))
    tf = tb_title.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    r1 = p1.add_run()
    r1.text = "MedX.ai — MedRAGent"
    r1.font.name = FONT
    r1.font.size = Pt(40)
    r1.font.bold = True
    r1.font.color.rgb = NAVY

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(8)
    r2 = p2.add_run()
    r2.text = "Hierarchical, Corrective & Agentic Retrieval for 18-Textbook Medical Question Answering"
    r2.font.name = FONT
    r2.font.size = Pt(20)
    r2.font.bold = True
    r2.font.color.rgb = EMERALD

    # Two balanced info cards
    add_rect(s1, 0.9, 3.35, 5.55, 2.55, NAVY_CARD, BORDER, rounded=True)
    add_card_title(s1, 1.15, 3.55, 5.0, "Project & Supervision", NAVY, 16)
    add_bullets(
        s1,
        1.15,
        4.0,
        5.05,
        1.8,
        [
            ("Project Group:", "Major Group 52 (7th Semester Major Capstone)"),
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
    r_sub.text = "18 Core MBBS Textbooks (125,847 Chunks) · Frozen 500-Q Benchmark · External PubMedQA Validation · Live Trace UI"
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
        1.48,
        11.6,
        5.1,
        [
            ("Part 1 — Mid-Sem Recap & Foundations (Slides 3–5):", "Comparison of Mid-Sem milestones vs. End-Sem deliverables, introduction to Medical RAG, and clinical motivation for MBBS students and doctors."),
            ("Part 2 — Problem, Literature & Research Gaps (Slides 6–8):", "Formal problem statement and four capstone objectives, synthesis of MedRAG/MIRAGE, i-MedRAG, Self-BioRAG, CRAG & RAPTOR, and four concrete research gaps."),
            ("Part 3 — Data, Workflow & Preprocessing (Slides 9–11):", "Full 18-textbook corpus (125,847 chunks), frozen 500-question subjective benchmark, PubMedQA external set, end-to-end workflow, and dual BM25/FAISS indexing."),
            ("Part 4 — Mathematical Architecture & Results (Slides 12–15):", "Formal retrieval formulations (BM25, Cosine, Weighted RRF, 2-Level Hierarchical, CRAG thresholds), evaluation metrics, and paired quantitative comparisons."),
            ("Part 5 — Interactive UI, Analysis & Future Scope (Slides 16–18):", "Botanical Glassmorphism live-trace UI, best-performing model analysis, threshold calibration roadmap, reproducibility package, and references."),
        ],
        font_size=15,
        space_after=14,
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
        1.92,
        5.45,
        4.7,
        [
            ("MCQ Proof-of-Concept (Phase 0):", "Established that RAG outperforms LLM-only on MedQA-US (1,273 dev questions) using the DSM-5 textbook."),
            ("Initial Retrieval Baselines (Phase A/B):", "Implemented standalone BM25 lexical, Dense FAISS, and early Hybrid RRF prototypes on single-book subsets."),
            ("Track A & Track B Prototypes:", "Tested early DSM-5 RAPTOR-style hierarchical retrieval (Track A) and multi-round iterative prompting (Track B) on 78 DSM-5 questions."),
            ("Mid-Sem Gap Identified:", "System was not yet scaled across all 18 textbooks, lacked a frozen subjective test set, had no CRAG abstention, and had no live UI."),
        ],
        font_size=13,
        space_after=10,
    )

    add_rect(s3, 6.83, 1.25, 5.95, 5.55, SAGE_CARD, BORDER, rounded=True)
    add_card_title(s3, 7.08, 1.45, 5.45, "Built & Verified for End-Sem (Phases C–E)", EMERALD, 17)
    add_bullets(
        s3,
        7.08,
        1.92,
        5.45,
        4.7,
        [
            ("Full 18-Textbook Corpus (Phase C):", "Processed 18 core MBBS textbooks into 125,847 chunks; benchmarked 5 chunking/storage variants and froze BM25 + FAISS indexes."),
            ("500-Q Frozen Benchmark & Phase D:", "Evaluated 8 systems on 100 frozen test questions (90 retrieval-labeled + 10 out-of-scope controls) and ran 360-Q fusion ablations."),
            ("Corrective & Agentic Routing:", "Implemented CorrectiveRAGPipeline (src/corrective.py) and deterministic RetrievalController (src/controller.py, max 4 calls)."),
            ("Phase E Validation, UI & Repro:", "Ran PubMedQA external validation (n=100), compiled literature comparison, built the live-trace Glassmorphism UI, and froze requirements."),
        ],
        font_size=13,
        space_after=10,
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
        1.48,
        11.6,
        5.1,
        [
            ("Limitations of Parametric LLMs in Medicine:", "Standalone Large Language Models store medical knowledge inside frozen weights; when queried on rare drug interactions or exact diagnostic criteria, they frequently hallucinate plausible-sounding but unverified statements."),
            ("Role of Retrieval-Augmented Generation (RAG):", "Medical RAG retrieves relevant textbook passages at inference time and conditions answer generation strictly on those passages, providing verifiable citations and reducing factual drift."),
            ("Why Single-Step Vector RAG Fails on Clinical Textbooks:", "Conventional flat top-k dense retrieval struggles with exact medical acronyms (e.g., DKA, pheochromocytoma), scattered multi-chapter evidence, and non-medical out-of-scope queries."),
            ("The MedRAGent Architecture:", "Unifies sparse lexical search (BM25Okapi) and normalized dense semantic search (FAISS IndexFlatIP) with 2-level textbook hierarchy, Corrective RAG grading, and bounded agentic routing."),
        ],
        font_size=15,
        space_after=14,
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
        1.48,
        11.6,
        5.1,
        [
            ("Information Overload Across 18+ Core Textbooks:", "MBBS students and residents must synthesize knowledge from massive reference books such as Harrison's Internal Medicine, Robbins Pathology, Katzung Pharmacology, and DSM-5, each spanning 1,000+ pages."),
            ("Exam Preparation & Differential Diagnosis:", "Medical learners need rapid cross-checking of diagnostic criteria, first-line vs. second-line pharmacology, and look-alike clinical syndromes directly anchored to primary textbooks."),
            ("Point-of-Care Speed with Traceability:", "Clinicians in busy wards or OPDs benefit from cited textbook excerpts in seconds rather than manually searching indices across multiple specialties."),
            ("Safety-First Educational Positioning:", "Unlike black-box chatbots that always guess, MedRAGent explicitly surfaces supporting textbooks, displays retrieval confidence, abstains when evidence is weak, and warns that it is an educational aid—not a clinical substitute."),
        ],
        font_size=15,
        space_after=14,
    )
    add_footer(s5, 5)

    # SLIDE 6 — Objective and Problem Statement
    s6 = prs.slides.add_slide(blank)
    set_bg(s6)
    add_header(s6, "Section 2 · Research Framing", "Objective and Problem Statement")
    add_rect(s6, 0.55, 1.22, 12.23, 1.45, NAVY_CARD, BORDER, rounded=True)
    add_card_title(s6, 0.80, 1.35, 11.7, "Problem Statement", NAVY, 16)
    add_bullets(
        s6,
        0.80,
        1.72,
        11.7,
        0.85,
        [
            ("Core Gap:", "Conventional medical RAG relies on static, single-step flat top-k retrieval that fails to integrate scattered multi-book evidence, lacks bounded reasoning budgets, and over-answers out-of-scope queries."),
        ],
        font_size=14,
        space_after=4,
    )

    add_rect(s6, 0.55, 2.85, 12.23, 3.95, WHITE, BORDER, rounded=True)
    add_card_title(s6, 0.80, 3.02, 11.7, "Four Measurable Capstone Objectives", EMERALD, 16)
    add_bullets(
        s6,
        0.80,
        3.45,
        11.7,
        3.2,
        [
            ("Objective 1 — Full 18-Textbook Scaling:", "Index all 18 core MBBS textbooks (125,847 chunks) into paired BM25Okapi lexical and L2-normalized FAISS dense vector stores with complete chunk provenance."),
            ("Objective 2 — Multi-Paradigm Retrieval:", "Implement and benchmark Weighted Hybrid RRF, 2-Level Textbook Hierarchical, Iterative Query Reformulation, and Corrective RAG (CRAG) on a frozen 500-Q subjective benchmark."),
            ("Objective 3 — Bounded Agentic Control & Abstention:", "Design a deterministic RetrievalController (max 4 retrieval calls) that classifies factual, multi-hop, and out-of-scope queries and enforces safe clinical abstention."),
            ("Objective 4 — External Validation & Live Trace UI:", "Verify out-of-domain generalization on PubMedQA, benchmark against published literature, and deploy a transparent real-time UI showing intermediate retrieval steps."),
        ],
        font_size=13.5,
        space_after=9,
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
        3.15,
        ["Paper & Venue", "Corpus / Dataset", "Method", "Reported Result", "Key Limitation"],
        [
            ["RAG (Lewis et al., NeurIPS 2020)", "Wikipedia / NQ / FEVER", "DPR dense retriever + BART generator", "SOTA open-domain QA", "General domain; single-step flat retrieval"],
            ["MedRAG / MIRAGE (Xiong et al., ACL 2024)", "MedCorp (7,663 Qs, 5 tasks)", "BM25 + MedCPT + RRF-4 fusion", "GPT-3.5 CoT: 60.7% -> 71.6%", "Single-step flat chunks; no abstention"],
            ["i-MedRAG (Xiong et al., arXiv 2024)", "MedCorp / MedQA-US", "Iterative follow-up LLM queries", "69.68% zero-shot MedQA", "Unbounded LLM loops; higher latency"],
            ["Self-BioRAG (Jeong et al., Bioinf. 2024)", "Biomedical / PubMedQA", "Self-reflection + selective retrieval", "54.6% PubMedQA (vs 46.2% RAG)", "Noisy top-10 context hurts abstract QA"],
            ["CRAG (Yan et al., 2024) & RAPTOR (ICLR 2024)", "PopQA / NarrativeQA", "3-way grading & recursive tree", "Outperforms vanilla RAG", "General domain; no clinical safety audit"],
        ],
        [2.65, 2.25, 2.55, 2.25, 2.53],
        font_size=11,
    )
    add_rect(s7, 0.55, 4.55, 12.23, 2.25, SAGE_CARD, BORDER, rounded=True)
    add_bullets(
        s7,
        0.80,
        4.70,
        11.7,
        2.0,
        [
            ("Key Literature Insight 1 — Hybrid Fusion Dominance:", "MIRAGE (ACL 2024) proved that combining sparse lexical (BM25) and dense semantic retrievers via Reciprocal Rank Fusion consistently outperforms single-retriever pipelines."),
            ("Key Literature Insight 2 — Need for Self-Correction:", "CRAG (2024) and Self-BioRAG (2024) show that grading retrieved evidence before generation prevents noisy or irrelevant chunks from corrupting the final answer."),
            ("Key Literature Insight 3 — Direct Motivation for MedRAGent:", "MedRAGent adapts RRF hybrid fusion, textbook-level hierarchy, and 3-way CRAG grading into a unified, bounded controller tailored for 18 medical textbooks."),
        ],
        font_size=13,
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
        1.48,
        11.6,
        5.1,
        [
            ("Gap 1 — Flat Chunk Blindness Across Specialties:", "Existing medical RAG pipelines treat 125,000+ chunks as an unstructured flat pool, ignoring that clinical questions naturally map to specific parent textbooks (e.g., Pharmacology vs. Psychiatry)."),
            ("Gap 2 — Unbounded Iterative Loops & Latency Spikes:", "Iterative follow-up retrieval methods (such as i-MedRAG) issue open-ended LLM reformulation calls without deterministic call budgets or query-complexity routing."),
            ("Gap 3 — Absence of Explicit Out-of-Scope Abstention:", "Most published RAG systems force an answer even on non-medical queries or weak evidence, whereas clinical tools require explicit abstention policies and control benchmarks."),
            ("Gap 4 — Over-Reliance on Multiple-Choice Accuracy:", "Standard benchmarks (MedQA, MedMCQA) measure 4-option selection rather than subjective, multi-sentence clinical synthesis with chunk-level citation faithfulness diagnostics."),
        ],
        font_size=15,
        space_after=14,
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
        2.45,
        ["Dataset / Corpus", "Size & Composition", "Role in MedRAGent", "Key Annotations"],
        [
            ["18 MBBS Textbooks Corpus", "18 PDFs -> 125,847 chunks", "Primary retrieval knowledge base", "chunk_id, textbook_name, source_file"],
            ["Subjective Dev Split", "400 clinical questions", "Phase C chunking & Phase D.1 RRF tuning", "Gold chunk IDs & reference answers"],
            ["Frozen Subjective Test Split", "100 questions (90 + 10 controls)", "Paired Phase D evaluation of all 8 systems", "90 retrieval-labeled + 10 out-of-scope"],
            ["PubMedQA (pqa_labeled)", "100 external clinical questions", "Phase E.1 out-of-domain generalization", "yes / no / maybe + long_answer"],
        ],
        [2.9, 2.75, 3.45, 3.13],
        font_size=11.5,
    )
    add_rect(s9, 0.55, 3.88, 12.23, 2.92, SAGE_CARD, BORDER, rounded=True)
    add_bullets(
        s9,
        0.80,
        4.04,
        11.7,
        2.65,
        [
            ("Breadth of 18 Specialties:", "Includes Anatomy (Gray), Biochemistry (Lippincott), Cell Biology (Alberts), First Aid Step 1 & 2, Gynecology (Novak), Histology (Ross), Immunology (Janeway), Internal Medicine (Harrison), Neurology (Adams), Obstetrics (Williams), Pathology (Robbins, Pathoma), Pediatrics (Nelson), Pharmacology (Katzung), Physiology (Levy), Psychiatry (DSM-5), and Surgery (Schwartz)."),
            ("Strict Dev/Test Isolation:", "All fusion weights (0.3 BM25 : 0.7 Dense) and chunking choices were tuned exclusively on the 400-Q dev set before a single frozen run on the 100-Q test set."),
            ("Dedicated Safety Controls:", "Ten explicit out-of-scope non-medical questions are embedded in the frozen test set to measure over-answering vs. correct abstention rates."),
        ],
        font_size=13,
        space_after=8,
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
        1.45,
        11.6,
        5.15,
        [
            ("Step 1 — Intent Classification (RetrievalController):", "Incoming user queries are deterministically classified into out_of_scope (immediate safe refusal), multi_hop (comparison, mechanism, or sequence queries), or factual single-hop medical queries."),
            ("Step 2 — Dual-Space Query Encoding:", "Each valid query is tokenized into lowercase alphanumeric terms for BM25Okapi scoring and simultaneously encoded into an L2-normalized dense vector (nomic-embed-text:latest for frozen eval; all-MiniLM-L6-v2 for fast UI serving)."),
            ("Step 3 — Bounded Retrieval Execution (Budget <= 4 Calls):", "The controller dispatches Weighted Hybrid RRF (0.3:0.7), 2-Level Textbook Hierarchical, Iterative Reformulation, or Corrective RAG while enforcing a strict maximum of 4 retrieval operations."),
            ("Step 4 — CRAG Evidence Grading & Refinement:", "Retrieved passages are graded into CORRECT (>0.70 confidence), AMBIGUOUS (0.35–0.70, triggering at most 1 bounded query rewrite), or INCORRECT (<0.35, triggering clinical abstention)."),
            ("Step 5 — Grounded Synthesis & JSON Audit Trail:", "The generator produces a structured SubjectiveResponse with textbook provenance, evidence_status (supported / partial / abstained), limitations, and a downloadable audit record."),
        ],
        font_size=14,
        space_after=11,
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
        1.48,
        11.6,
        5.1,
        [
            ("18-Textbook Parsing & Metadata Preservation:", "Raw medical textbook PDFs were cleaned and segmented into 125,847 coherent passages, each tagged with deterministic chunk_id, textbook_name, title, and source_file metadata."),
            ("Phase C Chunking & Storage Ablations:", "Evaluated five chunking configurations and benchmarked vector stores (ChromaDB vs. FAISS IndexFlatIP + pickled BM25Okapi) to optimize recall, memory footprint, and millisecond query latency."),
            ("Lexical Index (bm25_full_textbooks.pkl):", "Constructed an in-memory BM25Okapi index using deterministic lowercase alphanumeric tokenization ([a-z0-9]+) to guarantee exact matching on drug names, enzymes, and clinical syndromes."),
            ("Dense Vector Index (dense_full_textbooks.faiss):", "Pre-computed L2-normalized embeddings via nomic-embed-text:latest and stored them in FAISS IndexFlatIP so inner-product search computes exact cosine similarity across all 125,847 chunks."),
        ],
        font_size=15,
        space_after=14,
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
        1.48,
        11.6,
        5.1,
        [
            ("Control & Single-Retriever Baselines:", "Includes (1) LLM-Only Control (llama3.2:latest without retrieval), (2) BM25 Lexical Retriever, and (3) Dense FAISS Retriever, establishing the exact value added by retrieval and fusion."),
            ("Weighted Hybrid RRF (Paired Baseline):", "Fuses top-k BM25 and Dense FAISS candidate lists using Reciprocal Rank Fusion (k=60) with dev-tuned weights (0.3 BM25 : 0.7 Dense) to capture both exact terminology and semantic paraphrases."),
            ("2-Level Textbook Hierarchical Retrieval:", "Exploits corpus organization by retrieving 100 hybrid candidates, ranking parent textbooks via reciprocal candidate rank, and retaining top-k chunks exclusively from the top 2 textbooks."),
            ("Iterative & Corrective RAG (CRAG):", "Iterative RAG refines follow-up queries across bounded rounds; Corrective RAG (src/corrective.py) grades evidence adequacy, extracts supporting strips, and performs max 1 query rewrite or safe abstention."),
            ("Deterministic Agentic Controller (src/controller.py):", "Orchestrates Hybrid, Iterative, and Corrective workflows under a hard 4-call retrieval budget based on query intent and initial evidence scores."),
        ],
        font_size=14,
        space_after=11,
    )
    add_footer(s12, 12)

    # SLIDE 13 — Models Architecture: Structure & Implementation (Math!)
    s13 = prs.slides.add_slide(blank)
    set_bg(s13)
    add_header(s13, "Section 4 · Mathematical Formulations", "Models Architecture: Structure & Implementation")

    add_rect(s13, 0.55, 1.22, 6.0, 2.65, NAVY_CARD, BORDER, rounded=True)
    add_card_title(s13, 0.78, 1.34, 5.55, "1. Lexical & Dense Similarity Scoring", NAVY, 15)
    add_bullets(
        s13,
        0.78,
        1.70,
        5.55,
        2.05,
        [
            ("BM25Okapi:", "BM25(q, d) = Sum_t IDF(t) * [f(t,d)*(k1+1)] / [f(t,d) + k1*(1 - b + b*|d|/avgdl)]"),
            ("Normalized Cosine (FAISS IndexFlatIP):", "sim_cos(q, d) = (E(q) . E(d)) / (||E(q)||_2 * ||E(d)||_2)"),
            ("Weighted RRF (k = 60):", "RRF(d) = 0.3 / (60 + r_BM25(d)) + 0.7 / (60 + r_Dense(d))"),
        ],
        font_size=12.5,
        space_after=8,
    )

    add_rect(s13, 6.78, 1.22, 6.0, 2.65, SAGE_CARD, BORDER, rounded=True)
    add_card_title(s13, 7.01, 1.34, 5.55, "2. Hierarchy & CRAG Thresholds", EMERALD, 15)
    add_bullets(
        s13,
        7.01,
        1.70,
        5.55,
        2.05,
        [
            ("2-Level Textbook Score:", "S_book(B) = Sum_{d in B & C_100} 1 / (60 + r_hybrid(d)); keep top-k from top-2 books."),
            ("CRAG Confidence c:", "c > 0.70 -> CORRECT (direct synthesis); 0.35 <= c <= 0.70 -> AMBIGUOUS (max 1 rewrite)."),
            ("Safety Cutoff:", "c < 0.35 -> INCORRECT (safe clinical abstention; zero ungrounded guessing)."),
        ],
        font_size=12.5,
        space_after=8,
    )

    add_rect(s13, 0.55, 4.05, 12.23, 2.75, WHITE, BORDER, rounded=True)
    add_card_title(s13, 0.80, 4.18, 11.7, "3. Implementation Details (Phase D.1 Ablation & Bounded Routing)", NAVY, 15)
    add_bullets(
        s13,
        0.80,
        4.55,
        11.7,
        2.15,
        [
            ("Why Weighted RRF (0.3:0.7) Beat Cross-Encoder Reranking:", "On the 360-Q dev ablation, Weighted RRF achieved Hit@5 = 0.717 and Recall@5 = 0.664, whereas CrossEncoder (ms-marco-MiniLM-L-6-v2) scored 0.697 Hit@5 at 5,695.5 ms latency."),
            ("Bounded Agentic Controller (src/controller.py):", "Uses hybrid_threshold = 0.015 and call_budget = 4; routes factual queries to Hybrid, multi_hop queries to Iterative/Corrective, and out_of_scope queries to immediate refusal."),
            ("Uniform Response Contract (src/subjective.py):", "All 8 evaluated systems emit an identical SubjectiveResponse dataclass with answer, citations, evidence_status, abstention_reason, and retrieval_results."),
        ],
        font_size=13,
        space_after=8,
    )
    add_footer(s13, 13)

    # SLIDE 14 — Model Evaluation Metrics
    s14 = prs.slides.add_slide(blank)
    set_bg(s14)
    add_header(s14, "Section 4 · Quantitative Framework", "Model Evaluation Metrics")
    add_rect(s14, 0.55, 1.25, 12.23, 5.55, WHITE, BORDER, rounded=True)
    add_bullets(
        s14,
        0.85,
        1.45,
        11.6,
        5.15,
        [
            ("Hit@5 (Retrieval Presence):", "Hit@5 = (1 / N) * Sum_{i=1..N} I(|R_5(i) & G(i)| > 0). Measures the fraction of the 90 retrieval-labeled test queries where at least one gold chunk appears in top-5 results."),
            ("Recall@5 (Evidence Coverage):", "Recall@5 = (1 / N) * Sum_{i=1..N} |R_5(i) & G(i)| / |G(i)|. Captures how completely the retriever recovers all gold source passages needed for multi-passage answers."),
            ("Mean Reciprocal Rank (MRR):", "MRR = (1 / N) * Sum_{i=1..N} 1 / rank_1(R_5(i) & G(i)). Rewards placing the first relevant textbook passage at rank 1 rather than rank 4 or 5."),
            ("Lexical Citation Faithfulness & Abstention:", "Faithfulness measures the fraction of answer sentences sharing >= 15% non-stopword overlap with cited chunks (diagnostic, not clinical judgment); Abstention tracks total refusal rate and correct refusal on the 10 out-of-scope controls."),
            ("External PubMedQA Metrics:", "Evaluates Decision Accuracy and unweighted Macro-F1 = (1/3) * Sum_{c in {yes,no,maybe}} (2*P_c*R_c)/(P_c+R_c) alongside mean end-to-end latency (ms/query)."),
        ],
        font_size=13.5,
        space_after=10,
    )
    add_footer(s14, 14)

    # SLIDE 15 — Model Performance Comparison
    s15 = prs.slides.add_slide(blank)
    set_bg(s15)
    add_header(s15, "Section 4 · Experimental Results", "Model Performance Comparison (Frozen Test & PubMedQA)")
    add_table(
        s15,
        0.55,
        1.18,
        12.23,
        3.55,
        ["System (18-Textbook Test, n=100)", "Hit@5", "Recall@5", "MRR", "Lex. Faithfulness", "Abstention", "Latency (ms)"],
        [
            ["LLM-Only Control (llama3.2:latest)", "0.0000", "0.0000", "0.0000", "0.0000", "0.00", "1,596.5"],
            ["BM25 Lexical Baseline", "0.6556", "0.6222", "0.5717", "0.6593", "0.02", "4,429.0"],
            ["Dense FAISS Baseline", "0.6444", "0.6056", "0.5124", "0.6942", "0.03", "2,505.2"],
            ["Hybrid RRF (0.3 BM25 : 0.7 Dense)", "0.7556", "0.7167", "0.5993", "0.6758", "0.01", "4,974.1"],
            ["Corrective RAG (CRAG)", "0.6889", "0.6444", "0.5661", "0.3919", "0.59", "6,580.7"],
            ["Hierarchical (2-Level Textbook)", "0.6444", "0.6111", "0.5389", "0.7350", "0.04", "4,886.7"],
            ["Iterative RAG", "0.6444", "0.6056", "0.5085", "0.7042", "0.01", "9,866.0"],
            ["Agentic Controller (<= 4 calls)", "0.6444", "0.6056", "0.5356", "0.5767", "0.31", "10,196.0"],
        ],
        [4.13, 1.15, 1.25, 1.15, 1.65, 1.35, 1.55],
        font_size=11,
    )
    add_rect(s15, 0.55, 4.90, 12.23, 1.92, SAGE_CARD, BORDER, rounded=True)
    add_bullets(
        s15,
        0.80,
        5.02,
        11.7,
        1.7,
        [
            ("Hybrid RRF Leads Retrieval:", "Achieves +10.0% Hit@5 over BM25 (0.7556 vs. 0.6556) and +11.1% over Dense (0.6444), proving BM25 + FAISS fusion is essential."),
            ("PubMedQA External Transfer (Phase E.1, n=100):", "BM25 no-LLM heuristic achieved 37.0% decision accuracy, 0.2948 Macro-F1, 0.9967 lexical faithfulness, and 941.9 ms/query; --mode frozen is packaged for Ollama hosts."),
            ("Literature Context (Phase E.3):", "Compares alongside MedRAG/MIRAGE (71.6% avg on 5 tasks, GPT-3.5), i-MedRAG (69.68% MedQA), and Self-BioRAG (54.6% PubMedQA)."),
        ],
        font_size=12.5,
        space_after=6,
    )
    add_footer(s15, 15)

    # SLIDE 16 — UI
    s16 = prs.slides.add_slide(blank)
    set_bg(s16)
    add_header(s16, "Section 5 · Interactive Application", "Interactive UI — MedRAGent Glassmorphism Web App")
    add_rect(s16, 0.55, 1.25, 12.23, 5.55, WHITE, BORDER, rounded=True)
    add_bullets(
        s16,
        0.85,
        1.48,
        11.6,
        5.1,
        [
            ("Architecture (ui/server.py + ui/static/):", "Built with a FastAPI backend using Server-Sent Events (SSE) streaming paired with a responsive Botanical/Sage frosted-glass HTML/CSS/JS interface (backdrop-filter: blur(26px), GPU-composited 60fps animations)."),
            ("Clean Default Workspace (History + Chatbot):", "Left panel displays saved conversation history (+ New, Clear); center panel expands to full width by default with pre-loaded clinical query support, grounded answers, evidence status badges, and textbook chips."),
            ("High-Visibility 'Show Background Process' Toggle:", "An emerald CTA button in the header slides open the right-hand Background Trace panel on demand, streaming real-time bullet logs showing agentic strategy selection, all-MiniLM-L6-v2 embedding, retrieved chunk IDs with cosine/RRF scores, CrossEncoder reranking, and CRAG grades."),
            ("Zero-Friction Clinical Safety & Audit Export:", "Always executes Agentic CRAG across all 18 textbooks (top_k=5) without confusing manual dropdowns, and supports one-click JSON audit trail export."),
        ],
        font_size=14.5,
        space_after=12,
    )
    add_footer(s16, 16)

    # SLIDE 17 — Best-Performing Model Analysis
    s17 = prs.slides.add_slide(blank)
    set_bg(s17)
    add_header(s17, "Section 5 · Deep-Dive Diagnostics", "Best-Performing Model Analysis")
    add_rect(s17, 0.55, 1.25, 12.23, 5.55, WHITE, BORDER, rounded=True)
    add_bullets(
        s17,
        0.85,
        1.48,
        11.6,
        5.1,
        [
            ("Best Overall Retrieval — Weighted Hybrid RRF (0.3 BM25 : 0.7 Dense):", "Outperforms every single and advanced retriever on Hit@5 (0.7556), Recall@5 (0.7167), and MRR (0.5993) because BM25 locks onto exact drug/pathology names while dense FAISS captures clinical semantics; it even beat Cross-Encoder reranking on dev Hit@5 (0.717 vs. 0.697)."),
            ("Highest Citation Faithfulness & Fastest Advanced System — 2-Level Hierarchical:", "By first ranking parent textbooks across 100 hybrid candidates and restricting chunks to the top 2 books, Hierarchical achieved the highest lexical faithfulness (0.7350) at only 4,886.7 ms latency."),
            ("Best Safety & Out-of-Scope Control — Corrective RAG (CRAG):", "Achieved the highest Hit@5 among advanced workflows (0.6889) and caught 60% of out-of-scope controls; however, its 59% overall abstention rate indicates overly conservative confidence thresholds."),
            ("Balanced Orchestration — Agentic RetrievalController:", "Moderates abstention from 59% down to 31% while enforcing a strict <= 4 retrieval-call budget across factual, multi-hop, and out-of-scope queries."),
        ],
        font_size=14,
        space_after=11,
    )
    add_footer(s17, 17)

    # SLIDE 18 — Future Scope & References
    s18 = prs.slides.add_slide(blank)
    set_bg(s18)
    add_header(s18, "Section 5 · Roadmap & Citations", "Future Scope, Reproducibility & References")
    add_rect(s18, 0.55, 1.22, 12.23, 2.75, SAGE_CARD, BORDER, rounded=True)
    add_card_title(s18, 0.80, 1.35, 11.7, "Future Scope & Reproducibility Package", EMERALD, 16)
    add_bullets(
        s18,
        0.80,
        1.72,
        11.7,
        2.15,
        [
            ("CRAG Threshold Calibration & Full Ollama PubMedQA:", "Tune CRAG thresholds (0.35 / 0.70) on dev to cut false abstentions without sacrificing control refusal, and run full Ollama --mode frozen evaluation on PubMedQA and MEDIQA-AnS."),
            ("Live UI Controller Integration & Clinical Review:", "Wire RetrievalController intent routing directly into ui/server.py SSE logs and conduct clinician-in-the-loop expert grading beyond lexical faithfulness."),
            ("Frozen Reproducibility (phase_e/):", "All code, pinned requirements.txt, 12 passing unit tests (pytest), comparison tables, and exact CLI commands are committed in Codersworld-23/MedRAGent."),
        ],
        font_size=13,
        space_after=7,
    )

    add_rect(s18, 0.55, 4.15, 12.23, 2.65, WHITE, BORDER, rounded=True)
    add_card_title(s18, 0.80, 4.28, 11.7, "References", NAVY, 16)
    add_bullets(
        s18,
        0.80,
        4.64,
        11.7,
        2.08,
        [
            ("[1]", "P. Lewis et al., 'Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,' NeurIPS, 2020."),
            ("[2]", "G. Xiong et al., 'Benchmarking Retrieval-Augmented Generation for Medicine (MedRAG/MIRAGE),' Findings of ACL, 2024."),
            ("[3]", "G. Xiong et al., 'Improving Retrieval-Augmented Generation in Medicine with Iterative Follow-up Questions (i-MedRAG),' arXiv, 2024."),
            ("[4]", "M. Jeong et al., 'Improving Medical Reasoning through Retrieval and Self-Reflection (Self-BioRAG),' Bioinformatics, 2024."),
            ("[5]", "S.-Q. Yan et al., 'Corrective Retrieval Augmented Generation (CRAG),' arXiv, 2024; P. Sarthi et al., 'RAPTOR,' ICLR, 2024."),
        ],
        font_size=12,
        space_after=5,
    )
    add_footer(s18, 18)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))


if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "MedRAGent_EndSem_Defense_Group52.pptx"
    build_deck(target)
    print(f"Saved: {target}")

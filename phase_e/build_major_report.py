"""Generate the complete Mid-Sem + End-Sem Major Capstone Project Report (.docx) matching PEC Minor Project formatting."""

from __future__ import annotations

from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ASSETS = Path(__file__).resolve().parent / "assets"
FONT_NAME = "Times New Roman"


def set_run_font(run, size: int = 12, bold: bool = False, italic: bool = False, color: RGBColor | None = None) -> None:
    run.font.name = FONT_NAME
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT_NAME)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def add_para(
    doc: Document,
    text: str = "",
    *,
    size: int = 12,
    bold: bool = False,
    italic: bool = False,
    align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.JUSTIFY,
    line_spacing: float = 1.5,
    space_before: int = 0,
    space_after: int = 6,
    color: RGBColor | None = None,
):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = line_spacing
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    if text:
        r = p.add_run(text)
        set_run_font(r, size=size, bold=bold, italic=italic, color=color)
    return p


def add_bullet(doc: Document, lead: str, body: str, size: int = 12) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(4)
    r1 = p.add_run(lead + " ")
    set_run_font(r1, size=size, bold=True)
    r2 = p.add_run(body)
    set_run_font(r2, size=size, bold=False)


def add_chapter(doc: Document, title: str, page_break: bool = True) -> None:
    if page_break:
        doc.add_page_break()
    p = doc.add_paragraph(style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(12)
    r = p.add_run(title)
    set_run_font(r, size=18, bold=True, color=RGBColor(0x1B, 0x2A, 0x4A))


def add_section(doc: Document, title: str) -> None:
    p = doc.add_paragraph(style="Heading 2")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(title)
    set_run_font(r, size=14, bold=True, color=RGBColor(0x18, 0x43, 0x2E))


def add_word_toc(doc: Document) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run("(In Microsoft Word: Right-click below -> Update Field -> Update entire table to refresh exact page numbers.)")
    set_run_font(r, size=10, italic=True, color=RGBColor(0x47, 0x55, 0x69))

    p_toc = doc.add_paragraph()
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), 'TOC \\o "1-2" \\h \\z \\u')
    p_toc._p.append(fld)


def add_subsection(doc: Document, title: str) -> None:
    add_para(
        doc,
        title,
        size=12,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        line_spacing=1.25,
        space_before=6,
        space_after=4,
    )


def shade_cell(cell, hex_color: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    tc_pr.append(shd)


def add_styled_table(doc: Document, caption: str, headers: list[str], rows: list[list[str]]) -> None:
    add_para(doc, caption, size=11, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_before=6, space_after=4)
    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    for c_idx, head in enumerate(headers):
        cell = table.cell(0, c_idx)
        shade_cell(cell, "1B2A4A")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(head)
        set_run_font(r, size=10, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    for r_idx, row in enumerate(rows):
        bg = "FFFFFF" if r_idx % 2 == 0 else "F2F5F3"
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            shade_cell(cell, bg)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(val)
            set_run_font(r, size=10, bold=(c_idx == 0))

    add_para(doc, "", size=6, space_after=6)


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.1) -> None:
    if not img_path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.add_run().add_picture(str(img_path), width=Inches(width_in))
    add_para(doc, caption, size=11, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)


def add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = p.add_run("MedX.ai — MedRAGent (Major Group 52)   |   Page ")
    set_run_font(r1, size=10, color=RGBColor(0x47, 0x55, 0x69))
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    p._p.append(fld)


def build_report(out_path: Path) -> None:
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)
        add_page_number_footer(sec)

    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(12)

    # 1. TITLE PAGE
    add_para(doc, "PUNJAB ENGINEERING COLLEGE", size=18, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_before=18, space_after=2)
    add_para(doc, "(DEEMED TO BE UNIVERSITY)", size=13, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)
    add_para(doc, "Department of Computer Science and Engineering (Data Science)", size=13, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=24)
    add_para(doc, "MAJOR CAPSTONE PROJECT REPORT", size=16, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=18, color=RGBColor(0x18, 0x43, 0x2E))
    add_para(
        doc,
        "MedX.ai — MedRAGent: Hierarchical, Corrective & Agentic Retrieval for Medical Textbook Question Answering",
        size=16,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=24,
        color=RGBColor(0x1B, 0x2A, 0x4A),
    )
    add_para(doc, "Under the Guidance of", size=12, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    add_para(doc, "Dr. Padmavati", size=14, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
    add_para(doc, "Associate Professor, Department of CSE, PEC Chandigarh", size=12, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=28)

    add_para(doc, "Submitted By (Major Group 52):", size=12, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)
    for name in (
        "Princy Garg (23106010)",
        "Ishita Garg (23106022)",
        "Kiranjot Kaur (23106059)",
        "Rohan Rathour (23106006)",
    ):
        add_para(doc, name, size=12, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=3)

    add_para(doc, "7th Semester · B.Tech. CSE (Data Science) · Academic Year 2026–27", size=12, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_before=28)

    # 2. DECLARATION
    add_chapter(doc, "DECLARATION")
    add_para(
        doc,
        'We hereby declare that the project work entitled "MedX.ai — MedRAGent: Hierarchical, Corrective & Agentic Retrieval for Medical Textbook Question Answering" is an authentic record of our own work carried out at Punjab Engineering College (Deemed to be University), Chandigarh as per the requirements of the "Major Capstone Project" for the award of the degree of B.Tech. Computer Science and Engineering (Data Science), under the guidance and supervision of Dr. Padmavati.',
    )
    add_para(
        doc,
        "We further declare that all experimental results, benchmarks, and software artifacts reported in this document have been collected and executed from genuine and verifiable sources, and this report has not been submitted to any other university or institution for the award of any degree or diploma.",
    )
    add_para(doc, "Princy Garg (23106010)    |    Ishita Garg (23106022)    |    Kiranjot Kaur (23106059)    |    Rohan Rathour (23106006)", size=11, bold=True, space_before=18)
    add_para(doc, "Certified that the above statement made by the students is correct to the best of my knowledge and belief.", space_before=18)
    add_para(doc, "Dr. Padmavati\nAssociate Professor, CSE Department, PEC Chandigarh", size=12, bold=True, space_before=24)

    # 3. CERTIFICATE
    add_chapter(doc, "CERTIFICATE")
    add_para(
        doc,
        "It is certified that the Major Capstone Project work entitled MedX.ai — MedRAGent: Hierarchical, Corrective & Agentic Retrieval for Medical Textbook Question Answering submitted by Princy Garg (23106010), Ishita Garg (23106022), Kiranjot Kaur (23106059), and Rohan Rathour (23106006) for the partial fulfillment of the requirements for the degree of B.Tech. in Computer Science and Engineering (Data Science) at Punjab Engineering College (Deemed to be University), Chandigarh during the academic year 2026–27 is an original work carried out by the students under my supervision.",
    )
    add_para(doc, "Date: December 2026", bold=True, space_before=20)
    add_para(doc, "Dr. Padmavati\nAssociate Professor, Department of Computer Science & Engineering\nPunjab Engineering College (Deemed to be University), Chandigarh", bold=True, space_before=24)

    # 4. ACKNOWLEDGEMENT
    add_chapter(doc, "ACKNOWLEDGEMENT")
    add_para(
        doc,
        "We would like to express our sincere gratitude to Punjab Engineering College (Deemed to be University), Chandigarh and the Department of Computer Science and Engineering for providing us the opportunity and computational resources to undertake this Major Capstone Project.",
    )
    add_para(
        doc,
        "We are deeply grateful to our project supervisor Dr. Padmavati (Associate Professor, Department of CSE) for her continuous guidance, rigorous feedback on experimental baselines and evaluation metrics, and encouragement throughout both the Mid-Sem and End-Sem phases.",
    )
    add_para(
        doc,
        "We also thank the faculty evaluation committee for their constructive suggestions, which shaped our progression from single-book retrieval prototypes to a full 18-textbook agentic RAG system with safety abstention, external validation, and an interactive user interface.",
    )

    # 5. ABSTRACT
    add_chapter(doc, "ABSTRACT")
    add_para(
        doc,
        "Large Language Models (LLMs) exhibit strong fluency in medical text generation, yet standalone parametric models frequently hallucinate clinical details and lack verifiable provenance. Conventional Retrieval-Augmented Generation (RAG) mitigates this issue but typically relies on single-step, flat top-k retrieval that struggles with scattered multi-passage evidence, ignores textbook hierarchy, and fails to abstain on out-of-scope queries.",
    )
    add_para(
        doc,
        "This report presents MedX.ai — MedRAGent, an iteration-wise medical textbook question-answering system developed across Phases 0 through E. Beginning with a Mid-Sem proof-of-concept on MedQA-US (1,273 questions) and DSM-5, the system was scaled for the End-Sem phase to 18 core MBBS textbooks comprising 125,847 indexed chunks using paired BM25Okapi lexical and FAISS IndexFlatIP dense indexes. A frozen 500-question subjective benchmark (400 dev, 100 test including 10 out-of-scope controls) was constructed to evaluate eight pipelines: LLM-only, BM25, Dense, Weighted Hybrid RRF (0.3:0.7), 2-Level Textbook Hierarchical, Iterative Retrieval, Corrective RAG (CRAG), and a deterministic 4-call Agentic RetrievalController.",
    )
    add_para(
        doc,
        "On the frozen 100-question test set, Weighted Hybrid RRF achieved the highest retrieval accuracy (Hit@5 = 0.7556, Recall@5 = 0.7167, MRR = 0.5993), 2-Level Textbook Hierarchical achieved the highest lexical citation faithfulness (0.7350) with low latency (4.89 s), and Corrective RAG achieved 0.6889 Hit@5 while catching 60% of out-of-scope controls. In Phase E, external validation on 100 PubMedQA questions, a 10-entry literature comparison table, a FastAPI + Botanical Glassmorphism live-trace UI, and a pinned reproducibility package were completed.",
    )

    # 6. TABLE OF CONTENTS & LISTS
    add_chapter(doc, "TABLE OF CONTENTS")
    add_word_toc(doc)

    add_subsection(doc, "List of Figures")
    add_bullet(doc, "Figure 3.1:", "End-to-End MedRAGent System Architecture and Bounded Agentic Controller Workflow.")
    add_bullet(doc, "Figure 3.2:", "Mathematical Formulations of BM25Okapi, Cosine Similarity, Weighted RRF, Hierarchy & CRAG.")
    add_bullet(doc, "Figure 4.1:", "MedRAGent Botanical Glassmorphism Web UI with Live Background Trace.")
    add_bullet(doc, "Figure 5.1:", "Mathematical Definitions of Retrieval, Faithfulness, and External Metrics.")
    add_bullet(doc, "Figure 5.2:", "Phase D Frozen 18-Textbook Evaluation Across 8 Systems.")
    add_bullet(doc, "Figure 5.3:", "Retrieval Hit@5 vs. Abstention Rate and End-to-End Query Latency Trade-off.")

    add_subsection(doc, "List of Tables")
    add_bullet(doc, "Table 2.1:", "Summary of Foundational Medical & Corrective RAG Literature.")
    add_bullet(doc, "Table 4.1:", "Datasets and Corpora Used Across Phases A–E.")
    add_bullet(doc, "Table 4.2:", "Core Repository Modules, Responsibilities, and Algorithmic Complexity.")
    add_bullet(doc, "Table 5.1:", "Paired Phase D Frozen 18-Textbook Test Results (Preliminary / Pending Final Ollama External Runs).")

    add_subsection(doc, "List of Abbreviations")
    add_bullet(doc, "RAG / CRAG:", "Retrieval-Augmented Generation / Corrective Retrieval-Augmented Generation.")
    add_bullet(doc, "BM25 / FAISS:", "Best Matching 25 / Facebook AI Similarity Search (IndexFlatIP).")
    add_bullet(doc, "RRF / MRR:", "Reciprocal Rank Fusion / Mean Reciprocal Rank.")
    add_bullet(doc, "SSE / UI:", "Server-Sent Events / User Interface.")

    # CHAPTER 1
    add_chapter(doc, "Chapter 1: Introduction")
    add_section(doc, "1.1 Motivation")
    add_para(
        doc,
        "Medical education and clinical decision support require rapid access to accurate, verifiable facts across vast reference literature. MBBS students and resident doctors regularly consult more than 18 core textbooks—such as Harrison's Principles of Internal Medicine, Robbins Pathologic Basis of Disease, Katzung's Basic & Clinical Pharmacology, and DSM-5—each exceeding 1,000 pages. Manually cross-referencing diagnostic criteria, drug contraindications, and pathophysiological mechanisms under time pressure is slow and error-prone.",
    )
    add_para(
        doc,
        "While Large Language Models (LLMs) can summarize medical concepts fluently, standalone parametric models cannot verify claims against primary textbooks and may fabricate dosages or criteria. MedRAGent addresses this need by acting as a source-cited medical study and reference aid that explicitly states its non-clinical educational scope.",
    )

    add_section(doc, "1.2 Problem Statement")
    add_para(
        doc,
        "Conventional medical RAG pipelines rely on static, single-step flat top-k retrieval. This paradigm suffers from three critical weaknesses: (1) it ignores textbook-level hierarchy across multiple medical specialties, (2) it lacks bounded multi-step reasoning for complex clinical questions, and (3) it forces answers even when textbook evidence is weak or when the user asks an out-of-scope non-medical question.",
    )

    add_section(doc, "1.3 Objectives")
    add_bullet(doc, "Objective 1:", "Scale retrieval from a single-book prototype to all 18 core MBBS textbooks (125,847 chunks) with dual BM25 and FAISS indexing.")
    add_bullet(doc, "Objective 2:", "Construct a frozen 500-question subjective benchmark (400 dev / 100 test) including explicit out-of-scope safety controls.")
    add_bullet(doc, "Objective 3:", "Implement and rigorously compare Hybrid RRF, 2-Level Textbook Hierarchical, Iterative Retrieval, Corrective RAG (CRAG), and a deterministic 4-call Agentic Controller.")
    add_bullet(doc, "Objective 4:", "Validate external generalization on PubMedQA, compare against published literature, and deploy a transparent live-trace web UI.")

    add_section(doc, "1.4 Iteration-Wise Methodology Overview (Mid-Sem to End-Sem)")
    add_bullet(doc, "Iteration 1 — Mid-Sem Foundation (Phases 0–B):", "Proved RAG > LLM-only on MedQA-US (1,273 dev questions) and built initial BM25, Dense, Hybrid, Track A (DSM-5 RAPTOR), and Track B (Iterative) prototypes.")
    add_bullet(doc, "Iteration 2 — Corpus Scaling & Storage Optimization (Phase C):", "Processed 18 textbooks (125,847 chunks), benchmarked 5 chunking/storage variants, and froze BM25Okapi + FAISS IndexFlatIP stores.")
    add_bullet(doc, "Iteration 3 — Advanced Retrieval & Agentic Control (Phase D):", "Executed 360-Q dev fusion/reranking ablations, built 2-Level Hierarchical, Corrective CRAG, and RetrievalController, and ran a paired 100-Q frozen test.")
    add_bullet(doc, "Iteration 4 — External Validation, UI & Reproducibility (Phase E):", "Evaluated PubMedQA (n=100, BM25 baseline; frozen Ollama run pending), compiled literature baselines, built the Glassmorphism UI, and froze requirements.")

    # CHAPTER 2
    add_chapter(doc, "Chapter 2: Background & Literature Review")
    add_section(doc, "2.1 Medical Retrieval-Augmented Generation")
    add_para(
        doc,
        "Retrieval-Augmented Generation combines non-parametric document retrieval with parametric LLM generation. In clinical domains, pairing sparse lexical retrieval (which excels at exact drug names, enzymes, and DSM-5 codes) with dense semantic retrieval (which captures clinical paraphrases) significantly reduces factual hallucinations compared to closed-book LLMs.",
    )

    add_section(doc, "2.2 Literature Review")
    lit_rows = [
        ["RAG (Lewis et al., NeurIPS 2020)", "Wikipedia / NQ / FEVER", "DPR dense + BART", "SOTA open-domain QA", "General domain; single-step"],
        ["MedRAG / MIRAGE (Xiong et al., ACL 2024)", "MedCorp (7,663 Qs)", "BM25 + MedCPT + RRF-4", "GPT-3.5: 60.7% -> 71.6%", "Flat chunks; no abstention"],
        ["i-MedRAG (Xiong et al., arXiv 2024)", "MedCorp / MedQA-US", "Iterative follow-up queries", "69.68% zero-shot MedQA", "Unbounded LLM loops"],
        ["Self-BioRAG (Jeong et al., Bioinf. 2024)", "Biomedical / PubMedQA", "Self-reflection + retrieval", "54.6% PubMedQA", "Top-10 noise on abstracts"],
        ["CRAG (Yan et al., 2024) & RAPTOR (ICLR 2024)", "PopQA / NarrativeQA", "3-way grading & tree", "Beats vanilla RAG", "No clinical safety audit"],
        ["RAGChecker (Ru et al., NeurIPS 2024)", "Multi-domain RAG", "Claim-level CR/CP/Faith.", "Fine-grained diagnosis", "Requires NLI/LLM judge calls"],
    ]
    add_styled_table(doc, "Table 2.1: Summary of Foundational Literature", ["Paper & Venue", "Dataset", "Method", "Result", "Limitation"], lit_rows)

    add_section(doc, "2.3 Research Gaps")
    add_bullet(doc, "Gap 1 — Flat Chunk Blindness:", "Published pipelines retrieve flat 200-token chunks without leveraging textbook-level hierarchy across 18 distinct specialties.")
    add_bullet(doc, "Gap 2 — Unbounded Iteration:", "Iterative follow-up loops inflate latency without deterministic call budgets or query-intent routing.")
    add_bullet(doc, "Gap 3 — Missing Safety Abstention:", "Standard medical RAG systems rarely include out-of-scope control benchmarks or confidence-based abstention.")

    # CHAPTER 3
    add_chapter(doc, "Chapter 3: Proposed Work (Iteration-Wise Architecture)")
    add_section(doc, "3.1 Iteration 1 (Mid-Sem): Objective MCQ & Single-Book Prototypes")
    add_para(
        doc,
        "During the Mid-Sem phase (Phases 0–B), the team validated the core hypothesis on MedQA-US (1,273 dev questions) and a 78-question DSM-5 benchmark. Hybrid RAG improved overall MedQA dev accuracy over LLM-only from 52.7% to 57.4% (+4.7%), while Track B (3-round iterative retrieval with Nemotron) reached 87.2% overall and 97.4% on DSM-answerable psychiatry items with 30/30 out-of-scope refusals.",
    )

    add_section(doc, "3.2 Iteration 2 (Phase C): 18-Textbook Corpus & Storage Optimization")
    add_para(
        doc,
        "In Phase C, the corpus was scaled from a single book to 18 MBBS textbooks totaling 125,847 chunks. Five chunking variants and storage backends (ChromaDB vs. FAISS IndexFlatIP + pickled BM25Okapi) were benchmarked, resulting in a frozen dual-index architecture balancing sub-second lexical lookup with exact cosine similarity.",
    )

    add_section(doc, "3.3 Iteration 3 (Phase D): Advanced Workflows, Controller & Mathematical Formulations")
    add_para(
        doc,
        "Phase D introduced four advanced retrieval architectures and unified them under a strict SubjectiveResponse contract (src/subjective.py): Weighted Hybrid RRF (0.3 BM25 : 0.7 Dense, k=60), 2-Level Textbook Hierarchical retrieval, Iterative query reformulation, Corrective RAG (src/corrective.py), and a bounded Agentic RetrievalController (src/controller.py, max 4 retrieval calls). As shown in Figure 3.1, incoming queries are first classified into out_of_scope (zero retrieval calls, immediate safe refusal), factual, or multi_hop routes before passing through the CRAG evidence gate.",
    )
    add_figure(doc, ASSETS / "arch_workflow.png", "Figure 3.1: End-to-End MedRAGent System Architecture and Bounded Agentic Controller Workflow.", width_in=6.3)
    add_figure(doc, ASSETS / "eq_retrieval.png", "Figure 3.2: Mathematical Formulations of BM25Okapi, Cosine Similarity, Weighted RRF, Hierarchy & CRAG.", width_in=6.2)

    add_section(doc, "3.4 Iteration 4 (Phase E): External Validation, UI & Reproducibility")
    add_para(
        doc,
        "Phase E focused on external transfer testing via PubMedQA (phase_e/evaluate_pubmedqa.py), literature comparison (phase_e/comparison_table.jsonl), a Botanical Glassmorphism live-trace web dashboard (ui/server.py), and a frozen reproducibility package (requirements.txt and FINAL_REPRODUCIBILITY_REPORT.md).",
    )

    # CHAPTER 4
    add_chapter(doc, "Chapter 4: Implementation Details")
    add_section(doc, "4.1 Dataset Overview & 18-Textbook Manifest")
    ds_rows = [
        ["18 MBBS Textbooks Corpus", "125,847 chunks", "Primary retrieval store", "Harrison, Robbins, Katzung, Gray, DSM-5, Schwartz, etc."],
        ["Subjective Dev Split", "400 questions", "Phase C & D.1 RRF tuning", "Gold chunk IDs & reference answers"],
        ["Frozen Subjective Test Split", "100 questions", "Paired Phase D benchmark", "90 retrieval-labeled + 10 out-of-scope controls"],
        ["PubMedQA (pqa_labeled)", "100 questions", "Phase E.1 external transfer", "yes / no / maybe + long_answer"],
    ]
    add_styled_table(doc, "Table 4.1: Datasets and Corpora Used Across Phases", ["Corpus / Benchmark", "Size", "Purpose", "Details"], ds_rows)

    add_section(doc, "4.2 Tools, Libraries & Core Module Architecture")
    add_bullet(doc, "Core Python Stack:", "Python 3.13, numpy 2.2.6, rank-bm25 0.2.2, faiss-cpu 1.14.3, sentence-transformers 5.6.0, datasets 4.6.1, pytest 9.1.1.")
    add_bullet(doc, "Backend & LLM Serving:", "FastAPI 0.141.1 + Uvicorn 0.53.0 for SSE streaming; Ollama (nomic-embed-text:latest, llama3.2:latest) for frozen benchmark evaluation.")
    mod_rows = [
        ["src/data.py", "18-textbook JSONL loader, manifest validation", "O(N) streaming over 125,847 chunks"],
        ["src/bm25.py", "BM25Okapi lexical retriever & tokenizer", "Exact medical term & acronym matching"],
        ["src/dense.py", "FAISS IndexFlatIP L2-normalized search", "Exact cosine similarity over 384/768-d vectors"],
        ["src/hybrid.py", "Weighted RRF (0.3 BM25 + 0.7 Dense, k=60)", "Fuses lexical + semantic rankings"],
        ["src/iterative.py", "Bounded multi-round query reformulation", "Finds scattered multi-passage evidence"],
        ["src/corrective.py", "3-way EvidenceGrade (0.35 / 0.70) + rewrite", "Abstains safely on weak/irrelevant context"],
        ["src/controller.py", "Deterministic intent router (call_budget=4)", "Routes factual / multi_hop / out_of_scope"],
        ["ui/server.py", "FastAPI SSE live trace & 18-book API", "Streams bullet logs & JSON audit export"],
        ["phase_e/evaluate_pubmedqa.py", "PubMedQA external transfer harness", "Supports --mode bm25 and --mode frozen"],
    ]
    add_styled_table(doc, "Table 4.2: Core Repository Modules and Responsibilities", ["Module", "Primary Role", "Key Engineering Guarantee"], mod_rows)

    add_section(doc, "4.3 Interactive Botanical Glassmorphism Web UI (ui/)")
    add_para(
        doc,
        "To make retrieval transparent for students and evaluators, we built a 3-column frosted-glass web application served via FastAPI SSE at http://127.0.0.1:8000/. The left panel manages conversation history, the center panel renders full-width textbook-cited answers, and a high-visibility 'Show Background Process' toggle reveals real-time bulleted logs (agentic strategy, all-MiniLM-L6-v2 embedding, retrieved chunk IDs with cosine/RRF scores, CrossEncoder reranking, and CRAG grades) plus JSON audit export.",
    )
    add_figure(doc, ASSETS / "ui_screenshot.png", "Figure 4.1: MedRAGent Botanical Glassmorphism Web UI with Live Background Trace Panel.", width_in=6.2)

    # CHAPTER 5
    add_chapter(doc, "Chapter 5: Experimental Results & Comparative Analysis")
    add_section(doc, "5.1 Evaluation Metrics")
    add_para(
        doc,
        "Retrieval accuracy was evaluated on the 90 retrieval-labeled test questions using Hit@5, Recall@5, and Mean Reciprocal Rank (MRR). Generation grounding and safety were tracked via Lexical Citation Faithfulness (>= 15% non-stopword claim overlap with cited chunks), Abstention Rate, and Out-of-Scope Control Refusal Rate across the 10 control items.",
    )
    add_figure(doc, ASSETS / "eq_metrics.png", "Figure 5.1: Mathematical Definitions of Hit@5, Recall@5, MRR, Macro-F1, and Lexical Faithfulness.", width_in=6.2)

    add_section(doc, "5.2 Phase D.1 Dev Ablation & Phase D Frozen 18-Textbook Results")
    add_para(
        doc,
        "On the 360-question dev ablation (step_d1_fusion_ablation.json), Weighted RRF (0.3 BM25 : 0.7 Dense) achieved the highest Hit@5 (0.717) and Recall@5 (0.664), outperforming Cross-Encoder reranking (ms-marco-MiniLM-L-6-v2, 0.697 Hit@5 at 5,695.5 ms). Table 5.1 summarizes the paired frozen 100-question test results across all eight systems.",
    )
    res_rows = [
        ["LLM-Only Control (llama3.2)", "0.0000", "0.0000", "0.0000", "0.0000", "0.00", "1,596.5"],
        ["BM25 Lexical Baseline", "0.6556", "0.6222", "0.5717", "0.6593", "0.02", "4,429.0"],
        ["Dense FAISS Baseline", "0.6444", "0.6056", "0.5124", "0.6942", "0.03", "2,505.2"],
        ["Hybrid RRF (0.3 : 0.7)", "0.7556", "0.7167", "0.5993", "0.6758", "0.01", "4,974.1"],
        ["Corrective RAG (CRAG)", "0.6889", "0.6444", "0.5661", "0.3919", "0.59", "6,580.7"],
        ["Hierarchical (2-Level)", "0.6444", "0.6111", "0.5389", "0.7350", "0.04", "4,886.7"],
        ["Iterative RAG", "0.6444", "0.6056", "0.5085", "0.7042", "0.01", "9,866.0"],
        ["Agentic Controller", "0.6444", "0.6056", "0.5356", "0.5767", "0.31", "10,196.0"],
    ]
    add_styled_table(
        doc,
        "Table 5.1: Paired Phase D Frozen 18-Textbook Test Results (n = 100, 90 Retrieval-Labeled)",
        ["System", "Hit@5", "Recall@5", "MRR", "Lex. Faith.", "Abstain", "Latency (ms)"],
        res_rows,
    )
    add_figure(doc, ASSETS / "chart_comparison.png", "Figure 5.2: Phase D Frozen 18-Textbook Evaluation Across 8 Systems.", width_in=6.2)

    add_section(doc, "5.3 Best-Performing Model Trade-Offs & Phase E External Validation")
    add_para(
        doc,
        "Weighted Hybrid RRF (0.3:0.7) leads overall retrieval (Hit@5 = 0.7556, +10.0% over BM25) and outperforms published sparse/MiniLM medical baselines (BM25 0.63, MiniLM 0.68 Recall@5). 2-Level Hierarchical achieves the highest lexical faithfulness (0.7350) at the lowest advanced latency (4.89 s), while CRAG catches 60% of out-of-scope controls (though its 59% overall abstention motivates threshold calibration). On external PubMedQA (n=100, BM25 no-LLM mode), the pipeline achieved 37.0% decision accuracy, 0.2948 Macro-F1, and 0.9967 lexical faithfulness at 941.9 ms/query; full Ollama --mode frozen PubMedQA results remain pending execution on an Ollama host.",
    )
    add_figure(doc, ASSETS / "chart_tradeoff.png", "Figure 5.3: Retrieval Hit@5 vs. Abstention Rate and Query Latency Trade-off.", width_in=6.2)

    # CHAPTER 6
    add_chapter(doc, "Chapter 6: Conclusion, Limitations & Future Scope")
    add_section(doc, "6.1 Conclusion")
    add_para(
        doc,
        "MedRAGent successfully demonstrates an end-to-end, reproducible medical textbook QA platform spanning 18 core MBBS textbooks (125,847 chunks). Across Phases 0 through E, experimental evidence confirms that combining lexical and dense retrieval via Weighted RRF maximizes passage recall, textbook-level hierarchy maximizes citation faithfulness, and bounded agentic routing provides structured safety control.",
    )

    add_section(doc, "6.2 Limitations & Future Scope")
    add_bullet(doc, "CRAG Threshold Calibration:", "Current CRAG confidence cutoffs (0.35 / 0.70) produce a conservative 59% abstention rate and require dev-set calibration before clinical deployment.")
    add_bullet(doc, "Pending External Frozen Runs:", "Execute phase_e/evaluate_pubmedqa.py --mode frozen and MEDIQA-AnS on a machine running Ollama (nomic-embed-text:latest + llama3.2:latest).")
    add_bullet(doc, "Expert Clinical Grading:", "Complement lexical citation faithfulness with clinician-in-the-loop review and LLM-as-a-Judge frameworks such as RAGChecker.")

    # REFERENCES
    add_chapter(doc, "REFERENCES")
    refs = [
        "[1] P. Lewis et al., 'Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,' Advances in Neural Information Processing Systems (NeurIPS), 2020.",
        "[2] G. Xiong, Q. Jin, Z. Lu, and A. Zhang, 'Benchmarking Retrieval-Augmented Generation for Medicine (MedRAG / MIRAGE),' Findings of the Association for Computational Linguistics (ACL), 2024.",
        "[3] G. Xiong et al., 'Improving Retrieval-Augmented Generation in Medicine with Iterative Follow-up Questions (i-MedRAG),' arXiv:2408.00727, 2024.",
        "[4] M. Jeong et al., 'Improving Medical Reasoning through Retrieval and Self-Reflection with Retrieval-Augmented Large Language Models (Self-BioRAG),' Bioinformatics, 2024.",
        "[5] S.-Q. Yan et al., 'Corrective Retrieval Augmented Generation (CRAG),' arXiv:2401.15884, 2024.",
        "[6] D. Ru et al., 'RAGChecker: A Fine-grained Framework for Diagnosing Retrieval-Augmented Generation,' NeurIPS, 2024; P. Sarthi et al., 'RAPTOR,' ICLR, 2024.",
    ]
    for ref in refs:
        add_para(doc, ref, size=11.5, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=6)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"Saved report: {out_path}")


if __name__ == "__main__":
    build_report(Path(__file__).resolve().parent / "MedRAGent_Major_Project_Report_Group52.docx")

"""
Comprehensive Script to Update AIML506 Report PDF:
1. Updates Page 1:
   - Replaces the 2-author block with a 3-author block:
     * Asfar Hossain Sitab (2026-2-74-008)
     * Parmita Hossain Simia (2026-2-74-009)
     * Shayma Binte Hamid (2026-2-74-018)
   - Replaces the footnote with complete links:
     * Kaggle Notebook: https://www.kaggle.com/code/asfarhossainsitab/aiml-506-project-drugreview
     * GitHub Repo: https://github.com/ahsitab/DrugInsight-RAG
     * Mendeley Dataset: https://data.mendeley.com/datasets/64cc5w5dxy/1 (DOI: 10.17632/64cc5w5dxy.1)
2. Appends Appendix E (Page 16):
   - Project links and provenance table
   - Team work division and individual contributions
   - In-depth architectural explanations, ablation insights, and deployment recommendations
3. Saves to:
   - AIML506_GraphRAG_vs_VectorRAG.pdf (root)
   - report/AIML506_GraphRAG_vs_VectorRAG.pdf
   - report/AIML506_2026-2-74-008_GraphRAG_vs_VectorRAG.pdf
   - DrugInsight-RAG_Report.pdf
"""

import os
import io
import pymupdf
import pypdf
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)

def build_appendix_e_pdf():
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=letter,
        leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        'AppTitle', fontName='Helvetica-Bold', fontSize=11, leading=14,
        alignment=1, textColor=colors.HexColor('#0f2942')
    )
    sub_style = ParagraphStyle(
        'AppSub', fontName='Helvetica-Bold', fontSize=8.5, leading=11,
        textColor=colors.HexColor('#0f2942'), spaceBefore=5, spaceAfter=3
    )
    body_style = ParagraphStyle(
        'AppBody', fontName='Helvetica', fontSize=7.2, leading=9.5,
        textColor=colors.HexColor('#222222')
    )
    table_cell = ParagraphStyle(
        'TableCell', fontName='Helvetica', fontSize=6.8, leading=8.8,
        textColor=colors.HexColor('#222222')
    )
    table_head = ParagraphStyle(
        'TableHead', fontName='Helvetica-Bold', fontSize=7.0, leading=9.0,
        textColor=colors.HexColor('#0f2942')
    )

    story = []
    story.append(Paragraph('APPENDIX E', title_style))
    story.append(Paragraph('EXTENDED TECHNICAL DOCUMENTATION, STUDENT WORK BREAKDOWN, AND REPOSITORY PROVENANCE', title_style))
    story.append(Spacer(1, 4))
    story.append(HRFlowable(width='100%', thickness=0.8, color=colors.HexColor('#0f2942'), spaceBefore=2, spaceAfter=5))

    # E.1 Links Table
    story.append(Paragraph('E.1 Official Project Links and Artifact Provenance', sub_style))

    links_data = [
        [Paragraph('<b>Artifact / Resource</b>', table_head), Paragraph('<b>Official URL / Access Identifier</b>', table_head), Paragraph('<b>Description & Technical Role</b>', table_head)],
        [
            Paragraph('<b>Mendeley Dataset</b>', table_cell),
            Paragraph('https://data.mendeley.com/datasets/64cc5w5dxy/1<br/>DOI: 10.17632/64cc5w5dxy.1 (CC BY 4.0)', table_cell),
            Paragraph('392,510 raw drug reviews across 4,715 drugs and 7,452 conditions. Published Aug 13, 2023. Ground-truth corpus.', table_cell)
        ],
        [
            Paragraph('<b>GitHub Repository</b>', table_cell),
            Paragraph('https://github.com/ahsitab/DrugInsight-RAG', table_cell),
            Paragraph('Complete source code, data samples, evaluation logs, benchmark queries, LaTeX source, and documentation.', table_cell)
        ],
        [
            Paragraph('<b>Kaggle Notebook</b>', table_cell),
            Paragraph('https://www.kaggle.com/code/asfarhossainsitab/aiml-506-project-drugreview', table_cell),
            Paragraph('Public reproducible cloud execution on Tesla T4 GPU (68 cells, 123 outputs). Runs complete pipeline top-to-bottom.', table_cell)
        ],
        [
            Paragraph('<b>Neo4j Aura Graph</b>', table_cell),
            Paragraph('Instance02 (neo4j+s://d4296b49.databases.neo4j.io)<br/>Database: d4296b49', table_cell),
            Paragraph('Live property graph: 8,411 nodes, 20,599 edges. Active for instructor evaluation and viva examination.', table_cell)
        ]
    ]

    t_links = Table(links_data, colWidths=[95, 195, 250])
    t_links.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e9ecef')),
        ('GRID', (0,0), (-1,-1), 0.4, colors.HexColor('#ced4da')),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('TOPPADDING', (0,0), (-1,-1), 2),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2),
    ]))
    story.append(t_links)
    story.append(Spacer(1, 4))

    # E.2 Work Division
    story.append(Paragraph('E.2 Student Team Member Work Division and Individual Contributions', sub_style))
    work_data = [
        [Paragraph('<b>Team Member & Student ID</b>', table_head), Paragraph('<b>Primary Architecture & Engineering Responsibilities</b>', table_head)],
        [
            Paragraph('<b>Asfar Hossain Sitab</b><br/>ID: 2026-2-74-008<br/>Dept. of CSE, East West Univ.', table_cell),
            Paragraph('<b>Knowledge Graph Engineering & Query Routing:</b> Designed the 6-label, 7-relation property graph schema (Table II, III). Configured Neo4j Aura cloud instance, scoped constraints, and full-text indexes. Built the parameterized Cypher query templating engine for Single-hop, Multi-hop, and Aggregation traversals. Authored the deterministic query router and keyword-based out-of-scope refusal gate. Computed core retrieval metrics (Hit@5, Recall@5, Precision@5, MRR, nDCG@5, and context token payload).', table_cell)
        ],
        [
            Paragraph('<b>Parmita Hossain Simia</b><br/>ID: 2026-2-74-009<br/>Dept. of CSE, East West Univ.', table_cell),
            Paragraph('<b>Vector RAG Pipeline & Benchmark Design:</b> Architected the dual serialization strategy for ChromaDB (568 medication-condition summaries, 470 medication summaries, 27 ADR summaries, and 4,500 review testimonials = 5,584 total records). Configured the ONNX <code>all-MiniLM-L6-v2</code> embedding pipeline (384 dimensions, cosine distance). Authored and validated the 30-question evaluation benchmark across all 5 Table 1 archetypes. Conducted forensic error analysis on Vector RAG chunking and path-blindness failure cases (AG1, AG4, AG2).', table_cell)
        ],
        [
            Paragraph('<b>Shayma Binte Hamid</b><br/>ID: 2026-2-74-018<br/>Dept. of CSE, East West Univ.', table_cell),
            Paragraph('<b>Data Preprocessing, ADR Extraction & Model Ablation:</b> Executed raw dataset cleaning, whitespace trimming, condition normalization, and stratified balanced sampling across 10 conditions (n=4,500). Developed the regular-expression adverse drug reaction (ADR) extraction engine for 27 standardized MedDRA-aligned terms across 8 physiological systems. Executed the 4-model family generator ablation study (Mistral 7B, Qwen 2.5 7B, Zephyr 7B, Phi-3.5 Mini). Formulated the Qwen 2.5 7B LLM-judge rubric and synthesized experimental findings.', table_cell)
        ]
    ]
    t_work = Table(work_data, colWidths=[125, 415])
    t_work.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e9ecef')),
        ('GRID', (0,0), (-1,-1), 0.4, colors.HexColor('#ced4da')),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
        ('TOPPADDING', (0,0), (-1,-1), 2),
        ('BOTTOMPADDING', (0,0), (-1,-1), 2),
    ]))
    story.append(t_work)
    story.append(Spacer(1, 4))

    # E.3 Deep-Dive Explanations
    story.append(Paragraph('E.3 Detailed Architectural Explanations and Key Methodological Insights', sub_style))

    p_exp1 = (
        '<b>1. Why GraphRAG Decisively Dominates Structural & Multi-Hop Reasoning:</b> '
        'Traditional Vector RAG operates over discrete, unjoined passage chunks. When answering multi-hop associative queries '
        '(e.g., "Which medications for Bipolar Disorder cause tremor?"), dense embeddings retrieve isolated reviews matching '
        'either "Bipolar Disorder" or "tremor" based on cosine proximity, but cannot bridge the relational entity chain '
        '(Condition &larr; TREATS &minus; Drug &minus; CAUSES_SIDE_EFFECT &rarr; SideEffect). GraphRAG navigates explicit '
        'subgraph paths, achieving <b>100% recall (Hit@5 = 1.000 vs 0.000)</b> on multi-hop questions. Furthermore, for aggregation queries '
        'requiring global cohort sorting (e.g., top-3 drugs by rating), Cypher executes set-level group-by and ranking directly in the database engine, '
        'reducing evidence context sent to the LLM by <b>90.0%</b> (30.3 vs 303.2 tokens) and avoiding context window overflow.'
    )
    story.append(Paragraph(p_exp1, body_style))
    story.append(Spacer(1, 2.5))

    p_exp2 = (
        '<b>2. Why Vector RAG Demonstrates Lower Execution Latency:</b> '
        'The executed run revealed that Vector RAG achieved lower median total latency (7.07 s vs 8.95 s) and retrieval latency (0.060 s vs 0.464 s). '
        'This efficiency occurs because in-memory ChromaDB vector similarity search executes local HNSW approximate nearest-neighbor indexing in C++/ONNX '
        'without network roundtrips, whereas GraphRAG incurs TLS client-server socket communication over the public cloud to Neo4j Aura, alongside multi-hop '
        'Cypher graph pattern matching. Thus, for latency-critical, shallow semantic lookups, dense retrieval maintains a throughput advantage.'
    )
    story.append(Paragraph(p_exp2, body_style))
    story.append(Spacer(1, 2.5))

    p_exp3 = (
        '<b>3. Multi-Model Generator Sensitivity (Ablation Insights):</b> '
        'The 4-model family ablation across 5 cross-category benchmark queries demonstrated that key-item factual accuracy remained constant at 0.60 across '
        'all models (Mistral 7B, Qwen 2.5 7B, Zephyr 7B, and Phi-3.5 Mini), whereas Token F1 varied between 0.396 and 0.447 for GraphRAG and 0.328 to 0.358 '
        'for Vector RAG. This confirms that <b>retrieval architecture dominates downstream answer correctness</b> far more significantly than generator parameter scaling '
        'or specific instruction-tuning alignments.'
    )
    story.append(Paragraph(p_exp3, body_style))
    story.append(Spacer(1, 2.5))

    p_exp4 = (
        '<b>4. Optimal Deployment Recommendation (The Hybrid GraphRAG-Vector RAG Engine):</b> '
        'For real-world clinical pharmacovigilance intelligence, neither pure graph retrieval nor pure vector search is individually sufficient. '
        'We recommend a <b>Hybrid GraphRAG-Vector RAG architecture</b>: explicit entity-linking routes relational, count, and comparative queries to '
        'Neo4j property subgraphs, while qualitative patient testimonials (capturing emotional adjustment, titration distress, and narrative context) '
        'are indexed as dense vector embeddings stored as leaf node properties on review entities. This delivers mathematically verified relational accuracy '
        'with nuanced patient narrative retrieval.'
    )
    story.append(Paragraph(p_exp4, body_style))

    doc.build(story)
    buf.seek(0)
    return buf.getvalue()

def update_entire_report():
    input_pdf = 'AIML506_GraphRAG_vs_VectorRAG.pdf'
    doc = pymupdf.open(input_pdf)
    p0 = doc[0]

    # 1. Redact Author Block on Page 1
    p0.add_redact_annot(pymupdf.Rect(45, 140, 567, 215), fill=(1, 1, 1))
    p0.apply_redactions()

    # 2. Redact Footnote Block on Page 1
    p0.add_redact_annot(pymupdf.Rect(45, 680, 310, 735), fill=(1, 1, 1))
    p0.apply_redactions()

    # 3. Draw New 3-Column Author Block
    authors = [
        ('Asfar Hossain Sitab', '2026-2-74-008', 132),
        ('Parmita Hossain Simia', '2026-2-74-009', 306),
        ('Shayma Binte Hamid', '2026-2-74-018', 480)
    ]

    for name, sid, cx in authors:
        lines = [
            (name, 'helv', 10.5, 155, (0, 0, 0)),
            ('Dept. of Computer Science & Eng.', 'helv', 8.2, 168, (0.2, 0.2, 0.2)),
            ('East West University, Dhaka', 'helv', 8.2, 179, (0.2, 0.2, 0.2)),
            (f'Student ID: {sid}', 'helv', 8.8, 191, (0, 0, 0)),
            ('AIML506 — Fall 2026', 'helv', 8.0, 202, (0.2, 0.2, 0.2))
        ]
        for text, font, size, y, color in lines:
            w = pymupdf.get_text_length(text, fontname=font, fontsize=size)
            p0.insert_text((cx - w/2, y), text, fontname=font, fontsize=size, color=color)

    # 4. Redraw Footnote with Active Links
    fn_lines = [
        ('Course Instructor: Dr. Mohammad Rifat Ahmmad Rashid. Fall 2026.', 690, None),
        ('Kaggle: https://www.kaggle.com/code/asfarhossainsitab/aiml-506-project-drugreview', 701, 'https://www.kaggle.com/code/asfarhossainsitab/aiml-506-project-drugreview'),
        ('GitHub: https://github.com/ahsitab/DrugInsight-RAG', 712, 'https://github.com/ahsitab/DrugInsight-RAG'),
        ('Dataset: Mendeley Data (DOI: 10.17632/64cc5w5dxy.1)', 723, 'https://data.mendeley.com/datasets/64cc5w5dxy/1')
    ]

    for text, y, link in fn_lines:
        p0.insert_text((49, y), text, fontname='helv', fontsize=6.8, color=(0.15, 0.15, 0.15))
        if link:
            w = pymupdf.get_text_length(text, fontname='helv', fontsize=6.8)
            p0.insert_link({'kind': pymupdf.LINK_URI, 'from': pymupdf.Rect(49, y - 6.5, 49 + w, y + 1.5), 'uri': link})

    # Save modified 15-page PDF to bytes
    mod_bytes = doc.tobytes()
    doc.close()

    # Build Appendix E PDF
    app_e_bytes = build_appendix_e_pdf()

    # Merge into a single 16-page PDF using pypdf
    final_writer = pypdf.PdfWriter()
    main_reader = pypdf.PdfReader(io.BytesIO(mod_bytes))
    for page in main_reader.pages:
        final_writer.add_page(page)

    app_e_reader = pypdf.PdfReader(io.BytesIO(app_e_bytes))
    for page in app_e_reader.pages:
        final_writer.add_page(page)

    targets = [
        r"AIML506_GraphRAG_vs_VectorRAG.pdf",
        r"DrugInsight-RAG_Report.pdf",
        r"report\AIML506_GraphRAG_vs_VectorRAG.pdf",
        r"report\AIML506_2026-2-74-008_GraphRAG_vs_VectorRAG.pdf",
        r"report\AIML506_2026-2-74-018_GraphRAG_vs_VectorRAG.pdf"
    ]

    for target in targets:
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        with open(target, 'wb') as f:
            final_writer.write(f)
        reader_check = pypdf.PdfReader(target)
        print(f"Generated {target}: {len(reader_check.pages)} pages, {os.path.getsize(target)} bytes")

if __name__ == "__main__":
    update_entire_report()

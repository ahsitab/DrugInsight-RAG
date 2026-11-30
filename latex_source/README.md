# LaTeX Source Package: DrugInsight-RAG

This directory contains the complete, self-contained LaTeX source package for the IEEE conference paper:

> **DrugInsight-RAG: A Comparative Study of Graph-Based and Vector-Based Retrieval-Augmented Generation for Drug Review Analysis**

## 👥 Authors
- **Asfar Hossain Sitab** (Student ID: `2026-2-74-008`)
- **Parmita Hossain Simia** (Student ID: `2026-2-74-009`)
- **Shayma Binte Hamid** (Student ID: `2026-2-74-018`)
- *Department of Computer Science and Engineering, East West University, Dhaka, Bangladesh*
- *Course:* AIML506 — Machine Learning Systems (Fall 2026)
- *Instructor:* Dr. Mohammad Rifat Ahmmad Rashid

---

## 📁 Package Contents

```
latex_source/
├── main.tex                    # Complete IEEEtran master document
├── README.md                   # Compilation and Overleaf upload instructions
└── figures/                    # High-resolution publication figures
    ├── fig1_eda.png            # 6-panel exploratory data analysis plot
    ├── fig2_methodology.png    # End-to-end experimental workflow diagram
    ├── fig3_schema.png         # Typed Neo4j property graph schema
    ├── fig4_overall_scores.png # Primary evaluation metric comparison bar chart
    ├── fig5_category_hit_rates.png # Retrieval Hit@5 by query archetype
    └── fig6_latency_breakdown.png  # Component latency breakdown (retrieval vs generation)
```

---

## 🚀 How to Compile

### Option 1: On Overleaf (Recommended)
1. Zip the `latex_source/` folder (or select `main.tex` and the `figures/` folder).
2. Go to [Overleaf](https://www.overleaf.com), click **New Project** > **Upload Project**.
3. Upload the `.zip` file.
4. Set compiler to **pdfLaTeX** (default).
5. Click **Recompile**.

### Option 2: Local Compilation (TeX Live, MiKTeX, MacTeX)
Open a terminal in this directory and run:
```bash
pdflatex main.tex
pdflatex main.tex
```
*(Running twice resolves all cross-references, table labels, and figure numbers).*

---

## 🔗 Official Project Links
- **Kaggle Notebook:** [https://www.kaggle.com/code/asfarhossainsitab/aiml-506-project-drugreview](https://www.kaggle.com/code/asfarhossainsitab/aiml-506-project-drugreview)
- **GitHub Repository:** [https://github.com/ahsitab/DrugInsight-RAG](https://github.com/ahsitab/DrugInsight-RAG)
- **Mendeley Dataset:** [https://data.mendeley.com/datasets/64cc5w5dxy/1](https://data.mendeley.com/datasets/64cc5w5dxy/1) (DOI: `10.17632/64cc5w5dxy.1`)

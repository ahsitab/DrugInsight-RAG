# DrugInsight-RAG: Comparative Evaluation of Graph-Based, Dense-Vector, and Hybrid RAG for Drug Relationship QA

**Course:** AIML506 — Machine Learning Systems (Fall 2026)  
**Institution:** Department of Computer Science and Engineering, East West University, Dhaka, Bangladesh  
**Course Instructor:** Dr. Mohammad Rifat Ahmmad Rashid  
**Authors:**
- **Asfar Hossain Sitab** (Student ID: `2026-2-74-008`)
- **Parmita Hossain Simia** (Student ID: `2026-2-74-009`)
- **Shayma Binte Hamid** (Student ID: `2026-2-74-018`)

---

## 🔗 Official Project & Dataset Links

- **Operational Dataset (Kaggle):** [https://www.kaggle.com/datasets/asfarhossainsitab/drug-side-effects-indication](https://www.kaggle.com/datasets/asfarhossainsitab/drug-side-effects-indication) (`drugs.csv`, `drug_side_effects.csv`, `drug_indications.csv`)
- **Related Mendeley Data Record:** [https://data.mendeley.com/datasets/3z7c4r52n3/1](https://data.mendeley.com/datasets/3z7c4r52n3/1) (DOI: `10.17632/3z7c4r52n3.1` — supplementary record for Galeano & Paccanaro's GSEM study; see [Data & Provenance](#data-and-provenance))
- **Kaggle Executed Notebook:** [https://www.kaggle.com/code/asfarhossainsitab/aiml-506-project-drugreview](https://www.kaggle.com/code/asfarhossainsitab/aiml-506-project-drugreview)
- **GitHub Repository:** [https://github.com/ahsitab/DrugInsight-RAG](https://github.com/ahsitab/DrugInsight-RAG)
- **Compiled Manuscript (PDF):** [`main.pdf`](main.pdf) (17-Page IEEE Access-Style Manuscript)
- **Editable LaTeX Source:** [`main.tex`](main.tex) | Bibliography: [`references.bib`](references.bib)
- **Neo4j Cypher Reference (PDF):** [`Neo4j Cypher Queries for Drug Knowledge Base.pdf`](Neo4j%20Cypher%20Queries%20for%20Drug%20Knowledge%20Base.pdf) (10 Reference Queries; 5 Selected in Appendix E)

---

## 📌 Executive Summary

**DrugInsight-RAG** presents a controlled empirical evaluation of three Retrieval-Augmented Generation (RAG) architectures over a structured drug relationship knowledge base:

1. **GraphRAG (`Neo4j Aura`):** A typed property graph with 3 node labels (`AIML506Drug`, `AIML506Effect`, `AIML506Disease`), 2 relationship types (`HAS_SIDE_EFFECT`, `TREATS`), entity linking, and 14 fixed read-only Cypher query templates.
2. **DenseVectorRAG (`all-MiniLM-L6-v2`):** Exact NumPy cosine similarity search over **7,559** serialized drug-relationship text chunks (`384`-dimensional normalized embeddings).
3. **HybridVectorRAG (`Dense + BM25 RRF`):** Reciprocal-rank fusion ($c=60$, top 100 candidates per ranker) over dense embeddings and BM25 lexical scores, with typed drug/relation filtering for direct first-$N$ queries.

All three retrieval systems are evaluated against a frozen **30-question benchmark** (6 questions each across 5 categories: Single-Hop, Multi-Hop, Aggregation, Semantic/Descriptive, and Unanswerable) generated with a fixed seed (`506`) and an independent pandas oracle. Three quantized open-weight generators (**Mistral 7B Instruct v0.3**, **Qwen 2.5 7B Instruct**, and **Phi-3.5 Mini Instruct**, 4-bit NF4) complete **270 fresh responses** under identical prompts, evidence budgets (`1,600` context tokens, `2,400` input cap, `384` max new tokens), and greedy decoding, with **Qwen 2.5 14B Instruct** serving as an independent LLM judge.

> **Important Note:** This manuscript and repository reflect the current structured 3-CSV drug-relationship experiment and replace the earlier draft on patient-authored reviews and ChromaDB. Reported scores measure performance on this 30-question benchmark snapshot only and must **not** be interpreted as clinical safety or efficacy evidence.

---

## 📊 Main Results at a Glance

### 1. Canonical Dataset Snapshot ([`results/canonical_data_audit.csv`](results/canonical_data_audit.csv))
- **Raw CSV Inputs:** `drugs.csv` (`500` rows), `drug_side_effects.csv` (`50,663` rows), `drug_indications.csv` (`6,811` rows)
- **Normalized Entities:** **487** unique normalized drugs, **2,972** distinct side-effect terms, **1,991** distinct disease/indication terms
- **Canonical Relations:** **56,760** deduplicated facts (**50,199** `HAS_SIDE_EFFECT` + **6,561** `TREATS`)
- **Vector Index:** **7,559** relationship chunks (grouped by drug and relation, up to 8 alphabetically ordered targets per chunk)
- **Top Linked Side Effects (Distinct Drugs):** `nausea` (`416`), `dermatitis` (`385`), `headache` (`383`), `rash` (`383`), `vomiting` (`380`)
- **Top Linked Indications (Distinct Drugs):** `infection` (`71`), `renal impairment` (`55`), `renal failure` (`55`), `malignant neoplasm` (`54`), `hypertension` (`43`)

### 2. Overall Answer & Efficiency Metrics Across Models ([`results/overall_metrics.csv`](results/overall_metrics.csv))

| Generator | Retriever | Completed | Exact Acc. | Token F1 | Semantic Sim. | Structured Groundedness | Median Gen. Time (s) | Median Context Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mistral 7B v0.3** | **GraphRAG** | 30/30 | **0.733** | **0.736** | **0.845** | **0.739** | **7.64** | **133.5** |
| Mistral 7B v0.3 | DenseVectorRAG | 30/30 | 0.167 | 0.113 | 0.326 | 0.312 | 14.26 | 600.0 |
| Mistral 7B v0.3 | HybridVectorRAG | 30/30 | 0.167 | 0.163 | 0.393 | 0.314 | 15.43 | 597.5 |
| **Qwen 2.5 7B** | **GraphRAG** | 30/30 | **0.800** | **0.758** | **0.859** | **0.783** | **6.95** | **127.5** |
| Qwen 2.5 7B | DenseVectorRAG | 30/30 | 0.200 | 0.215 | 0.380 | 0.522 | 10.91 | 531.5 |
| Qwen 2.5 7B | HybridVectorRAG | 30/30 | 0.233 | 0.248 | 0.437 | 0.456 | 10.15 | 532.5 |
| **Phi-3.5 Mini** | **GraphRAG** | 30/30 | **0.733** | **0.776** | **0.881** | **0.750** | **5.49** | **134.0** |
| Phi-3.5 Mini | DenseVectorRAG | 30/30 | 0.200 | 0.212 | 0.386 | 0.423 | 13.96 | 616.5 |
| Phi-3.5 Mini | HybridVectorRAG | 30/30 | 0.233 | 0.220 | 0.416 | 0.358 | 12.65 | 618.5 |

**Unweighted Mean Exact Accuracy Across Generators:**
- **GraphRAG:** **0.756** (Token F1: **0.757**, Groundedness: **0.757**)
- **HybridVectorRAG:** `0.211` (Token F1: `0.210`, Groundedness: `0.376`)
- **DenseVectorRAG:** `0.189` (Token F1: `0.180`, Groundedness: `0.419`)

### 3. Mean Exact Accuracy by Question Category ([`results/winner_by_type.csv`](results/winner_by_type.csv))

| Question Type ($n=6$ each) | GraphRAG | DenseVectorRAG | HybridVectorRAG |
| :--- | :---: | :---: | :---: |
| **Single Hop** | **1.000** | 0.000 | 0.111 |
| **Multi Hop** | **0.778** | 0.000 | 0.000 |
| **Aggregation** | **1.000** | 0.000 | 0.000 |
| **Semantic (Concept Linking)** | 0.000 | 0.000 | 0.000 |
| **Unanswerable (Refusal)** | **1.000** | 0.944 | 0.944 |

- **Semantic Concept-Linking Audit:** All 6 free-text semantic descriptions mapped to incorrect controlled-vocabulary terms (`0/6`), e.g., hair loss → `hair disorder` instead of `alopecia`, ringing in ears → `ear pain` instead of `tinnitus`.

### 4. Independent LLM Judge & System Efficiency ([`results/judge_by_model_system.csv`](results/judge_by_model_system.csv), [`results/build_cost.csv`](results/build_cost.csv))
- **Qwen 2.5 14B Judge (268 valid ratings; human calibration pending):**
  - GraphRAG: **2.467 / 3** mean correctness, **0.767** fully-correct rate, **0.871** judge grounding
  - HybridVectorRAG: `1.522 / 3` mean correctness, `0.272` fully-correct rate, `0.620` judge grounding
  - DenseVectorRAG: `1.389 / 3` mean correctness, `0.211` fully-correct rate, `0.554` judge grounding
- **Build & Query-Time Latency:**
  - **GraphRAG:** Build `43.240 s` | Median Retrieval `0.554 s` | Median Gen `6.951 s` | Est. End-to-End `7.574 s` | Context `133.5` tokens
  - **DenseVectorRAG:** Build `131.235 s` | Median Retrieval `0.023 s` | Median Gen `13.958 s` | Est. End-to-End `13.991 s` | Context `600.0` tokens
  - **HybridVectorRAG:** Build `131.235 s` | Median Retrieval `0.417 s` | Median Gen `12.647 s` | Est. End-to-End `12.921 s` | Context `597.5` tokens

---

## 📁 Repository Structure

```text
DrugInsight-RAG/
├── main.tex                                     # Editable IEEEtran two-column LaTeX source
├── main.pdf                                     # Compiled 17-page IEEE Access-style manuscript
├── references.bib                               # BibTeX bibliography database
├── IEEEtran.cls                                 # IEEEtran document class
├── IEEEtran.bst                                 # IEEEtran bibliography style
├── README.md                                    # Project overview, links, and empirical summary
├── CITATION.cff                                 # Citation metadata
├── CHANGELOG.md                                 # Manuscript & benchmark revision history
├── REPORT_QA.md                                 # Build and content QA verification checklist
├── Neo4j Cypher Queries for Drug Knowledge Base.pdf # 10 Reference Cypher queries for Neo4j Aura
├── contact_sheet.png                            # Overview contact sheet of generated figures
├── .gitignore                                   # Excludes LaTeX build artifacts, caches, and secrets
├── data/
│   └── README.md                                # Dataset schema, provenance, and reproduction notes
├── figures/
│   ├── fig1_eda.png                             # Exploratory analysis of canonical drug data
│   ├── fig2_architecture.png (.dot)             # End-to-end GraphRAG vs Vector vs Hybrid workflow
│   ├── fig3_graph_schema.png (.dot)             # Typed Neo4j property-graph schema & counts
│   ├── fig4_exact_accuracy.png                  # Exact answer accuracy across models & retrievers
│   ├── fig5_category_accuracy.png               # Mean exact accuracy by question category
│   ├── fig6_retrieval_by_type.png               # Hit@5, Precision@5, MRR@5 by question type
│   ├── fig7_efficiency.png                      # Build time, query latency, and context token size
│   └── fig8_judge_results.png                   # Independent 14B LLM-judge outcomes
├── results/
│   ├── overall_metrics.csv                      # Model-by-retriever exact accuracy, F1, latency
│   ├── category_metrics.csv                     # Per-category metrics across all 9 runs
│   ├── retrieval_summary.csv                    # Retrieval metrics split by native relevance scope
│   ├── retrieval_by_type.csv                    # Hit@5, P@5, MRR@5, nDCG@5 by question type
│   ├── judge_by_model_system.csv                # Qwen 2.5 14B judge results by model & retriever
│   ├── judge_by_type.csv                        # Judge results broken down by question category
│   ├── judge_validation.csv                     # Judge calibration status (268 valid, 0 human)
│   ├── build_cost.csv                           # Build/index time, latency, and token budgets
│   ├── model_ablation_bootstrap.csv             # Paired bootstrap intervals vs Mistral 7B v0.3
│   ├── benchmark.csv                            # Frozen 30-question benchmark metadata
│   ├── benchmark_questions_and_gold.csv         # Full 30 questions and pandas-oracle gold answers
│   ├── entity_linking_summary.csv               # Entity linking audit across logged questions
│   ├── semantic_linking_check.csv               # 6 semantic phrase-to-concept linking outcomes
│   ├── selected_failure_examples.csv            # Qualitative failure cases (F1–F6)
│   ├── raw_csv_audit.csv                        # Input CSV row/column integrity audit
│   ├── canonical_data_audit.csv                 # Normalized drug/effect/indication counts
│   ├── graph_counts.csv                         # Neo4j Aura node and relationship cardinalities
│   ├── top_side_effects.csv                     # Top 10 most frequently linked side effects
│   ├── top_indications.csv                      # Top 10 most frequently linked indications
│   └── winner_by_type.csv                       # Best system per question category
└── notebook/
    └── aiml-506-project-drugreview.ipynb        # Executed Kaggle notebook (experimental source)
```

---

## 🛠️ Compile the Manuscript

### Local Compilation (TeX Live / MiKTeX)
From the repository root:
```bash
latexmk -pdf -interaction=nonstopmode main.tex
```
Or run `pdflatex` twice:
```bash
pdflatex main.tex
pdflatex main.tex
```
The numbered bibliography is embedded directly inside `main.tex` for single-step compilation, and `references.bib` is also provided for future maintenance.

### Overleaf
1. Zip the repository folder (ensuring `main.tex`, `IEEEtran.cls`, and `figures/` are included).
2. In Overleaf, click **New Project → Upload Project** and upload the `.zip`.
3. Set `main.tex` as the main document with compiler **pdfLaTeX**, then click **Recompile**.

---

## <a id="data-and-provenance"></a>🔬 Data and Provenance

- **Operational Input Source:** [https://www.kaggle.com/datasets/asfarhossainsitab/drug-side-effects-indication](https://www.kaggle.com/datasets/asfarhossainsitab/drug-side-effects-indication)
- **Executed Notebook:** [https://www.kaggle.com/code/asfarhossainsitab/aiml-506-project-drugreview](https://www.kaggle.com/code/asfarhossainsitab/aiml-506-project-drugreview)
- **Related Supplementary Record:** [https://data.mendeley.com/datasets/3z7c4r52n3/1](https://data.mendeley.com/datasets/3z7c4r52n3/1) (`DOI: 10.17632/3z7c4r52n3.1`, Galeano & Paccanaro, 2022). An audit of the Mendeley archive showed substantial differences from the active Kaggle CSVs (`505` drugs vs `487` normalized; `165` drug overlap; `11,197` pair overlap), so exact Kaggle-to-Mendeley lineage is **not established**. Its CC BY 4.0 license is therefore not assumed for the Kaggle mirror, and the raw CSVs are intentionally omitted from GitHub. Verify the Kaggle dataset's terms before redistributing raw CSVs.
- To reproduce the snapshot locally, place `drugs.csv` (`cid_flat`, `drug_name`), `drug_side_effects.csv` (`drug_cid`, `side_effect`, `meddra_cui`), and `drug_indications.csv` (`drug_cid`, `disease`) into your runtime data directory (matching [`data/README.md`](data/README.md)).
- The notebook relies on Kaggle Secrets (`NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD`, and optional `HF_TOKEN`). **Never commit credentials or `.env` files.**

---

## ⚠️ Interpretation Limits & Safety Notice

- `HAS_SIDE_EFFECT` encodes a recorded drug–side-effect association in the table, **not** proof of patient-level causality.
- `TREATS` encodes a dataset indication relation, **not** clinical efficacy.
- The benchmark consists of 30 templated queries generated from the canonical snapshot, and the `0/6` semantic linking failure reflects the absence of narrative prose and biomedical synonym mapping.
- The independent Qwen 2.5 14B LLM judge has `268` valid ratings and `0` matched human calibration labels; judge calibration remains pending.
- **This repository is strictly a research prototype and must not be used for clinical decision-making, diagnosis, or prescribing.**

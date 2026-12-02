# Data input files

The notebook expects three CSV files in one directory:

| File | Required columns | Rows in the supplied snapshot |
|---|---|---:|
| `drugs.csv` | `cid_flat`, `drug_name` | 500 |
| `drug_side_effects.csv` | `drug_cid`, `side_effect`, `meddra_cui` | 50,663 |
| `drug_indications.csv` | `drug_cid`, `disease` | 6,811 |

The notebook normalizes names and deduplicates by normalized `(drug, relation, target)`, producing 487 normalized drug names and 56,760 unique named relations.

The notebook records the Kaggle dataset page as the operational input source: <https://www.kaggle.com/datasets/asfarhossainsitab/drug-side-effects-indication>. This page is cited directly in the manuscript. No DOI for the Kaggle page is recorded in the supplied notebook.

The notebook also records Mendeley Data DOI `10.17632/3z7c4r52n3.1` (https://doi.org/10.17632/3z7c4r52n3.1), which belongs to the supplementary data for Galeano and Paccanaro's GSEM study. It is a genuine, related data record, but the audit found substantial differences from the current Kaggle CSVs and did not establish exact file lineage. Therefore, the Mendeley DOI is not presented as the DOI for these CSVs, and its CC BY 4.0 licence must not be transferred to the Kaggle mirror.

The CSVs are not copied into this GitHub package because the provenance and reuse terms of the active Kaggle mirror have not been independently established. Verify the Kaggle dataset's own licence before redistributing it.

Do not store API keys, Hugging Face tokens, Neo4j URIs with credentials, or database passwords in this directory.

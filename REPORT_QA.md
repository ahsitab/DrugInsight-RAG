# Build and content QA

- Compiled `main.tex` successfully with pdfLaTeX (two passes).
- Final PDF length: **17 pages**.
- No unresolved `??` cross-reference markers were found in extracted PDF text.
- The final PDF contains the current notebook's key figures, tables, 30-question benchmark, six selected failure cases, references, and appendices.
- Core figures and result tables were regenerated from the current executed notebook outputs and the supplied three CSV files.
- The raw CSV files are intentionally not included because the active Kaggle mirror's provenance/licence needs independent verification.
- The package uses the locally compile-ready `IEEEtran` journal class in a two-column IEEE-style layout. It is not the official `ieeeaccess.cls` distribution; replace the class with the current official IEEE Access template before a formal IEEE Access submission.
- The PDF has a float-only figure page (page 5) and a short final references page. These are layout characteristics, not compilation failures.
- Remaining author tasks are listed in the manuscript's final appendix: verify data provenance/licence, complete the 10-label human judge calibration, add author contact/biography details, and review the AI-use disclosure.

- Added Table I: an eight-study background literature comparison with in-text citations.
- Verified the Mendeley supplementary dataset record: DOI `10.17632/3z7c4r52n3.1`, URL `https://data.mendeley.com/datasets/3z7c4r52n3/1`; it is related to Galeano and Paccanaro (2022), not verified as the source of the Kaggle CSVs.
- Added the notebook-recorded Kaggle dataset page as the operational dataset reference; no Kaggle DOI was recorded, so no DOI was invented.
- Added complete reference entries for Adusumalli et al. (2015) and Khaleel et al. (2022), and completed the Nygren et al. (2026) volume/article metadata.
- Recompiled with pdfLaTeX; no unresolved citation or cross-reference warnings remain after the final pass.

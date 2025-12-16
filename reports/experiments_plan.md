## Experiment Plan

| Experiment ID | Objective | Design Notes | Metrics |
| --- | --- | --- | --- |
| E1 | Baseline performance | `TF-IDF+LR` with default cleaning; log train/dev/test | Accuracy, Macro-F1, ROC-AUC |
| E2 | Impact of cleaning | Compare default vs. variants (keep HTML, keep stopwords, etc.) | Metric deltas, error counts |
| E3 | Data balancing | Oversample negatives, adjust class weights | Macro-F1, Recall |
| E4 | Lightweight neural model | Freeze DistilBERT encoder, train classifier head | Accuracy, Macro-F1 |
| E5 | Subset analysis | Split by text length and noise flags | Macro-F1 per subset |
| E6 | Confidence thresholds | Study 0.5/0.6/0.7 cutoffs for precision/recall trade-offs | Precision, Recall, F1 |

### Timeline

- Week 1: Finish data download/cleaning scripts and run E1 baseline.
- Week 2: Execute E2 and E3, draft preliminary analysis.
- Week 3: Train DistilBERT and wrap up E4 and E5.
- Week 4: Complete E6, error analysis, final report, and demo polish.

### Resource Notes

- Hardware: Apple M1 (CPU), 16GB RAM.
- Estimated runtime: baseline < 10 minutes; frozen DistilBERT about 2–3 hours.
- Key dependencies: `datasets`, `scikit-learn`, `transformers`, `streamlit`.

## Final Report Outline (ACL Style)

1. **Introduction**
   - Role of sentiment analysis in moderation and recommendation
   - Motivation: how data quality impacts model performance
   - Summary of contributions (baseline, data-centric experiments, improved model, error and ethics analysis)

2. **Related Work**
   - IMDB dataset and classic sentiment classification approaches
   - Impact of data quality and noise on NLP models
   - Lightweight Transformer fine-tuning in resource-constrained settings

3. **Method**
   - Problem definition and notation
   - Data cleaning strategies (HTML stripping, stop-word handling, length thresholds, etc.)
   - Model list: TF-IDF+LR, DistilBERT with frozen encoder, optional BiLSTM
   - Data-centric experiment design: noise injection, resampling, feature engineering

4. **Experimental Setup**
   - Data splits and sample statistics
   - Training details: hyperparameters, hardware (M1 CPU), runtime
   - Evaluation metrics: Accuracy, Macro-F1, ROC-AUC, confidence histograms

5. **Results and Analysis**
   - Overall metric comparison: baseline vs. improved model
   - Visualizations showing the effects of cleaning and resampling
   - Error case studies: sarcasm, double negation, long reviews
   - Performance breakdown by length and noise subsets

6. **Ethics and Fairness Discussion**
   - Potential biases and their impact on different user groups
   - Role of confidence thresholds and manual review
   - Limitations from data sources and annotation bias

7. **Conclusion and Future Work**
   - Recap of findings
   - Future directions: active learning, domain adaptation, explainability

Appendix: experiment configuration tables, additional error cases, sample visualizations.


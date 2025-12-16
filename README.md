## Data-Centric Study of IMDB Review Sentiment Classification

This project focuses on the IMDB movie review dataset and investigates how data quality, preprocessing strategies, and model choices affect sentiment classification performance. Our goals are:

- Build reproducible pipelines for both baseline and improved models.
- Compare data cleaning, resampling, and feature-engineering techniques.
- Combine quantitative metrics and qualitative error analysis to understand model behavior on challenging language phenomena.
- Reflect on ethical and fairness issues when applying sentiment analysis to real-world content moderation.

### Repository Structure

- `data/`
  - `raw/`: downloaded raw data (run scripts to populate).
  - `processed/`: cached preprocessed artifacts.
- `src/`
  - `data/`: loading, cleaning, and splitting scripts.
  - `models/`: training and inference code for baseline and improved models.
  - `eval/`: evaluation metrics and error-analysis utilities.
- `scripts/`: entry points to download data, train models, and evaluate.
- `notebooks/`: exploratory data analysis and visualization.
- `reports/`: documentation, analysis notes, and generated figures.
- `app/`: optional lightweight interface or API demo.

### Quick Start

1. Create and activate a Python virtual environment (Python 3.10+ recommended).
2. Install dependencies: `pip install -r requirements.txt`.
3. Run `scripts/download_imdb.py` to fetch and cache the dataset.
4. Train the baseline with `scripts/train_baseline.py` and the improved model with `scripts/train_improved.py`.
5. Run `scripts/evaluate_models.py` to produce metrics, confusion matrices, and error analysis reports.

### Planned Study Highlights

- **Baseline**: `TF-IDF + Logistic Regression` as a traditional linear reference.
- **Improved approach**: freeze the `DistilBERT` encoder, train only the classifier head, and pair it with data cleaning and class reweighting; optionally explore a lightweight BiLSTM.
- **Data-centric experiments**: examine the effects of stop-word removal, emoji handling, length truncation, noise filtering, and class balancing.
- **Evaluation**: report overall `Accuracy`, `Macro-F1`, and `ROC-AUC`, plus error analysis on subsets such as long reviews, sarcasm, and double negation.
- **Ethical reflection**: discuss potential biases and misuse risks of sentiment analysis in moderation and recommendation systems.

### References

- Maas et al. (2011). Learning Word Vectors for Sentiment Analysis.
- Relevant coursework notes on text classification, model evaluation, and fairness analysis.


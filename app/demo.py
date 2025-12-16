"""Streamlit demo: IMDB sentiment predictions and confidence display."""

from __future__ import annotations

import joblib
import numpy as np
import streamlit as st
from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_PATH = PROJECT_ROOT / "models" / "baseline" / "baseline_model.joblib"
DISTILBERT_DIR = PROJECT_ROOT / "models" / "distilbert"


@st.cache_resource
def load_baseline():
    if BASELINE_PATH.exists():
        return joblib.load(BASELINE_PATH)
    return None


@st.cache_resource
def load_distilbert():
    if DISTILBERT_DIR.exists():
        try:
            tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_DIR)
            model = AutoModelForSequenceClassification.from_pretrained(DISTILBERT_DIR)
            model.to("cpu")
            model.eval()
            return tokenizer, model
        except OSError:
            return None
    return None


def predict_with_distilbert(text: str, resources):
    tokenizer, model = resources
    inputs = tokenizer(
        [text],
        truncation=True,
        max_length=256,
        return_tensors="pt",
        padding=True,
    )
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    return probs


def main():
    st.set_page_config(page_title="IMDB Sentiment Analysis Demo", layout="wide")
    st.title("IMDB Sentiment Analysis Demo")
    st.markdown(
        "Interactively compare the course project models. Choose the baseline or "
        "improved system, submit a review, and inspect confidences plus guidance."
    )

    baseline_model = load_baseline()
    distilbert_resources = load_distilbert()

    options = []
    if baseline_model is not None:
        options.append("Baseline TF-IDF + LR")
    if distilbert_resources is not None:
        options.append("DistilBERT Fine-tuned")

    if not options:
        st.error("No trained models found. Please run the training scripts first.")
        return

    model_choice = st.sidebar.selectbox("Select a model", options)
    text = st.text_area("Paste a movie review:", height=200)

    if st.button("Run prediction", type="primary") and text.strip():
        if model_choice == "Baseline TF-IDF + LR" and baseline_model is not None:
            probs = baseline_model.predict_proba([text])[0]
        else:
            probs = predict_with_distilbert(text, distilbert_resources)

        label = int(np.argmax(probs))
        sentiment = "Positive" if label == 1 else "Negative"
        st.success(f"Predicted sentiment: **{sentiment}** (positive probability {probs[1]:.4f})")
        st.progress(float(probs[1]))

        st.caption(
            "Tip: if the model confidence falls below 0.6, request a human review—"
            "especially for sarcasm, figurative language, or long-context inputs."
        )


if __name__ == "__main__":
    main()


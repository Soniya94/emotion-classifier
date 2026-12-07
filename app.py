from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.clean_text import clean_text

BASE = Path(__file__).parent


@st.cache_resource
def load_files():
    model = joblib.load(BASE / "models" / "model.joblib")
    vectorizer = joblib.load(BASE / "models" / "vectorizer.joblib")
    return model, vectorizer


model, vectorizer = load_files()

st.title("Emotion Classifier")
st.write("Type a sentence and the model will guess the emotion: anger, fear, joy, love, sadness or surprise.")

text = st.text_area("Your sentence", "I am so happy today, thank you!")

if st.button("Predict"):
    cleaned = clean_text(text)
    if not cleaned:
        st.warning("Please type some words (letters only, not just symbols or emojis).")
    else:
        probs = model.predict_proba(vectorizer.transform([cleaned]))[0]
        best = probs.argmax()
        st.subheader(f"Emotion: {model.classes_[best]} ({probs[best]:.0%} confident)")
        chart = pd.DataFrame({"emotion": model.classes_, "probability": probs}).set_index("emotion")
        st.bar_chart(chart)
        st.caption("Cleaned text used by the model: " + cleaned)
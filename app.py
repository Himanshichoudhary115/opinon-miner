import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from preprocess import preprocess_text
import time
from streamlit_lottie import st_lottie
import requests

# --- Page config ---
st.set_page_config(page_title="Opinion Miner - Sentiment Analysis", layout="wide", page_icon="📝")

# --- Load Lottie Animation ---
def load_lottieurl(url):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()

lottie_animate = load_lottieurl("https://assets10.lottiefiles.com/packages/lf20_0yfsb3a1.json")  # fun animation

# --- Title ---
st.title("📝 Opinion Miner – Sentiment Analysis Tool")
st.markdown("Classify text reviews into **Positive**, **Negative**, or **Neutral** using ML & Deep Learning.")

# --- Sidebar navigation ---
menu = ["Home", "Single Review", "Batch Prediction", "Model Evaluation"]
choice = st.sidebar.selectbox("Navigation", menu)

# --- Load models (cached) ---
@st.cache_resource
def load_models():
    lr = joblib.load("models/lr_model.pkl")
    tfidf = joblib.load("models/tfidf.pkl")
    lstm = load_model("models/lstm_model.h5")
    tokenizer = joblib.load("models/tokenizer.pkl")
    max_len = joblib.load("models/max_len.pkl")
    cm = joblib.load("models/confusion_matrix.pkl")
    report = joblib.load("models/classification_report.pkl")
    return {"lr": lr, "tfidf": tfidf, "lstm": lstm, 
            "confusion_matrix": cm, "classification_report": report}, tokenizer, max_len

models, tokenizer, max_len = load_models()

# --- Prediction function ---
def predict_sentiment(text, models, tokenizer, max_len):
    cleaned = preprocess_text(text)

    # Logistic Regression
    vec = models["tfidf"].transform([cleaned])
    lr_pred = models["lr"].predict(vec)[0]

    # LSTM
    seq = tokenizer.texts_to_sequences([cleaned])
    pad = pad_sequences(seq, maxlen=max_len)
    lstm_prob = models["lstm"].predict(pad, verbose=0)[0][0]

    if lstm_prob > 0.6 and lr_pred == 1:
        return "Positive"
    elif lstm_prob < 0.4 and lr_pred == 0:
        return "Negative"
    else:
        return "Neutral"

# --- Pages ---
if choice == "Home":
    st.subheader("Project Overview")
    st.write("""
    This app classifies reviews using **Logistic Regression, Naive Bayes, and LSTM**.
    You can test a single review or upload a dataset for batch prediction.
    """)
    if lottie_animate:
        st_lottie(lottie_animate, height=300, key="home_animation")

elif choice == "Single Review":
    st.subheader("Classify a Single Review")
    user_input = st.text_area("Enter a review", "The movie was fantastic and exciting!")

    if st.button("Predict Sentiment"):
        with st.spinner("Analyzing review..."):
            time.sleep(1)  # small delay for animation effect
            sentiment = predict_sentiment(user_input, models, tokenizer, max_len)
            if sentiment == "Positive":
                st.success(f"Prediction: 😀 **{sentiment}**")
            elif sentiment == "Negative":
                st.error(f"Prediction: 😞 **{sentiment}**")
            else:
                st.info(f"Prediction: 😐 **{sentiment}**")

elif choice == "Batch Prediction":
    st.subheader("Batch Prediction from CSV")
    uploaded_file = st.file_uploader("Upload a CSV file with a 'review' column", type="csv")

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.write("Uploaded Data:", df.head())

        # Progress bar
        progress_bar = st.progress(0)
        predictions = []
        for i, review in enumerate(df["review"]):
            predictions.append(predict_sentiment(review, models, tokenizer, max_len))
            progress_bar.progress((i+1)/len(df))
            time.sleep(0.05)  # visual effect

        df["predicted_sentiment"] = predictions
        st.write("Predictions:", df.head())

        st.download_button("📥 Download Predictions", df.to_csv(index=False), "predictions.csv")

elif choice == "Model Evaluation":
    st.subheader("Model Evaluation Results")
    st.write("Confusion Matrix and Metrics for Logistic Regression")

    cm = models["confusion_matrix"]
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="coolwarm", xticklabels=["Negative","Positive"], yticklabels=["Negative","Positive"])
    plt.title("Confusion Matrix")
    st.pyplot(plt)

    st.text("Classification Report (Logistic Regression):")
    st.text(models["classification_report"])

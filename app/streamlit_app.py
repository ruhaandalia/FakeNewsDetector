import streamlit as st
import joblib

st.title("📰 Fake News Detector")
st.write("Detect whether a news article is **Fake** or **Real** using a trained ML model.")


model = joblib.load("models/fake_news_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

news_text = st.text_area("Enter news text here:")

if st.button("Predict"):
    if news_text.strip():
        vectorized = vectorizer.transform([news_text])
        prediction = model.predict(vectorized)[0]
        result = "🚨 Fake News" if prediction == 1 else "✅ Real News"
        st.success(result)
    else:
        st.warning("Please enter some text to classify.")

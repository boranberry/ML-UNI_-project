
import streamlit as st
import joblib
from pathlib import Path

from preprocessing import (
    clean_arabic_text,
    remove_stopwords,
    stem_text
)

st.set_page_config(
    page_title="Arabic News Classifier",
    page_icon="📰",
    layout="centered"
)


st.markdown("""
<style>
    .main {
        direction: rtl;
    }

    .title {
        text-align: center;
        font-size: 36px;
        font-weight: bold;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        color: gray;
        font-size: 16px;
        margin-bottom: 30px;
    }

    .result {
        padding: 20px;
        border-radius: 12px;
        background-color: rgba(46, 160, 100, 0.12);
        text-align: center;
        margin-top: 20px;
    }

    .result-label {
        font-size: 18px;
        color: gray;
    }

    .result-category {
        font-size: 30px;
        font-weight: bold;
        margin-top: 8px;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():

    BASE_DIR = Path(__file__).resolve().parent
    MODEL_PATH = BASE_DIR / "final_arabic_news_classifier.joblib"
    model_data = joblib.load(MODEL_PATH)

    model = model_data["model"]
    vectorizer = model_data["vectorizer"]

    return model, vectorizer

try:
    model, vectorizer = load_model()
except Exception as e:
    st.error(f"Could not load the model: {e}")
    st.stop()

def predict_news(text):

    cleaned_text = clean_arabic_text(text)
    cleaned_text = remove_stopwords(cleaned_text)
    cleaned_text = stem_text(cleaned_text)

    text_tfidf = vectorizer.transform([cleaned_text])
    prediction = model.predict(text_tfidf)[0]

    return prediction


st.markdown(
    '<div class="title">📰 Arabic News Classifier</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'An AI-powered application for classifying Arabic news articles'
    '</div>',
    unsafe_allow_html=True
)

st.divider()

st.subheader("أدخل نص الخبر")

news_text = st.text_area(
    "News Article",
    placeholder="اكتب الخبر العربي هنا...",
    height=200,
    label_visibility="collapsed"
)

if st.button("تصنيف الخبر  🔍", use_container_width=True):

    if not news_text.strip():

        st.warning("من فضلك أدخل نص الخبر أولاً.")

    else:

        with st.spinner("جاري تحليل الخبر..."):

            try:
                prediction = predict_news(news_text)

                st.markdown(
                    f"""
                    <div class="result">
                        <div class="result-label">
                            التصنيف المتوقع
                        </div>
                        <div class="result-category">
                            {prediction}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            except Exception as e:
                st.error(f"Prediction failed: {e}")


st.divider()

st.caption(
    "Arabic News Classification | Linear SVM + TF-IDF"
)

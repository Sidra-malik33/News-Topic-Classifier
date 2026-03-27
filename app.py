import streamlit as st
from transformers import pipeline

st.set_page_config(
    page_title="AI News Topic Classifier",
    page_icon="📰",
    layout="centered"
)

# Header
st.title("📰 AI News Topic Classifier")
st.write("Classify news headlines into topics using a fine-tuned BERT model.")

# Load model
@st.cache_resource
def load_model():
    classifier = pipeline(
        "text-classification",
        model="news-classifier-model/news_classifier_model",
        tokenizer="news-classifier-model/news_classifier_model"
    )
    return classifier

classifier = load_model()

label_map = {
    "LABEL_0": "🌍 World",
    "LABEL_1": "🏅 Sports",
    "LABEL_2": "💼 Business",
    "LABEL_3": "💻 Sci/Tech"
}

# User input
headline = st.text_input(
    "Enter a news headline",
    placeholder="Example: Apple releases new AI chip for MacBook"
)

# Prediction
if headline:

    result = classifier(headline)

    label = label_map[result[0]["label"]]
    score = result[0]["score"]

    st.success(f"Predicted Topic: {label}")
    st.write(f"Confidence Score: {score:.2f}")

# Footer
st.markdown("---")
st.caption("Built with BERT + Hugging Face + Streamlit")
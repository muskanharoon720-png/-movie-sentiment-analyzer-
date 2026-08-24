import streamlit as st
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk

nltk.download('stopwords')
nltk.download('wordnet')

# Model aur vectorizer load karein
with open('sentiment_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('tfidf_vectorizer.pkl', 'rb') as f:
    tfidf = pickle.load(f)

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)

# ---- Streamlit UI ----
st.title("🎬 Movie Review Sentiment Analyzer")
st.write("Apna review likhein aur dekhein wo Positive hai ya Negative!")

user_input = st.text_area("Review yahan likhein:", height=150)

if st.button("Predict Sentiment"):
    if user_input.strip() == "":
        st.warning("Please kuch text likhein!")
    else:
        cleaned = clean_text(user_input)
        vector = tfidf.transform([cleaned]).toarray()
        prediction = model.predict(vector)[0]
        
        if prediction == 1:
            st.success("Sentiment: Positive 😊")
        else:
            st.error("Sentiment: Negative 😞")
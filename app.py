
import streamlit as st
import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import BernoulliNB

# Download NLTK data
nltk.download("stopwords")
nltk.download("wordnet")

# Load dataset
df = pd.read_csv("output.csv")

# Normalize column names
df.columns = df.columns.str.strip().str.lower()

# Detect review column automatically
review_candidates = [c for c in df.columns if "review" in c or "text" in c or "comment" in c]
if len(review_candidates) == 0:
    st.error("No review column found in dataset")
    st.write("Columns found:", list(df.columns))
    st.stop()
review_col = review_candidates[0]

# Detect label column automatically
label_candidates = [c for c in df.columns if "like" in c or "sentiment" in c or "label" in c]
if len(label_candidates) == 0:
    st.error("No label column found in dataset")
    st.write("Columns found:", list(df.columns))
    st.stop()
label_col = label_candidates[0]

# Preprocessing setup
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)

# Clean reviews
df["clean_review"] = df[review_col].apply(clean_text)

# Train model
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["clean_review"])
y = df[label_col]

model = BernoulliNB()
model.fit(X, y)

# UI
st.title("🍽 Restaurant Review Sentiment Analysis")

user_input = st.text_area("Enter a review")

if st.button("Predict Sentiment"):
    cleaned = clean_text(user_input)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]

    if prediction == 1:
        st.success("Positive Review 😊")
    else:
        st.error("Negative Review 😞")
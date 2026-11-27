import streamlit as st
import pickle
import re
import string

st.set_page_config(
    page_title="SMS Spam Detection",
    page_icon="📩"
)

with open("spam_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("tfidf_vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )
    text = re.sub(r'\s+', ' ', text).strip()
    return text

st.title("📩 SMS Spam Detection")
st.write("Enter your SMS message to check whether it is Spam or Not Spam.")

message = st.text_area("Enter your message:")

if st.button("Predict"):
    if message.strip():
        cleaned = clean_text(message)
        vectorized = tfidf.transform([cleaned])
        prediction = model.predict(vectorized)[0]

        if prediction == 1:
            st.error("⚠️ This message is SPAM!")
        else:
            st.success("✅ This message is NOT SPAM!")
    else:
        st.warning("Please enter a message.")

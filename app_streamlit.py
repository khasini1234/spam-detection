import streamlit as st
import pickle
import re

# ---------------------------
# Load Model
# ---------------------------
model = pickle.load(open("spam_model.pkl", "rb"))

# ---------------------------
# Text Cleaning Function
# ---------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ---------------------------
# Page Config
# ---------------------------
st.set_page_config(page_title="Spam Detector", layout="centered")

# ---------------------------
# UI Design
# ---------------------------
st.markdown("""
<style>
.big-title {
    font-size: 42px;
    font-weight: bold;
    text-align: center;
}
.sub-text {
    text-align: center;
    color: gray;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="big-title">📧 Spam Email Detection</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-text">Detect whether an email is Spam or Ham</p>', unsafe_allow_html=True)

# ---------------------------
# Input Box
# ---------------------------
email = st.text_area("✉️ Enter Email Content", height=150)

# ---------------------------
# Button Click
# ---------------------------
if st.button("🔍 Check Email"):

    # Input validation
    if len(email) < 10:
        st.warning("⚠️ Please enter proper email text")
    else:
        # Clean text
        cleaned_email = clean_text(email)

        # Prediction
        result = model.predict([cleaned_email])
        proba = model.predict_proba([cleaned_email])[0]

        spam_prob = proba[1]
        ham_prob = proba[0]

        # Result Display
        if spam_prob > ham_prob:
            st.error(f"🚨 Spam ({spam_prob*100:.2f}% confidence)")
        else:
            st.success(f"✅ Ham ({ham_prob*100:.2f}% confidence)")

        # Progress bar
        st.progress(int(spam_prob * 100))

        # ---------------------------
        # Explainability (Important Words)
        # ---------------------------
        try:
            vectorizer = model.named_steps['countvectorizer']
            feature_names = vectorizer.get_feature_names_out()

            email_vector = vectorizer.transform([cleaned_email])
            important_words = [feature_names[i] for i in email_vector.nonzero()[1]]

            st.write("🔍 Important words:", important_words[:10])
        except:
            st.info("⚠️ Explainability not available")

        # ---------------------------
        # History Feature
        # ---------------------------
        if "history" not in st.session_state:
            st.session_state.history = []

        st.session_state.history.append((email, result[0]))

        st.write("🧠 Recent Predictions:")
        for item in st.session_state.history[-5:]:
            st.write(item)
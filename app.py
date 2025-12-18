import streamlit as st
import pickle
import numpy as np
from scipy.sparse import hstack

# Load model
model = pickle.load(open("model/model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

st.title("🚨 Fake Internship Detection System")
st.write("This ML system predicts whether an internship is Legit, Suspicious, or Scam.")

desc = st.text_area("Paste Internship Description")
stipend = st.number_input("Monthly Stipend (₹)", min_value=0)
email = st.text_input("Company Email Domain (e.g. gmail.com)")

if st.button("Analyze"):
    text_lower = desc.lower()

    # Rule-based safety checks
    if "fee" in text_lower or "payment" in text_lower or "registration" in text_lower:
        st.error("❌ Scam Internship (Rule-based detection)")
    else:
        email_type = 0 if "gmail" in email or "yahoo" in email or "outlook" in email else 1
        text_vec = vectorizer.transform([desc])
        num_vec = np.array([[stipend, email_type]])
        final_vec = hstack([text_vec, num_vec])

        prediction = model.predict(final_vec)[0]

        if prediction == "legit":
            st.success("✅ Legit Internship")
        elif prediction == "suspicious":
            st.warning("⚠️ Suspicious Internship")
        else:
            st.error("❌ Scam Internship")

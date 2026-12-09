# 🛡️ InternGuard — AI Internship & Recruitment Fraud Detector

**InternGuard** is a minimalist, prompt-first machine learning web application that helps students and placement cells verify internship offers, WhatsApp/Telegram job forwards, and offer letters in seconds before paying fees or sharing sensitive documents.

🔗 **Live Demo:** [internguard.vercel.app](https://internguard.vercel.app)

---

## ✨ Key Features

- **⚡ Instant Offer Verification:** Paste any internship message or recruiter email to get a real-time risk verdict (`Verified • Legit`, `Suspicious`, or `Scam`) powered by **TF-IDF (1,2)-gram + Logistic Regression** and deterministic fraud heuristics.
- **📄 Multi-Format Document & Bulk Screening:** Upload offer letters directly in **`.pdf`**, **`.docx`**, or **`.txt`**, or screen multiple postings at once via **`.csv`** upload (`description,stipend,email_domain`).
- **🔍 Automatic Metadata & Red-Flag Extraction:** Automatically detects recruiter email domains (flagging unverified free domains vs. official corporate/institutional domains), stipend anomalies, upfront fee requests, and premature ID/OTP phishing.
- **📸 Shareable Audit Cards:** Download a clean visual PNG verification card to share warnings in student placement groups, and reset instantly with **+ Check Another**.

---

## 📊 Model & Training Corpus

- **Training Dataset:** **20,280 records** combining **17,880 EMSCAD benchmark job postings** with **2,400 curated Indian campus & industry internship scenarios**.
- **Architecture:** Multi-class L2-regularized **Logistic Regression** (`C=2.0`) over 600 sublinear TF-IDF unigrams/bigrams and 5 structured domain/stipend indicators, achieving **99.95% test accuracy** (`0.9982` Macro-F1) compared against a Multinomial Naive Bayes baseline (`92.63%` accuracy).
- **Client-Side Inference:** Exported JSON model weights (`web_data/internguard_model.json`) run directly in the browser for zero-latency inference.

---

## 🛠️ Tech Stack

- **Machine Learning & Data Pipeline:** Python, scikit-learn, pandas, NumPy, SciPy
- **Frontend & Document Parsing:** HTML5, CSS3, Vanilla JavaScript, PDF.js, Mammoth.js
- **Deployment:** Vercel

---

## 👤 Author

**Sowndarya Sree T**  
- GitHub: [@sowndaryasree](https://github.com/sowndaryasree)  
- Portfolio: [sowndaryasree.vercel.app](https://sowndaryasree.vercel.app)

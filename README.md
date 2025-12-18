# 🚨 Fake Internship Scam Detection System

## 📌 Overview
This project is a Machine Learning based system that detects fake and scam internship postings.  
It helps students identify fraudulent internships using text analysis and additional features.

---

## 🎯 Problem Statement
Many students fall victim to fake internships that demand registration fees or promise guaranteed jobs.  
This project aims to automatically classify internship postings as **Legit**, **Suspicious**, or **Scam**.

---

## 🧠 Approach Used
A **Hybrid Detection System** is implemented:
- Rule-based checks for obvious scam patterns
- Machine Learning (NLP) for uncertain cases

This improves reliability and reduces wrong predictions.

---

## 🛠️ Technologies Used
- Python  
- Machine Learning  
- Natural Language Processing (TF-IDF)  
- Scikit-learn  
- Streamlit  
- Pandas, NumPy  

---

## ⚙️ How It Works
1. User enters internship details
2. Rule-based logic checks for scam keywords
3. ML model analyzes the data
4. Final prediction is shown to the user

---

## 🧪 ML Model Details
- Algorithm: Multinomial Naive Bayes
- Features:
  - Internship description
  - Stipend amount
  - Email domain type
- Output: Legit / Suspicious / Scam

---

## ▶️ How to Run

```bash
pip install pandas numpy scikit-learn streamlit scipy
python train.py
streamlit run app.py

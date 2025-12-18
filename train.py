import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report
from scipy.sparse import hstack
import pickle

# Load dataset
df = pd.read_csv("dataset/internships.csv")

# Convert email to type: free = 0, official = 1
df["email_type"] = df["email"].apply(
    lambda x: 0 if "gmail" in x or "yahoo" in x or "outlook" in x else 1
)

# Inputs
X_text = df["description"]
X_numeric = df[["stipend", "email_type"]]
y = df["label"]

# Text to numbers
vectorizer = TfidfVectorizer(stop_words="english")
X_text_vec = vectorizer.fit_transform(X_text)

# Combine text + numeric features
X = hstack([X_text_vec, X_numeric])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Evaluate
print("Model Evaluation Report:\n")
print(classification_report(y_test, model.predict(X_test)))

# Save model & vectorizer
pickle.dump(model, open("model/model.pkl", "wb"))
pickle.dump(vectorizer, open("model/vectorizer.pkl", "wb"))

print("\nModel and vectorizer saved successfully!")

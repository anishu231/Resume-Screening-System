

# mport Libraries
import pandas as pd
import numpy as np
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics.pairwise import cosine_similarity

#  Text Cleaning Function
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z ]", "", text)
    return text

# Load Dataset
data = pd.read_csv("resumes.csv")
data["Resume_Text"] = data["Resume_Text"].apply(clean_text)

# Feature Extraction (TF-IDF)
tfidf = TfidfVectorizer(stop_words="english", max_features=3000)
X = tfidf.fit_transform(data["Resume_Text"])
y = data["Label"]

#  Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Model Evaluation
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))


job_description = """
Looking for a Machine Learning Engineer with Python,
NLP, Scikit-learn, Pandas, and Deep Learning experience.
"""

job_description = clean_text(job_description)

def resume_match_score(resume_text, job_desc):
    texts = [resume_text, job_desc]
    vectors = tfidf.transform(texts)
    similarity = cosine_similarity(vectors[0], vectors[1])
    return similarity[0][0]

# 🔹 Test Resume
test_resume = """
Python Developer with Machine Learning, NLP,
Data Analysis using Pandas and Scikit-learn.
"""

test_resume = clean_text(test_resume)

# Prediction
resume_vector = tfidf.transform([test_resume])
prediction = model.predict(resume_vector)[0]
score = resume_match_score(test_resume, job_description)

print("\nResume Shortlisted:", "YES" if prediction == 1 else "NO")
print("Matching Score:", round(score * 100, 2), "%")
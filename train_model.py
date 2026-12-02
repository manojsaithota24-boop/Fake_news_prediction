import os
import re
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATASET_PATH = "fake_news_dataset.csv"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "fake_news_model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

print("Loading dataset...")

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded.")
print("Original shape:", df.shape)

df = df[["title", "text", "label"]]

df["title"] = df["title"].fillna("")
df["text"] = df["text"].fillna("")

df["content"] = df["title"] + " " + df["text"]

print("Cleaning text...")

df["content"] = df["content"].apply(clean_text)

df = df[df["content"].str.len() > 10]

print("Usable records:", len(df))

X = df["content"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("Creating TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=100000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("TF-IDF created.")
print("Training Logistic Regression model...")

model = LogisticRegression(
    max_iter=1000,
    C=2.0
)

model.fit(X_train_tfidf, y_train)

print("Model trained.")
print("Evaluating model...")

y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)

print()
print("=" * 60)
print("FAKE NEWS DETECTION MODEL RESULTS")
print("=" * 60)
print(f"Accuracy: {accuracy * 100:.2f}%")

print()
print("Classification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["REAL", "FAKE"]
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print()
print("Saving model...")

joblib.dump(model, MODEL_PATH)
joblib.dump(vectorizer, VECTORIZER_PATH)

print()
print("=" * 60)
print("TRAINING COMPLETED SUCCESSFULLY")
print("=" * 60)
print("Model:", MODEL_PATH)
print("Vectorizer:", VECTORIZER_PATH)
print(f"Final Accuracy: {accuracy * 100:.2f}%")
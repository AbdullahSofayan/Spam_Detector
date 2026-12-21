
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "spam.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "spam_pipeline.joblib"

# Load dataset
spam_df = pd.read_csv(DATA_PATH)

# Convert labels to numerical values
spam_df["spam"] = spam_df["Category"].apply(
    lambda x: 1 if x == "spam" else 0
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    spam_df["Message"],
    spam_df["spam"],
    test_size=0.25,
    random_state=42,
    stratify=spam_df["spam"]
)

# Create ML pipeline
pipeline = Pipeline([
    ("vectorizer", CountVectorizer()),
    ("classifier", MultinomialNB())
])

# Train model
pipeline.fit(X_train, y_train)

# Evaluate model
predictions = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"Model Accuracy: {accuracy:.2%}")

# Train on the full dataset before saving
pipeline.fit(spam_df["Message"], spam_df["spam"])

# Create models directory if it doesn't exist
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Save trained model
joblib.dump(pipeline, MODEL_PATH)

print("Model saved successfully!")

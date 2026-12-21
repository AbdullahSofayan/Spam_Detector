
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "spam_pipeline.joblib"

# Load trained model
model = joblib.load(MODEL_PATH)


def predict_spam(message):
    prediction = model.predict([message])[0]

    return "Spam" if prediction == 1 else "Ham"

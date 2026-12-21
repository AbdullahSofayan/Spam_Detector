
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from pathlib import Path

from spam_model import predict_spam
from mangum import Mangum

BASE_DIR = Path(__file__).resolve().parent
INDEX_PATH = BASE_DIR / "static" / "index.html"

app = FastAPI(
    title="Spam Detector API",
    description="An API for detecting spam messages using Machine Learning",
    version="1.0.0"
)


class MessageRequest(BaseModel):
    message: str


@app.get("/")
def home():
    return FileResponse(INDEX_PATH)


@app.post("/predict")
def predict(request: MessageRequest):

    if not request.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty"
        )

    result = predict_spam(request.message)

    return {
        "message": request.message,
        "prediction": result
    }


# AWS Lambda handler
handler = Mangum(app)

from fastapi import FastAPI
from .schemas.review import ReviewRequest, SentimentResponse
from .services.predictor import predict_sentiment

app=FastAPI(title="sentiment Analysis API", version="1.0.0")

@app.get("/")
def home():
    return {"message": "welcome to the sentiment Analysis API"}

@app.post("/predict", response_model=SentimentResponse)
def predict(request:ReviewRequest):
    sentiment, confidence = predict_sentiment(request.review)
    return SentimentResponse(sentiment=sentiment, confidence=confidence)
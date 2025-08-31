from pydantic import BaseModel

class ReviewRequest(BaseModel):
    review: str

class SentimentResponse(BaseModel):
    sentiment: str
    confidence: float

    
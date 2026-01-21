from pydantic import BaseModel, HttpUrl, Field

class VideoRequest(BaseModel):
    url: str = Field(..., description="The YouTube URL to process")

class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's question")

class ProcessResponse(BaseModel):
    message: str
    method: str
    length: int

class AnswerResponse(BaseModel):
    answer: str
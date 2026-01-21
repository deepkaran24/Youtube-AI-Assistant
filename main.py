import os
import uuid
from typing import Optional

from fastapi import FastAPI, Request, HTTPException, Response, Depends
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

# Local imports
from models import VideoRequest, QuestionRequest, ProcessResponse, AnswerResponse
from utils import extract_video_id
from services import get_transcript, create_rag_chain, ask_question

load_dotenv()

app = FastAPI(title="YouTube RAG")

# Setup Templates & Static
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# --- Dependency for Session Management ---
def get_session_id(request: Request, response: Response) -> str:
    """Retrieves UID from cookie or creates a new one."""
    uid = request.cookies.get("uid")
    if not uid:
        uid = str(uuid.uuid4())
        # Set cookie on the response object
        response.set_cookie(key="uid", value=uid, httponly=True)
    return uid

# --- Routes ---

@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/process", response_model=ProcessResponse)
async def process_video(
    req_body: VideoRequest, 
    response: Response, # Needed to set cookie
    uid: str = Depends(get_session_id) # Dependency Injection
):
    video_id = extract_video_id(req_body.url)
    if not video_id:
        raise HTTPException(status_code=400, detail="Invalid YouTube URL")

    # Fetching is blocking, so we run it directly (or could use run_in_executor)
    transcript, method = get_transcript(video_id)
    if not transcript:
        raise HTTPException(status_code=500, detail="Could not fetch transcript")

    # Creating chain is CPU/IO mixed, doing it async
    char_len = await create_rag_chain(uid, transcript)

    return {
        "message": "Video processed successfully",
        "method": method,
        "length": char_len
    }

@app.post("/ask", response_model=AnswerResponse)
async def ask_bot(
    req_body: QuestionRequest, 
    request: Request
):
    uid = request.cookies.get("uid")
    if not uid:
        raise HTTPException(status_code=400, detail="Session expired. Please reload.")

    try:
        answer = await ask_question(uid, req_body.question)
        return {"answer": answer}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
import logging
import requests
import yt_dlp
from typing import Tuple, Optional, Dict, Any

from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

logger = logging.getLogger("uvicorn")

# In-memory storage (Not production ready for scaling, use Redis instead)
VECTOR_STORES: Dict[str, Any] = {}

# --- YouTube Logic (Blocking I/O) ---
def _fetch_api(video_id: str) -> Tuple[Optional[str], Optional[str]]:
    try:
        t_list = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])
        return " ".join(t["text"] for t in t_list), None
    except Exception as e:
        return None, str(e)

def _fetch_ytdlp(video_id: str) -> Tuple[Optional[str], Optional[str]]:
    try:
        url = f"https://www.youtube.com/watch?v={video_id}"
        opts = {
            "writesubtitles": True, "writeautomaticsub": True,
            "skip_download": True, "subtitleslangs": ["en"], "quiet": True
        }
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
            subs = info.get("subtitles", {}).get("en") or info.get("automatic_captions", {}).get("en")
            if not subs: return None, "No subtitles found"
            
            json3_url = next((s["url"] for s in subs if s.get("ext") == "json3"), subs[0]["url"])
            data = requests.get(json3_url).json()
            
            text = " ".join(
                seg["utf8"].replace("\n", " ") 
                for event in data.get("events", []) 
                for seg in event.get("segs", []) if "utf8" in seg
            )
            return (text, None) if text else (None, "Empty transcript")
    except Exception as e:
        return None, str(e)

def get_transcript(video_id: str) -> Tuple[Optional[str], str]:
    text, _ = _fetch_api(video_id)
    if text: return text, "API"
    
    text, _ = _fetch_ytdlp(video_id)
    if text: return text, "yt-dlp"
    
    return None, "Failed"

# --- RAG Logic ---
async def create_rag_chain(uid: str, transcript: str):
    """Creates a RAG chain and stores it."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = splitter.create_documents([transcript])
    
    # OpenAIEmbeddings is officially async compatible in newer versions, 
    # but often runs fast enough synchronously for small docs.
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    # FAISS is CPU bound, running it directly is fine for small scale
    vector_store = FAISS.from_documents(docs, embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    
    prompt = PromptTemplate(
        template="Context:\n{context}\n\nQuestion: {question}\n\nAnswer:",
        input_variables=["context", "question"]
    )

    def format_docs(docs): return "\n\n".join(d.page_content for d in docs)

    chain = (
        RunnableParallel({"context": retriever | format_docs, "question": RunnablePassthrough()})
        | prompt
        | llm
        | StrOutputParser()
    )
    
    VECTOR_STORES[uid] = chain
    return len(transcript)

async def ask_question(uid: str, question: str) -> str:
    if uid not in VECTOR_STORES:
        raise ValueError("Session expired or video not loaded.")
    
    # invoke is sync, ainvoke is async
    return await VECTOR_STORES[uid].ainvoke(question)
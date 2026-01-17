import os
import re
import json
import logging
from typing import Optional, Tuple, Dict, Any, List

import yt_dlp
import requests
from flask import Flask, request, render_template, jsonify, session
from dotenv import load_dotenv

# YouTube Transcript API
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound

# LangChain Imports
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda,
)
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

load_dotenv()


# Logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Flask App

app = Flask(__name__)
app.secret_key = os.urandom(24)

# Session-scoped RAG chains
VECTOR_STORES: Dict[str, Any] = {}


# Utility Functions

def extract_video_id(url_or_id: Optional[str]) -> Optional[str]:
    """Extract YouTube video ID from URL or raw ID."""
    if not url_or_id:
        return None

    candidate = url_or_id.strip()
    patterns = [
        r"(?:v=|/)([0-9A-Za-z_-]{11}).*",
        r"^([0-9A-Za-z_-]{11})$",
    ]

    for pattern in patterns:
        match = re.search(pattern, candidate)
        if match:
            return match.group(1)

    return candidate


# Transcript Fetching (FAST + FALLBACK)

def fetch_transcript_youtube_api(video_id: str) -> Tuple[Optional[str], Optional[str]]:
    """Method 1: YouTube Transcript API (FAST)"""
    try:
        logger.info("Trying YouTube Transcript API for video: %s", video_id)
        transcript_list = YouTubeTranscriptApi.get_transcript(
            video_id, languages=["en"]
        )
        transcript = " ".join(entry["text"] for entry in transcript_list)
        logger.info("YouTube Transcript API succeeded — %d chars", len(transcript))
        return transcript, None

    except TranscriptsDisabled:
        return None, "Transcripts are disabled for this video"
    except NoTranscriptFound:
        return None, "No English transcript found"
    except Exception as e:
        logger.exception("YouTube Transcript API error")
        return None, str(e)


def fetch_transcript_ytdlp(video_id: str) -> Tuple[Optional[str], Optional[str]]:
    """Method 2: yt-dlp (FALLBACK)"""
    try:
        logger.info("Trying yt-dlp for video: %s", video_id)
        url = f"https://www.youtube.com/watch?v={video_id}"

        ydl_opts = {
            "writesubtitles": True,
            "writeautomaticsub": True,
            "skip_download": True,
            "subtitleslangs": ["en"],
            "quiet": True,
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)

            subs = info.get("subtitles", {}).get("en") or info.get(
                "automatic_captions", {}
            ).get("en")

            if not subs:
                return None, "No English subtitles found"

            json3_url = next(
                (s["url"] for s in subs if s.get("ext") == "json3"), subs[0]["url"]
            )

            response = requests.get(json3_url, timeout=10)
            data = response.json()

            text_parts = []
            for event in data.get("events", []):
                for seg in event.get("segs", []):
                    if "utf8" in seg:
                        text_parts.append(seg["utf8"].replace("\n", " "))

            transcript = " ".join(text_parts)
            if not transcript:
                return None, "Transcript empty"

            logger.info("yt-dlp succeeded — %d chars", len(transcript))
            return transcript, None

    except Exception as e:
        logger.exception("yt-dlp error")
        return None, str(e)


def fetch_transcript_with_fallback(
    video_id: str,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Smart transcript fetcher"""
    transcript, error = fetch_transcript_youtube_api(video_id)
    if transcript:
        return transcript, None, "YouTube Transcript API"

    logger.warning("YT API failed: %s", error)
    transcript, error = fetch_transcript_ytdlp(video_id)
    if transcript:
        return transcript, None, "yt-dlp"

    return None, f"All methods failed: {error}", None


# Embeddings
def download_openai_embeddings():
    return OpenAIEmbeddings(model="text-embedding-3-small")



# RAG Chain Builder

def build_rag_chain(transcript: str):
    logger.info("Building RAG chain")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50
    )
    docs = splitter.create_documents([transcript])
    logger.info("Chunks created: %d", len(docs))

    embeddings = download_openai_embeddings()

    vector_store = FAISS.from_documents(docs, embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.3,
        max_tokens=512,
    )

    def format_docs(docs: List[Any]) -> str:
        return "\n\n".join(d.page_content for d in docs)[:2000]

    prompt = PromptTemplate(
        template=(
            "Answer the question using the context below. "
            "Be concise and factual.\n\n"
            "Context:\n{context}\n\n"
            "Question: {question}\n\nAnswer:"
        ),
        input_variables=["context", "question"],
    )

    chain = (
        RunnableParallel(
            {
                "context": retriever | RunnableLambda(format_docs),
                "question": RunnablePassthrough(),
            }
        )
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain



# Routes

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/process", methods=["POST"])
def process():
    try:
        payload = request.get_json(silent=True) or {}
        url = (payload.get("url") or "").strip()

        if not url:
            return jsonify({"error": "Please provide a YouTube URL"}), 400

        video_id = extract_video_id(url)
        if not video_id:
            return jsonify({"error": "Invalid YouTube URL"}), 400

        logger.info("Processing video: %s", video_id)

        transcript, error, method = fetch_transcript_with_fallback(video_id)
        if error:
            return jsonify({"error": error}), 500

        if "uid" not in session:
            session["uid"] = os.urandom(8).hex()

        VECTOR_STORES[session["uid"]] = build_rag_chain(transcript)

        return jsonify(
            {
                "message": f"Video loaded successfully using {method}",
                "method": method,
                "transcript_length": len(transcript),
            }
        )

    except Exception as e:
        logger.exception("Process error")
        return jsonify({"error": str(e)}), 500


@app.route("/ask", methods=["POST"])
def ask():
    try:
        uid = session.get("uid")
        if not uid or uid not in VECTOR_STORES:
            return jsonify({"error": "Please load a video first"}), 400

        payload = request.get_json(silent=True) or {}
        question = (payload.get("question") or "").strip()
        if not question:
            return jsonify({"error": "Question required"}), 400

        logger.info("Question: %s", question)
        answer = VECTOR_STORES[uid].invoke(question)

        return jsonify({"answer": answer})

    except Exception as e:
        logger.exception("Ask error")
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True, port=5000)

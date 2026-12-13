
# ==========================================
# STAGE 5: MAIN APPLICATION - FASTAPI
# ==========================================

# Step 1: Importing Required Libraries

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from indexing import index_youtube_video

from retrieval import (
    load_vector_store,
    create_mmr_retriever
)

from generation import create_main_chain


# ==========================================
# Step 2: Creating FastAPI Application
# ==========================================

app = FastAPI(
    title="YouTube RAG Chatbot",
    description="YouTube Chatbot using LangChain, RAG and LLMs",
    version="1.0"
)


# ==========================================
# Step 3: Global Variables
# ==========================================

main_chain = None
MODEL_PROVIDER = "ollama"

SUPPORTED_PROVIDERS = [
    "ollama",
    "groq",
    "gemini",
    "cohere",
    "nvidia",
    "openrouter",
    "recursive",
    "glm"
]


# ==========================================
# Step 4: Creating Request Models
# ==========================================

class YouTubeRequest(BaseModel):

    youtube_url: str
    model_provider: str = "ollama"


class ChatRequest(BaseModel):

    query: str


# ==========================================
# Step 5: Indexing Endpoint
# ==========================================

@app.post("/index")

def index_video(request: YouTubeRequest):

    global main_chain, MODEL_PROVIDER

    try:

        # Validate YouTube URL

        youtube_url = request.youtube_url.strip()

        if not youtube_url:

            raise HTTPException(
                status_code=400,
                detail="YouTube URL cannot be empty."
            )

        # Select Model Provider

        MODEL_PROVIDER = request.model_provider.strip().lower()

        if MODEL_PROVIDER not in SUPPORTED_PROVIDERS:

            raise HTTPException(
                status_code=400,
                detail=f"Unsupported provider. Choose from: {SUPPORTED_PROVIDERS}"
            )

        # Execute Indexing

        result = index_youtube_video(youtube_url)

        # Load FAISS Vector Store

        vector_store = load_vector_store()

        # Create MMR Retriever

        mmr_retriever = create_mmr_retriever(
            vector_store
        )

        # Create Main RAG Chain

        main_chain = create_main_chain(
            MODEL_PROVIDER,
            mmr_retriever
        )

        return {
            "status": "success",
            "message": "Video indexed successfully!",
            "indexing_details": result,
            "model_provider": MODEL_PROVIDER
        }

    except HTTPException:

        raise

    except Exception as e:

        main_chain = None

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ==========================================
# Step 6: Chat Endpoint
# ==========================================

@app.post("/chat")

def chat_with_video(request: ChatRequest):

    global main_chain

    if main_chain is None:

        raise HTTPException(
            status_code=400,
            detail="Please index a YouTube video first."
        )

    try:

        # User Query

        query = request.query.strip()

        if not query:

            raise HTTPException(
                status_code=400,
                detail="Query cannot be empty."
            )

        # Invoke Main Chain

        response = main_chain.invoke(query)

        # Return Final Response

        return {
            "status": "success",
            "question": query,
            "answer": response
        }

    except HTTPException:

        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ==========================================
# Step 7: Home Endpoint
# ==========================================

@app.get("/")

def home():

    return {
        "message": "Welcome to YouTube RAG Chatbot API",
        "status": "running",
        "supported_providers": SUPPORTED_PROVIDERS
    }


# ==========================================
# STAGE 4: GENERATION
# ==========================================

# Step 1: Importing Required Libraries

import os
from dotenv import load_dotenv

from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_cohere import ChatCohere
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_openai import ChatOpenAI

from langchain_core.runnables import RunnableSequence
from langchain_core.output_parsers import StrOutputParser

from retrieval import load_vector_store, create_mmr_retriever
from augmentation import create_augmentation_chain


# Load Environment Variables

load_dotenv()


# ==========================================
# Step 2: Creating LLM Selection Function
# ==========================================

def create_llm(MODEL_PROVIDER):

    MODEL_PROVIDER = MODEL_PROVIDER.strip().lower()

    # 1. Ollama

    if MODEL_PROVIDER == "ollama":

        model_1 = ChatOllama(
            model="qwen2.5:3b",
            temperature=0
        )

    # 2. Groq

    elif MODEL_PROVIDER == "groq":

        model_1 = ChatGroq(
            model="openai/gpt-oss-120b",
            temperature=0.1
        )

    # 3. Gemini

    elif MODEL_PROVIDER == "gemini":

        model_1 = ChatGoogleGenerativeAI(
            model="gemini-3.8-flash",
            temperature=0.1
        )

    # 4. Cohere

    elif MODEL_PROVIDER == "cohere":

        model_1 = ChatCohere(
            model="command-a-plus-05-2026",
            temperature=0.1
        )

    # 5. NVIDIA

    elif MODEL_PROVIDER == "nvidia":

        model_1 = ChatNVIDIA(
            model="nvidia/nemotron-3.5-lightning-30b-a3b",
            temperature=0.1
        )

    # 6. OpenRouter

    elif MODEL_PROVIDER == "openrouter":

        model_1 = ChatOpenAI(
            model="liquid/lfm-3-1.7b:free",
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("Open_router_api_key"),
            temperature=0.1
        )

    # 7. Recursive Flint through OpenRouter

    elif MODEL_PROVIDER == "recursive":

        model_1 = ChatOpenAI(
            model="recursive/flint-v1.0:free",
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("Open_router_api_key"),
            temperature=0.7,
            max_retries=0
        )

    # 8. GLM through Official Z.ai API

    elif MODEL_PROVIDER == "glm":

        model_1 = ChatOpenAI(
            model="GLM-4.5-flash",
            base_url="https://api.z.ai/api/paas/v4",
            api_key=os.getenv("ZAI_API_KEY"),
            temperature=0.7
        )

    else:

        raise ValueError(
            "Invalid Provider! Choose: ollama, groq, gemini, "
            "cohere, nvidia, openrouter, recursive, glm"
        )

    return model_1


# ==========================================
# Step 3: Creating Main RAG Chain
# ==========================================

def create_main_chain(MODEL_PROVIDER, mmr_retriever):

    # Initialize Selected LLM

    model_1 = create_llm(MODEL_PROVIDER)

    # Create Augmentation Components

    parallel_chain, rag_prompt = create_augmentation_chain(
        mmr_retriever
    )

    # Initialize Output Parser

    parser = StrOutputParser()

    # Connect Complete RAG Pipeline

    main_chain = RunnableSequence(
        parallel_chain,
        rag_prompt,
        model_1,
        parser
    )

    return main_chain


# ==========================================
# Step 4: Standalone Execution
# ==========================================

if __name__ == "__main__":

    try:

        # Load FAISS Vector Store

        vector_store = load_vector_store()

        # Create MMR Retriever

        mmr_retriever = create_mmr_retriever(
            vector_store
        )

        # Select LLM Provider

        MODEL_PROVIDER = input(
            "\nEnter LLM Provider "
            "(ollama, groq, gemini, cohere, nvidia, "
            "openrouter, recursive, glm): "
        ).strip().lower()

        # Create Main RAG Chain

        main_chain = create_main_chain(
            MODEL_PROVIDER,
            mmr_retriever
        )

        # User Query

        query = input("\nEnter the query: ").strip()

        # Generate Response

        response = main_chain.invoke(query)

        print("\n" + "=" * 50)
        print("FINAL CHATBOT RESPONSE")
        print("=" * 50)

        print(response)

    except Exception as e:

        print(f"\nGeneration Error: {e}")

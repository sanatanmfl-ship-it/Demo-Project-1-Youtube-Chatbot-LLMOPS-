
# ==========================================
# STAGE 1: INDEXING
# ==========================================

# Step 1: Importing Required Libraries

from langchain_ollama import OllamaEmbeddings
from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.document_loaders import YoutubeLoader
from langchain_community.vectorstores import FAISS


# ==========================================
# Step 2: Creating Indexing Function
# ==========================================
## https://www.youtube.com/watch?v=zqzk43bSdDI

def index_youtube_video(Youtube_Video_url):

    # ==========================================
    # Step 3: Load YouTube Transcript
    # ==========================================

    loader = YoutubeLoader.from_youtube_url(
        Youtube_Video_url,
        language=["en"]
    )

    documents = loader.load()

    if not documents:
        raise ValueError("No transcript found for this video.")

    print("=" * 50)
    print(f"The Length of Documents is: {len(documents)}")
    print("=" * 50)

    print(f"\nThe Page Content is:\n{documents[0].page_content}")
    print(f"\nThe Meta Data is:\n{documents[0].metadata}")


    # ==========================================
    # Step 4: Initialize Embedding Model
    # ==========================================

    embedding = OllamaEmbeddings(
        model="nomic-embed-text"
    )


    # ==========================================
    # Step 5: Creating SemanticChunker Object
    # ==========================================

    text_splitter = SemanticChunker(
        embeddings=embedding,
        breakpoint_threshold_type="standard_deviation",
        breakpoint_threshold_amount=3
    )

    chunks = text_splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No chunks generated from transcript.")

    print("=" * 50)
    print(f"The Length of Chunks is: {len(chunks)}")
    print("=" * 50)

    print(f"\nThe Page Content is:\n{chunks[0].page_content}")
    print(f"\nThe Meta Data is:\n{chunks[0].metadata}")


    # ==========================================
    # Step 6: Create FAISS Vector Store
    # ==========================================

    vector_store = FAISS.from_documents(
        embedding=embedding,
        documents=chunks
    )


    # ==========================================
    # Step 7: Save FAISS Vector Store
    # ==========================================

    Vector_store_index = "Vector_Store_embeddings"

    vector_store.save_local(Vector_store_index)

    print("\nIndexing Completed Successfully!")

    print(f"FAISS Vector Embeddings Created: {Vector_store_index}")


    # ==========================================
    # Step 8: Return Indexing Result
    # ==========================================

    return {
        "status": "success",
        "message": "Indexing Completed Successfully!",
        "vector_store_index": Vector_store_index,
        "total_documents": len(documents),
        "total_chunks": len(chunks)
    }


# ==========================================
# Step 9: Standalone Execution
# ==========================================

if __name__ == "__main__":

    Youtube_Video_url = input("\nEnter the URL: ").strip()

    try:

        result = index_youtube_video(Youtube_Video_url)

        print("\nFinal Indexing Result:")
        print(result)

    except Exception as e:

        print(f"\nIndexing Error: {e}")

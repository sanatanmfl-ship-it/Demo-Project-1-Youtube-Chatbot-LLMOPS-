
# ==========================================
# STAGE 2: RETRIEVAL
# ==========================================

# Step 1: Importing Required Libraries

from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS


# ==========================================
# Step 2: Creating Function to Load FAISS
# ==========================================

def load_vector_store():

    embedding = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    Vector_store_index = "Vector_Store_embeddings"

    vector_store = FAISS.load_local(
        Vector_store_index,
        embeddings=embedding,
        allow_dangerous_deserialization=True
    )

    print("Vector Store Loaded Successfully!")

    return vector_store


# ==========================================
# Step 3: Creating MMR Retriever Function
# ==========================================

def create_mmr_retriever(vector_store):

    mmr_retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 3,
            "fetch_k": 5,
            "lambda_mult": 0.5
        }
    )

    return mmr_retriever


# ==========================================
# Step 4: Standalone Execution
# ==========================================

if __name__ == "__main__":

    try:

        # Load FAISS Vector Store

        vector_store = load_vector_store()


        # User Query

        query = input("\nEnter the query: ").strip()


        # ==========================================
        # Step 5: Similarity Search
        # ==========================================

        result_1_similarity_score = vector_store.similarity_search_with_score(
            query,
            k=3
        )

        for i, (document, score) in enumerate(
            result_1_similarity_score
        ):

            print(f"\nDocument page is: {i+1}")

            print(f"\nDocument content:\n{document.page_content}")

            print(f"\nMetadata:\n{document.metadata}")

            print(f"\nDocument score:\n{score}")


        # ==========================================
        # Step 6: MMR Retriever
        # ==========================================

        mmr_retriever = create_mmr_retriever(vector_store)

        retrieved_docs = mmr_retriever.invoke(query)

        for i, document in enumerate(retrieved_docs):

            print(f"\nDocument page is: {i+1}")

            print("\nThe Page Contents are:")

            print(document.page_content)

            print("\nThe Metadata is:")

            print(document.metadata)


        print("\nRetrieval Completed Successfully!")

    except Exception as e:

        print(f"\nRetrieval Error: {e}")

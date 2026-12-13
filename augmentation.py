
# ==========================================
# STAGE 3: AUGMENTATION
# ==========================================

# Step 1: Importing Required Libraries

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    RunnableSequence,
    RunnableParallel,
    RunnableLambda,
    RunnablePassthrough
)

from retrieval import load_vector_store, create_mmr_retriever


# ==========================================
# Step 2: Creating a Function for Augmentation
# ==========================================

def format_docs(retrieved_docs):

    full_context = "\n".join(
        document.page_content for document in retrieved_docs
    )

    return full_context


# ==========================================
# Step 3: Creating Augmentation Chain
# ==========================================

def create_augmentation_chain(mmr_retriever):

    # Creating Context Chain

    context_chain = RunnableSequence(
        mmr_retriever,
        RunnableLambda(format_docs)
    )


    # ==========================================
    # Step 4: Creating Parallel Chain
    # ==========================================

    parallel_chain = RunnableParallel({
        "full_content": context_chain,
        "query": RunnablePassthrough()
    })


    # ==========================================
    # Step 5: Creating RAG Prompt
    # ==========================================

    rag_prompt = ChatPromptTemplate.from_template(
        template="""
        You are Youtube Video Chatbot excellent assistant,
        which analyzes Video Transcript and answers based on the
        context given below. If you dont get answers from the video,
        then say, I dont know the response, do not hallucinate.

        Context:
        {full_content}

        Query:
        {query}
        """
    )

    return parallel_chain, rag_prompt


# ==========================================
# Step 6: Standalone Execution
# ==========================================

if __name__ == "__main__":

    try:

        # Load FAISS Vector Store

        vector_store = load_vector_store()


        # Create MMR Retriever

        mmr_retriever = create_mmr_retriever(vector_store)


        # Create Augmentation Chain

        parallel_chain, rag_prompt = create_augmentation_chain(
            mmr_retriever
        )


        # User Query

        query = input("\nEnter the question: ").strip()


        # ==========================================
        # Step 7: Testing Parallel Chain
        # ==========================================

        parallel_chain_response = parallel_chain.invoke(query)

        print("=" * 50)
        print("The Parallel Chain Response")
        print("=" * 50)

        print(parallel_chain_response)


        # ==========================================
        # Step 8: Testing RAG Prompt
        # ==========================================

        prompt_value = rag_prompt.invoke(
            parallel_chain_response
        )

        print("=" * 50)
        print("The Augmented Response")
        print("=" * 50)

        print(prompt_value.to_string())


        print("\nAugmentation Completed Successfully!")

    except Exception as e:

        print(f"\nAugmentation Error: {e}")

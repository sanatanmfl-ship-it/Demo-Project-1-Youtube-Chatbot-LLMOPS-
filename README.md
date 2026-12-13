<<<<<<< HEAD
Note -
1. Make Indexing.py  , Execute it , then go to 2nd step i.e. Retrieval
2. Retrieval , Execute it , then go to 3rd step i.e. Augmentation
3. Augmentation , Execute it , then go it 4th step 
4. Generation , Execute it, then move to main.py
5. main.py (Import main_chain from Generation , thats it , it is a final step)

How we will implement it
Let's follow this order so that you understand every modification.
1. Step 1 – Modify indexing.py
   
   Create a function that accepts a YouTube URL and saves the FAISS vector database.
2. Step 2 – Modify retrieval.py
   
   Create a function that loads FAISS and returns the MMR retriever.
3. Step 3 – Modify augmentation.py
   
   Connect the retriever with your parallel chain and RAG prompt.
4. Step 4 – Modify generation.py
   
   Create the LLM initialization function and generation chain.
5. Step 5 – Build main.py
   
   Implement FastAPI, Pydantic request models, /index, and /chat.
6. Step 6 – Test using Swagger UI
   
   Run the application and test everything through the browser at /docs.
=======
YouTube RAG Chatbot using LangChain, FAISS, Ollama and FastAPI.
Visibility
>>>>>>> 4adf64510d2d657b6d697d808baa1f0b0211f1a5

from langchain_community.vectorstores import Chroma
import os

def create_or_load_vectorstore(chunks, embedding):
    if os.path.exists("db"):
        print("📂 Loading existing vector DB...")
        return Chroma(
            persist_directory="db",
            embedding_function=embedding
        )
    else:
        print("🆕 Creating new vector DB...")
        vectordb = Chroma.from_documents(
            documents=chunks,
            embedding=embedding,
            persist_directory="db"
        )
        return vectordb
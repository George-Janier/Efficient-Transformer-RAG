from src.loader import load_documents
from src.splitter import split_documents
from src.embeddings import get_embedding_model
from src.vectorstore import create_or_load_vectorstore
from src.retriever import get_retriever
from src.generator import generate_answer
import ollama
import os

# 🔹 Local LLM
def llm(prompt):
    response = ollama.chat(
        model="phi",
        messages=[{"role": "user", "content": prompt}]
    )

    print("\n🔍 FULL RESPONSE:\n", response)

    return response.get('message', {}).get('content', None)


# 🔹 Build pipeline (optimized)
def build_pipeline():
    embedding = get_embedding_model()

    if os.path.exists("db"):
        print("⚡ Loading existing DB (fast)...")
        vectordb = create_or_load_vectorstore(None, embedding)
    else:
        print("🔄 First time setup...")
        docs = load_documents()
        chunks = split_documents(docs)
        vectordb = create_or_load_vectorstore(chunks, embedding)

    return get_retriever(vectordb)


# 🔹 Run query (YOU WERE MISSING THIS)
def run_query(query, retriever):
    docs = retriever.get_relevant_documents(query)

    # 🔹 Remove duplicates
    unique_docs = []
    seen = set()

    for doc in docs:
        key = (doc.page_content, doc.metadata.get("source"))
        if key not in seen:
            unique_docs.append(doc)
            seen.add(key)

    docs = unique_docs

    # 🔹 Filter junk
    filtered_docs = []
    for doc in docs:
        text = doc.page_content.lower()
        if "table" not in text and "figure" not in text:
            filtered_docs.append(doc)

    docs = filtered_docs

    print("\n📄 Retrieved Documents:", len(docs))

    # 🚨 🔥 CRITICAL FIX
    if len(docs) == 0:
        return "I don't know"

    # 🔹 Only call LLM if context exists
    answer = generate_answer(query, docs, llm)

    return answer


# 🔹 Main loop
if __name__ == "__main__":
    retriever = build_pipeline()

    print("\n✅ RAG System Ready! Ask your questions.\n")

    while True:
        query = input("Ask (or type 'exit'): ")

        if query.lower() == "exit":
            print("👋 Exiting...")
            break

        result = run_query(query, retriever)
        print("\n🧠 Answer:\n", result)
        print("\n" + "="*60 + "\n")
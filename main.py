import warnings
warnings.filterwarnings("ignore")
from src.loader import load_documents
from src.splitter import split_documents
from src.embeddings import get_embedding_model
from src.vectorstore import create_or_load_vectorstore
from src.retriever import get_retriever
from src.generator import generate_answer
import ollama
import os
from src.bm25 import create_bm25
from src.reranker import rerank
# 🔹 Local LLM
def llm(prompt):
    response = ollama.chat(
        model="phi3",
        messages=[{"role": "user", "content": prompt}],
        options={
            "temperature": 0,      # no randomness
            "num_predict": 100     # short output
        }
    )

    return response.get('message', {}).get('content', "")


# 🔹 Build pipeline (optimized)
def build_pipeline():
    embedding = get_embedding_model()

    if os.path.exists("db"):
        print("⚡ Loading existing DB...")
        vectordb = create_or_load_vectorstore(None, embedding)
        chunks = []  # will load later if needed
    else:
        print("🔄 First time setup...")
        docs = load_documents()
        chunks = split_documents(docs)
        vectordb = create_or_load_vectorstore(chunks, embedding)

    retriever = get_retriever(vectordb)

    # 🔥 Add BM25
    if not chunks:
        docs = load_documents()
        chunks = split_documents(docs)

    bm25, tokenized_chunks = create_bm25(chunks)

    return retriever, bm25, chunks
def hybrid_search(query, retriever, bm25, chunks, k=5):
    # 🔹 Vector search
    vector_docs = retriever.invoke(query)

    # 🔹 BM25 search
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)

    # 🔥 ADD THIS HERE (IMPORTANT)
    if scores.size == 0 or max(scores) < 2:
        bm25_docs = []
    else:
        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:k]

        bm25_docs = [chunks[i] for i in top_indices]

    # 🔹 FILTER BM25 (extra safety)
    filtered_bm25 = []
    for doc in bm25_docs:
        if any(word in doc.page_content.lower() for word in tokenized_query):
            filtered_bm25.append(doc)

    # 🔹 Combine
    combined = vector_docs + filtered_bm25

    # 🔹 Deduplicate
    unique_docs = []
    seen = set()

    for doc in combined:
        key = (doc.page_content, doc.metadata.get("source"))
        if key not in seen:
            unique_docs.append(doc)
            seen.add(key)

    return unique_docs[:k]

# 🔹 Run query (YOU WERE MISSING THIS)
def run_query(query, retriever, bm25, chunks):
    docs = hybrid_search(query, retriever, bm25, chunks)
    docs, scores = rerank(query, docs, top_k=4)
    # 🔹 Filter junk only (dedup already done)
    # filtered_docs = []
    # for doc in docs:
    #     text = doc.page_content.lower()
    #     # if "table" not in text and "figure" not in text:
    #     filtered_docs.append(doc)

    # docs = filtered_docs

    print("\n📄 Retrieved Documents:", len(docs))

    # 🚨 Empty context guard
    if len(docs) == 0:
        return "I don't know"

    # 🔥 NEW: Relevance threshold
    # if len(scores) == 0 or max(scores) < 0.2:
    #     return "I don't know"
    answer = generate_answer(query, docs, llm)
    sources = [doc.metadata.get("source") for doc in docs]
    return f"{answer}\n\nSources: {set(sources)}"


# 🔹 Main loop
if __name__ == "__main__":
    retriever, bm25, chunks = build_pipeline()

    print("\n✅ Hybrid RAG System Ready!\n")

    while True:
        query = input("Ask (or type 'exit'): ")

        if query.lower() == "exit":
            print("👋 Exiting...")
            break

        result = run_query(query, retriever, bm25, chunks)

        print("\n🧠 Answer:\n", result)
        print("\n" + "="*60 + "\n")
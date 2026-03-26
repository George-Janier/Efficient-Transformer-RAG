from sentence_transformers import CrossEncoder

reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(query, docs, top_k=2):
    pairs = [(query, doc.page_content) for doc in docs]

    scores = reranker_model.predict(pairs)

    scored_docs = list(zip(docs, scores))
    scored_docs.sort(key=lambda x: x[1], reverse=True)

    top_docs = scored_docs[:top_k]

    return [doc for doc, _ in top_docs], [score for _, score in top_docs]
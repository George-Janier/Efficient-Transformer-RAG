def generate_answer(query, docs, llm):
    context = ""

    for i, doc in enumerate(docs):
        context += f"[{i+1}] {doc.page_content}\n\n"

    prompt = f"""
    You MUST answer ONLY using the provided context.

    Rules:
    - If answer is NOT clearly in context → say "I don't know"
    - Do NOT use outside knowledge
    - Do NOT guess
    - Keep answer short and accurate

    Context:
    {context}

    Question: {query}
    """

    return llm(prompt)
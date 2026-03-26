def generate_answer(query, docs, llm):
    if not docs:
        return "I don't know"

    context = ""

    for i, doc in enumerate(docs):
        context += f"[{i+1}] {doc.page_content}\n\n"

    prompt = f"""
    Answer the question using ONLY the context below.

    STRICT RULES:
    - If context only mentions the topic but does NOT explain it → say "I don't know"
    - Do NOT use outside knowledge
    - Do NOT guess
    - Answer in 2-3 lines only
    - DO NOT generate new questions
    - DO NOT continue conversation
    - DO NOT add extra text
    - If not found → say "I don't know"

    Context:
    {context}

    Question: {query}

    Final Answer:
    """

    response = llm(prompt)

    # 🔥 HARD TRIM (VERY IMPORTANT)
    response = response.split("Question:")[0]
    response = response.split("```")[0]

    return response.strip()
from langchain.text_splitter import RecursiveCharacterTextSplitter

def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " "]
    )

    chunks = splitter.split_documents(documents)

    enriched_chunks = []

    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")

        # 🔥 ADD CONTEXT (MOST IMPORTANT FIX)
        chunk.page_content = f"""
        This content is from a research paper.

        Source: {source}

        {chunk.page_content}
        """

        enriched_chunks.append(chunk)

    return enriched_chunks
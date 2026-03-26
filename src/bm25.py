from rank_bm25 import BM25Okapi
import re
def tokenize(text):
    return re.findall(r"\w+", text.lower())
def create_bm25(chunks):
    tokenized_chunks = [tokenize(chunk.page_content) for chunk in chunks]
    bm25 = BM25Okapi(tokenized_chunks)
    return bm25, tokenized_chunks
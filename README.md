# Efficient Transformer RAG System
Production-grade Retrieval-Augmented Generation (RAG) system for efficient Transformer research papers with local LLM, hallucination control, and persistent vector search.

## Features
- Hybrid retrieval (BM25 + vector search)
- Cross-encoder reranking
- Local LLM integration (Ollama)
- Hallucination control
- Source attribution
- Evaluation pipeline with semantic similarity
- CI-based automatic evaluation

## Architecture
- Document ingestion → chunking → embeddings → vector DB
- Hybrid retrieval + reranking
- Answer generation with context grounding
- Evaluation using semantic similarity and keyword matching

## Tech Stack
- LangChain
- ChromaDB
- Sentence Transformers
- Ollama (local LLM)
- GitHub Actions (CI)

## Evaluation
- Semantic similarity scoring
- Keyword matching
- Accuracy-based validation
- CI fails if performance drops

## How to Run
```bash
python main.py

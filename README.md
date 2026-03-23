Phase 1: Production RAG with local LLM and hallucination control

## Phase 1 Implementation

This PR introduces a production-style Retrieval-Augmented Generation (RAG) system.

### Features:
- Vector-based retrieval using ChromaDB
- Pretrained embeddings (MiniLM)
- Local LLM inference using Ollama (phi)
- Persistent vector storage
- Context filtering and deduplication
- Hallucination control ("I don't know" fallback)

### Dataset:
Research papers on efficient Transformer architectures:
- Performer
- Linformer
- BigBird

### Outcome:
A grounded QA system that answers only from retrieved context.

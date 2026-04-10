# RAG-test1

A minimal, dependency-free Python implementation of a **Retrieval-Augmented Generation (RAG)** pipeline, built for learning and testing.

---

## Overview

RAG is a technique that grounds language-model responses in a custom knowledge base by:

1. **Ingesting** documents into a store.
2. **Retrieving** the most relevant documents for a query (using TF-IDF scoring).
3. **Generating** an answer that is conditioned on the retrieved context.

This repository provides a clean, testable implementation of each stage.

```
rag/
├── document_store.py   # In-memory document storage
├── retriever.py        # TF-IDF keyword retriever
└── pipeline.py         # End-to-end RAG pipeline

tests/
├── test_document_store.py
├── test_retriever.py
└── test_pipeline.py
```

---

## Quick start

```python
from rag import RAGPipeline

pipeline = RAGPipeline(top_k=3)

# 1. Ingest documents
pipeline.add_documents([
    "Python is a high-level programming language.",
    "RAG combines retrieval with language model generation.",
    "Machine learning models require large amounts of training data.",
])

# 2. Query the pipeline
result = pipeline.query("What is RAG?")
print(result["answer"])
```

---

## Running the tests

No extra dependencies are required beyond `pytest`:

```bash
pip install pytest
python -m pytest tests/ -v
```

All 55 tests should pass in under a second.

---

## Testing ideas covered

| Area | What is tested |
|---|---|
| `DocumentStore` | Add, get, delete, clear; metadata; duplicate IDs; error cases |
| `Retriever` | TF-IDF scoring; top-k; sorted results; empty/stopword queries; dirty-index rebuild |
| `RAGPipeline` | End-to-end query; custom generator; metadata propagation; incremental ingestion |

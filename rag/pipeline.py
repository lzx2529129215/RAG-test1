"""
End-to-end RAG pipeline.

The pipeline wires together a :class:`~rag.document_store.DocumentStore`,
a :class:`~rag.retriever.Retriever`, and an *answer generator* callable.
A simple built-in generator is provided for testing; replace it with a call
to your preferred LLM API in production.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

from .document_store import Document, DocumentStore
from .retriever import Retriever


# ---------------------------------------------------------------------------
# Built-in generator (for testing / demonstration)
# ---------------------------------------------------------------------------


def _default_generator(query: str, context_docs: List[Document]) -> str:
    """Assemble a deterministic answer from retrieved context (no LLM needed).

    This generator is intentionally simple so that the pipeline can be tested
    without any network calls or model downloads.
    """
    if not context_docs:
        return "I could not find relevant information to answer your question."

    snippets = "\n".join(
        f"[{i + 1}] {doc.content}" for i, doc in enumerate(context_docs)
    )
    return (
        f"Based on the retrieved context, here is what I found:\n\n"
        f"{snippets}\n\n"
        f"(Query: {query!r})"
    )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class RAGPipeline:
    """Orchestrates document ingestion, retrieval, and answer generation.

    Parameters
    ----------
    document_store:
        Optional pre-built store.  A new empty store is created when omitted.
    top_k:
        Number of documents passed to the generator.
    generator:
        Callable ``(query, context_docs) -> answer_str``.  Defaults to the
        built-in test generator.
    """

    def __init__(
        self,
        document_store: Optional[DocumentStore] = None,
        top_k: int = 3,
        generator: Optional[Callable[[str, List[Document]], str]] = None,
    ) -> None:
        self.store = document_store if document_store is not None else DocumentStore()
        self.retriever = Retriever(self.store, top_k=top_k)
        self.generator = generator or _default_generator

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def add_documents(self, texts: List[str], metadatas: Optional[List[Dict[str, str]]] = None) -> List[str]:
        """Ingest plain-text documents and rebuild the retrieval index.

        Returns the list of document IDs that were assigned.
        """
        ids = self.store.add_texts(texts, metadatas=metadatas)
        self.retriever.mark_dirty()
        return ids

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def query(self, question: str, top_k: Optional[int] = None) -> Dict:
        """Run the full RAG pipeline for *question*.

        Returns
        -------
        dict with keys:
            - ``question``: the original question
            - ``context``: list of (document, score) tuples
            - ``answer``: the generated answer string
        """
        if not question or not question.strip():
            raise ValueError("question must be a non-empty string")

        context: List[Tuple[Document, float]] = self.retriever.retrieve(question, top_k=top_k)
        context_docs = [doc for doc, _ in context]
        answer = self.generator(question, context_docs)

        return {
            "question": question,
            "context": context,
            "answer": answer,
        }

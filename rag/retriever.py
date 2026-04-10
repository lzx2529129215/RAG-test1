"""
Keyword-based retriever using TF-IDF scoring (no external dependencies).

The retriever builds an inverted index over the document store and scores
documents for a given query using the classic TF-IDF weighting scheme.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import List, Tuple

from .document_store import Document, DocumentStore

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_STOPWORDS = {
    "a", "an", "the", "is", "it", "in", "on", "at", "to", "and", "or",
    "of", "for", "with", "that", "this", "are", "was", "be", "by", "as",
    "from", "not", "but", "have", "has", "had", "do", "does", "did",
}


def _tokenize(text: str) -> List[str]:
    """Lowercase, strip punctuation, and remove common stopwords."""
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [t for t in tokens if t not in _STOPWORDS]


def _tf(term_counts: Counter, term: str) -> float:
    """Term frequency: proportion of *term* within the document."""
    total = sum(term_counts.values())
    if total == 0:
        return 0.0
    return term_counts[term] / total


def _idf(num_docs: int, doc_freq: int) -> float:
    """Smoothed inverse document frequency."""
    return math.log((1 + num_docs) / (1 + doc_freq)) + 1.0


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------


class Retriever:
    """Retrieves the top-*k* most relevant documents for a query.

    The index is built lazily on the first call to :meth:`retrieve` and
    can be rebuilt explicitly via :meth:`build_index`.

    Parameters
    ----------
    document_store:
        The :class:`~rag.document_store.DocumentStore` to index.
    top_k:
        Default number of documents to return per query.
    """

    def __init__(self, document_store: DocumentStore, top_k: int = 3) -> None:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        self._store = document_store
        self.top_k = top_k
        self._index_dirty = True
        self._doc_term_counts: dict = {}
        self._doc_freq: Counter = Counter()
        self._num_docs: int = 0

    # ------------------------------------------------------------------
    # Index management
    # ------------------------------------------------------------------

    def build_index(self) -> None:
        """(Re-)build the TF-IDF inverted index from the document store."""
        docs = self._store.all()
        self._num_docs = len(docs)
        self._doc_term_counts = {}
        self._doc_freq = Counter()

        for doc in docs:
            tokens = _tokenize(doc.content)
            counts = Counter(tokens)
            self._doc_term_counts[doc.doc_id] = counts
            for term in counts:
                self._doc_freq[term] += 1

        self._index_dirty = False

    def _ensure_index(self) -> None:
        if self._index_dirty:
            self.build_index()

    def mark_dirty(self) -> None:
        """Signal that the index must be rebuilt before the next retrieval."""
        self._index_dirty = True

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(self, query: str, top_k: int | None = None) -> List[Tuple[Document, float]]:
        """Return the top documents most relevant to *query*.

        Parameters
        ----------
        query:
            The user's natural-language query string.
        top_k:
            Override the instance-level ``top_k`` for this call.

        Returns
        -------
        List[Tuple[Document, float]]
            Pairs of ``(document, score)`` sorted by descending relevance.
        """
        if not query or not query.strip():
            return []

        k = top_k if top_k is not None else self.top_k
        self._ensure_index()

        if self._num_docs == 0:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scores: dict[str, float] = {}
        for doc_id, term_counts in self._doc_term_counts.items():
            score = 0.0
            for term in query_tokens:
                if term in term_counts:
                    tf = _tf(term_counts, term)
                    idf = _idf(self._num_docs, self._doc_freq[term])
                    score += tf * idf
            if score > 0:
                scores[doc_id] = score

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
        results: List[Tuple[Document, float]] = []
        for doc_id, score in ranked:
            doc = self._store.get(doc_id)
            if doc is not None:
                results.append((doc, score))
        return results

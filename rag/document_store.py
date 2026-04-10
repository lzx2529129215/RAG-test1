"""
Document store for a RAG pipeline.

Provides an in-memory store for ingesting, retrieving, and managing documents.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Document:
    """A single document with text content and optional metadata."""

    content: str
    metadata: Dict[str, str] = field(default_factory=dict)
    doc_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def __post_init__(self) -> None:
        if not isinstance(self.content, str):
            raise TypeError("content must be a string")
        if not self.content.strip():
            raise ValueError("content must not be empty")


class DocumentStore:
    """In-memory store that holds :class:`Document` objects."""

    def __init__(self) -> None:
        self._store: Dict[str, Document] = {}

    # ------------------------------------------------------------------
    # Mutating operations
    # ------------------------------------------------------------------

    def add(self, document: Document) -> str:
        """Add a document to the store and return its ID."""
        if not isinstance(document, Document):
            raise TypeError("Expected a Document instance")
        self._store[document.doc_id] = document
        return document.doc_id

    def add_texts(self, texts: List[str], metadatas: Optional[List[Dict[str, str]]] = None) -> List[str]:
        """Convenience wrapper: create :class:`Document` objects from plain text.

        Parameters
        ----------
        texts:
            List of raw text strings.
        metadatas:
            Optional list of metadata dicts, aligned with *texts*.

        Returns
        -------
        List[str]
            The IDs assigned to the newly created documents.
        """
        if metadatas is not None and len(metadatas) != len(texts):
            raise ValueError("metadatas must have the same length as texts")

        ids: List[str] = []
        for i, text in enumerate(texts):
            meta = metadatas[i] if metadatas else {}
            doc = Document(content=text, metadata=meta)
            ids.append(self.add(doc))
        return ids

    def delete(self, doc_id: str) -> bool:
        """Remove a document by ID. Returns *True* if it existed."""
        if doc_id in self._store:
            del self._store[doc_id]
            return True
        return False

    def clear(self) -> None:
        """Remove all documents."""
        self._store.clear()

    # ------------------------------------------------------------------
    # Query operations
    # ------------------------------------------------------------------

    def get(self, doc_id: str) -> Optional[Document]:
        """Return a document by ID, or *None* if not found."""
        return self._store.get(doc_id)

    def all(self) -> List[Document]:
        """Return all stored documents."""
        return list(self._store.values())

    def __len__(self) -> int:
        return len(self._store)

    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self._store

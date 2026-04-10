"""Tests for the document store module."""

import pytest

from rag.document_store import Document, DocumentStore


class TestDocument:
    def test_create_basic(self):
        doc = Document(content="Hello world")
        assert doc.content == "Hello world"
        assert doc.doc_id  # non-empty UUID string
        assert doc.metadata == {}

    def test_create_with_metadata(self):
        doc = Document(content="test", metadata={"source": "wiki"})
        assert doc.metadata["source"] == "wiki"

    def test_create_with_explicit_id(self):
        doc = Document(content="test", doc_id="my-id")
        assert doc.doc_id == "my-id"

    def test_unique_ids(self):
        d1 = Document(content="first")
        d2 = Document(content="second")
        assert d1.doc_id != d2.doc_id

    def test_empty_content_raises(self):
        with pytest.raises(ValueError):
            Document(content="   ")

    def test_non_string_content_raises(self):
        with pytest.raises(TypeError):
            Document(content=123)  # type: ignore[arg-type]


class TestDocumentStore:
    def setup_method(self):
        self.store = DocumentStore()

    # ------------------------------------------------------------------
    # add / len / contains
    # ------------------------------------------------------------------

    def test_add_returns_id(self):
        doc = Document(content="test document")
        returned_id = self.store.add(doc)
        assert returned_id == doc.doc_id

    def test_len_after_add(self):
        assert len(self.store) == 0
        self.store.add(Document(content="one"))
        assert len(self.store) == 1
        self.store.add(Document(content="two"))
        assert len(self.store) == 2

    def test_contains_after_add(self):
        doc = Document(content="check me")
        self.store.add(doc)
        assert doc.doc_id in self.store

    def test_contains_missing_id(self):
        assert "nonexistent" not in self.store

    def test_add_non_document_raises(self):
        with pytest.raises(TypeError):
            self.store.add("not a document")  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # get
    # ------------------------------------------------------------------

    def test_get_existing(self):
        doc = Document(content="retrievable")
        self.store.add(doc)
        retrieved = self.store.get(doc.doc_id)
        assert retrieved is doc

    def test_get_missing_returns_none(self):
        assert self.store.get("nope") is None

    # ------------------------------------------------------------------
    # add_texts
    # ------------------------------------------------------------------

    def test_add_texts_basic(self):
        ids = self.store.add_texts(["first", "second", "third"])
        assert len(ids) == 3
        assert len(self.store) == 3

    def test_add_texts_with_metadata(self):
        ids = self.store.add_texts(["hello"], metadatas=[{"src": "test"}])
        doc = self.store.get(ids[0])
        assert doc is not None
        assert doc.metadata["src"] == "test"

    def test_add_texts_metadata_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            self.store.add_texts(["a", "b"], metadatas=[{"x": "1"}])

    # ------------------------------------------------------------------
    # delete / clear / all
    # ------------------------------------------------------------------

    def test_delete_existing(self):
        doc = Document(content="to delete")
        self.store.add(doc)
        result = self.store.delete(doc.doc_id)
        assert result is True
        assert doc.doc_id not in self.store
        assert len(self.store) == 0

    def test_delete_missing(self):
        result = self.store.delete("ghost")
        assert result is False

    def test_clear(self):
        self.store.add_texts(["a", "b", "c"])
        self.store.clear()
        assert len(self.store) == 0

    def test_all_returns_all_docs(self):
        self.store.add_texts(["x", "y"])
        all_docs = self.store.all()
        assert len(all_docs) == 2
        assert all(isinstance(d, Document) for d in all_docs)

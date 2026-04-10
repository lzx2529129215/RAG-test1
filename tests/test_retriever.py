"""Tests for the keyword-based retriever."""

import pytest

from rag.document_store import Document, DocumentStore
from rag.retriever import Retriever, _tokenize


class TestTokenize:
    def test_lowercases(self):
        assert _tokenize("Hello World") == ["hello", "world"]

    def test_removes_stopwords(self):
        tokens = _tokenize("the cat is on the mat")
        assert "the" not in tokens
        assert "is" not in tokens
        assert "cat" in tokens
        assert "mat" in tokens

    def test_strips_punctuation(self):
        tokens = _tokenize("hello, world!")
        assert tokens == ["hello", "world"]

    def test_empty_string(self):
        assert _tokenize("") == []

    def test_only_stopwords(self):
        assert _tokenize("the is a an") == []


class TestRetriever:
    def setup_method(self):
        self.store = DocumentStore()
        self.store.add_texts([
            "Python is a popular programming language for data science.",
            "Machine learning models require large amounts of training data.",
            "RAG combines retrieval with language model generation.",
            "Deep learning uses neural networks with many layers.",
            "Natural language processing helps computers understand text.",
        ])
        self.retriever = Retriever(self.store, top_k=3)

    # ------------------------------------------------------------------
    # Basic retrieval
    # ------------------------------------------------------------------

    def test_returns_results(self):
        results = self.retriever.retrieve("Python programming")
        assert len(results) > 0

    def test_returns_tuples_of_doc_and_score(self):
        results = self.retriever.retrieve("machine learning")
        for doc, score in results:
            assert isinstance(doc, Document)
            assert isinstance(score, float)
            assert score > 0

    def test_respects_top_k(self):
        results = self.retriever.retrieve("data science models", top_k=2)
        assert len(results) <= 2

    def test_results_sorted_descending(self):
        results = self.retriever.retrieve("language models neural")
        scores = [s for _, s in results]
        assert scores == sorted(scores, reverse=True)

    def test_most_relevant_document_first(self):
        results = self.retriever.retrieve("RAG retrieval language generation")
        top_doc, _ = results[0]
        assert "RAG" in top_doc.content

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------

    def test_empty_query_returns_empty(self):
        assert self.retriever.retrieve("") == []

    def test_whitespace_query_returns_empty(self):
        assert self.retriever.retrieve("   ") == []

    def test_stopwords_only_query_returns_empty(self):
        assert self.retriever.retrieve("the is a") == []

    def test_no_matching_docs_returns_empty(self):
        results = self.retriever.retrieve("xyzzy foobar quux")
        assert results == []

    def test_empty_store_returns_empty(self):
        empty_store = DocumentStore()
        retriever = Retriever(empty_store)
        assert retriever.retrieve("any query") == []

    def test_invalid_top_k_raises(self):
        with pytest.raises(ValueError):
            Retriever(self.store, top_k=0)

    # ------------------------------------------------------------------
    # Index management
    # ------------------------------------------------------------------

    def test_index_rebuilt_after_adding_documents(self):
        new_store = DocumentStore()
        new_store.add_texts(["basketball sport teams"])
        retriever = Retriever(new_store, top_k=1)

        # Query before adding new doc
        results_before = retriever.retrieve("soccer football sport")

        # Add a more-relevant document
        new_store.add_texts(["soccer football sport championship"])
        retriever.mark_dirty()
        results_after = retriever.retrieve("soccer football sport")

        assert len(results_after) >= len(results_before)
        top_doc, _ = results_after[0]
        assert "soccer" in top_doc.content

    def test_top_k_override_per_call(self):
        results = self.retriever.retrieve("data language learning", top_k=1)
        assert len(results) == 1

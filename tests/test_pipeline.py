"""End-to-end tests for the RAG pipeline."""

import pytest

from rag.document_store import Document, DocumentStore
from rag.pipeline import RAGPipeline, _default_generator


class TestDefaultGenerator:
    def test_returns_string(self):
        docs = [Document(content="Paris is the capital of France.")]
        result = _default_generator("What is the capital of France?", docs)
        assert isinstance(result, str)
        assert "Paris" in result

    def test_no_docs_fallback_message(self):
        result = _default_generator("some question", [])
        assert "could not find" in result.lower()

    def test_includes_query_in_output(self):
        docs = [Document(content="The sky is blue.")]
        result = _default_generator("sky color", docs)
        assert "sky color" in result

    def test_lists_all_docs(self):
        docs = [
            Document(content="First fact."),
            Document(content="Second fact."),
        ]
        result = _default_generator("facts", docs)
        assert "First fact." in result
        assert "Second fact." in result


class TestRAGPipeline:
    CORPUS = [
        "Python is a high-level, general-purpose programming language.",
        "Machine learning is a subset of artificial intelligence.",
        "Retrieval-Augmented Generation combines search with LLMs.",
        "Neural networks are inspired by the human brain.",
        "Data preprocessing is an important step in machine learning pipelines.",
    ]

    def setup_method(self):
        self.pipeline = RAGPipeline(top_k=3)
        self.pipeline.add_documents(self.CORPUS)

    # ------------------------------------------------------------------
    # Basic functionality
    # ------------------------------------------------------------------

    def test_query_returns_dict_with_required_keys(self):
        result = self.pipeline.query("What is Python?")
        assert "question" in result
        assert "context" in result
        assert "answer" in result

    def test_question_preserved_in_result(self):
        q = "What is machine learning?"
        result = self.pipeline.query(q)
        assert result["question"] == q

    def test_context_contains_relevant_document(self):
        result = self.pipeline.query("RAG retrieval generation language")
        context_texts = [doc.content for doc, _ in result["context"]]
        assert any("Retrieval-Augmented Generation" in t for t in context_texts)

    def test_answer_is_non_empty_string(self):
        result = self.pipeline.query("machine learning AI")
        assert isinstance(result["answer"], str)
        assert len(result["answer"]) > 0

    def test_top_k_override(self):
        result = self.pipeline.query("data machine learning networks", top_k=2)
        assert len(result["context"]) <= 2

    # ------------------------------------------------------------------
    # Empty / edge-case queries
    # ------------------------------------------------------------------

    def test_empty_query_raises(self):
        with pytest.raises(ValueError):
            self.pipeline.query("")

    def test_whitespace_query_raises(self):
        with pytest.raises(ValueError):
            self.pipeline.query("   ")

    def test_query_with_no_matching_docs(self):
        result = self.pipeline.query("xyzzy foobar nonexistent term")
        assert result["context"] == []
        assert "could not find" in result["answer"].lower()

    # ------------------------------------------------------------------
    # Custom generator
    # ------------------------------------------------------------------

    def test_custom_generator_is_called(self):
        called_with = {}

        def custom_gen(query, docs):
            called_with["query"] = query
            called_with["docs"] = docs
            return "custom answer"

        pipeline = RAGPipeline(generator=custom_gen)
        pipeline.add_documents(["Some document about cats."])
        result = pipeline.query("cats")

        assert result["answer"] == "custom answer"
        assert called_with["query"] == "cats"
        assert isinstance(called_with["docs"], list)

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def test_add_documents_returns_ids(self):
        pipeline = RAGPipeline()
        ids = pipeline.add_documents(["doc one", "doc two"])
        assert len(ids) == 2

    def test_add_documents_with_metadata(self):
        pipeline = RAGPipeline()
        ids = pipeline.add_documents(
            ["document with metadata"],
            metadatas=[{"source": "test-suite"}],
        )
        doc = pipeline.store.get(ids[0])
        assert doc is not None
        assert doc.metadata["source"] == "test-suite"

    def test_new_documents_are_retrievable(self):
        self.pipeline.add_documents(["Quantum computing uses qubits."])
        result = self.pipeline.query("quantum qubits computing")
        context_texts = [doc.content for doc, _ in result["context"]]
        assert any("Quantum" in t for t in context_texts)

    def test_pipeline_with_prebuilt_store(self):
        store = DocumentStore()
        store.add_texts(["Custom store document about rockets."])
        pipeline = RAGPipeline(document_store=store)
        result = pipeline.query("rockets")
        assert any("rockets" in doc.content for doc, _ in result["context"])

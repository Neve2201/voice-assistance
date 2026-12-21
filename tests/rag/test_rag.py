"""Tests for knowledge base loading and FAISS RAG retrieval."""

from app.rag.document_loader import load_knowledge_base
from app.rag.retriever import KnowledgeRetriever


def test_load_knowledge_base():
    chunks = load_knowledge_base()
    assert len(chunks) >= 8
    ids = [c.doc_id for c in chunks]
    assert len(ids) == len(set(ids))


def test_retriever_english_and_hindi():
    retriever = KnowledgeRetriever()
    retriever.build_index()

    en_results = retriever.retrieve("What is your 30 day return policy?")
    assert len(en_results) > 0
    assert en_results[0].category == "return_policy"

    hi_results = retriever.retrieve("रिफंड कितने दिनों में मिलता है?")
    assert len(hi_results) > 0


def test_retriever_empty_query():
    retriever = KnowledgeRetriever()
    assert retriever.retrieve("") == []

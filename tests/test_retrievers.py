import os
from src.features.rag.retrievers.faiss_retriever import FaissRetriever
from src.features.rag.retrievers.chroma_retriever import ChromaRetriever
from src.features.rag.retrievers.bm25_retriever import BM25Retriever
from src.features.rag.retrievers.page_tree_retriever import PageTreeRetriever
from src.features.rag.retrievers.knowledge_tree_retriever import KnowledgeTreeRetriever
def test_faiss_retriever():
    retriever = FaissRetriever(index_path="data/processed/faiss_index")
    assert retriever is not None
    if os.path.exists("data/processed/faiss_index/index.faiss"):
        res = retriever.retrieve("test query", top_k=1)
        assert isinstance(res, list)

def test_chroma_retriever():
    retriever = ChromaRetriever()
    assert retriever is not None
    if os.path.exists("data/processed/chroma_db"):
        res = retriever.retrieve("test query", top_k=1)
        assert isinstance(res, list)

def test_bm25_retriever():
    retriever = BM25Retriever()
    assert retriever is not None
    if os.path.exists("data/processed/bm25_index"):
        res = retriever.retrieve("test query", top_k=1)
        assert isinstance(res, list)

def test_page_tree_retriever():
    retriever = PageTreeRetriever()
    assert retriever is not None
    if os.path.exists("data/processed/tree_index"):
        res = retriever.retrieve("test query", top_k=1)
        assert isinstance(res, list)

def test_knowledge_tree_retriever():
    retriever = KnowledgeTreeRetriever()
    assert retriever is not None
    if os.path.exists("data/processed/knowledge_tree"):
        res = retriever.retrieve("test query", top_k=1)
        assert isinstance(res, list)

from src.features.rag.pipeline import RAGPipeline
from src.infrastructure.llm_client import LLMGenerator

class PipelineFactory:
    @staticmethod
    def create(strategy: str) -> RAGPipeline:
        generator = LLMGenerator()
        if strategy == "bm25":
            from src.features.rag.retrievers.bm25_retriever import BM25Retriever
            return RAGPipeline(BM25Retriever(), generator)
        elif strategy == "chroma":
            from src.features.rag.retrievers.chroma_retriever import ChromaRetriever
            return RAGPipeline(ChromaRetriever(), generator)
        elif strategy == "faiss":
            from src.features.rag.retrievers.faiss_retriever import FaissRetriever
            return RAGPipeline(FaissRetriever(), generator)
        elif strategy == "knowledge_tree":
            from src.features.rag.retrievers.knowledge_tree_retriever import KnowledgeTreeRetriever
            return RAGPipeline(KnowledgeTreeRetriever(), generator)
        elif strategy == "page_tree":
            from src.features.rag.retrievers.page_tree_retriever import PageTreeRetriever
            return RAGPipeline(PageTreeRetriever(), generator)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

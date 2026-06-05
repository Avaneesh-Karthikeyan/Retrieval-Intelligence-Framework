import chromadb
import yaml
import os
from typing import List, Dict, Any
from src.features.rag.retrievers.base_retriever import BaseRetriever
from src.infrastructure.embeddings import EmbeddingModel
from src.core.logger import get_logger

logger = get_logger(__name__)

class ChromaRetriever(BaseRetriever):
    def __init__(self, config_path: str = "configs/benchmark_config.yaml"):
        self.embedding_model = EmbeddingModel()
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f).get("chroma", {})
            
        self.persist_directory = self.config.get("persist_directory", "data/processed/chroma_db")
        self.top_k = self.config.get("top_k", 3)
        self.collection_name = "rag_collection"
        
        os.makedirs(self.persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(name=self.collection_name)
        
    def add_documents(self, chunks: List[Dict[str, Any]]):
        if not chunks:
            return
            
        texts = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        ids = [c["metadata"]["chunk_id"] for c in chunks]
        
        embeddings = self.embedding_model.get_embeddings(texts)
        
        self.collection.add(
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )
        logger.info(f"Added {len(chunks)} chunks to ChromaDB at {self.persist_directory}")
        
    def retrieve(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        k = top_k or self.top_k
        query_emb = self.embedding_model.get_embeddings([query])
        
        results = self.collection.query(
            query_embeddings=query_emb,
            n_results=k
        )
        
        retrieved = []
        if results and results['documents']:
            docs = results['documents'][0]
            metas = results['metadatas'][0]
            dists = results['distances'][0] if 'distances' in results and results['distances'] else [0]*len(docs)
            for d, m, dist in zip(docs, metas, dists):
                retrieved.append({
                    "text": d,
                    "metadata": m,
                    "score": dist
                })
                
        return retrieved

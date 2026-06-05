import os
import yaml
import faiss
import numpy as np
import pickle
from typing import List, Dict, Any
from src.features.rag.retrievers.base_retriever import BaseRetriever
from src.infrastructure.embeddings import EmbeddingModel
from src.core.logger import get_logger

logger = get_logger(__name__)

class FaissRetriever(BaseRetriever):
    def __init__(self, config_path: str = "configs/benchmark_config.yaml", index_path: str = None):
        self.embedding_model = EmbeddingModel()
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f).get("faiss", {})
            
        self.index_path = index_path or self.config.get("index_path", "data/processed/faiss_index")
        self.top_k = self.config.get("top_k", 3)
        self.index = None
        self.doc_store = []
        
    def add_documents(self, chunks: List[Dict[str, Any]]):
        """Builds and saves the FAISS index."""
        if not chunks:
            return
            
        texts = [c["text"] for c in chunks]
        embeddings = self.embedding_model.get_embeddings(texts)
        embeddings_np = np.array(embeddings).astype("float32")
        
        dim = embeddings_np.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings_np)
        
        self.doc_store.extend(chunks)
        
        os.makedirs(self.index_path, exist_ok=True)
        faiss.write_index(self.index, os.path.join(self.index_path, "index.faiss"))
        with open(os.path.join(self.index_path, "doc_store.pkl"), "wb") as f:
            pickle.dump(self.doc_store, f)
            
        logger.info(f"Saved FAISS index with {len(self.doc_store)} chunks to {self.index_path}")
        
    def load_index(self):
        index_file = os.path.join(self.index_path, "index.faiss")
        store_file = os.path.join(self.index_path, "doc_store.pkl")
        if os.path.exists(index_file) and os.path.exists(store_file):
            self.index = faiss.read_index(index_file)
            with open(store_file, "rb") as f:
                self.doc_store = pickle.load(f)
            logger.info(f"Loaded FAISS index from {self.index_path}")
        else:
            logger.warning("FAISS index files not found.")

    def retrieve(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        k = top_k or self.top_k
        if self.index is None or not self.doc_store:
            self.load_index()
            if self.index is None:
                return []
                
        query_emb = self.embedding_model.get_embeddings([query])
        query_np = np.array(query_emb).astype("float32")
        
        distances, indices = self.index.search(query_np, k)
        results = []
        for i, idx in enumerate(indices[0]):
            if idx != -1 and idx < len(self.doc_store):
                res = self.doc_store[idx].copy()
                res["score"] = float(distances[0][i])
                results.append(res)
                
        return results

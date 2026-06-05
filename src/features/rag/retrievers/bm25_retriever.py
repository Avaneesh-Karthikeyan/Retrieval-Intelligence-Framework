import yaml
import os
import pickle
from rank_bm25 import BM25Okapi
from typing import List, Dict, Any
from src.features.rag.retrievers.base_retriever import BaseRetriever
from src.core.logger import get_logger

logger = get_logger(__name__)

class BM25Retriever(BaseRetriever):
    def __init__(self, config_path: str = "configs/benchmark_config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f).get("bm25", {})
            
        self.top_k = self.config.get("top_k", 3)
        self.lowercase = self.config.get("lowercase", True)
        self.index_path = "data/processed/bm25_index"
        self.bm25 = None
        self.doc_store = []
        
    def _tokenize(self, text: str) -> List[str]:
        if self.lowercase:
            text = text.lower()
        return text.split()
        
    def add_documents(self, chunks: List[Dict[str, Any]]):
        if not chunks:
            return
            
        self.doc_store.extend(chunks)
        tokenized_corpus = [self._tokenize(c["text"]) for c in self.doc_store]
        self.bm25 = BM25Okapi(tokenized_corpus)
        
        os.makedirs(self.index_path, exist_ok=True)
        with open(os.path.join(self.index_path, "bm25_index.pkl"), "wb") as f:
            pickle.dump({"bm25": self.bm25, "doc_store": self.doc_store}, f)
        logger.info(f"Saved BM25 index with {len(self.doc_store)} chunks to {self.index_path}")
        
    def load_index(self):
        index_file = os.path.join(self.index_path, "bm25_index.pkl")
        if os.path.exists(index_file):
            with open(index_file, "rb") as f:
                data = pickle.load(f)
                self.bm25 = data["bm25"]
                self.doc_store = data["doc_store"]
            logger.info("Loaded BM25 index")
        else:
            logger.warning("BM25 index not found.")

    def retrieve(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        k = top_k or self.top_k
        if self.bm25 is None or not self.doc_store:
            self.load_index()
            if self.bm25 is None:
                return []
                
        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                res = self.doc_store[idx].copy()
                res["score"] = scores[idx]
                results.append(res)
                
        return results

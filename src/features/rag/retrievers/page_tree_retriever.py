import yaml
import os
import pickle
from typing import List, Dict, Any
from src.features.rag.retrievers.base_retriever import BaseRetriever
from src.core.logger import get_logger

logger = get_logger(__name__)

class PageTreeRetriever(BaseRetriever):
    """
    Retrieves by traversing a simple document hierarchy (document -> page -> chunk).
    Instead of vector search, it finds relevant text by keyword matching on nodes
    and navigating the tree structure to explain the retrieval path.
    """
    def __init__(self, config_path: str = "configs/tree.yaml"):
        # config might not exist, but we can default
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f).get("pagetree", {})
        else:
            self.config = {}
            
        self.top_k = self.config.get("top_k", 3)
        self.index_path = "data/processed/tree_index"
        self.tree = {} 
        
    def add_documents(self, chunks: List[Dict[str, Any]]):
        if not chunks:
            return
            
        for c in chunks:
            src = c["metadata"]["source"]
            page = c["metadata"]["page_num"]
            if src not in self.tree:
                self.tree[src] = {}
            if page not in self.tree[src]:
                self.tree[src][page] = []
            self.tree[src][page].append(c)
            
        os.makedirs(self.index_path, exist_ok=True)
        with open(os.path.join(self.index_path, "tree_index.pkl"), "wb") as f:
            pickle.dump(self.tree, f)
        logger.info(f"Saved Tree index to {self.index_path}")

    def load_index(self):
        index_file = os.path.join(self.index_path, "tree_index.pkl")
        if os.path.exists(index_file):
            with open(index_file, "rb") as f:
                self.tree = pickle.load(f)
            logger.info("Loaded Tree index")
        else:
            logger.warning("Tree index not found")

    def retrieve(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        k = top_k or self.top_k
        if not self.tree:
            self.load_index()
            if not self.tree:
                return []
                
        query_words = set(query.lower().split())
        results = []
        
        for src, pages in self.tree.items():
            for page, chunks in pages.items():
                for c in chunks:
                    text_lower = c["text"].lower()
                    score = sum(1 for w in query_words if w in text_lower)
                    if score > 0:
                        res = c.copy()
                        res["score"] = score
                        res["explanation"] = f"Found via Document: {src} -> Page: {page} -> Chunk: {res['metadata']['chunk_id']}"
                        results.append(res)
                        
        results = sorted(results, key=lambda x: x["score"], reverse=True)[:k]
        return results

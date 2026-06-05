import json
import os
from typing import List, Dict, Any
from src.features.rag.retrievers.base_retriever import BaseRetriever
from src.core.logger import get_logger

logger = get_logger(__name__)

class KnowledgeTreeRetriever(BaseRetriever):
    def __init__(self):
        self.top_k = 3
        self.tree_path = "data/processed/knowledge_tree/knowledge_tree.json"
        self.concept_index_path = "data/processed/knowledge_tree/concept_index.json"
        self.rel_index_path = "data/processed/knowledge_tree/relationship_index.json"
        
        self.knowledge_tree = []
        self.concept_index = {}
        self.relationship_index = {}
        
    def load_index(self):
        if os.path.exists(self.tree_path):
            with open(self.tree_path, "r", encoding="utf-8") as f:
                self.knowledge_tree = json.load(f)
            with open(self.concept_index_path, "r", encoding="utf-8") as f:
                self.concept_index = json.load(f)
            with open(self.rel_index_path, "r", encoding="utf-8") as f:
                self.relationship_index = json.load(f)
                
            logger.info(f"Loaded Knowledge Tree ({len(self.knowledge_tree)} nodes)")

    def retrieve(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        k = top_k or self.top_k
        if not self.knowledge_tree:
            self.load_index()
            if not self.knowledge_tree:
                return []
                
        q_lower = query.lower()
        
        # 1. Match Concepts via Alias Index
        matched_concepts = set()
        for alias, canonical in self.concept_index.items():
            if len(alias) > 3 and alias in q_lower:
                matched_concepts.add(canonical)
                
        if not matched_concepts:
            words = set(q_lower.split())
            for canonical in self.relationship_index.keys():
                for w in words:
                    if len(w) > 3 and w in canonical.lower():
                        matched_concepts.add(canonical)
                        
        # 2. Expand via Relationship Index (Depth 1)
        expanded_concepts = set()
        for mc in matched_concepts:
            rels = self.relationship_index.get(mc, [])
            for r in rels:
                if r not in matched_concepts:
                    expanded_concepts.add(r)
                
        # 3. Pull Evidence from Knowledge Tree
        results = []
        seen_chunk_ids = set()
        
        # In true graph traversal, we want to ensure we return a mix of matched and expanded
        # Instead of just taking the first matching chunks, let's distribute
        
        node_scores = []
        for node in self.knowledge_tree:
            concept = node.get("concept")
            if concept in matched_concepts:
                node_scores.append((10, concept, "Matched", node))
            elif concept in expanded_concepts:
                node_scores.append((5, concept, "Expanded", node))
        
        # Sort nodes by score
        node_scores.sort(key=lambda x: x[0], reverse=True)
        
        # Pull chunks round-robin from top nodes to guarantee diverse traversal representation
        idx_map = {i: 0 for i in range(len(node_scores))}
        added = 0
        
        while added < k and node_scores:
            made_progress = False
            for i in range(len(node_scores)):
                score, concept, rtype, node = node_scores[i]
                chunks = node.get("chunks", [])
                c_idx = idx_map[i]
                
                if c_idx < len(chunks):
                    c = chunks[c_idx]
                    c_id = c.get("metadata", {}).get("chunk_id")
                    if c_id not in seen_chunk_ids:
                        seen_chunk_ids.add(c_id)
                        res = c.copy()
                        res["score"] = score
                        res["explanation"] = f"{rtype} Concept: {concept} -> Evidence Chunk: {c_id}"
                        res["matched_concept"] = concept
                        res["chapter"] = node.get("chapter", "Unknown")
                        res["node_type"] = rtype
                        results.append(res)
                        added += 1
                        made_progress = True
                    idx_map[i] += 1
                    if added >= k:
                        break
            if not made_progress:
                break
                
        return results[:k]

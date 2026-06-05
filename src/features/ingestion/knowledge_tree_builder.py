import os
import json
import pickle
import time
from src.infrastructure.llm_client import LLMGenerator
from src.core.logger import get_logger

logger = get_logger(__name__)

class KnowledgeTreeBuilder:
    def __init__(self):
        self.llm = LLMGenerator()
        self.tree_index_path = "data/processed/tree_index/tree_index.pkl"
        self.out_path = "data/processed/knowledge_tree"
        os.makedirs(self.out_path, exist_ok=True)
        
    def load_chunks(self):
        if not os.path.exists(self.tree_index_path):
            raise FileNotFoundError(f"Missing {self.tree_index_path}")
        with open(self.tree_index_path, "rb") as f:
            return pickle.load(f)
            
    def build_tree(self):
        logger.info("Starting Scalable Knowledge Tree Building...")
        tree_data = self.load_chunks()
        
        knowledge_tree = []
        concept_index = {}
        relationship_index = {}
        
        for src, pages in tree_data.items():
            if "Atomic" not in src:
                continue # For this evidence run, let's focus on Atomic Habits to save time
                
            logger.info(f"Processing source: {src}")
            
            # Flatten all chunks sequentially
            all_chunks = []
            for p in sorted(pages.keys()):
                for c in pages[p]:
                    c["metadata"]["page_num"] = p
                    all_chunks.append(c)
            
            logger.info(f"Total chunks loaded: {len(all_chunks)}")
            
            batch_size = 12  # group chunks to reduce LLM calls (~85 batches)
            
            for i in range(0, len(all_chunks), batch_size):
                batch_chunks = all_chunks[i:i+batch_size]
                
                # We will just take the first 3000 chars to avoid context limits
                combined_text = " ".join([c["text"] for c in batch_chunks])[:3000]
                
                chapter_guess = f"Chapter Segment {i//batch_size + 1}"
                
                prompt = f"""
You are a conceptual knowledge extractor. Extract exactly ONE core concept and its relationships from this text.
Return ONLY valid JSON matching this structure exactly (no markdown formatting, no backticks, no explanations):
{{
    "chapter": "Name of chapter or logical section based on text",
    "concept": "The primary core concept (e.g. Identity, Systems)",
    "aliases": ["Alternative phrase 1", "Alternative phrase 2"],
    "related": ["Related concept A", "Related concept B"]
}}

Text:
{combined_text}
"""
                try:
                    res = self.llm.generate(prompt)
                    if res.startswith("```json"): res = res[7:]
                    if res.startswith("```"): res = res[3:]
                    if res.endswith("```"): res = res[:-3]
                    
                    data = json.loads(res.strip())
                    
                    concept = data.get("concept", "Unknown Concept").strip()
                    chapter = data.get("chapter", chapter_guess).strip()
                    aliases = data.get("aliases", [])
                    related = data.get("related", [])
                    
                    # 1. Update Knowledge Tree (Nodes + Chunks)
                    # Instead of duplicating, we map concept -> chunks
                    node = {
                        "concept": concept,
                        "chapter": chapter,
                        "aliases": aliases,
                        "related": related,
                        "chunks": batch_chunks,
                        "source": src
                    }
                    knowledge_tree.append(node)
                    
                    # 2. Update Concept Index (Alias -> Canonical Concept)
                    concept_index[concept.lower()] = concept
                    for a in aliases:
                        if isinstance(a, str):
                            concept_index[a.lower()] = concept
                            
                    # 3. Update Relationship Index (Concept -> Related Concepts)
                    if concept not in relationship_index:
                        relationship_index[concept] = set()
                    for r in related:
                        if isinstance(r, str):
                            relationship_index[concept].add(r.strip())
                            
                    logger.info(f"Extracted Concept: {concept} (Batch {i//batch_size + 1})")
                    
                except Exception as e:
                    logger.error(f"Failed JSON parse for batch {i//batch_size}: {e}")
                    # Fallback node to preserve chunks
                    knowledge_tree.append({
                        "concept": f"Fallback Concept {i//batch_size}",
                        "chapter": chapter_guess,
                        "aliases": [],
                        "related": [],
                        "chunks": batch_chunks,
                        "source": src
                    })
                    
        # Clean up sets for JSON serialization
        for k in relationship_index:
            relationship_index[k] = list(relationship_index[k])
            
        with open(os.path.join(self.out_path, "knowledge_tree.json"), "w", encoding="utf-8") as f:
            json.dump(knowledge_tree, f, indent=4)
            
        with open(os.path.join(self.out_path, "concept_index.json"), "w", encoding="utf-8") as f:
            json.dump(concept_index, f, indent=4)
            
        with open(os.path.join(self.out_path, "relationship_index.json"), "w", encoding="utf-8") as f:
            json.dump(relationship_index, f, indent=4)
            
        logger.info("Knowledge Tree indices generated successfully.")

if __name__ == "__main__":
    builder = KnowledgeTreeBuilder()
    builder.build_tree()

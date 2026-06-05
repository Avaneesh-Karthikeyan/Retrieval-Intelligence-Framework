# From src.features.benchmark.metrics.py
from src.features.benchmark.metrics import (
    compute_retrieval_hit_rate,
    compute_context_relevance,
    compute_answer_length,
    compute_hallucination_flag
)

class BenchmarkScorer:
    def __init__(self):
        pass
        
    def score_result(self, query: str, target_source: str, result: dict) -> dict:
        retrieved_chunks = result.get("retrieved_chunks", [])
        answer = result.get("answer", "")
        
        scores = {
            "retrieval_hit_rate": compute_retrieval_hit_rate(retrieved_chunks, target_source),
            "context_relevance": compute_context_relevance(query, retrieved_chunks),
            "answer_length": compute_answer_length(answer),
            "hallucination_flag": compute_hallucination_flag(answer, retrieved_chunks),
            "retrieval_latency": result.get("retrieval_latency", 0),
            "generation_latency": result.get("generation_latency", 0),
            "total_latency": result.get("latency", 0)
        }
        return scores

# From src.features.benchmark.metrics.py
import re

def compute_retrieval_hit_rate(retrieved_chunks: list, target_source: str) -> int:
    """
    Returns 1 if the target document appears in the retrieved chunks, else 0.
    """
    for chunk in retrieved_chunks:
        src = chunk.get("metadata", {}).get("source", "")
        if target_source.lower() in src.lower():
            return 1
    return 0

def compute_context_relevance(query: str, retrieved_chunks: list) -> str:
    """
    Simple scoring: low, medium, high based on keyword overlap.
    """
    if not retrieved_chunks:
        return "low"
        
    query_words = set(re.findall(r'\w+', query.lower()))
    if not query_words:
        return "low"
        
    context_text = " ".join([c["text"] for c in retrieved_chunks]).lower()
    context_words = set(re.findall(r'\w+', context_text))
    
    overlap = len(query_words.intersection(context_words))
    ratio = overlap / len(query_words)
    
    if ratio > 0.5:
        return "high"
    elif ratio > 0.2:
        return "medium"
    return "low"

def compute_answer_length(answer: str) -> int:
    return len(answer)

def compute_hallucination_flag(answer: str, retrieved_chunks: list) -> bool:
    """
    Returns True if answer seems unsupported by retrieved context.
    """
    ans_lower = answer.lower()
    if "insufficient context" in ans_lower or "does not contain" in ans_lower:
        return False
        
    context_text = " ".join([c["text"] for c in retrieved_chunks]).lower()
    
    ans_words = set(re.findall(r'\w+', ans_lower))
    ctx_words = set(re.findall(r'\w+', context_text))
    
    if len(ans_words) < 5:
        return False
        
    overlap = len(ans_words.intersection(ctx_words))
    ratio = overlap / len(ans_words)
    
    if ratio < 0.1:
        return True
    return False

# From src.features.benchmark.metrics.py
from typing import List

def evaluate_retrieval(retrieved_docs: List[str], ground_truth: str) -> bool:
    """
    Checks if ground_truth is present in the retrieved docs.
    Returns True if it is a hit.
    """
    for doc in retrieved_docs:
        if ground_truth.lower() in doc.lower():
            return True
    return False

def evaluate_correctness(answer: str, ground_truth: str) -> int:
    """
    0 = incorrect
    1 = partially correct
    2 = correct
    (Stub implementation for evaluation utilities)
    """
    if answer.strip().lower() == ground_truth.strip().lower():
        return 2
    if ground_truth.lower() in answer.lower():
        return 1
    return 0


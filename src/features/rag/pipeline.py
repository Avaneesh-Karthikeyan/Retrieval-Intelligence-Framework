from src.features.rag.retrievers.base_retriever import BaseRetriever
from src.infrastructure.llm_client import LLMGenerator

class RAGPipeline:
    def __init__(self, retriever: BaseRetriever, generator: LLMGenerator):
        self.retriever = retriever
        self.generator = generator

    def run(self, query: str, top_k: int = 3) -> dict:
        import time
        t0 = time.time()
        
        retrieved_chunks = self.retriever.retrieve(query, top_k=top_k)
        t1 = time.time()
        
        context_parts = []
        for chunk in retrieved_chunks:
            text = chunk.get("text", "")
            src = chunk.get("metadata", {}).get("source", "Unknown")
            context_parts.append(f"[{src}] {text}")
            
        context = "\n\n".join(context_parts)
        # Using build_prompt which was merged into llm_client
        from src.infrastructure.llm_client import build_prompt
        prompt = build_prompt(query, context)
        
        answer = self.generator.generate(prompt)
        t2 = time.time()
        
        return {
            "query": query,
            "answer": answer,
            "retrieved_chunks": retrieved_chunks,
            "retrieval_latency": t1 - t0,
            "generation_latency": t2 - t1,
            "latency": t2 - t0
        }

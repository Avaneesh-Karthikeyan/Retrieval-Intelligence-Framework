import os
import sys

# Ensure the root directory is in the path if running directly
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.features.rag.pipelines.semantic_rag import SemanticRAGPipeline
from src.features.rag.pipelines.chroma_rag import ChromaRAGPipeline
from src.features.rag.pipelines.overlap_rag import OverlapRAGPipeline
from src.features.rag.pipelines.bm25_rag import BM25RAGPipeline
from src.features.rag.pipelines.tree_rag import TreeRAGPipeline
from src.features.benchmark.metrics import BenchmarkScorer
from src.features.benchmark.result_analyzer import ResultAnalyzer
from src.core.logger import get_logger

logger = get_logger(__name__)

# 20 Benchmark Questions
BENCHMARK_DATASET = [
    # Atomic Habits
    {"query": "What does the book say about 1 percent improvement?", "source": "Atomic_Habits.pdf"},
    {"query": "How do you build a system rather than setting goals?", "source": "Atomic_Habits.pdf"},
    {"query": "What are the four laws of behavior change?", "source": "Atomic_Habits.pdf"},
    {"query": "Explain habit compounding over time.", "source": "Atomic_Habits.pdf"},
    {"query": "Why is making a habit attractive important?", "source": "Atomic_Habits.pdf"},
    
    # Resume
    {"query": "What AI technologies and systems has Avaneesh worked on?", "source": "Avaneesh_Karthikeyan_GenAI_Resume.pdf"},
    {"query": "Where did Avaneesh graduate from?", "source": "Avaneesh_Karthikeyan_GenAI_Resume.pdf"},
    {"query": "List the vector databases Avaneesh uses.", "source": "Avaneesh_Karthikeyan_GenAI_Resume.pdf"},
    {"query": "What is Avaneesh's experience with natural language processing?", "source": "Avaneesh_Karthikeyan_GenAI_Resume.pdf"},
    {"query": "Has Avaneesh built any real-time voice AI systems?", "source": "Avaneesh_Karthikeyan_GenAI_Resume.pdf"},
    
    # LangChain Blog
    {"query": "What are LangChain chains and vector stores?", "source": "Avaneesh_Langchain_blog.pdf"},
    {"query": "How does LangChain help in developing LLM applications?", "source": "Avaneesh_Langchain_blog.pdf"},
    {"query": "Explain what a Prompt Template is in LangChain.", "source": "Avaneesh_Langchain_blog.pdf"},
    {"query": "What retrieval strategies does LangChain support?", "source": "Avaneesh_Langchain_blog.pdf"},
    {"query": "How do agents work within LangChain?", "source": "Avaneesh_Langchain_blog.pdf"},
    
    # Research Paper
    {"query": "How is Rorschach analysis automated?", "source": "Avi_research_paper.pdf"},
    {"query": "What machine learning models are used for psychological analysis?", "source": "Avi_research_paper.pdf"},
    {"query": "Who introduced the Rorschach inkblot test and when?", "source": "Avi_research_paper.pdf"},
    {"query": "What challenges exist in developing an online Rorschach test?", "source": "Avi_research_paper.pdf"},
    {"query": "How does the system handle subjectivity in traditional test practices?", "source": "Avi_research_paper.pdf"}
]

class BenchmarkRunner:
    def __init__(self):
        logger.info("Initializing pipelines for benchmark...")
        self.pipelines = {
            "Semantic RAG": SemanticRAGPipeline(),
            "Chroma RAG": ChromaRAGPipeline(),
            "Overlap RAG": OverlapRAGPipeline(),
            "BM25 RAG": BM25RAGPipeline(),
            "Tree RAG": TreeRAGPipeline()
        }
        self.scorer = BenchmarkScorer()
        self.analyzer = ResultAnalyzer()
        
    def run_benchmark(self):
        logger.info("Starting Benchmark Run (20 Questions)...")
        total = len(BENCHMARK_DATASET)
        
        for i, item in enumerate(BENCHMARK_DATASET, 1):
            query = item["query"]
            target = item["source"]
            logger.info(f"Query {i}/{total}: {query}")
            
            for p_name, pipeline in self.pipelines.items():
                try:
                    result = pipeline.run(query, top_k=3)
                    scores = self.scorer.score_result(query, target, result)
                    self.analyzer.add_result(p_name, query, target, scores)
                except Exception as e:
                    logger.error(f"Pipeline {p_name} failed on query '{query}': {e}")
                    
        self.analyzer.generate_reports()
        self.analyzer.print_summary()

if __name__ == "__main__":
    runner = BenchmarkRunner()
    runner.run_benchmark()

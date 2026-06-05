from src.features.rag.factory import PipelineFactory

def test_pipeline_execution():
    pipeline = PipelineFactory.create("faiss")
    # Mock generator to avoid Ollama inference in unit tests
    class MockGenerator:
        def generate(self, prompt):
            return "Mock answer"
    pipeline.generator = MockGenerator()
    
    result = pipeline.run("test query", top_k=1)
    
    assert "answer" in result
    assert result["answer"] == "Mock answer"
    assert "retrieval_latency" in result
    assert "generation_latency" in result
    assert "latency" in result
    assert "retrieved_chunks" in result

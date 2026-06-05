# From src.infrastructure.llm_client.py
import yaml
import requests
from src.core.logger import get_logger

logger = get_logger(__name__)

class LLMGenerator:
    def __init__(self, config_path: str = "configs/benchmark_config.yaml"):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f).get("ollama", {})
            
        self.model = self.config.get("model", "llama3:8b")
        self.temperature = self.config.get("temperature", 0.0)
        self.api_url = self.config.get("api_url", "http://localhost:11434/api/generate")
        logger.info(f"Initialized LLMGenerator with model: {self.model}")
        
    def generate(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "temperature": self.temperature
        }
        try:
            response = requests.post(self.api_url, json=payload, timeout=120)
            response.raise_for_status()
            data = response.json()
            return data.get("response", "").strip()
        except Exception as e:
            logger.error(f"Error during Ollama generation: {str(e)}")
            return f"Error: Failed to generate response ({str(e)})"

# From src.infrastructure.llm_client.py
def build_prompt(query: str, context: str) -> str:
    """
    Context-aware prompt template.
    Instructs the model to answer concisely and only from the provided context.
    """
    return f"""You are a helpful and precise assistant. 
Answer the user's question using ONLY the provided context below.
If the context does not contain sufficient information to answer the question, state: "Insufficient context to answer this question."
Do NOT hallucinate or use outside knowledge. Keep the answer concise.

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:
"""


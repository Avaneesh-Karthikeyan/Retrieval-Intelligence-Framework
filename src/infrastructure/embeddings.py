import yaml
from sentence_transformers import SentenceTransformer
from typing import List
from src.core.logger import get_logger

logger = get_logger(__name__)

class EmbeddingModel:
    _instance = None
    
    def __new__(cls, config_path: str = "configs/benchmark_config.yaml"):
        if cls._instance is None:
            cls._instance = super(EmbeddingModel, cls).__new__(cls)
            cls._instance._initialize(config_path)
        return cls._instance
        
    def _initialize(self, config_path: str):
        try:
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f).get("embedding", {})
        except Exception as e:
            logger.error(f"Failed to load embedding config from {config_path}: {e}")
            self.config = {"model_name": "BAAI/bge-small-en-v1.5", "device": "cpu", "normalize_embeddings": True}
            
        model_name = self.config.get("model_name", "BAAI/bge-small-en-v1.5")
        device = self.config.get("device", "cpu")
        
        logger.info(f"Loading embedding model {model_name} on {device}")
        self.model = SentenceTransformer(model_name, device=device)
        self.normalize = self.config.get("normalize_embeddings", True)
        
    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generates embeddings for a list of texts.
        """
        embeddings = self.model.encode(texts, normalize_embeddings=self.normalize)
        return embeddings.tolist()

from abc import ABC, abstractmethod
from typing import List, Dict, Any

class BaseRetriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieve the top_k most relevant chunks for the given query.
        Must return a list of dictionaries, each containing at least 'text' and 'metadata'.
        """
        pass

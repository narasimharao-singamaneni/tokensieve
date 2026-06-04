from abc import ABC, abstractmethod
from typing import List
from app.models.schemas import ChatMessage

class BaseTokenizerStrategy(ABC):
    """
    Abstract Base Class establishing the strict contract for all 
    token-counting strategies inside TokenSieve.
    """
    
    @abstractmethod
    def count_tokens(self, messages: List[ChatMessage]) -> int:
        """Calculates the absolute token weight for a given message context."""
        pass
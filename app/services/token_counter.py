from typing import List
from app.models.schemas import ChatMessage
from app.services.tokenization.registry import tokenizer_registry

class TokenProfilerService:
    """High-level orchestration service for executing context profiling across TokenSieve."""
    
    async def profile_payload_volume(self, messages: List[ChatMessage], model: str) -> int:
        """
        Dynamically fetches the correct underlying tokenizer strategy 
        and calculates total message token overhead.
        """
        # 1. Resolve the decoupled tokenization engine
        strategy = tokenizer_registry.get_strategy(model)
        
        # 2. Execute the token count using the strategy matrix
        total_tokens = strategy.count_tokens(messages)
        
        return total_tokens
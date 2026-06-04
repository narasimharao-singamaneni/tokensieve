from app.services.tokenization.base import BaseTokenizerStrategy
from app.services.tokenization.strategies import TiktokenStrategy

class TokenizerRegistry:
    """Dynamically resolves and caches tokenization strategies based on model destination."""
    
    def __init__(self):
        # Pre-instantiate standard operational strategies to keep lookup overhead under 1ms
        self._strategies = {
            "gpt-4o": TiktokenStrategy(encoding_name="o200k_base"),
            "gpt-4-turbo": TiktokenStrategy(encoding_name="cl100k_base"),
            "gpt-4": TiktokenStrategy(encoding_name="cl100k_base"),
            "llama3-70b-8192": TiktokenStrategy(encoding_name="cl100k_base"),  # Groq target
            "llama3-8b-8192": TiktokenStrategy(encoding_name="cl100k_base"),   # Groq target
        }

    def get_strategy(self, model_name: str) -> BaseTokenizerStrategy:
        """Resolves the precise tokenizer strategy or defaults to standard base encoding."""
        return self._strategies.get(model_name, TiktokenStrategy("cl100k_base"))

# Export a single global instance for the system to share across ASGI endpoints
tokenizer_registry = TokenizerRegistry()
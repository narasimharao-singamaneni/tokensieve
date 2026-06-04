import tiktoken
from typing import List
from app.models.schemas import ChatMessage
from app.services.tokenization.base import BaseTokenizerStrategy

class TiktokenStrategy(BaseTokenizerStrategy):
    """OpenAI and Groq specific tokenizer leveraging the Rust-backed tiktoken library."""
    
    def __init__(self, encoding_name: str = "cl100k_base"):
        try:
            self.encoder = tiktoken.get_encoding(encoding_name)
        except ValueError:
            self.encoder = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, messages: List[ChatMessage]) -> int:
        """Asynchronously parses and calculates token weight for incoming conversation frames."""
        num_tokens = 0
        
        for message in messages:
            num_tokens += 4  # Framing overhead: <|im_start|>{role}\n{content}<|im_end|>\n
            if message.content:
                num_tokens += len(self.encoder.encode(message.content))
            if message.role:
                num_tokens += len(self.encoder.encode(message.role))
            if message.name:
                num_tokens += len(self.encoder.encode(message.name))
                num_tokens += -1  # Adjustment for explicit name boundaries
                
        num_tokens += 2  # Closure tokens indicating final assistant handoff
        return num_tokens

class HuggingFaceStrategy(BaseTokenizerStrategy):
    """Anthropic/Claude and native Llama model tokenizer fallback strategy."""
    
    def __init__(self, model_path: str):
        # When ready to support Anthropic/HuggingFace, initialize the library here
        self.model_path = model_path
        
    def count_tokens(self, messages: List[ChatMessage]) -> int:
        # Custom counting mapping matching Hugging Face's tokenization logic
        raise NotImplementedError("HuggingFace strategy tracking will be implemented in Module 4.")
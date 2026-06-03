import tiktoken
from typing import List
from app.models.schemas import ChatMessage

class TokenProfiler:
    """High-performance token calculation service leveraging tiktoken BPE parsing."""
    
    def __init__(self, default_model: str = "gpt-4o"):
        self.default_model = default_model
        
    def _get_encoder(self, model_name: str):
        """Resolves the correct encoding matrix for the designated model."""
        try:
            return tiktoken.encoding_for_model(model_name)
        except KeyError:
            # Fallback to standard cl100k_base encoding if explicit model name is unrecognized
            return tiktoken.get_encoding("cl100k_base")

    async def calculate_messages_tokens(self, messages: List[ChatMessage], model: str) -> int:
        """
        Asynchronously parses and calculates token weight for incoming conversation frames.
        
        Matches the strict structural counting rules utilized by commercial providers to
        prevent budget mismatch.
        """
        encoder = self._get_encoder(model)
        num_tokens = 0
        
        # Every message in chat completions carries specific framing tokens
        for message in messages:
            num_tokens += 4  # Framing overhead per object: <|im_start|>{role}\n{content}<|im_end|>\n
            
            if message.content:
                num_tokens += len(encoder.encode(message.content))
            if message.role:
                num_tokens += len(encoder.encode(message.role))
            if message.name:
                num_tokens += len(encoder.encode(message.name))
                num_tokens += -1  # Adjustment for explicit name boundaries
                
        num_tokens += 2  # Standard closure framing tokens indicating final assistant handoff
        return num_tokens
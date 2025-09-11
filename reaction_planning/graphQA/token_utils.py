"""
Token extraction utilities for LLM response handling.
"""
from typing import Any, Tuple, Union

from langchain_core.messages import AIMessage, BaseMessage


class TokenExtractor:
    """Utility class for extracting token usage from LLM responses."""
    
    @staticmethod
    def extract_token_usage(message: Union[AIMessage, BaseMessage, Any]) -> Tuple[int, int]:
        """
        Extract prompt and completion tokens from a LangChain message object.
        
        Args:
            message: LangChain message object with token usage metadata
            
        Returns:
            Tuple of (prompt_tokens, completion_tokens)
        """
        prompt_tokens = 0
        completion_tokens = 0

        # Try standard usage_metadata first
        usage = getattr(message, "usage_metadata", None)
        if usage:
            prompt_tokens = usage.get("input_tokens", usage.get("prompt_tokens", 0))
            completion_tokens = usage.get("output_tokens", usage.get("completion_tokens", 0))

        # Fallback to response_metadata (Ollama-style)
        if prompt_tokens == 0 or completion_tokens == 0:
            metadata = getattr(message, "response_metadata", {})
            prompt_tokens = metadata.get("prompt_eval_count", prompt_tokens)
            completion_tokens = metadata.get("eval_count", completion_tokens)

        return prompt_tokens, completion_tokens

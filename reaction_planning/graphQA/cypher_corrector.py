import logging
from typing import Any, List, Tuple

from langchain.prompts import ChatPromptTemplate
from langchain_neo4j.chains.graph_qa.cypher import extract_cypher
from langchain_neo4j.graphs.graph_store import GraphStore

from GReacRAG.reaction_planning.prompts.prompt_templates.cypher_corrector_prompts import (
    CYPHER_CORRECTOR_PROMPT,
)
from GReacRAG.reaction_planning.graphQA.token_utils import TokenExtractor

logger = logging.getLogger(__name__)


class CypherCorrector:
    """
    A dedicated class for correcting Cypher queries using LLM-based correction.
    
    This class handles the correction of invalid or erroneous Cypher queries by invoking
    an LLM with a correction prompt that includes error information.
    
    Args:
        llm (Any): The language model to use for correcting Cypher queries.
        graph (GraphStore): The graph database interface for schema access.
        correct_cypher_prompt (ChatPromptTemplate): Prompt template for Cypher correction.
    """
    
    def __init__(
        self,
        llm: Any,
        graph: GraphStore,
        correct_cypher_prompt: ChatPromptTemplate = CYPHER_CORRECTOR_PROMPT
    ):
        self.llm = llm
        self.graph = graph
        self.corrector_chain = correct_cypher_prompt | llm

    def correct_cypher(
        self, generated_cypher: str, question: str, errors: List[str]
    ) -> Tuple[str, int, int]:
        """
        Correct a Cypher query based on provided error information.
        
        Args:
            generated_cypher (str): The original Cypher query that needs correction.
            question (str): The original question that the Cypher query should answer.
            errors (List[str]): List of error messages to help guide the correction.
            
        Returns:
            Tuple[str, int, int]: A tuple containing:
                - str: The corrected Cypher query
                - int: Number of prompt tokens used
                - int: Number of completion tokens used
                
        Raises:
            Exception: If correction fails due to LLM or parsing errors.
        """
        try:
            corrected_cypher = self.corrector_chain.invoke({
                "question": question,
                "schema": self.graph.schema,
                "cypher": generated_cypher,
                "errors": self.format_cypher_errors(errors)  
            })
            prompt_tokens, completion_tokens = TokenExtractor.extract_token_usage(corrected_cypher)

            return extract_cypher(corrected_cypher.content), prompt_tokens, completion_tokens
        except Exception as e:
            logger.error(f"Cypher correction failed (attempted to fix errors: {errors}): {e}")
            raise

    @staticmethod
    def format_cypher_errors(errors: List[str]) -> str:
        """
        Format a list of Cypher error messages into a clean bullet-point string
        for use in LLM prompts.

        Args:
            errors (List[str]): List of raw error strings.

        Returns:
            str: Deduplicated, stripped, and formatted error list as a single string.
        """
        cleaned = [e.strip() for e in errors if e and e.strip()]
        return "\n".join(f"- {e}" for e in cleaned)

import logging
from typing import Any, Tuple

from langchain.prompts import ChatPromptTemplate
from langchain_neo4j.graphs.graph_store import GraphStore

from GReacRAG.reaction_planning.prompts.prompt_templates.cypher_validator_prompts import (
    CYPHER_VALIDATOR_PROMPT,
    ValidateCypherOutput,
)
from GReacRAG.reaction_planning.graphQA.token_utils import TokenExtractor

logger = logging.getLogger(__name__)


class CypherValidator:
    """
    A dedicated class for validating Cypher queries using LLM-based validation.
    
    This class handles the validation of generated Cypher queries by invoking an LLM
    with a validation prompt and returning structured validation results.
    
    Args:
        llm (Any): The language model to use for validating Cypher queries.
        graph (GraphStore): The graph database interface for schema access.
        validate_cypher_prompt (ChatPromptTemplate): Prompt template for Cypher validation.
    """
    
    def __init__(
        self,
        llm: Any,
        graph: GraphStore,
        validate_cypher_prompt: ChatPromptTemplate = CYPHER_VALIDATOR_PROMPT
    ):
        self.llm = llm
        self.graph = graph
        self.validator_chain = validate_cypher_prompt | llm.with_structured_output(
            ValidateCypherOutput, include_raw=True
        )

    def validate_cypher(
        self, question: str, generated_cypher: str
    ) -> Tuple[ValidateCypherOutput, int, int]:
        """
        Validate a Cypher query using LLM-based validation.
        
        Args:
            question (str): The original question that the Cypher query should answer.
            generated_cypher (str): The Cypher query to validate.
            
        Returns:
            Tuple[ValidateCypherOutput, int, int]: A tuple containing:
                - ValidateCypherOutput: The parsed validation result
                - int: Number of prompt tokens used
                - int: Number of completion tokens used
                
        Raises:
            Exception: If validation fails due to LLM or parsing errors.
        """
        try:
            validation_response = self.validator_chain.invoke({
                "question": question,
                "schema": self.graph.schema,
                "cypher": generated_cypher,
            })
            parsed_validation_response: ValidateCypherOutput = validation_response["parsed"]
            raw_validation_response = validation_response["raw"]

            prompt_tokens, completion_tokens = TokenExtractor.extract_token_usage(raw_validation_response)
       
            return parsed_validation_response, prompt_tokens, completion_tokens
        except Exception as e:
            logger.error(f"Validation failed for Cypher: {generated_cypher} — {e}")
            raise
import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union

from langchain.prompts import ChatPromptTemplate
# from langchain_core.messages import AIMessage, BaseMessage
from langchain_neo4j.chains.graph_qa.cypher import extract_cypher
from langchain_neo4j.graphs.graph_store import GraphStore
from GReacRAG.reaction_planning.graphQA.directionality_corrector import (
    CypherDirectionalityCorrector,
)
from GReacRAG.reaction_planning.graphQA.cypher_validator import CypherValidator
from GReacRAG.reaction_planning.graphQA.cypher_corrector import CypherCorrector
from GReacRAG.reaction_planning.prompts.prompt_generator import PromptBuilder
from GReacRAG.reaction_planning.prompts.prompt_templates.cypher_corrector_prompts import (
    CYPHER_CORRECTOR_PROMPT,
)
from GReacRAG.reaction_planning.prompts.prompt_templates.cypher_validator_prompts import (
    CYPHER_VALIDATOR_PROMPT,
    ValidateCypherOutput,
)
from GReacRAG.reaction_planning.prompts.prompt_templates.qa_prompts import (
    CYPHER_QA_CHEMISTRY_PROMPT,
)
from GReacRAG.reaction_planning.graphQA.token_utils import TokenExtractor

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME", "sentence-transformers/all-mpnet-base-v2"
)


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GraphQAPipeline:
    """A pipeline to handle question answering over a graph database using LLMs and Cypher queries.
    This class integrates LLMs for generating Cypher queries, validating and correcting them,
    executing the queries against a graph database, and using the results to answer user questions.
    It supports optional LLM-based validation and correction of Cypher queries, as well as
    directional correction based on the graph schema.   
    Args:
        llm (Any): The language model to use for generating and validating Cypher queries.
        graph (GraphStore): The graph database interface for executing Cypher queries.
        cypher_prompt_builder (PromptBuilder): Builder for creating Cypher generation prompts.
        qa_prompt (ChatPromptTemplate): Prompt template for the QA LLM.
        correct_cypher_prompt (Optional[ChatPromptTemplate]): Prompt template for Cypher correction.
        validate_cypher_prompt (Optional[ChatPromptTemplate]): Prompt template for Cypher validation.
        top_k (int): Maximum number of results to return from Cypher queries.
        use_llm_validation (bool): Whether to use LLM-based validation and correction of Cypher.
        max_validation_attempts (int): Maximum attempts for LLM-based Cypher correction.
    """
    def __init__(
        self,
        llm: Any,
        graph: GraphStore,
        cypher_prompt_builder: PromptBuilder,
        qa_prompt: ChatPromptTemplate = CYPHER_QA_CHEMISTRY_PROMPT,
        correct_cypher_prompt: Optional[ChatPromptTemplate] = CYPHER_CORRECTOR_PROMPT,
        validate_cypher_prompt: Optional[ChatPromptTemplate] = CYPHER_VALIDATOR_PROMPT,
        *,
        top_k: int = 100,
        use_llm_validation: bool = False,
        max_validation_attempts: int = 3
    ):
        self.graph = graph
        self.schema = graph.schema
        self.top_k = top_k
        self.use_llm_validation = use_llm_validation
        self.llm = llm
        self.qa_chain = qa_prompt | llm

        self.cypher_prompt_builder = cypher_prompt_builder
        cypher_prompt = self.cypher_prompt_builder.create_prompt()
        self.cypher_chain = cypher_prompt | llm
        self.max_validation_attempts = max_validation_attempts
        self.directionality_corrector = CypherDirectionalityCorrector(graph)
        
        # Optional LLM-based validation and correction chains
        if use_llm_validation:
            if not validate_cypher_prompt or not correct_cypher_prompt:
                raise ValueError("Both validate_cypher_prompt and correct_cypher_prompt must be provided if use_llm_validation is True.")
            # self.validator_chain = validate_cypher_prompt | llm.with_structured_output(
            #     ValidateCypherOutput, include_raw=True
            # )
            # self.corrector_chain = correct_cypher_prompt | llm
            self.validator = CypherValidator(llm, graph, validate_cypher_prompt)
            self.corrector = CypherCorrector(llm, graph, correct_cypher_prompt)


    def generate_cypher(self, question: str) -> Tuple[str, List, int, int]:
        try:
            input_payload = self.cypher_prompt_builder.build_prompt_inputs(question)
            raw_cypher_text = self.cypher_chain.invoke(input_payload)
            prompt_tokens, completion_tokens = TokenExtractor.extract_token_usage(raw_cypher_text)
            
            # Store selected examples if available (for dynamic one-shot/few-shot scenarios)
            selected_examples = getattr(self.cypher_prompt_builder, 'selected_examples', [])
      
            return extract_cypher(raw_cypher_text.content), selected_examples, prompt_tokens, completion_tokens
        except Exception as e:
            logger.error(f"Failed to generate Cypher: {e}")
            raise 


    def is_query_executable(self, cypher: str) -> Optional[str]:
        """
        Checks if the Cypher query is valid/executable by running EXPLAIN.
        Returns None if valid, or an error message string if not.
        Args:
            cypher (str): The Cypher query to check.
        Returns:
            Optional[str]: None if the query is valid, or an error message if invalid.
        """
        try:
            self.graph.query(f"EXPLAIN {cypher}")
            return None
        except Exception as e:
            logger.error(f"Query failed EXPLAIN: {e}")
            return str(e)     




    def execute_query(self, cypher: str) -> List[Dict[str, Any]]:
        """Execute the generated Cypher query
        
        Args:
            cypher (str): The Cypher query to execute.

        Returns:
            List[Dict[str, Any]]: The results of the query, limited to top_k.
        """
        try:
            return self.graph.query(cypher)[: self.top_k]
        
        except Exception as e:
            logger.error(f"Query execution failed: {e}")
            raise
    

    def apply_directionaly_correction(self, cypher: str) -> str:
        try:
            """Apply directional correction to the Cypher query using the graph schema."""
            corrected_cypher = self.directionality_corrector.apply_directionaly_correction(cypher)
            return corrected_cypher
        
        except Exception as e:
            logger.warning(f"Directional correction failed for Cypher: {cypher} — {e}")
            return cypher  

    def retrieve_reaction_context(self, all_pathways: List[List[int]]) -> List[Dict[str, Any]]:
        """
        Predefined template to retrieve reaction context from the graph database.
        """
        query = """
        MATCH (r:Reaction {{id: {target_id} }})
        OPTIONAL MATCH (r)<-[:REACTS_IN]-(reactant:Molecule)
        OPTIONAL MATCH (r)-[:PRODUCES]->(product:Molecule)
        OPTIONAL MATCH (r)-[:USES_AGENT]->(agent:Molecule)
        OPTIONAL MATCH (r)-[:USES_SOLVENT]->(solvent:Molecule)
        RETURN 
        r.id as reaction_id,
        collect(DISTINCT reactant.name) as reactants,
        collect(DISTINCT product.name) as products,
        collect(DISTINCT agent.name) as agents,
        collect(DISTINCT solvent.name) as solvents;
        """
        all_reactions = []

        for pathway in all_pathways:
            pathway_context = [
                self.execute_query(query.format(target_id=str(reaction_id)))[0]
                for reaction_id in pathway
            ]
            all_reactions.append(pathway_context)

        return all_reactions


    def generate_response(self, question: str, context: List[Dict[str, Any]]) ->  Tuple[str, int, int]:
        """Run the QA LLM"""
        try:
            if not context:
                logger.warning("No context provided for question answering. Returning empty response.")
                return "", 0, 0
            response = self.qa_chain.invoke({"question": question, "context": context})
            prompt_tokens, completion_tokens = TokenExtractor.extract_token_usage(response)

            return response.content, prompt_tokens, completion_tokens

        except Exception as e:
            logger.error(f"Failed to generate response: {e}")
            raise

    def validate_cypher(
        self, question: str, generated_cypher: str
    ) -> Tuple[ValidateCypherOutput, int, int]:
        """
        Validate a Cypher query using the modular validator component.
        
        Args:
            question (str): The original question.
            generated_cypher (str): The Cypher query to validate.
            
        Returns:
            Tuple[ValidateCypherOutput, int, int]: Validation result and token usage.
            
        Raises:
            ValueError: If validator is not available.
        """
        if not self.validator:
            raise ValueError("Validator not available. Enable use_llm_validation to use this method.")
        
        return self.validator.validate_cypher(question, generated_cypher)
    
    

    def correct_cypher(self, generated_cypher: str, question: str, errors: List[str]) -> Tuple[str, int, int]:
        """
        Correct a Cypher query using the modular corrector component.
        
        Args:
            generated_cypher (str): The original Cypher query.
            question (str): The original question.
            errors (List[str]): List of error messages.
            
        Returns:
            Tuple[str, int, int]: Corrected Cypher query and token usage.
            
        Raises:
            ValueError: If corrector is not available.
        """
        if not self.corrector:
            raise ValueError("Corrector not available. Enable use_llm_validation to use this method.")
        
        return self.corrector.correct_cypher(generated_cypher, question, errors)

        

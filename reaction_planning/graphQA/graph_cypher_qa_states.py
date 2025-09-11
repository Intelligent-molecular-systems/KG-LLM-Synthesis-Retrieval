from operator import add
from typing import Annotated, List, Optional
from typing_extensions import TypedDict

from GReacRAG.reaction_planning.graphQA.cypher_graph_qa_pipeline import GraphQAPipeline


class OverallState(TypedDict):
    question: str
    pipeline: GraphQAPipeline


    generated_cypher: Optional[str]
    results: Optional[List[dict]]
    selected_examples: Optional[List[dict]]  # For dynamic one-shot/few-shot scenarios
    intermediate_results: Optional[List[dict]]  # For multi-step retrieval
    multi_step_retrieval: Optional[bool]  # Indicates if multi-step retrieval is used
    answer: Optional[str]
    steps: Annotated[List[str], add]
    

    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]

    # For validation and retry logic
    cypher_valid: Optional[bool]
    cypher_errors: Optional[List[str]]
    cypher_error_history: Optional[List[List[str]]]  # Removed add annotation to manually manage
    attempt: Optional[int]

    error: Optional[str]


class OutputState(TypedDict):
    question: str
    generated_cypher: Optional[str]
    results: Optional[List[dict]]
    intermediate_results: Optional[List[dict]]
    selected_examples: Optional[List[dict]]  # For dynamic one-shot/few-shot scenarios
    answer: Optional[str]
    steps: Annotated[List[str], add]

    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]

    cypher_valid: Optional[bool]
    cypher_errors: Optional[List[str]]
    cypher_error_history: Optional[List[List[str]]]  # Removed add annotation to manually manage
    attempt: Optional[int]
    # explain_attempt: Optional[int] 

    error: Optional[str]
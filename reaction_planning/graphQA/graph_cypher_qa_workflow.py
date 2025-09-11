from functools import wraps
from typing import Any, Dict

from langgraph.graph import END, START, StateGraph

from GReacRAG.reaction_planning.graphQA.graph_cypher_qa_states import (
    OutputState,
    OverallState,
)


def safe_node(node_name: str):
    """Decorator to handle exceptions in graph nodes.
    If an exception occurs, it updates the state with the error message and
    the step where the error occurred.
    Args:
        node_name (str): The name of the node function being decorated.
    Returns:
        A wrapped function that handles exceptions and updates the state accordingly."""
    def decorator(fn):
        @wraps(fn)
        def wrapped(state):
            try:
                result = fn(state)
                return result
            except Exception as error:
                return {
                    **state,
                    "error": str(error),
                    "steps": [f"error_in_{node_name}"],
                }

        return wrapped

    return decorator


def should_continue_or_fail(state):
    """Determines whether to continue or fail the workflow based on the state.
    Args:
        state (OverallState): The current state of the workflow.
    Returns:
        str: "fail" if there is an error in the state, "continue" otherwise.
    """
    return "fail" if "error" in state else "continue"


@safe_node("generate_cypher")
def generate_cypher_node(state: OverallState) -> OverallState:
    """Generates a Cypher query from the user's question.
     Args:
         state (OverallState): The current state of the workflow.
     Returns:
         OverallState: The updated state with the generated Cypher query and related information.
     """
    question = state["question"]
    pipeline = state["pipeline"]

    cypher, selected_examples, prompt_tokens, completion_tokens = pipeline.generate_cypher(question)

    result = {
        **state,
        "generated_cypher": cypher,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "steps": ["generated_cypher"],
    }
    
    # Only save selected_examples if non-empty
    if selected_examples:
        result["selected_examples"] = selected_examples
    
    return result


@safe_node("execute_query")
def execute_query_node(state: OverallState) -> OverallState:
    """Executes the generated Cypher query.
    Args:
        state (OverallState): The current state of the workflow.
    Returns:
        OverallState: The updated state with the query results and related information.
    """
    pipeline = state["pipeline"]
    cypher = state.get("generated_cypher")

    results = pipeline.execute_query(cypher)
    if state.get("multi_step_retrieval"):
        return {
            **state,
            "results": results,
            "intermediate_results": results,
            "steps": ["executed_query"],
        }
    
    else:
        return {
            **state,
            "results": results,
            "steps": ["executed_query"],
        }


@safe_node("fetch_reaction_context")
def fetch_reaction_context(state: OverallState) -> OverallState:
    """Fetches the reaction context for the executed query.
    Args:
        state (OverallState): The current state of the workflow.
    Returns:
        OverallState: The updated state with the fetched reaction context.
    """
    pipeline = state["pipeline"]
    results = state.get("results", [])

    all_pathways = [
        [node['id'] for node in list(record.values())[0] if isinstance(node, dict) and 'id' in node]
        for record in results
    ]
    results = pipeline.retrieve_reaction_context(all_pathways)
    return {
        **state,
        "results": results,
        "steps": ["reaction_context_fetched"], 
    }



@safe_node("generate_response")
def generate_response_node(state: OverallState) -> OutputState:
    """Generates a response from the QA pipeline.
    Args:
        state (OverallState): The current state of the workflow.
    Returns:
        OverallState: The updated state with the generated response.
    """
    pipeline = state["pipeline"]
    question = state["question"]
    context = state.get("results", [])

    answer, prompt_tokens, completion_tokens = pipeline.generate_response(
        question, context
    )

    return {
        **state,
        "answer": answer,
        "prompt_tokens": state.get("prompt_tokens", 0) + prompt_tokens,
        "completion_tokens": state.get("completion_tokens", 0) + completion_tokens,
        "steps": ["generated_response"],
    }


@safe_node("validate_cypher")
def validate_cypher_node(state: OverallState) -> OverallState:
    """Validates the generated Cypher query.
    Args:
        state (OverallState): The current state of the workflow.
    Returns:
        OverallState: The updated state with validation results: cypher_valid (True/False), cypher_errors if identified, and cypher_error_history.
    """
    pipeline = state["pipeline"]
    question = state["question"]
    generated_cypher = state.get("generated_cypher")


    validation, prompt_tokens, completion_tokens = pipeline.validate_cypher(question, generated_cypher)
    current_errors = validation.errors or []
    
    # Get existing history and only add if this exact error set is not already present
    existing_history = state.get("cypher_error_history") or []
    if current_errors and current_errors not in existing_history:
        updated_history = existing_history + [current_errors]
    else:
        updated_history = existing_history
    
    return {
        **state,
        "cypher_valid": validation.is_valid,
        "cypher_errors": current_errors,
        "cypher_error_history": updated_history,
        "prompt_tokens": state.get("prompt_tokens", 0) + prompt_tokens,
        "completion_tokens": state.get("completion_tokens", 0) + completion_tokens,
        "steps": ["validated_cypher"],
    }


@safe_node("correct_cypher")
def correct_cypher_node(state: OverallState) -> OverallState:
    """Corrects the generated Cypher query."""

    pipeline = state["pipeline"]
    question = state["question"]
    generated_cypher = state["generated_cypher"]
    cypher_errors = state.get("cypher_errors") or []  # Handle None case
    attempt = state.get("attempt", 1)

    corrected, prompt_tokens, completion_tokens = pipeline.correct_cypher(generated_cypher, question, cypher_errors)
    return {
        **state,
        "cypher_errors": [],
        "generated_cypher": corrected,
        "attempt": attempt + 1,
        "prompt_tokens": state.get("prompt_tokens", 0) + prompt_tokens,
        "completion_tokens": state.get("completion_tokens", 0) + completion_tokens,
        "steps": ["corrected_cypher"],
    }


@safe_node("explain_check")
def explain_check_node(state: OverallState) -> OverallState:
    """Checks if the generated Cypher query is executable."""

    pipeline = state["pipeline"]
    cypher = state.get("generated_cypher")
    error = pipeline.is_query_executable(cypher)

    attempt = state.get("attempt", 1)

    if error:
        # Get existing history and only add if this exact error is not already present
        existing_history = state.get("cypher_error_history") or []
        current_error_list = [error]
        if current_error_list not in existing_history:
            updated_history = existing_history + [current_error_list]
        else:
            updated_history = existing_history
            
        return {
            **state,
            "cypher_errors": [error],
            "cypher_error_history": updated_history,
            "attempt": attempt,
            "steps": ["explain_failed"],
        }
    return {
        **state,
        "cypher_errors": None,
        "attempt": attempt,
        "steps": ["explain_passed"],
    }

@safe_node("directionality_correction")
def directionality_correction_node(state: OverallState) -> OverallState:
    """Applies directionality correction to the generated Cypher query. """

    pipeline = state["pipeline"]
    cypher = state.get("generated_cypher")

    corrected_directionally_cypher = pipeline.apply_directionaly_correction(cypher)
    if corrected_directionally_cypher == cypher:
        return {
            **state,
            "generated_cypher": cypher,
            "steps": ["directionality_not_corrected"]
        }
    return {
        **state,
        "generated_cypher": corrected_directionally_cypher,
        "steps": ["directionality_corrected"]
    }



def should_retry_after_execution_validation(state: OverallState) -> str:
    """Determines whether to retry after execution validation."""

    if state.get("error"):
        return "fail"

    if state.get("attempt", 1) > state["pipeline"].max_validation_attempts:
        return "max_attempts"

    if state.get("cypher_errors"):
        return "retry"
    
    return "continue"


def should_validate_after_directionality_correction(state: OverallState) -> str:
    """Determines whether to validate after directionality correction."""

    if state.get("error"):
        return "fail"

    if state["pipeline"].use_llm_validation:
        return "llm_validation"
    
    return "continue"

def should_retry_after_llm_validation(state: OverallState) -> str:
    """Determines whether to retry after LLM validation."""

    if state.get("error"):
        return "fail"
    
    # LLM validation doesn't track attempts - that's handled by explain_check
    # Just check if the validation passed or failed
    if state.get("cypher_valid", False):
        return "valid"
        
    if state.get("cypher_errors"):
        return "retry"

    return "retry"

    

def build_graph_qa_workflow() -> StateGraph:
    langgraph = StateGraph(OverallState, output=OutputState)

    # Add nodes
    langgraph.add_node("generate_cypher", generate_cypher_node)
    langgraph.add_node("execute_query", execute_query_node)
    langgraph.add_node("generate_response", generate_response_node)
    langgraph.add_node("explain_check", explain_check_node)
    langgraph.add_node("validate_cypher", validate_cypher_node)
    langgraph.add_node("correct_cypher", correct_cypher_node)
    langgraph.add_node("directionality_correction", directionality_correction_node)

    # Define edges
    langgraph.set_entry_point("generate_cypher")
    langgraph.add_conditional_edges(
        "generate_cypher",
        should_continue_or_fail,
        {
            "continue": "explain_check",
            "fail": END,
        },
    )

    # After validation, decide to execute, retry, or end
    langgraph.add_conditional_edges(
        "explain_check",
        should_retry_after_execution_validation,
        {
            "continue": "directionality_correction",  # If explain check passes, proceed to directionality correction
            "retry": "correct_cypher",
            "max_attempts": "execute_query",  # Proceed even if max attempts reached and still invalid
            "fail": END,
        },
    )

    langgraph.add_conditional_edges(
        "directionality_correction",
        should_validate_after_directionality_correction,
        {
            "continue": "execute_query",  # Proceed to execution
            "llm_validation": "validate_cypher",  # If validation is needed after directionality correction
            "fail": END,
        },
    )


    langgraph.add_conditional_edges(
        "validate_cypher",
        should_retry_after_llm_validation,
        {
            "valid": "execute_query",
            "retry": "correct_cypher",
            "fail": END,  # Handle potential error from validate_cypher
        },
    )

    langgraph.add_conditional_edges(
        "correct_cypher",
        should_continue_or_fail,
        {
            "continue": "explain_check",  # Loop back to validation after correction
            "fail": END,
        },
    )

    langgraph.add_edge("execute_query", END)


    # Optionally, if multi-step retrieval is enabled, fetch reaction context before generating response
    #langgraph.add_edge("execute_query", "fetch_reaction_context")
    #langgraph.add_edge("fetch_reaction_context", END)


    return langgraph.compile()




def build_graph_qa_workflow_cypher_generation() -> StateGraph:
    langgraph = StateGraph(OverallState, output=OutputState)

    # Add node
    langgraph.add_node("generate_cypher", generate_cypher_node)
    langgraph.add_node("explain_check", explain_check_node)


    # Define edges
    langgraph.set_entry_point("generate_cypher")

    langgraph.add_conditional_edges(
        "generate_cypher",
        should_continue_or_fail,
        {
            "continue": "explain_check",
            "fail": END,
        },
    )
    langgraph.add_edge("explain_check", END)

    return langgraph.compile()




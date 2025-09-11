
import os
import re
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Add the parent directory to sys.path to import from GReacRAG
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from data_loaders import load_json
from evaluation.analysis.plotting_utils import plot_analysis_heatmap


def arrow_points_to_named_node(cypher: str) -> dict:
    """Check if the Cypher query's arrow points to a node with a 'name' property. """



    FLAGS = re.IGNORECASE | re.DOTALL | re.VERBOSE

    #  ... -[:REACTS_IN|PRODUCES*..n]-> ( ... { name: "..." } ... )
    # ... -[:REACTS_IN|PRODUCES*..n]-> ( ... { name: "..." } ... ) or { name: variableName }
    NAME_ON_RIGHT = re.compile(r"""
    -\s*\[
    \s*:\s*REACTS_IN\|PRODUCES
    (?:\s*\*[^]]*)?            # optional *..n / *n / *a..b
    \]\s*->\s*
    \(\s*[^)]*\{[^}]*\bname\s*:\s*(?:(['"]).*?\1|[a-zA-Z_][a-zA-Z0-9_]*)[^}]*\}[^)]*\)
    """, FLAGS)

    # Good:  ( ... { name: "..." } ... ) <-[:REACTS_IN|PRODUCES*..n]- ... or { name: variableName }
    NAME_ON_LEFT  = re.compile(r"""
    \(\s*[^)]*\{[^}]*\bname\s*:\s*(?:(['"]).*?\1|[a-zA-Z_][a-zA-Z0-9_]*)[^}]*\}[^)]*\)\s*
    <-\s*\[
    \s*:\s*REACTS_IN\|PRODUCES
    (?:\s*\*[^]]*)?
    \]\s*-\s*
    """, FLAGS)

    # Bad (flipped):  ( {name} ) -[:...]-> ...
    FLIPPED_RIGHT = re.compile(r"""
    \(\s*[^)]*\{[^}]*\bname\s*:\s*(?:(['"]).*?\1|[a-zA-Z_][a-zA-Z0-9_]*)[^}]*\}[^)]*\)\s*
    -\s*\[
    \s*:\s*REACTS_IN\|PRODUCES
    (?:\s*\*[^]]*)?
    \]\s*->\s*
    """, FLAGS)

    # Bad (flipped):  ... <-[:...]- ( {name} )
    FLIPPED_LEFT  = re.compile(r"""
    <-\s*\[
    \s*:\s*REACTS_IN\|PRODUCES
    (?:\s*\*[^]]*)?
    \]\s*-\s*
    \(\s*[^)]*\{[^}]*\bname\s*:\s*(?:(['"]).*?\1|[a-zA-Z_][a-zA-Z0-9_]*)[^}]*\}[^)]*\)
    """, FLAGS)

    good = bool(NAME_ON_RIGHT.search(cypher) or NAME_ON_LEFT.search(cypher))
    flipped = bool(FLIPPED_RIGHT.search(cypher) or FLIPPED_LEFT.search(cypher))
    errors = []
    if not good:
        errors.append("Arrow does not point to a node with { name: ... }.")
    if flipped and not good:
        errors.append("Likely flipped: { name: ... } is on the wrong side of the arrow.")
    if not good:
        print(cypher)
    return {"ok": good, "errors": errors}



def undirected_traversal(cypher: str) -> bool:
    """Check if the Cypher query represents an undirected traversal."""
    # Look for patterns that indicate undirected traversal
    return re.search(r"->|<-", cypher) is None

def incorrect_entity_names(cypher: str, template: str, question: str) -> bool:
    try:
        mols = extract_mols(template, question)      # -> {'mol2': 'COc1ccc(CC(=O)Nc2sccc2-c2nnn(C)n2)cc1'}
        missing = check_mols_in_cypher(mols, cypher)
       
        return bool(missing)
    except Exception as e:
        print(f"  DEBUG: Exception in incorrect_entity_names: {e}")
        print(f"    Template: {template}")
        print(f"    Question: {question}")
        return False



def compile_mol_template(template: str) -> re.Pattern:
    """
    Turn a template with placeholders into a regex that only *captures* mol1/mol2.
    - {mol1}/{mol2} -> (?P<mol1>.+?)/(?P<mol2>.+?)
    - numeric placeholders like {n}, {steps} -> \d+
    - any other {placeholder} -> .*?  (not captured)
    Everything else is escaped literally.
    """
    NUMERIC_KEYS = {"n", "steps", "k", "num", "count"}

    out = []
    i = 0
    while i < len(template):
        if template[i] == "{":
            j = template.find("}", i + 1)
            if j == -1:  # unmatched, escape "{"
                out.append(re.escape(template[i]))
                i += 1
                continue
            key = template[i+1:j].strip()
            if key in ("mol1", "mol2"):
                out.append(f"(?P<{key}>.+?)")
            elif key in NUMERIC_KEYS:
                out.append(r"\d+")
            else:
                out.append(r".+?")  # ignore other placeholders
            i = j + 1
        else:
            out.append(re.escape(template[i]))
            i += 1
    return re.compile("".join(out), flags=re.DOTALL)

def extract_mols(template: str, question: str) -> Dict[str, str]:
    pat = compile_mol_template(template)
    m = pat.search(question.strip())
    if not m:
        raise ValueError("Question does not match the template (mol1/mol2 not found).")
    # Only return the ones actually present in the template
    vals = {}
    for k in ("mol1", "mol2"):
        try:
            v = m.group(k)
            if v is not None:
                vals[k] = v.strip()
        except IndexError:
            pass  # placeholder not in template
        except KeyError:
            pass
    return vals

def check_mols_in_cypher(mols: Dict[str, str], cypher: str) -> List[str]:
    """Return list of molecule strings missing verbatim from the cypher."""
    missing = []
    for k, v in mols.items():
        if v and v not in cypher:
            missing.append(v)
    return missing


def incorrect_context(intermediate_results, results) -> List[str]:

    if intermediate_results and (not results or not results[0]): #any(not it for it in results)):
        return True

    return False

def evaluate_multi_step_retrieved_results(retrieval_metrics, gt_data_input, gen_data_input, template_mapping, query_type=None):
    """
    Evaluate multi-step retrieved results to compute:
    1. Percentage of overall non-perfect F1 scores
    2. Percentage of individual errors (wrong directionality, incorrect entity names, incorrect context)
    3. Error coverage percentage
    """

  
    wrong_directionality = 0
    incorrect_entities = 0
    incorrect_context_count = 0
    invalid_queries = 0
    total_queries = 0
    imperfect_retrieval = 0
    explained_cases = 0
    N_total = 0
    incorrect_pathway_length = 0
    incorrect_number_of_paths_retrieved = 0
    undirected_traversal_count = 0
    # query_validity_rate = 0

    # gen_data = [gen_data_input[i:i+300] for i in range(0, len(gen_data_input), 300)]
    # gt_data = [gt_data_input[i:i+300] for i in range(0, len(gt_data_input), 300)]
    

    for qtype, type_comparison in retrieval_metrics.items():
        if query_type and qtype != query_type:
            continue

        # Get the corresponding template for this query type
        template = template_mapping.get(qtype)
        if template is None:
            print(f"Warning: No template found for query type '{qtype}'. Skipping...")
            continue
            
        print(f"Processing query type: {qtype}")
        # print(f"Template: {template}")
        
        rr = type_comparison['retrieved_results']
        f1 = np.array(rr['exact_path_f1']['raw_scores'])

        mask = f1 < 1.0  # Non-perfect F1 scores
        # print(sum(f1[mask]))
        path_length_match_scores = np.array(rr['path_length_match']['raw_scores'])
        path_count_match_scores = np.array(rr['path_count_match']['raw_scores'])

        # Get original indices for this query type
        original_indices = type_comparison.get('original_indices', [])
        
        print(f"{qtype}: {len(original_indices)} samples, F1 scores: {len(f1)}")
        
        # Check for size mismatch and skip if empty
        if len(f1) == 0:
            print(f"  WARNING: No F1 scores found for {qtype}, skipping...")
            continue
            
        if len(f1) != len(original_indices):
            print(f"  WARNING: Size mismatch for {qtype}: F1 scores ({len(f1)}) vs original indices ({len(original_indices)})")
            continue
            
        if len(path_length_match_scores) != len(f1):
            print(f"  WARNING: Size mismatch for {qtype}: path_length_match_scores ({len(path_length_match_scores)}) vs F1 scores ({len(f1)})")
            continue
        
        # Use original indices to get the correct data samples
        gen_samples = [gen_data_input[idx] for idx in original_indices]
        gt_samples = [gt_data_input[idx] for idx in original_indices]

        # Update totals
        N = len(f1)
        N_total += N
        imperfect_count = mask.sum()
        imperfect_retrieval += imperfect_count
        total_queries += imperfect_count

        # Skip if no imperfect cases
        if imperfect_count == 0:
            print(f"  No imperfect cases found for {qtype}")
            continue

        # Only process samples with imperfect F1 scores
        gen_samples_array = np.array(gen_samples)
        gt_samples_array = np.array(gt_samples)
        
        gen_arr = gen_samples_array[mask]
        gt_arr = gt_samples_array[mask]
        path_length_match_imperfect = path_length_match_scores[mask]
        path_count_match_imperfect = path_count_match_scores[mask]

        case_explained = np.zeros(imperfect_count, dtype=bool)  # Track explained cases for imperfect samples only

        for i, (gen_item, gt_item, path_length_match) in enumerate(zip(gen_arr, gt_arr, path_length_match_imperfect)):
            cypher = gen_item.get('generated_cypher', '')
            question = gen_item.get('question', '')
            results = gen_item.get('results', [])
            intermediate_results = gen_item.get('intermediate_results', [])
            
            # Error 1: Wrong directionality (arrow doesn't point to named node)
            direction_check = arrow_points_to_named_node(cypher)
            if not direction_check['ok']:
                wrong_directionality += 1
                case_explained[i] = True
            
            # Error 2: Incorrect entity names (molecules not found in cypher)
            try:
                if incorrect_entity_names(cypher, template, question):
                    incorrect_entities += 1
                    case_explained[i] = True
                    
            except (ValueError, AttributeError) as e:
                # Skip if template matching fails, but log it
                print(f"  DEBUG: Template matching failed for case {i}: {e}")
                print(f"    Template: {template}")
                print(f"    Question: {question[:100]}...")
                pass
            
            # Error 3: Incorrect context (has intermediate but no final results)
            if incorrect_context(intermediate_results, results):
                incorrect_context_count += 1
                case_explained[i] = True

            # Error 4: Invalid query (check if error occurred during execution)
            if "error_in_execute_query" in gen_item.get("steps", {}):
                invalid_queries += 1
                case_explained[i] = True

            # Error 5: Incorrect pathway length
            n = gt_item.get('n')
            if path_length_match == 0 or check_n_pattern_in_cypher(cypher, n):
                incorrect_pathway_length += 1
                case_explained[i] = True

            # Error 6: Check n pattern in Cypher query
            if path_count_match_imperfect[i] == 0:
               
                incorrect_number_of_paths_retrieved += 1
                case_explained[i] = True
 
            # # Error 7: Undirected traversal not handled
            if undirected_traversal(cypher):
                undirected_traversal_count += 1
                case_explained[i] = True



        # Add explained cases from this query type
        explained_cases += case_explained.sum()
        print(f"Query type {qtype} summary: {case_explained.sum()}/{imperfect_count} cases explained")

    # Calculate percentages
    final_results = {
        # "Task": query_type,
        "Retrieval Error Rate": imperfect_retrieval / N_total * 100 if N_total else 0.0,
        "Invalid Query Rate": invalid_queries / N_total * 100 if total_queries else 0.0,
        "Error Coverage": explained_cases / (total_queries) * 100 if total_queries else 0.0,
        "Wrong-endpoint Anchoring": wrong_directionality  if total_queries else 0.0,
        "Undirected Traversal": undirected_traversal_count if total_queries else 0.0,
        "Incorrect Entity Names": incorrect_entities  if total_queries else 0.0,
        "Incorrect Context": incorrect_context_count if total_queries else 0.0,
        "Incorrect Pathway Length": incorrect_pathway_length if total_queries else 0.0,

    }
    
    return final_results

def check_n_pattern_in_cypher(cypher: str, n_value: int) -> bool:
    """
    Check if the Cypher query contains the correct pattern for n value.
    Returns True if either '..n' or '= n' pattern is found with the correct n value.
    
    Args:
        cypher: The Cypher query string to check
        n_value: The expected n value from ground truth
        
    Returns:
        bool: True if correct pattern found, False otherwise
    """
    if not cypher or n_value is None:
        return False
    
    n_str = str(n_value)
    
    # Pattern 1: ..n (in path expressions like *..n or *1..n)
    #pattern_range = re.search(rf'\.\\.{re.escape(n_str)}(?!\d)', cypher)
    pattern_range = re.search(
        rf'(?:\.{{2}}|\*{{1,2}})\s*{re.escape(n_str)}(?!\d)',
        cypher
    )
    # Pattern 2: = n (in WHERE clauses or other comparisons)
    pattern_equals = re.search(rf'=\s*{re.escape(n_str)}(?!\d)', cypher)
    
    return bool(pattern_range or pattern_equals)

def plot_results_heatmap(results: dict, query_type: str = ""):
    """
    Create a heatmap visualization of the multi-step retrieval results.
    
    Args:
        results: Dictionary containing the evaluation results from evaluate_multi_step_retrieved_results
        query_type: Query type identifier for the plot title and filename
    """
    plot_analysis_heatmap(
        results=results,
        query_type=query_type,
        figsize=(9, 2.5),
        percentage_threshold=4,
        blank_row_indices=[2, 4],
        show_dual_sections=True,
        annotation_sizes={'top': 4, 'bottom': 4}
    )

if __name__ == "__main__":


    # Labels for the heatmap columns
    LEGEND_TEXT = [
       "ZS-P1", "ZS-P2",  "ZS-P3", "ZS-P4", "ZS-P5",
       "1S-P1-p", "1S-P2-p", "1S-P3-p", "1S-P4-p", "1S-P5-p",
       "1S-P1-i", "1S-P2-i", "1S-P3-i", "1S-P4-i", "1S-P5-i",
        "1D-R-P1", "1D-R-P2", "1D-R-P3", "1D-R-P4", "1D-R-P5",
       "1D-S-P1", "1D-S-P2", "1D-S-P3", "1D-S-P4", "1D-S-P5",
    ]


    # Load ground truth data
    template_path = "GReacRAG/evaluation/multi-hop/multi_hop_2stage.csv"
    template_df = pd.read_csv(template_path, sep=";")
    template_mapping = dict(zip(template_df['query_type'], template_df['question']))




    # Paths to generated results
    gen_paths = [
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/zero_shot/cypher_multi_prompt_optimization_gpt_1200_multi_step_zero_shot_0_minimal.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/zero_shot/cypher_multi_prompt_optimization_gpt_1200_multi_step_zero_shot_2_explicit_2_1_.json",

        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/zero_shot/cypher_multi_prompt_optimization_gpt_1200_multi_step_zero_shot_3_verbose_3.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/zero_shot/cypher_multi_prompt_optimization_gpt_1200_multi_step_zero-shot_4_entity_corrected.json_backfilled.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/zero_shot/cypher_multi_prompt_optimization_gpt_1200_multi_step_zero-shot_5_output_corrected.json_backfilled.json",

        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_static_prec/cypher_multi_prompt_optimization_gpt_1200_multi_step_static-few-shot_0_minimal.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_static_prec/cypher_multi_prompt_optimization_gpt_1200_multi_step_static-few-shot_2_explicit_2_1.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_static_prec/cypher_multi_prompt_optimization_gpt_1200_multi_step_static-few-shot_3_verbose_3.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_static_prec/cypher_multi_prompt_optimization_gpt_1200_multi_step_static-few-shot_4_entity.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_static_prec/cypher_multi_prompt_optimization_gpt_1200_multi_step_static-few-shot_5_output.json",


        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_static_interm/cypher_multi_prompt_optimization_gpt_1200_multi_step_static-few-shot_0_minimal.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_static_interm/cypher_multi_prompt_optimization_gpt_1200_multi_step_static-few-shot_2_explicit_2_1.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_static_interm/cypher_multi_prompt_optimization_gpt_1200_multi_step_static-few-shot_3_verbose_3.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_static_interm/cypher_multi_prompt_optimization_gpt_1200_multi_step_static-few-shot_4_entity.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_static_interm/cypher_multi_prompt_optimization_gpt_1200_multi_step_static-few-shot_5_output.json",

        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_dynamic_random/cypher_multi_prompt_optimization_gpt_1200_multi_step_dynamic-random-few-shot_0_minimal.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_dynamic_random/cypher_multi_prompt_optimization_gpt_1200_multi_step_dynamic-random-few-shot_2_explicit_2_1.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_dynamic_random/cypher_multi_prompt_optimization_gpt_1200_multi_step_dynamic-random-few-shot_3_verbose_3.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_dynamic_random/cypher_multi_prompt_optimization_gpt_1200_multi_step_dynamic-random-few-shot_4_entity.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_dynamic_random/cypher_multi_prompt_optimization_gpt_1200_multi_step_dynamic-random-few-shot_5_output.json",


        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_dynamic_semantic/cypher_multi_prompt_optimization_gpt_1200_multi_step_dynamic-similarity-few-shot_0_minimal.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_dynamic_semantic/cypher_multi_prompt_optimization_gpt_1200_multi_step_dynamic-similarity-few-shot_2_explicit_2_1.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_dynamic_semantic/cypher_multi_prompt_optimization_gpt_1200_multi_step_dynamic-similarity-few-shot_3_verbose_3.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_dynamic_semantic/cypher_multi_prompt_optimization_gpt_1200_multi_step_dynamic-similarity-few-shot_4_entity.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_dynamic_semantic/cypher_multi_prompt_optimization_gpt_1200_multi_step_dynamic-similarity-few-shot_5_output.json",
    ]


    # Paths to Retrieval Metrics
    gen_paths_metrics = [
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/zero_shot/cypher_multi_prompt_optimization_gpt_1200_multi_step_zero_shot_0_minimal_metrics.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/zero_shot/cypher_multi_prompt_optimization_gpt_1200_multi_step_zero_shot_2_explicit_2_1__metrics.json",

        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/zero_shot/cypher_multi_prompt_optimization_gpt_1200_multi_step_zero_shot_3_verbose_3_metrics.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/zero_shot/cypher_multi_prompt_optimization_gpt_1200_multi_step_zero_shot_4_entity_corrected.json_backfilled_metrics.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/zero_shot/cypher_multi_prompt_optimization_gpt_1200_multi_step_zero_shot_5_output_corrected.json_backfilled_metrics.json",


        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_static_prec/cypher_multi_prompt_optimization_gpt_1200_multi_step_static-few-shot_0_minimal_metrics.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_static_prec/cypher_multi_prompt_optimization_gpt_1200_multi_step_static-few-shot_2_explicit_2_1_metrics.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_static_prec/cypher_multi_prompt_optimization_gpt_1200_multi_step_static-few-shot_3_verbose_3_metrics.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_static_prec/cypher_multi_prompt_optimization_gpt_1200_multi_step_static-few-shot_4_entity_metrics.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_static_prec/cypher_multi_prompt_optimization_gpt_1200_multi_step_static-few-shot_5_output_metrics.json",


        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_static_interm/cypher_multi_prompt_optimization_gpt_1200_multi_step_static-few-shot_0_minimal_metrics.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_static_interm/cypher_multi_prompt_optimization_gpt_1200_multi_step_static-few-shot_2_explicit_2_1_metrics.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_static_interm/cypher_multi_prompt_optimization_gpt_1200_multi_step_static-few-shot_3_verbose_3_metrics.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_static_interm/cypher_multi_prompt_optimization_gpt_1200_multi_step_static-few-shot_4_entity_metrics.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_static_interm/cypher_multi_prompt_optimization_gpt_1200_multi_step_static-few-shot_5_output_metrics.json",


        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_dynamic_random/cypher_multi_prompt_optimization_gpt_1200_multi_step_dynamic-random-few-shot_0_minimal_metrics.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_dynamic_random/cypher_multi_prompt_optimization_gpt_1200_multi_step_dynamic-random-few-shot_2_explicit_2_1_metrics.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_dynamic_random/cypher_multi_prompt_optimization_gpt_1200_multi_step_dynamic-random-few-shot_3_verbose_3_metrics.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_dynamic_random/cypher_multi_prompt_optimization_gpt_1200_multi_step_dynamic-random-few-shot_4_entity_metrics.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_dynamic_random/cypher_multi_prompt_optimization_gpt_1200_multi_step_dynamic-random-few-shot_5_output_metrics.json",


        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_dynamic_semantic/cypher_multi_prompt_optimization_gpt_1200_multi_step_dynamic-similarity-few-shot_0_minimal_metrics.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_dynamic_semantic/cypher_multi_prompt_optimization_gpt_1200_multi_step_dynamic-similarity-few-shot_2_explicit_2_1_metrics.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_dynamic_semantic/cypher_multi_prompt_optimization_gpt_1200_multi_step_dynamic-similarity-few-shot_3_verbose_3_metrics.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_dynamic_semantic/cypher_multi_prompt_optimization_gpt_1200_multi_step_dynamic-similarity-few-shot_4_entity_metrics.json",
        "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_dynamic_semantic/cypher_multi_prompt_optimization_gpt_1200_multi_step_dynamic-similarity-few-shot_5_output_metrics.json",
    ]




    # Specify the query type to analyze (or None for all)

    #query_type  = "Reaction Chains Between Molecules"
    #query_type = "Reaction Chains to Target"
    #query_type = "Multi-step Precursor Identification"
    # query_type = "Intermediate Molecule Identification"
    query_type = None


    # Load ground truth data
    gt_path = "GReacRAG/evaluation/multi-hop/cypher_multi_hop_eval_300_corrected.json"
    gt_data = load_json(gt_path)

    results = {prompt: {} for prompt in LEGEND_TEXT}

    for gen_path_metric, gen_path_data, prompt in zip(gen_paths_metrics, gen_paths, LEGEND_TEXT):
        try:
       
        
            gen_data = load_json(gen_path_data)
            gen_data_metrics = load_json(gen_path_metric)

            print(f"Processing {prompt}")
            results[prompt] = evaluate_multi_step_retrieved_results(gen_data_metrics, gt_data, gen_data, template_mapping, query_type)

        except FileNotFoundError as e:
            print(f"File not found for {prompt}: {e}")
            continue
        except Exception as e:
            print(f"Error processing {prompt}: {e}")
            continue
   
    plot_results_heatmap(results, query_type)
import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import nltk
from neo4j import GraphDatabase
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
from zss import Node, simple_distance

nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)


from evaluation_util import compute_mean_and_variance

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))
from data_loaders import load_json, save_json_to_file

neo4j_config = load_json("GReacRAG/graph/config_neo4j.json")
URI = neo4j_config.get("NEO4J_URI")
AUTH = (neo4j_config.get("NEO4J_USERNAME"), neo4j_config.get("NEO4J_PASSWORD"))




def normalize_whitespace(query: str) -> str:
    query = re.sub(r'\s+', ' ', query)  # Collapse all whitespace
    return query.strip()


def tokenize_cypher_preserving_smiles(query):
    """
    Tokenize a Cypher query while preserving SMILES notation and complex strings.
    
    This function carefully tokenizes Cypher queries by identifying and preserving:
    - Quoted strings (both single and double quotes) 
    - Identifiers and keywords
    - Numbers
    - Individual symbols and punctuation
    
    Args:
        query (str): The Cypher query string to tokenize
        
    Returns:
        List[str]: A list of tokens extracted from the query, with quoted strings,
                  identifiers, numbers, and symbols preserved as separate tokens
    """
    # Match:
    # - Quoted strings in '...' or "..."
    # - Words (identifiers, keywords)
    # - Numbers
    # - Symbols and punctuation
    pattern = r"""(['"][^'"]*['"])|([A-Za-z_]+)|(\d+)|([^\s\w])"""
    
    # Extract all non-None matches and flatten
    matches = re.findall(pattern, query)
    return [token for group in matches for token in group if token]





def normalize_cypher_query(query: str) -> str:
    """
    Normalize a Cypher query by removing extra whitespace and formatting consistently.
    
    This function cleans up Cypher queries by:
    - Stripping leading and trailing whitespace
    - Removing extra whitespace from each line
    - Joining lines with consistent newline formatting
    
    Args:
        query (str): The Cypher query string to normalize
        
    Returns:
        str: The normalized Cypher query with consistent whitespace formatting
        
    Example:
        >>> normalize_cypher_query("  MATCH (n)  \\n   RETURN n  ")
        'MATCH (n)\\nRETURN n'
    """
    query = query.strip()

    query = query.strip()

    lines = [line.strip() for line in query.splitlines()]
    return '\n'.join(lines)




def get_explain_plan(query, uri=URI, auth=AUTH):
    driver = GraphDatabase.driver(uri, auth=auth)
    with driver.session() as session:
        try:
            plan = session.run(f"EXPLAIN {query}").consume().plan
            return plan
        
        except Exception as e:
           raise RuntimeError(f"Failed to get explain plan for query: {query}\nError: {e}")
        

def to_zss_tree(plan_node) -> Node:
    root = Node(plan_node['operatorType'])
    for child in plan_node.get('children', []):
        root.addkid(to_zss_tree(child))
    return root



def print_zss_tree(node: Node, depth=0):
    indent = "  " * depth
    print(f"{indent}- {node.label}" )
    for child in node.children:
        print_zss_tree(child, depth + 1)


def compare_plans(query1: str, query2: str):
    plan1 = get_explain_plan(query1)
    plan2 = get_explain_plan(query2)


    tree1 = to_zss_tree(plan1)
    tree2 = to_zss_tree(plan2)

    distance = simple_distance(tree1, tree2)

    return distance



def compute_tree_edit_distances(preds: List[str], refs: List[str], errors: List[str]) -> Dict[Tuple[int, int], int]:
    pred_plans = [get_explain_plan(q) for q, err in zip(preds, errors) if err is None]
    ref_plans = [get_explain_plan(q) for q, err in zip(refs, errors) if err is None]


    pred_trees = [to_zss_tree(plan) for plan in pred_plans]
    ref_trees = [to_zss_tree(plan) for plan in ref_plans]

    distances = []

    for i in range(len(pred_trees)):
        dist = simple_distance(pred_trees[i], ref_trees[i])
        distances.append(dist)
    
    return distances



# Syntax Evaluation Functions
def exact_match(pred: str, ref: str) -> float:
    """
    Calculate exact match score between predicted and reference strings.
    
    Compares two strings after stripping whitespace and returns 1.0 if they
    are identical, 0.0 otherwise. This is used as a strict evaluation metric
    for Cypher query correctness.
    
    Args:
        pred (str): The predicted string to compare
        ref (str): The reference (ground truth) string to compare against
        
    Returns:
        float: 1.0 if strings match exactly after whitespace normalization, 
               0.0 otherwise
    """
    return float(pred.strip() == ref.strip())

def compute_bleu_scores(preds, refs):
    """Compute BLEU scores for a list of predicted and reference Cypher queries.
    Args: 
    """
    smooth_fn = SmoothingFunction().method1
    return [
        sentence_bleu([tokenize_cypher_preserving_smiles(ref)], tokenize_cypher_preserving_smiles(pred), smoothing_function=smooth_fn) if pred and ref else 0.0
        #sentence_bleu([ref.split()], pred.split(), smoothing_function=smooth_fn)
        for pred, ref in zip(preds, refs)
    ]

def compute_meteor_scores(preds, refs):
    """Compute METEOR scores for a list of predicted and reference Cypher queries.
    Args:
        preds (List[str]): List of predicted Cypher queries.
        refs (List[str]): List of reference Cypher queries.
    Returns:
        List[float]: List of METEOR scores.
    """
    return [
        meteor_score([tokenize_cypher_preserving_smiles(ref)], tokenize_cypher_preserving_smiles(pred))
        for pred, ref in zip(preds, refs)
    ]


def compute_rouge_scores(preds, refs):
    """
    Compute ROUGE-L F1 scores for a list of predicted and reference Cypher queries.
    Args:
        preds (List[str]): List of predicted Cypher queries.
        refs (List[str]): List of reference Cypher queries.
    Returns:
        List[float]: List of ROUGE-L F1 scores.
    """
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)  # ← stemmer off for code
    return [
        scorer.score(
            " ".join(tokenize_cypher_preserving_smiles(ref)),
            " ".join(tokenize_cypher_preserving_smiles(pred))
        )['rougeL'].fmeasure
        for pred, ref in zip(preds, refs)
    ]


def evaluate_cypher_predictions(preds, refs, errors=None) -> Dict[str, Dict[str, float]]:
    print(f"Evaluating {len(preds)} predictions against {len(refs)} references.")
    preds = [normalize_cypher_query(p) if p else None for p in preds]
    refs = [normalize_cypher_query(r) for r in refs]
    
    exact_scores = [exact_match(p, r) for p, r in zip(preds, refs)]
    bleu_scores = compute_bleu_scores(preds, refs)
    meteor_scores = compute_meteor_scores(preds, refs)
    rouge_scores = compute_rouge_scores(preds, refs)


    return {
        "exact_match": compute_mean_and_variance(exact_scores),
        "bleu": compute_mean_and_variance(bleu_scores),
        "meteor": compute_mean_and_variance(meteor_scores),
        "rougeL_f1": compute_mean_and_variance(rouge_scores),
        "query_error_rate": sum(e is not None for e in errors) / len(errors) if errors else 0,
    }



if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate generated Cypher queries against ground-truth."
    )
    
    parser.add_argument("--gen-dir", required=True,
                        help="Folder that contains *generated* query JSON files")
    parser.add_argument("--out-dir", required=True,
                        help="Where to write the evaluation-metrics JSON")
    parser.add_argument("--gt-file", default="GReacRAG/evaluation/2-hop/cypher_2hop_eval_filled_1.json",
                        help="File that contains *ground truth* query JSON")
    parser.add_argument("--gt-cypher-key", default="cypher_query",
                help="JSON key that holds the ground-truth Cypher")
    args = parser.parse_args()


    gen_dir = Path(args.gen_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    gen_dir = Path(args.gen_dir).expanduser().resolve()

    gen_files = {f.stem: f for f in gen_dir.glob("*.json")}

    data_gt = load_json(args.gt_file)

    for gen_name, gen_file in gen_files.items():

        #data_gen = load_json("/Users/olgabunkova/Documents/MEP/GReacRAG/evaluation/2-hop/cypher_prompt_optimization/cypher_2hop_prompt_optimization_contextual_pc_1_4.json")
        data_gen = load_json(gen_file)
        print(f"Loaded {len(data_gen)} generated queries and {len(data_gt)} ground truth queries.")

        grouped_preds = defaultdict(list)
        grouped_refs = defaultdict(list)
        grouped_errors = defaultdict(list)

        for gen_item, gt_item in zip(data_gen, data_gt):
            
            query_type = gt_item.get("query_type") 
            pred_cypher = gen_item.get("generated_cypher")
            gt_cypher = gt_item.get(args.gt_cypher_key)



            grouped_preds[query_type].append(pred_cypher)
            grouped_refs[query_type].append(gt_cypher)
            grouped_errors[query_type].append(gen_item.get("error")) 

        results_per_query_type = {
        qtype: evaluate_cypher_predictions(preds, refs, errors)
        for qtype, preds, refs, errors in zip(
            grouped_preds.keys(),
            grouped_preds.values(),
            grouped_refs.values(),
            grouped_errors.values()
        )
        }
        
        print("Evaluation Results per Query Type:")
        print(results_per_query_type)

        save_json_to_file(results_per_query_type,  out_dir / f"{gen_file.stem}_metrics.json")

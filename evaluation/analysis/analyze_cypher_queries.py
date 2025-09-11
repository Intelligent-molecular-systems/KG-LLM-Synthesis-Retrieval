import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Add the parent directory to sys.path to import from GReacRAG
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from data_loaders import load_json

from evaluation.analysis.plotting_utils import plot_analysis_heatmap


def uses_with_clause(query: str) -> bool:
    return "WITH" in query.upper()



def extract_cypher_query(query: str) -> str:
    """
    Extracts the Cypher query from a string that may contain additional text.
    The Cypher query is expected to start with "cypher" followed by a newline.
    """
    pattern = r"cypher\n(.*)"
    match = re.search(pattern, query, re.DOTALL)
    if match:
        return match.group(1).strip()
    return query.strip()


RELATION_ORDER = ["USES_AGENT", "USES_SOLVENT", "PRODUCES", "REACTS_IN"]

def extract_relation_directions_dict(query: str) -> dict:
    """
    Extracts a mapping from relation name to set of directions ("left", "right")
    by checking only what comes after the closing bracket `]`.
    """
    pattern = r'\[\s*\w*:?([A-Z_]+)\s*\](->|-)'
    matches = re.findall(pattern, query)

    rel_dirs = defaultdict(list)
    for rel, arrow in matches:
        if rel not in RELATION_ORDER:
            continue
        direction = 'right' if arrow == '->' else 'left'
        rel_dirs[rel].append(direction)
    return dict(rel_dirs)


def is_same_edge_direction(gt_query: str, gen_query: str) -> bool:
    """
    Returns True if for every relation in RELATION_ORDER, the direction list
    (including order and duplicates) is exactly the same in GT and GEN queries.
    """
    gt_dirs = extract_relation_directions_dict(gt_query)
    gen_dirs = extract_relation_directions_dict(gen_query)
   
    for rel in RELATION_ORDER:
        gen_vals = gen_dirs.get(rel, [])
  
        if any(g in gt_dirs.get(rel, []) for g in gen_vals):
            continue
        else:   
            return False
        
    return True



def extract_ordered_relationships(query: str):
    # Step 1: Extract all MATCH / OPTIONAL MATCH lines
    match_lines = re.findall(r'(?:MATCH|OPTIONAL MATCH)[^\n;]+', query)

    rels = []
    for line in match_lines:
        # Step 2: Find all [:REL_TYPE] in the line
        rels_in_line = re.findall(r':([A-Z_]+)', line)
        rels.extend(rels_in_line)
    return rels

def check_relation_order(query: str):
    found_order = extract_ordered_relationships(query)
    filtered = [r for r in found_order if r in RELATION_ORDER]
    order_indices = [RELATION_ORDER.index(r) for r in filtered]
    is_correct_order = order_indices == sorted(order_indices)
    return filtered, is_correct_order

def is_same_clause_order(gt_query: str, gen_query: str):
    gt_order = extract_ordered_relationships(gt_query)
    gen_order = extract_ordered_relationships(gen_query)


    gt_filtered = [r for r in gt_order if r in RELATION_ORDER]
    gen_filtered = [r for r in gen_order if r in RELATION_ORDER]

    gt_indices = [RELATION_ORDER.index(r) for r in gt_filtered]
    gen_indices = [RELATION_ORDER.index(r) for r in gen_filtered]

    is_same_order = gt_indices == gen_indices

    return is_same_order

def retrieve_f1_scores(gen_data_metrics):
    """
    Extracts F1 scores from the generated data metrics.
    """
    f1_scores = []
    for key, type_comparison in gen_data_metrics.items():
        f1_scores.extend(type_comparison['retrieved_results']['micro_metric']['f1']['raw_scores'])
    

 
    return f1_scores


def extract_relation_aliases(query: str) -> dict:
    """
    Extracts relationship aliases for RELATION_ORDER.
    Returns a mapping: RELATION_NAME -> alias (or None if no alias used).
    If a relation appears multiple times with different aliases, only the first is kept.
    """
    pattern = r'-\[\s*(\w*)\s*:\s*(' + '|'.join(RELATION_ORDER) + r')\s*\]'
    matches = re.findall(pattern, query)

    return [alias if alias else None for alias, rel in matches]

def extract_all_aliases(query: str) -> dict:
    """
    Extracts aliases of:
      - Nodes labeled :Molecule or :Reaction
      - Relationships with alias (e.g. -[rel:TYPE]-)
      - RETURN / WITH aliases defined via AS
    """
    # Node aliases directly before :Molecule or :Reaction
    node_matches = re.findall(r'\(\s*(\w+)\s*:(Molecule|Reaction)\b', query)

    # Relationship aliases: -[alias:RELATION]->
    rel_matches = extract_relation_aliases(query)
    # Aliases in RETURN/ WITH clauses: ... AS alias
    return_aliases = re.findall(r'\bAS\s+([a-zA-Z_][\w]*)', query, flags=re.IGNORECASE)

    return {
        "node_aliases": {alias for alias, label in node_matches},
        "rel_aliases": set(rel_matches),
        "return_aliases": set(return_aliases),
    }
    
def extract_all_aliases(query: str) -> dict:
    """
    Extracts aliases of:
      - Nodes labeled :Molecule or :Reaction
      - Relationships with alias (e.g. -[rel:TYPE]-)
      - RETURN / WITH aliases defined via AS
    """
    # Node aliases directly before :Molecule or :Reaction
    node_matches = re.findall(r'\(\s*(\w+)\s*:(Molecule|Reaction)\b', query)

    # Relationship aliases: -[alias:RELATION]->
    rel_matches = extract_relation_aliases(query)
    # Aliases in RETURN/ WITH clauses: ... AS alias
    return_aliases = re.findall(r'\bAS\s+([a-zA-Z_][\w]*)', query, flags=re.IGNORECASE)

    return {
        "node_aliases": {alias for alias, label in node_matches},
        "rel_aliases": set(rel_matches),
        "return_aliases": set(return_aliases),
    }

def are_aliases_different(gt_query: str, gen_query: str):
    gt_aliases = extract_all_aliases(gt_query)
    gen_aliases = extract_all_aliases(gen_query)

    node_diff = gt_aliases["node_aliases"] != gen_aliases["node_aliases"]
    rel_diff = gt_aliases["rel_aliases"] != gen_aliases["rel_aliases"]
    return_diff = gt_aliases["return_aliases"] != gen_aliases["return_aliases"]

    return node_diff or rel_diff or return_diff






if __name__ == "__main__":


   
    LEGEND_TEXT = [
        "ZS-P1", "ZS-P2", "ZS-P3", "ZS-P4", "ZS-P5",
        "1S-P1", "1S-P2", "1S-P3", "1S-P4", "1S-P5",
        "1D-R-P1", "1D-R-P2", "1D-R-P3", "1D-R-P4", "1D-R-P5",
        "1D-S-P1", "1D-S-P2", "1D-S-P3", "1D-S-P4", "1D-S-P5",
    ]


    labels = ["1_1", "1_2", "1_3", "1_4", "2_0"]

    gt_path = "GReacRAG/evaluation/2-hop/cypher_2hop_eval_200_corrected.json"
    gt_data = load_json(gt_path)
    title = "1-Shot"

    gen_paths = [
        f"GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_experiments/zero_shot/classic_style/cypher_2hop_prompt_optimization_gpt_1200_{i}.json"
        for i in labels
    ] + [
        f"GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_experiments/few_shot/1shot_static/cypher_2hop_prompt_optimization_gpt_1200_1shot_static_{i}.json"
        for i in labels
    ] + [
        f"GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_experiments/few_shot/1shot_dynamic_random/cypher_2hop_prompt_optimization_gpt_1200_1shot_dynamic_random_{i}.json"
        for i in labels
    ] + [
        f"GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_experiments/few_shot/1shot_dynamic_semantic/cypher_2hop_prompt_optimization_gpt_1200_1shot_dynamic_semantic_{i}.json"
        for i in labels
    ]

    gen_paths_metrics = [
    f"GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/zero_shot/classic_style/normalized/cypher_2hop_prompt_optimization_gpt_1200_{i}_metrics.json"
    for i in labels
] + [
    f"GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_static/cypher_2hop_prompt_optimization_gpt_1200_1shot_static_{i}_metrics.json"
    for i in labels
] + [
    f"GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_dynamic_random/cypher_2hop_prompt_optimization_gpt_1200_1shot_dynamic_random_{i}_metrics.json"
    for i in labels
] + [
    f"GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_dynamic_semantic/cypher_2hop_prompt_optimization_gpt_1200_1shot_dynamic_semantic_{i}_metrics.json"
    for i in labels
]

    results = {prompt: {} for prompt in LEGEND_TEXT}

    
    for gen_path, gen_path_metric, prompt in zip(gen_paths, gen_paths_metrics, LEGEND_TEXT):
        print(f"Processing {prompt}...")    
        gen_data = load_json(gen_path)  
        gen_data_metrics = load_json(gen_path_metric)

        f1_scores = retrieve_f1_scores(gen_data_metrics)

        correct_queries_total = 0
        with_order = 0
        diff_edge_dir = 0
        diff_clause_order = 0
        diff_aliases = 0


        for gt_item, gen_item, f1_score in zip(gt_data, gen_data, f1_scores):
            gt_item['cypher_query'] = extract_cypher_query(gt_item['cypher_query'])
            gen_item['generated_cypher'] = extract_cypher_query(gen_item['generated_cypher'])


            if f1_score==1:
                correct_queries_total += 1
                diff_clause_order += 1 if not is_same_clause_order(gt_item['cypher_query'], gen_item['generated_cypher']) else 0
                diff_edge_dir += 1 if not is_same_edge_direction(gt_item['cypher_query'], gen_item['generated_cypher']) else 0
                with_order += 1 if uses_with_clause(gt_item['cypher_query']) == uses_with_clause(gen_item['generated_cypher']) else 0
                diff_aliases += 1 if are_aliases_different(gt_item['cypher_query'], gen_item['generated_cypher']) else 0    

        results[prompt] = {
            #"f1=1": correct_queries_total,
            "Aliases": diff_aliases / correct_queries_total * 100 if correct_queries_total > 0 else 0,
            "WITH clause": with_order / correct_queries_total * 100 if correct_queries_total > 0 else 0,
            "Edge Directionality": diff_edge_dir / correct_queries_total * 100 if correct_queries_total > 0 else 0,
            "Clause Order": diff_clause_order / correct_queries_total * 100 if correct_queries_total > 0 else 0,

        }

    with open("GReacRAG/evaluation/visualization/cypher_query_analysis.json", "w") as f:
        json.dump(results, f, indent=4)

    # Use shared plotting function
    plot_analysis_heatmap(
        results=results,
        title=title,
        figsize=(12, 4),
        show_dual_sections=False,
        annotation_sizes={'default': 5}
    )


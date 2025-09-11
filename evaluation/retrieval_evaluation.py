import os
import sys

from collections import defaultdict
from typing import Any, Dict, List
import re
import unicodedata


import numpy as np
import torch
from sentence_transformers import SentenceTransformer, util
from evaluation_util import compute_mean_and_variance

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))
from data_loaders import load_json, save_json_to_file

from nltk.stem import PorterStemmer


_model = SentenceTransformer(
    "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
)

MATCHED_TYPES = {
    "precursors": "reactants",
    "direct_precursors": "reactants",
    "DirectPrecursors": "reactants",
    "precursor": "reactants",

}

def compute_prf1j(preds, refs):
    """Computes precision, recall, and F1 score for two sets of predictions and references.
     Args:
        preds (List[str]): List of predicted items.
        refs (List[str]): List of reference (ground truth) items.
    Returns:
        Dict[str, float]: A dictionary containing precision, recall, F1 score, and J"""
   
    
    pred_set = set(preds)
    gt_set = set(refs)

    if not pred_set and not gt_set:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "jaccard": 1.0}

    if not pred_set:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "jaccard": 0.0}

    tp, fp, fn = count_tp_fp_fn(preds, refs)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
    jaccard = tp / len(pred_set | gt_set) if (pred_set | gt_set) else 0.0

    return {"precision": precision, "recall": recall, "f1": f1, "jaccard": jaccard}


def count_tp_fp_fn(preds, refs):
    """Return true-positive, false-positive, false-negative counts.
    Args:
        preds (List[str]): List of predicted items.
        refs (List[str]): List of reference (ground truth) items.
    Returns:
        Tuple[int, int, int]: A tuple containing counts of (TP, FP, FN)."""
    pred_set = set(preds)
    gt_set = set(refs)
    tp = len(pred_set & gt_set)
    fp = len(pred_set - gt_set)
    fn = len(gt_set - pred_set)
    return tp, fp, fn


def extract_retrieved_result_dicts(data) -> list:
    """Recursively collects all dicts from nested lists of retrieved data."""
    reactions = []
    
    if isinstance(data, dict):
        flat_dict = {}
        for k, v in data.items():
            if isinstance(v, list) and any(isinstance(i, list) for i in v):
                flat_dict[k] = [
                    item
                    for sublist in v
                    for item in (sublist if isinstance(sublist, list) else [sublist])
                ]
            else:
                flat_dict[k] = v
        reactions.append(flat_dict)
    elif isinstance(data, list):
        for item in data:
            reactions.extend(extract_retrieved_result_dicts(item))
    return reactions


def flatten_retrieved_results_by_key(
    retrieved_rows: List[Dict[str, Any]],
) -> Dict[str, List]:
    """Flatten retrieved results by keys, merging lists of values."""
    reactions = extract_retrieved_result_dicts(retrieved_rows)
    flat = defaultdict(list)
    for r in reactions:
        for k, v in r.items():
            
            if isinstance(v, list):
                if not v:
                    flat[k] = []
                    continue

                for item in v:
                    if isinstance(item, dict) and 'name' in item:
                        flat[k].append(item['name'])
                    elif isinstance(item, (str, float)):
                        flat[k].append(item)
                # flat[k].extend(v)
            elif isinstance(v, float) or v is None:
                flat[k].append(v)

            elif "type" not in k.lower() and isinstance(v, str):
                flat[k].append(v)

          
          
    return flat



    

def to_snake(s: str) -> str:
    _RE_ACRONYM_TO_WORD = re.compile(r'([A-Z]+)([A-Z][a-z])')
    _RE_LOWER_TO_ACRONYM = re.compile(r'([a-z0-9])([A-Z]{2,})(?=$|[^a-z])') 
    _RE_LOWER_TO_UPPER   = re.compile(r'([a-z0-9])([A-Z])')   

    s = unicodedata.normalize("NFKC", s).strip()
    s = re.sub(r'[\s\-]+', '_', s)                # spaces/hyphens -> underscore
    s = _RE_ACRONYM_TO_WORD.sub(r'\1_\2', s)      # split ACRONYM+Word
    s = _RE_LOWER_TO_ACRONYM.sub(r'\1_\2', s)     # split lower+ACRONYM
    s = _RE_LOWER_TO_UPPER.sub(r'\1_\2', s)       # split lower+Upper
    s = s.lower()
    s = re.sub(r'_+', '_', s).strip('_')          # collapse/trim underscores
    return s

def normalize_key(key: str) -> str:
    """
    Normalize a key by:
    - Lowercasing
    - Removing suffixes like '_names', '_name', 'names', 'name'
    - Stripping leading/trailing whitespace
    """
    key = to_snake(key)
    key = re.sub(r'(?:_?names?)$', '', key)
    return key


def stem(word, stemmer):
    return stemmer.stem(word.lower())

def is_yield_key(s: str) -> bool:
        return "yield" in normalize_key(s)

def match_pred_to_gt_keys(pred_keys, gt_keys, threshold=0.93):
    """
    Match predicted keys to ground truth keys based on cosine similarity
    using an efficient matrix-based approach.
    """

    mapping = {pred_key: None for pred_key in pred_keys}
    unmatched_pred_keys1 = []
    remaining_gt_keys = set(gt_keys)



    normalized_pred_keys = {pred_key: normalize_key(pred_key) for pred_key in pred_keys}

    # -------- PASS 1.1: exact normalized (consume) --------
    for pred_key in pred_keys:
        k = normalized_pred_keys[pred_key]

        if pred_key in remaining_gt_keys:
            gt_match = pred_key
        elif k in remaining_gt_keys:
            gt_match = k
        elif is_yield_key(pred_key) and "target_yield" in remaining_gt_keys:
            gt_match = "target_yield"
        else:
            unmatched_pred_keys1.append(pred_key)
            continue
            
        mapping[pred_key] = gt_match
        remaining_gt_keys.discard(gt_match) # removes if exists, else does nothing


    # -------- PASS 1.2: synonym normalized (consume) --------
    unmatched_pred_keys2 = []
    for pred_key in unmatched_pred_keys1:
        k = normalized_pred_keys[pred_key]
        if k in MATCHED_TYPES and MATCHED_TYPES[k] in remaining_gt_keys:
            gt_match = MATCHED_TYPES[k]
            mapping[pred_key] = gt_match
            remaining_gt_keys.discard(gt_match)
        else:
            unmatched_pred_keys2.append(pred_key)



    stemmer = PorterStemmer()
    gt_stems_lookup = {stem(gt_key, stemmer): gt_key for gt_key in remaining_gt_keys}


    # -------- PASS 2: stem (many-to-one; do NOT consume) --------
    unmatched_pred_keys3 = []
    for pk in unmatched_pred_keys2:
        pk_stem = stem(normalized_pred_keys[pk], stemmer)
            
        if pk_stem in gt_stems_lookup:
            # tie-breaker: first GT with the same stem
            mapping[pk] = gt_stems_lookup[pk_stem]
        else:
            unmatched_pred_keys3.append(pk)


    if not unmatched_pred_keys3 or not remaining_gt_keys:
        return mapping
    


    # -------- PASS 3: embeddings (many-to-one; do NOT consume) --------
    
    # Encode unmatched pred keys and remaining gt keys ONCE
    gt_list = list(remaining_gt_keys)
    pred_embs = _model.encode(unmatched_pred_keys3, convert_to_tensor=True)
    gt_embs = _model.encode(gt_list, convert_to_tensor=True)

    # Compute the cosine similarity matrix between all pairs
    cos_sim_matrix = util.cos_sim(pred_embs, gt_embs)

    
    # Allow many-to-one matching for ground truth keys to predicted keys
    for i, pred_key in enumerate(unmatched_pred_keys3):
        similarities = cos_sim_matrix[i]
        max_score, max_idx = similarities.max(dim=0)
        
        if max_score < threshold:
            continue  # skip if similarity too low

        gt_key = gt_list[max_idx.item()]
        #if ("yield" in pred_key and "yield" in gt_key) or ("yield" not in pred_key):
        if ("yield" not in pred_key):
            mapping[pred_key] = gt_key

    return mapping

def evaluate_result_by_flattend_keys(pred_flat, gt_flat, KEY_MATCH_DICT, KEY_UNMATCH_DICT, threshold=0.93):
    """Evaluate results by matching flattened keys from predictions and ground truth."""
    key_matches = match_pred_to_gt_keys(
        list(pred_flat.keys()), list(gt_flat.keys()), threshold
    )

    merged_preds_by_gt = {gt_key: None for gt_key in gt_flat.keys()}
    context_key_completeness_scores = defaultdict(int)

    flag = False


    for pred_key, gt_key in key_matches.items():

        if gt_key is not None:

            # Co-product handling
            # if gt_key == 'product' and len(pred_vals) != len(gt_flat[gt_key]):
            #     print(f"Co-product mismatch for key: {pred_key} with gt_key: {gt_key}")
            #     gt_flat['products'] = gt_flat[gt_key] + gt_flat['products']
            #     gt_flat.pop(gt_key, None)
            #     gt_key = 'products'

            KEY_MATCH_DICT[gt_key].add(pred_key)
            pred_vals = pred_flat[pred_key]
            merged_preds_by_gt[gt_key] = pred_vals

            if (pred_vals and gt_flat[gt_key]) or (not pred_vals and not gt_flat[gt_key]):
                context_key_completeness_scores[gt_key] = 1

            else:
                context_key_completeness_scores[gt_key] = 0
             


        else:
            KEY_UNMATCH_DICT[pred_key]+=1
            print(f"Unmatched key: {pred_key}")

    for gt_key, matched in merged_preds_by_gt.items():
        if matched is None:
      
            merged_preds_by_gt[gt_key] = []
            context_key_completeness_scores[gt_key] = -1

   

    prf1_per_key = defaultdict(dict)
    

    matched_scores = []

    TP = FP = FN = 0

    for gt_key, pred_vals in merged_preds_by_gt.items():

        gt_vals = gt_flat.get(gt_key, [])
        try:
            
            # if isinstance(pred_vals, list) and 'name' in pred_vals[0]:
            #     pred_vals = [pred_vals[0]['name']]

            score = compute_prf1j(pred_vals, gt_vals)
            prf1_per_key[gt_key] = score


            tp, fp, fn = count_tp_fp_fn(pred_vals, gt_vals)
            TP += tp
            FP += fp
            FN += fn
            matched_scores.append(score)
        except Exception as e:
            prf1_per_key[gt_key] = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "jaccard": 0.0}
            print(f"Error computing metrics for {gt_key}:{pred_vals} {e}")
  

    # Calculate the final metrics for both scenarios
    matched_metric = compute_macro_mean(matched_scores)
    micro_metric = compute_micro_mean(TP, FP, FN)
  


    return {
        "macro_matched_metric": matched_metric,
        "micro_metric": micro_metric,
        "metric_per_key": prf1_per_key,
        "context_key_completeness": context_key_completeness_scores,
    }

def compute_micro_mean(TP_total, FP_total, FN_total):
    """Compute micro-averaged precision, recall, and F1 score."""
    precision = TP_total / (TP_total + FP_total) if (TP_total + FP_total) > 0 else 0.0
    recall = TP_total / (TP_total + FN_total) if (TP_total + FN_total) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    jaccard = (
        TP_total / (TP_total + FP_total + FN_total)
        if (TP_total + FP_total + FN_total) > 0
        else 0.0
    )

    return {"precision": precision, "recall": recall, "f1": f1, "jaccard": jaccard}


def compute_macro_mean(scores_list):
    if not scores_list:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "jaccard": 0.0}
    macro_scores = {
        key: np.mean([s[key] for s in scores_list]) for key in scores_list[0]
    }
    return macro_scores


def evaluate_retrieved_results(all_preds, all_gts, KEY_MATCH_DICT, KEY_UNMATCH_DICT) -> Dict[str, Dict[str, float]]:
    """Evaluate retrieved results by computing average and variance for each metric."""

    # global KEY_MATCH_DICT, KEY_UNMATCH_DICT
    score_types = ["macro_matched_metric", "micro_metric"]
    metrics = ["precision", "recall", "f1"]

    # 1. More concise initialization using a dictionary comprehension.
    score_collectors = {stype: {m: [] for m in metrics} for stype in score_types}
    metric_per_key = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    context_key_completeness = defaultdict(list)
    

    # 2. The main processing loop remains the same for clarity, as it performs I/O-like operations.
    for pred, gt in zip(all_preds, all_gts):
        pred_flat = flatten_retrieved_results_by_key(pred)
        gt_flat = flatten_retrieved_results_by_key(gt)
    
 

        dual_scores = evaluate_result_by_flattend_keys(pred_flat, gt_flat, KEY_MATCH_DICT, KEY_UNMATCH_DICT)

        # Append scores to the collectors
        for stype in score_types:
            for m in metrics:
                score_collectors[stype][m].append(dual_scores[stype][m])

        for gt_key, score in dual_scores['metric_per_key'].items():
            for m in metrics:
                metric_per_key[gt_key][m]['raw_scores'].append(score[m])

        for gt_key, completeness in dual_scores['context_key_completeness'].items():
            context_key_completeness[gt_key].append(completeness)


 
    # 3. More concise final aggregation using a nested dictionary comprehension.
    # This replaces the final two nested for-loops with a single statement.
    final_results = {
        stype: {
            metric: compute_mean_and_variance(scores)
            for metric, scores in metric_lists.items()
        }

        for stype, metric_lists in score_collectors.items()
    }

    final_results["metric_per_key"] = metric_per_key
   



    incomplete_keys_mean = {
        k: v.count(0) / len([x for x in v if x != -1]) if any(x != -1 for x in v) else 0
        for k, v in context_key_completeness.items()
    }
    missing_context_mean = {
        k: v.count(-1) / len(v) if v else 0
        for k, v in context_key_completeness.items()
    }

    final_results["context_key_completeness"] = context_key_completeness

    final_results["context_key_completeness_mean"] = {
        "incomplete_keys": incomplete_keys_mean,
        "missing_context": missing_context_mean,
    }


    keys = {
        "matched_keys": {k: list(v) for k, v in KEY_MATCH_DICT.items()},
        "unmatched_keys": KEY_UNMATCH_DICT #{k: list(v) for k, v in KEY_UNMATCH_DICT.items()},
    }
    return final_results, keys


if __name__ == "__main__":
    # Example usage
    gts =[
      {
        "reaction_id": 58874,
        "product": "O=C1N(CCCCN2CCN(c3nsc4cc(Cl)ccc34)CC2)CSC12CCCCC2",
        "reactants": [
          "O=S1CN(CCCCBr)CC12CCCCC2",
          "O=C([O-])[O-]",
          "Clc1ccc2c(N3CCNCC3)nsc2c1"
        ],
        "agents": [
          "[Na+]",
          "[K+]",
          "[I-]"
        ],
        "solvents": [
          "CC#N"
        ],
        "co_products": [
          "Cl"
        ]
      }
    ]
    preds = [
            {
                "reactionId": 58874,
                "reactionType": "Reaction",
                "reactants": [],
                "agentNames": [
                    "[Na+]",
                    "[K+]",
                    "[I-]"
                ],
                "solvents": [
                    "CC#N"
                ],
                "co-products": [
                    "Cl"
                ]
            }
    ]
    query_types = ["Single Synthesis Output"]

    results, keys = evaluate_retrieved_results(preds, gts, defaultdict(set), defaultdict(int))
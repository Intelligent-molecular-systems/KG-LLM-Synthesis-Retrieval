
def _shared_prefix_len(a, b):
    k = 0
    for x, y in zip(a, b):
        if x == y:
            k += 1
        else:
            break
    return k

def _shared_suffix_len(a, b):
    k = 0
    for x, y in zip(reversed(a), reversed(b)):
        if x == y:
            k += 1
        else:
            break
    return k

def _best_pred_to_gt_prefix_recall(pred_paths, gt_paths):
    """
    Order-sensitive PREFIX overlap.
    For each predicted path p, score max_{g in GT} LCP(p,g)/len(g),
    then average over predicted paths.
    """
    P = [p for p in set(pred_paths) if p]
    G = [g for g in set(gt_paths)  if g]
    if not P or not G: return 0.0

    scores = []
    for p in P:
        best = 0.0
        for g in G:
            k = _shared_prefix_len(p, g)
            if g: best = max(best, k / len(g))
        scores.append(best)
    return sum(scores) / len(scores)

def _best_pred_to_gt_suffix_recall(pred_paths, gt_paths):
    """
    Order-sensitive SUFFIX overlap.
    For each predicted path p, score max_{g in GT} LCSuf(p,g)/len(g),
    then average over predicted paths.
    """
    P = [p for p in set(pred_paths) if p]
    G = [g for g in set(gt_paths)  if g]
    if not P or not G: return 0.0

    scores = []
    for p in P:
        best = 0.0
        for g in G:
            k = _shared_suffix_len(p, g)
            if g: best = max(best, k / len(g))
        scores.append(best)
    return sum(scores) / len(scores)

def _best_pred_to_gt_prefix_or_suffix_recall(pred_paths, gt_paths):
    """
    Convenience: for each pred path, take the better of prefix or suffix recall.
    """
    P = [p for p in set(pred_paths) if p]
    G = [g for g in set(gt_paths)  if g]
    if not P or not G: return 0.0

    scores = []
    for p in P:
        best = 0.0
        for g in G:
            if not g: continue
            k_pref = _shared_prefix_len(p, g) / len(g)
            k_suff = _shared_suffix_len(p, g) / len(g)
            best = max(best, k_pref, k_suff)
        scores.append(best)
    return sum(scores) / len(scores)


def evaluate_multi_step_retrieval(all_preds, all_gts):
    precision_scores = []
    recall_scores = []
    f1_scores = []
    path_length_match_scores = []
    jaccard_scores = []
    exact_match_accuracy_scores = []
    path_count_matches = []

    for pred, gt in zip(all_preds, all_gts):
        if not pred:
   
            precision_scores.append(0.0)
            recall_scores.append(0.0)
            f1_scores.append(0.0)
            path_length_match_scores.append(-1)  # Nothing was returned
            path_count_matches.append(-1)  # No paths to
            jaccard_scores.append(0)
            continue

        
        # pred_pathways = [
        #     tuple([node['id'] for node in list(record.values())[0] if isinstance(node, dict) and 'id' in node])
        #     for record in pred
        # ]
    

        pred_pathways = []
        for record in pred:
            record_value = None
            for value in record.values():
                if isinstance(value, list) and value and isinstance(value[0], dict) and 'id' in value[0]:
                    record_value = value
                    break
            
            if record_value:
                pathway = tuple(node['id'] for node in record_value if isinstance(node, dict) and 'id' in node)
                pred_pathways.append(pathway)
            else:
                pred_pathways.append(tuple())  

        # Remove duplicate tuples while preserving order
        pred_pathways = list(dict.fromkeys(pred_pathways))

        gt_pathways = [
            tuple([node['id'] for node in list(record.values())[0]])
            for record in gt
        ]
        
        # Remove duplicate tuples while preserving order
        gt_pathways = list(dict.fromkeys(gt_pathways))
        
   
      
        # Calculate path length match metric
        # -1 if nothing was returned or all are empty tuples
        # 0 if tuples are non-empty but not of equal length
        # 1 if tuples are of the same size
        # if not pred_pathways or not gt_pathways or len(pred_pathways[0]) == 0 or len(gt_pathways[0]) == 0:
    
        if not pred_pathways or len(pred_pathways[0]) == 0 or len(gt_pathways[0]) == 0:
            path_length_match_score = -1
        else:
            # Check if first predicted pathway has same length as first ground truth pathway
            if len(pred_pathways[0]) == len(gt_pathways[0]):
                path_length_match_score = 1
            else:
                path_length_match_score = 0

        path_length_match_scores.append(path_length_match_score)
        
        if not pred_pathways or len(pred_pathways[0]) == 0:
            path_count_match_score = -1

        elif len(pred_pathways) == len(gt_pathways):
            path_count_match_score  = 1
        
        else:   
            path_count_match_score = 0 
       
        path_count_matches.append(path_count_match_score)

        # Keep as lists to preserve order, but convert to sets for efficient intersection
        # The tuples themselves preserve the order of nodes within each pathway
        # Alternative: could use list operations but sets are more efficient for large datasets
        pred_set = set(pred_pathways)
        gt_set = set(gt_pathways)

        true_positives = len(pred_set & gt_set)
        precision = true_positives / len(pred_set) if pred_set else 0.0
        recall = true_positives / len(gt_set) if gt_set else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        jaccard = _best_pred_to_gt_prefix_or_suffix_recall(pred_pathways, gt_pathways)

        
        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)
        jaccard_scores.append(jaccard)
       
        exact_match_accuracy_scores.append(1.0 if true_positives == len(pred_set) == len(gt_set) else 0.0)


    return {
        "exact_path-set_accuracy": {
            "mean": sum(exact_match_accuracy_scores) / len(exact_match_accuracy_scores) if exact_match_accuracy_scores else 0.0,
            "raw_scores": exact_match_accuracy_scores
        },
        "partial_path_recall": {
            "mean": sum(jaccard_scores) / len(jaccard_scores) if jaccard_scores else 0.0,
            "raw_scores": jaccard_scores
        },
        "exact_path_precision": {
            "mean": sum(precision_scores) / len(precision_scores) if precision_scores else 0.0,
            "raw_scores": precision_scores
        },
        "exact_path_recall": {
            "mean": sum(recall_scores) / len(recall_scores) if recall_scores else 0.0,
            "raw_scores": recall_scores
        },
        "exact_path_f1": {
            "mean": sum(f1_scores) / len(f1_scores) if f1_scores else 0.0,
            "raw_scores": f1_scores
        },
        "path_length_match": {
            "mean": sum(path_length_match_scores) / len(path_length_match_scores) if path_length_match_scores else 0.0,
            "raw_scores": path_length_match_scores
        },
        "path_count_match": {
            "mean": sum(path_count_matches) / len(path_count_matches) if path_count_matches else 0.0,
            "raw_scores": path_count_matches
        }
    }



if __name__ == "__main__":



    gen = [[{'reaction_nodes': [{'id': 283461, 'type': 'Reaction'}, {'id': 243507, 'type': 'Reaction'}]}]]
    gt = [[{'reaction_nodes': [{'id': 283461, 'type': 'Reaction'}]}]]
    results = evaluate_multi_step_retrieval(gen, gt)


    print("Precision:", results['exact_path_precision']['mean'])
    print("Recall:", results['exact_path_recall']['mean'])
    print("F1 Score:", results['exact_path_f1']['mean'])
    print("Path Length Match:", results['path_length_match']['mean'])
    print("Jaccard:", results['node_level_jaccard']['mean'])
    print("Exact Match Accuracy:", results['exact_path_set_accuracy']['mean'])
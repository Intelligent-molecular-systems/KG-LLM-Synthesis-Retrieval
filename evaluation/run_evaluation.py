import argparse
from collections import defaultdict
from pathlib import Path

from cypher_evaluation import evaluate_cypher_predictions
from data_loaders import load_json, save_json_to_file
from multi_step_retrieval_evaluation import evaluate_multi_step_retrieval
from retrieval_evaluation import evaluate_retrieved_results


def main():

    parser = argparse.ArgumentParser(
        description="Evaluate generated Cypher queries against ground-truth."
    )
    
    parser.add_argument("--gen-dir", required=True,
                        help="Folder that contains *generated* query JSON files")
    parser.add_argument("--out-dir", required=True,
                        help="Where to write the evaluation-metrics JSON")
    parser.add_argument("--gt-file", default="GReacRAG/evaluation/2-hop/cypher_2hop_eval_200_corrected.json",
                        help="File that contains *ground truth* query JSON")
    parser.add_argument("--gt-cypher-key", default="cypher_query",
                help="JSON key that holds the ground-truth Cypher")
    parser.add_argument("--multi-step", action='store_true',
                        help="If set, evaluates multi-step retrieval results instead of Cypher queries")
    args = parser.parse_args()
    multi_step_evaluation = args.multi_step
    
    gen_dir = Path(args.gen_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    gen_dir = Path(args.gen_dir).expanduser().resolve()

    gen_files = {f.stem: f for f in gen_dir.glob("*.json")}
    print(f"Found {len(gen_files)} generated query files in {gen_dir}")
    data_gt = load_json(args.gt_file)

    results_per_query_type = {}


    for gen_name, gen_file in gen_files.items():

        data_gen = load_json(gen_file)

        print(f"Loaded {len(data_gen)} generated queries and {len(data_gt)} ground truth queries.")

        grouped_preds_cypher = defaultdict(list)
        grouped_refs_cypher = defaultdict(list)
        grouped_errors = defaultdict(list)
        grouped_preds_retrieved_results = defaultdict(list)
        grouped_refs_retrieved_results = defaultdict(list)
        grouped_original_indices = defaultdict(list)  # Store original indices

        
        #MAX_PER_TYPE = 100

        for original_idx, (gen_item, gt_item) in enumerate(zip(data_gen, data_gt)):
        
            query_type = gt_item.get("query_type") 
            try:
                pred_cypher = gen_item.get("generated_cypher", "")
            except:
                print(gen_item)
            
            gt_cypher = gt_item.get(args.gt_cypher_key)
            
            gt_retrieved_results = gt_item.get("results", [])

            pred_retrieved_results = gen_item.get(
                "intermediate_results" if multi_step_evaluation else "results",
                []
            )

       
            grouped_preds_cypher[query_type].append(pred_cypher)
            grouped_refs_cypher[query_type].append(gt_cypher)
            grouped_errors[query_type].append(gen_item.get("error")) 
            grouped_preds_retrieved_results[query_type].append(pred_retrieved_results)
            grouped_refs_retrieved_results[query_type].append(gt_retrieved_results)
            grouped_original_indices[query_type].append(original_idx)  # Store original index

        KEY_MATCH_DICT = defaultdict(set)
        KEY_UNMATCH_DICT = defaultdict(int)
        
        for qtype in grouped_preds_cypher.keys():
            # Get the lists for Cypher evaluation
            preds_cypher = grouped_preds_cypher[qtype]
            refs_cypher = grouped_refs_cypher[qtype]
            errors = grouped_errors[qtype] # Errors are typically tied to Cypher generation

            # Get the lists for retrieved results evaluation
            preds_retrieved = grouped_preds_retrieved_results[qtype]
            refs_retrieved = grouped_refs_retrieved_results[qtype]
            original_indices = grouped_original_indices[qtype]  # Get original indices
            cypher_queries = evaluate_cypher_predictions(preds_cypher, refs_cypher, errors)



            keys = {}
            if multi_step_evaluation:
                retrieved_results = evaluate_multi_step_retrieval(preds_retrieved, refs_retrieved)
            else:
                retrieved_results, keys = evaluate_retrieved_results(preds_retrieved, refs_retrieved, KEY_MATCH_DICT, KEY_UNMATCH_DICT)

            results_per_query_type[qtype] = {
                "cypher_queries": cypher_queries,
                "retrieved_results": retrieved_results,
                "original_indices": original_indices  # Store original indices mapping
            }
        
        print("Evaluation Results per Query Type:")
        save_json_to_file(results_per_query_type,  out_dir / f"{gen_file.stem}_metrics.json")

        if keys:
            save_json_to_file(keys, out_dir / f"matched_keys/{gen_file.stem}_keys.json")


# python GReacRAG/evaluation/run_evaluation.py --gen-dir GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_experiments/zero_shot/classic_style --out-dir GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/zero_shot/classic_style/normalized --gt-cypher-key cypher_query
# python GReacRAG/evaluation/run_evaluation.py --gen-dir GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_experiments/zero_shot/pattern_comprehension --out-dir GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/zero_shot/pattern_comprehension --gt-cypher-key cypher_query_pc
# python GReacRAG/evaluation/run_evaluation.py --gen-dir GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_experiments/few_shot/1shot_static --out-dir GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_static --gt-cypher-key cypher_query
# python GReacRAG/evaluation/run_evaluation.py --gen-dir GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_experiments/few_shot/1shot_dynamic_random --out-dir GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_dynamic_random --gt-cypher-key cypher_query
# python GReacRAG/evaluation/run_evaluation.py --gen-dir GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_experiments/few_shot/1shot_dynamic_semantic --out-dir GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_dynamic_semantic --gt-cypher-key cypher_query



# python GReacRAG/evaluation/run_evaluation.py --gen-dir GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/zero_shot  --out-dir GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/zero_shot --gt-cypher-key cypher_query --gt-file GReacRAG/evaluation/multi-hop/cypher_multi_hop_eval_300_corrected.json --multi-step
# python GReacRAG/evaluation/run_evaluation.py --gen-dir GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_static  --out-dir GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_static --gt-cypher-key cypher_query --gt-file GReacRAG/evaluation/multi-hop/cypher_multi_hop_eval_300_corrected.json --multi-step
# python GReacRAG/evaluation/run_evaluation.py --gen-dir GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_dynamic_random  --out-dir GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_dynamic_random --gt-cypher-key cypher_query --gt-file GReacRAG/evaluation/multi-hop/cypher_multi_hop_eval_300_corrected.json --multi-step
# python GReacRAG/evaluation/run_evaluation.py --gen-dir GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_experiments/1shot_dynamic_semantic --out-dir GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_dynamic_semantic --gt-cypher-key cypher_query --gt-file GReacRAG/evaluation/multi-hop/cypher_multi_hop_eval_300_corrected.json --multi-step



# python GReacRAG/evaluation/run_evaluation.py --gen-dir GReacRAG/evaluation/2-hop/mini1200/self_correction_prompt_optimization_experiments --out-dir GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/self_correction
# python GReacRAG/evaluation/run_evaluation.py --gen-dir GReacRAG/evaluation/2-hop/mini1200/self_correction_prompt_optimization_experiments/prompt1 --out-dir GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/self_correction/prompt1


# python GReacRAG/evaluation/run_evaluation.py --gen-dir GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_experiments/zero_shot/classic_style --out-dir GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/test --gt-cypher-key cypher_query



#python GReacRAG/evaluation/run_evaluation.py --gen-dir GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_experiments/zero_shot/classic_style --out-dir GReacRAG/evaluation/2-hop/mini2450/cypher_prompt_optimization_experiments --gt-cypher-key cypher_query


# python GReacRAG/evaluation/run_evaluation.py --gen-dir GReacRAG/evaluation/2-hop/demonstration_alignment/experiments --out-dir GReacRAG/evaluation/2-hop/demonstration_alignment/metrics --gt-cypher-key cypher_query


# python GReacRAG/evaluation/run_evaluation.py --gen-dir GReacRAG/evaluation/multi-hop/self_correction/experiments  --out-dir GReacRAG/evaluation/multi-hop/self_correction/metrics  --gt-file GReacRAG/evaluation/multi-hop/cypher_multi_hop_eval_300_corrected.json --gt-cypher-key cypher_query --multi-step

# python GReacRAG/evaluation/run_evaluation.py --gen-dir GReacRAG/evaluation/multi-hop/test  --out-dir GReacRAG/evaluation/multi-hop/test --gt-cypher-key cypher_query --gt-file GReacRAG/evaluation/multi-hop/cypher_multi_hop_eval_300_corrected.json --multi-step

# python GReacRAG/evaluation/run_evaluation.py --gen-dir GReacRAG/evaluation/multi-hop/self_correction/experiments/test --out-dir GReacRAG/evaluation/multi-hop/self_correction/experiments/test --multi-step
# python GReacRAG/evaluation/run_evaluation.py --gen-dir GReacRAG/evaluation/multi-hop/self_correction/test --out-dir GReacRAG/evaluation/multi-hop/self_correction/test --multi-step

if __name__ == "__main__":
    main()


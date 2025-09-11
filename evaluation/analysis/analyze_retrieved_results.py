import os
import re
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Add the parent directory to sys.path to import from GReacRAG
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from data_loaders import load_json

from evaluation.analysis.plotting_utils import plot_analysis_heatmap


class SMILESExtractor:
    def __init__(self, template_file: str):
        """Initialize with template file."""
        self.templates = self._load_templates(template_file)
    
    def _load_templates(self, template_file: str) -> list:
        """Load unique templates from CSV file using pandas."""
        # Load CSV with pandas
        df = pd.read_csv(template_file, delimiter=';')
        
        # Get unique question templates and convert to list
        unique_templates = df['question'].drop_duplicates().tolist()
        # print(unique_templates)
        return unique_templates
    
    def _escape_regex_chars(self, text: str) -> str:
        """Escape special regex characters in template text."""
        # Escape special regex characters but keep {mol} as a placeholder
        escaped = re.escape(text)
        # Replace the escaped placeholder back to a regex group
        escaped = escaped.replace(r'\{mol\}', r'(.+?)')
        return escaped
    
    def _extract_multi_smiles_from_text(self, text: str) -> list:
        """Extract multiple SMILES from text patterns like 'X and Y' or 'X, Y and Z'."""
        # Handle patterns like "X and Y" or "X, Y and Z"
        # First, replace " and " with a delimiter
        text = text.replace(' and ', '|||')
        # Then split by commas and the delimiter
        parts = []
        for part in text.split(','):
            parts.extend(part.split('|||'))
        
        # Clean up and filter
        smiles_list = [s.strip() for s in parts if s.strip()]
        return smiles_list
    
    def extract_smiles_from_question(self, question: str) -> list:
        """Extract SMILES entities from a question using all available templates."""
        for template in self.templates:

            # Create regex pattern from template
            pattern = self._escape_regex_chars(template)
            
            # Try to match the question against this template
            match = re.match(pattern, question)
            if match:
                # Extract the SMILES (first capture group)
                smiles_text = match.group(1)
                
                # Use the proper multi-SMILES extraction method
                return self._extract_multi_smiles_from_text(smiles_text)
        
        
        print(f"No SMILES found in question: {question}")
        return []


def smiles_incorrectly_copied(question: str, cypher_query: str, smiles_extractor: SMILESExtractor) -> bool:
    """
    Check if SMILES from question are present verbatim in the generated Cypher query.
    Returns True if any SMILES is incorrectly copied (i.e., not found verbatim in Cypher).
    """
    if not cypher_query:
        return False
        
    # Extract SMILES from question using template
    extracted_smiles_list = smiles_extractor.extract_smiles_from_question(question)
    
    if not extracted_smiles_list:
        return False
    
    # Check if all SMILES strings appear in the Cypher query
    for smiles in extracted_smiles_list:
        if smiles not in cypher_query:
            return True  # At least one SMILES is missing
    
    return False  # All SMILES found


def evaluate_retrieved_results(retrieval_metrics, gt_data_input, gen_data_input, template_path: str, query_type: str = None):
    # Initialize SMILES extractor
    smiles_extractor = SMILESExtractor(template_path)
    
    wrong_directionality_reactants = 0
    total_reactants_checked = 0
    imperfect_retrieval = 0
    total_queries = 0
    explained_cases = 0
    null_yield = 0
    semantic_retrieval_error = 0
    total_yield_cases = 0
    incorrect_smiles_entities = 0


    missing_context = defaultdict(int)
    context_counts = defaultdict(int)

    incomplete = 0

    incomplete_reactants = 0    
    incomplete_agents = 0
    incomplete_solvents = 0
    incomplete_products = 0
    incomplete_coproducts = 0
    non_detected = 0

    duplicate_errors = 0
    N_total = 0
 
    query_validity_rate = 0


    gen_data = [gen_data_input[i:i+200] for i in range(0, len(gen_data_input), 200)]
    gt_data = [gt_data_input[i:i+200] for i in range(0, len(gt_data_input), 200)]

    for (qtype, type_comparison), gen, gt in zip(retrieval_metrics.items(), gen_data, gt_data):
        if query_type and qtype != query_type:
            continue
        
        print(f"Processing query type: {qtype}")
        rr = type_comparison['retrieved_results']
        f1 = np.array(rr['micro_metric']['f1']['raw_scores'])
        mask = f1 < 1.0

        for item in np.array(gen)[mask]:
            if item.get('cypher_error_history') and not item.get('cypher_error_history')[0]:
                print(item)
                non_detected += 1

        N = len(f1)
        N_total += N
        query_validity_rate += type_comparison['cypher_queries']['query_error_rate'] 

        # Check for incorrectly copied SMILES entities first
        smiles_errors_for_type = 0
        queries_with_smiles_errors = set()
        
        for i, r in enumerate(gen):
            question = r.get('question', '')
            cypher_query = r.get('generated_cypher', '')
            if smiles_incorrectly_copied(question, cypher_query, smiles_extractor):
                incorrect_smiles_entities += 1
                smiles_errors_for_type += 1
                queries_with_smiles_errors.add(i)
        
        # Count empty retrievals excluding cases with incorrect SMILES
        for i, r in enumerate(gen):
            if not r.get('results') and not r.get('error') and i not in queries_with_smiles_errors:
                semantic_retrieval_error += 1
        
        print(f"Empty retrievals (excluding SMILES errors): {semantic_retrieval_error}")
        
        total_queries += mask.sum()
        imperfect_retrieval += mask.sum()

        kc = rr.get('context_key_completeness', {})
        masked_arr = lambda key: np.array(kc.get(key, []))[mask] if key in kc else np.array([])

        reactants = masked_arr('reactants')
        agents = masked_arr('agents')
        solvents = masked_arr('solvents')
        products = masked_arr('products')
        coproducts = masked_arr('co_products')
        single_product = masked_arr('product')
        yields = masked_arr('target_yield')


        products_recall = np.array(rr['metric_per_key'].get('products', {}).get('recall', {}).get('raw_scores', []))
        coproducts_recall = np.array(rr['metric_per_key'].get('co_products', {}).get('recall', {}).get('raw_scores', []))
        product_recall = np.array(rr['metric_per_key'].get('product', {}).get('recall', {}).get('raw_scores', []))
        reactants_recall = np.array(rr['metric_per_key'].get('reactants', {}).get('recall', {}).get('raw_scores', []))
        agents_recall = np.array(rr['metric_per_key'].get('agents', {}).get('recall', {}).get('raw_scores', []))
        solvents_recall = np.array(rr['metric_per_key'].get('solvents', {}).get('recall', {}).get('raw_scores', []))



        products_recall = products_recall[mask] if len(products_recall) > 0 else np.array([])
        coproducts_recall = coproducts_recall[mask] if len(coproducts_recall) > 0 else np.array([])
        product_recall = product_recall[mask] if len(product_recall) > 0 else np.array([])
        reactants_recall = reactants_recall[mask] if len(reactants_recall) > 0 else np.array([])
        agents_recall = agents_recall[mask] if len(agents_recall) > 0 else np.array([])
        solvents_recall = solvents_recall[mask] if len(solvents_recall) > 0 else np.array([])



        # Wrong directionality
        valid_reactants = reactants[reactants != -1]
        if len(valid_reactants) > 0:
            wrong_directionality_reactants += (valid_reactants == 0).sum()
            total_reactants_checked += len(valid_reactants)

        # Wrong directionality check
        case_explained = np.zeros(len(reactants), dtype=bool)
        case_explained |= (reactants == 0)

        masked_gen = np.array(gen)[mask]
        for i in range(len(reactants)):
            if reactants[i] == 0:
                print(masked_gen[i]['generated_cypher'])
                print(masked_gen[i].get('results', []))

        # Missing context
        for arr in [agents, solvents, yields, products, coproducts, single_product]:
            if arr.shape == case_explained.shape:
                case_explained |= (arr == -1)
        
        masked_arr_0=np.array(gen)
        masked_arr_0 = masked_arr_0[mask]
        gt_arr = np.array(gt)[mask]
        # Check if the query is valid

        # Incomplete retrieval
        for recall_arr, label in [(reactants_recall, "reactants"), 
                                  (agents_recall, "agents"), 
                                  (solvents_recall, "solvents"), 
                                  (products_recall, "products"), 
                                  (coproducts_recall, "co_products")]:
            if recall_arr.size > 0:
                not_explained = ~case_explained
                new_incomplete = (recall_arr > 0) & (recall_arr < 1)
            
                #print(f"Processing {label} recall: {recall_arr}")
               
                if label == "reactants":
                    incomplete_reactants += np.sum(new_incomplete)
                elif label == "agents":
                    incomplete_agents += np.sum(new_incomplete)
                elif label == "solvents":
                    incomplete_solvents += np.sum(new_incomplete)
                elif label == "products":
                    incomplete_products += np.sum(new_incomplete)
                elif label == "co_products":
                    incomplete_coproducts += np.sum(new_incomplete)

                new_incomplete_total = new_incomplete & not_explained
                case_explained |= new_incomplete
                incomplete += np.sum(new_incomplete_total)
           


        # Duplicate detection
        gen_arr, gt_arr = np.array(gen)[mask], np.array(gt)[mask]
        for i, (gen_item, gt_item) in enumerate(zip(gen_arr, gt_arr)):
            gen_results = gen_item.get('results', [])
            if len(gen_results) == len(gt_item['results']) == 1:
                for key in gen_item['results'][0]:
                    if "id" in key.lower():
                        gen_id_key = key
                        gt_id = gt_item['results'][0].get("reaction_id")
                        gen_id = gen_results[0].get(gen_id_key)
                        if gen_id and gen_id != gt_id:
                            duplicate_errors += 1
                            case_explained[i] = True
                        break

        explained_cases += case_explained.sum()

        for key in ['reactants', 'agents', 'solvents', 'products', 'co_products']:
            arr = masked_arr(key)
            if len(arr) > 0:
                missing_context[key] += (arr == -1).sum()
                context_counts[key] += len(arr)

        arr = masked_arr('target_yield')
        if len(arr) > 0:
            null_yield += (arr == -1).sum()
            total_yield_cases += len(arr)
       
       
    print("total_queries:", total_queries)
    final_results = {
        "Retrieval Error Rate": imperfect_retrieval / N_total * 100 if N_total else 0.0,
        "Invalid Query Rate": query_validity_rate / len(retrieval_metrics) * 100,
        "Non-Detected Error Rate": non_detected / total_queries * 100,

        "Error Coverage": explained_cases / total_queries * 100 if N_total else 0.0,
        "Empty Retrieval": semantic_retrieval_error,
        "Incorrect SMILES Entities": incorrect_smiles_entities,
        "Wrong Reactant Directionality": wrong_directionality_reactants, #total_reactants_checked * 100 if total_reactants_checked else 0.0,
        "Null Yield": null_yield ,
        "Duplicate Data": duplicate_errors,
        "Reactants Missing": missing_context['reactants'],
        "Agents Missing": missing_context['agents'],
        "Solvents Missing": missing_context['solvents'],
        "Products Missing": missing_context['products'],
        "Incomplete Products": incomplete_products,
        "Incomplete Reactants": incomplete_reactants,
        "Incomplete Agents": incomplete_agents,
        "Incomplete Solvents": incomplete_solvents,     
        "Incomplete Co-products": incomplete_coproducts
    }
    

    return final_results

            

def plot_heatmap_error_analysis(metrics, title="Error Analysis Heatmap"):
    """
    Plots a heatmap for error analysis metrics.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Convert metrics to a 2D array for heatmap
    data = np.array([[metrics['wrong_directionality_reactants'], metrics['incomplete_context'], metrics['missing_yield']]])
    
    # Create a heatmap
    sns.heatmap(data, annot=True, cmap='coolwarm', xticklabels=['Wrong Directionality', 'Incomplete Context', 'Missing Yield'], yticklabels=['Metrics'])
    
    plt.title(title)
    plt.show()



if __name__ == "__main__":  
    
    gt_path = "GReacRAG/evaluation/2-hop/cypher_2hop_eval_200_corrected.json"
    gt_data = load_json(gt_path)
    template_path = "GReacRAG/evaluation/2-hop/cypher_2hop_templates_1.csv"



    LEGEND_TEXT = [
        "ZS-P1", "ZS-P2", "ZS-P3", "ZS-P4", "ZS-P5",
        "1S-P1", "1S-P2", "1S-P3", "1S-P4", "1S-P5",
        "1D-R-P1", "1D-R-P2", "1D-R-P3", "1D-R-P4", "1D-R-P5",
        "1D-S-P1", "1D-S-P2", "1D-S-P3", "1D-S-P4", "1D-S-P5",
    ]

    labels = ["1_1", "1_2", "1_3", "1_4", "2_0"]
    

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

  



    # gen_paths_metrics = [
    #     # "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/self_correction/cypher_2hop_prompt_optimization_gpt_1200_self_correction_1_2_metrics.json",
    #     # "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/self_correction/cypher_2hop_prompt_optimization_gpt_1200_self_correction_1_4_metrics.json",
    #     # "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/self_correction/cypher_2hop_prompt_optimization_gpt_1200_self_correction_2static-random-few-shot_1_2_metrics.json",
    #     # "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/self_correction/cypher_2hop_prompt_optimization_gpt_1200_self_correction_2static-random-few-shot_1_4_metrics.json",
    #     # "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/self_correction/cypher_2hop_prompt_optimization_gpt_1200_self_correction_dynamic-random-few-shot_1_2_metrics.json",
    #     # "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/self_correction/cypher_2hop_prompt_optimization_gpt_1200_self_correction_dynamic-random-few-shot_1_4_metrics.json",
    #     "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/self_correction/prompt0/cypher_2hop_prompt_optimization_gpt_1200_self_correction_dynamic-similarity-few-shot_1_2_metrics.json",
    #    "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/self_correction/prompt0/cypher_2hop_prompt_optimization_gpt_1200_self_correction_dynamic-similarity-few-shot_1_4_metrics.json"
    # ]
    # gen_paths = [
    #     # "GReacRAG/evaluation/2-hop/mini1200/self_correction_prompt_optimization_experiments/cypher_2hop_prompt_optimization_gpt_1200_self_correction_1_2.json",
    #     # "GReacRAG/evaluation/2-hop/mini1200/self_correction_prompt_optimization_experiments/cypher_2hop_prompt_optimization_gpt_1200_self_correction_1_4.json",
    #     # "GReacRAG/evaluation/2-hop/mini1200/self_correction_prompt_optimization_experiments/cypher_2hop_prompt_optimization_gpt_1200_self_correction_2static-random-few-shot_1_2.json",
    #     # "GReacRAG/evaluation/2-hop/mini1200/self_correction_prompt_optimization_experiments/cypher_2hop_prompt_optimization_gpt_1200_self_correction_2static-random-few-shot_1_4.json",
    #     # "GReacRAG/evaluation/2-hop/mini1200/self_correction_prompt_optimization_experiments/cypher_2hop_prompt_optimization_gpt_1200_self_correction_dynamic-random-few-shot_1_2.json",
    #     # "GReacRAG/evaluation/2-hop/mini1200/self_correction_prompt_optimization_experiments/cypher_2hop_prompt_optimization_gpt_1200_self_correction_dynamic-random-few-shot_1_4.json",
    #     "GReacRAG/evaluation/2-hop/mini1200/self_correction_prompt_optimization_experiments/prompt0/cypher_2hop_prompt_optimization_gpt_1200_self_correction_dynamic-similarity-few-shot_1_2.json",
    #    "GReacRAG/evaluation/2-hop/mini1200/self_correction_prompt_optimization_experiments/prompt0/cypher_2hop_prompt_optimization_gpt_1200_self_correction_dynamic-similarity-few-shot_1_4.json"
    # ]



    LEGEND_TEXT = [
        "ZS-P2", "ZS-P2-SC",
        "ZS-P4", "ZS-P4-SC",
        "1D-R-P2", "1D-R-P2-SC", 
        "1D-R-P4", "1D-R-P4-SC", 
        "1D-S-P2", "1D-S-P2-SC",
        "1D-S-P4", "1D-S-P4-SC",
    ]

    results = {prompt: {} for prompt in LEGEND_TEXT}
    query_type = None
    title =""
    
    # query_type = "Co-product identification"
    # title = "Co-Product Identification"

    # query_type = "Condition-based"
    # title = "Condition-based: Agents & Solvents"

    # query_type = "Precursor identification"
    # title = "Precursor Identification"

    # query_type = "Product-to-reaction mapping"
    # title = "Product-to-Reaction Mapping"

    # query_type = "Multi-product Output"
    # title = "Multi-Product Reaction"

    # query_type = "Best-yielding reaction"
    # title = "Best-Yielding Reaction"
 

    for gen_path_metric, gen_path_data, prompt in zip(gen_paths_metrics, gen_paths, LEGEND_TEXT):
   
        gen_data = load_json(gen_path_data)
        gen_data_metrics = load_json(gen_path_metric)
        results[prompt] =  evaluate_retrieved_results(gen_data_metrics, gt_data, gen_data, template_path, query_type)




    # Use shared plotting function
    plot_analysis_heatmap(
        results=results,
        title=title,
        query_type=query_type,
        figsize=(13, 4),
        percentage_threshold=6,
        blank_row_indices=[2, 4],
        show_dual_sections=True,
        annotation_sizes={'top': 4, 'bottom': 5},
        save_filename=f"retrieved_result_analysis_single_step_queries_{query_type}_SINGLE"
    )
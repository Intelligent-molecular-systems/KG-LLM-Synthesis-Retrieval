import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, ttest_rel
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import seaborn as sns




def run_significance_tests(data1, data2, multi_step=False, alpha=0.05):
    results = []

    for query_type in data1:
        # if query_type != "Precursor identification":
        #     continue
        print(f"Processing query type: {query_type}")

        if multi_step:
       
            zero_metrics = data1[query_type]["retrieved_results"]
            few_metrics = data2[query_type]["retrieved_results"]

        else:
            zero_metrics = data1[query_type]["retrieved_results"]['micro_metric']
            few_metrics = data2[query_type]["retrieved_results"]['micro_metric']

        for metric in zero_metrics:
            data1_scores = zero_metrics[metric].get("raw_scores", [])
            data2_scores = few_metrics.get(metric, {}).get("raw_scores", [])

            zero_mean = zero_metrics[metric].get("mean")
            few_mean = few_metrics[metric].get("mean")

            if few_mean > zero_mean:
                change_direction = "Improvement"
            else:
                change_direction = "Decline"


            # Wilcoxon signed-rank test
            try:
                wilcoxon_stat, wilcoxon_p = wilcoxon(data1_scores, data2_scores)
            except ValueError:
                wilcoxon_stat, wilcoxon_p = None, None

            # Optional: Paired t-test
            try:
                t_stat, t_p = ttest_rel(data1_scores, data2_scores)
            except ValueError:
                t_stat, t_p = None, None

            results.append({
                "query_type": query_type,
                "metric": metric,
                "change_direction": change_direction,
                "wilcoxon_stat": wilcoxon_stat,
                "wilcoxon_p": wilcoxon_p,
                "wilcoxon_significant": wilcoxon_p is not None and wilcoxon_p < alpha,
                "ttest_stat": t_stat,
                "ttest_p": t_p,
                "ttest_significant": t_p is not None and t_p < alpha
            })

            if wilcoxon_p is not None and wilcoxon_p < alpha:
                print(f"Wilcoxon test significant for {query_type} - {metric}: p={wilcoxon_p:.3e}, direction={change_direction}")

    return results
    # df = pd.DataFrame(results)
    # return df


def make_annotation(p_df, dir_df, sig_df):
    annot = p_df.astype("object").copy()  # <- Fix here
    for row in p_df.index:
        for col in p_df.columns:
            pval = p_df.loc[row, col]
            direction = dir_df.loc[row, col]
            sig = sig_df.loc[row, col]

            if pd.isna(pval):
                annot.loc[row, col] = ""
            elif sig:
                sci_pval = f"{pval:.3e}"
                symbol = "Δ↑" if direction == "Improvement" else "Δ↓" if direction == "Decline" else "–"
                annot.loc[row, col] = f"{sci_pval}\n{symbol}"
            else:
                annot.loc[row, col] = f"{pval:.3e}"
    return annot


def plot_all_prompt_significance(results_json):
    prompts = list(results_json.keys())
    num_prompts = len(prompts)

    num_prompts_to_plot = min(num_prompts, 5)

    fig, axes = plt.subplots(num_prompts_to_plot, 2, figsize=(10, 3 * num_prompts_to_plot), sharey=True, constrained_layout=True)

    plt.rcParams.update({'font.size': 8})
    plt.rcParams.update({'axes.labelsize': 8})
    plt.rcParams.update({'xtick.labelsize': 7})
    plt.rcParams.update({'ytick.labelsize': 7})
    plt.rcParams.update({'axes.titlesize': 7})

    # Define the two colors for significant and insignificant
    significant = '#5c8888' # Light green
    insignificant =  '#2d2238' # A dark grey/blue, or choose another dark color




    # Create a custom colormap
    # We want values <= 0.05 to be significant and values > 0.05 to be insignificant
    # Create a custom colormap
    cmap = ListedColormap([significant, insignificant])

    for i in range(num_prompts_to_plot):
        prompt = prompts[i]
        df = pd.DataFrame(results_json[prompt])
        #df = df[(df['query_type'] == 'Best-yielding reaction') & (df['metric'] == 'f1')]

        w_pivot = df.pivot(index='query_type', columns='metric', values='wilcoxon_significant').astype(float)
        w_pivot = w_pivot.apply(lambda col: col.map(lambda x: 0 if x else 1))

        t_pivot = df.pivot(index='query_type', columns='metric', values='ttest_significant').astype(float)
        t_pivot = t_pivot.apply(lambda col: col.map(lambda x: 0 if x else 1))

        w_p = df.pivot(index='query_type', columns='metric', values='wilcoxon_p')
        w_sig = df.pivot(index='query_type', columns='metric', values='wilcoxon_significant')
        w_dir = df.pivot(index='query_type', columns='metric', values='change_direction')

        t_p = df.pivot(index='query_type', columns='metric', values='ttest_p')
        t_sig = df.pivot(index='query_type', columns='metric', values='ttest_significant')
        t_dir = df.pivot(index='query_type', columns='metric', values='change_direction')

        w_annot = make_annotation(w_p, w_dir, w_sig)
        t_annot = make_annotation(t_p, t_dir, t_sig)


        # Wilcoxon Test Plot
        sns.heatmap(
            w_pivot, ax=axes[i, 0], annot=w_annot,
            fmt="",
            #fmt=".2e",
            cmap=cmap, # Use our custom colormap
            cbar=False, # No colorbar for Wilcoxon plots
            vmin=0, vmax=1, # Set vmin/vmax to cover the full p-value range for correct color mapping
            annot_kws={"fontsize": 8}
        )
        axes[i, 0].set_title(f"{prompt}\nWilcoxon Test", fontsize=9)
        axes[i, 0].set_xlabel("Metric", fontsize=7)
        axes[i, 0].set_ylabel("Query Type", fontsize=8)
        axes[i, 0].tick_params(axis='x', labelsize=7)
        axes[i, 0].tick_params(axis='y', labelsize=7)

        # T-test Plot with individual colorbar
        plot_obj = sns.heatmap(
            t_pivot, ax=axes[i, 1], annot=t_annot,
            fmt="",
            #fmt=".2e",
            cmap=cmap, # Use our custom colormap
            cbar=True, # Enable colorbar for every t-test plot
            cbar_kws={'label': 'p-value', 'pad': 0.1},
            vmin=0, vmax=1, # Set vmin/vmax to cover the full p-value range for correct color mapping
            annot_kws={"fontsize": 8}
        )

        cb_obj = plot_obj.collections[0].colorbar
        
        cb_obj.ax.set_ylabel('p-value', fontsize=8)
        cb_obj.ax.yaxis.set_label_position('left')
        cb_obj.ax.tick_params(labelsize=7)
        

        cb_obj.set_ticks([0.25, 0.75])

    
        # Set the actual text labels
        cb_obj.set_ticklabels([ '< 0.05\n(Significant)', '≥ 0.05\n(Insignificant)'])

        cb_obj.ax.yaxis.set_label_coords(2.5, 0.5) # Adjust label position if it overlaps

        axes[i, 1].set_title(f"{prompt}\nt-test", fontsize=9)
        axes[i, 1].set_xlabel("Metric", fontsize=7)
        axes[i, 1].set_ylabel("", fontsize=8)
        axes[i, 1].tick_params(axis='x', labelsize=7)
        axes[i, 1].tick_params(axis='y', labelsize=7)

    plt.show()
    fig.savefig("GReacRAG/evaluation/figures/significance_testing_few_shot_random_vs_few_shot_semantic.png", dpi=300, bbox_inches="tight")



if __name__== "__main__":
    

    LEGEND_TEXT  = [
        "1 – Base Contextual",
        "2 – 1 + Explicit MATCH/Pattern Comprehension",
        "3 – 2 + Direction",
        "4 – 3 + Yield",
        "5 – 4 + Full Context Rules",
    ]


    # LEGEND_TEXT = [
    #     "2 – 1 + Explicit MATCH/Pattern Comprehension",
    #     "4 – 2 + Yield"
    # ]

    # prompt_indices = ["1_1", "1_2", "1_3", "1_4", "2_0"]
    # prompt_indices = ["1_2", "1_4"]
    all_results = {}
    one_shot_static = [
        "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_static/cypher_2hop_prompt_optimization_gpt_1200_1shot_static_1_1_metrics.json",
        "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_static/cypher_2hop_prompt_optimization_gpt_1200_1shot_static_1_2_metrics.json",
        "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_static/cypher_2hop_prompt_optimization_gpt_1200_1shot_static_1_3_metrics.json",
        "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_static/cypher_2hop_prompt_optimization_gpt_1200_1shot_static_1_4_metrics.json",
        "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_static/cypher_2hop_prompt_optimization_gpt_1200_1shot_static_2_0_metrics.json"
    ]
    one_shot_dynamic_similarity = [
        "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_dynamic_semantic/cypher_2hop_prompt_optimization_gpt_1200_1shot_dynamic_semantic_1_1_metrics.json",
        "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_dynamic_semantic/cypher_2hop_prompt_optimization_gpt_1200_1shot_dynamic_semantic_1_2_metrics.json",
        "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_dynamic_semantic/cypher_2hop_prompt_optimization_gpt_1200_1shot_dynamic_semantic_1_3_metrics.json",
        "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_dynamic_semantic/cypher_2hop_prompt_optimization_gpt_1200_1shot_dynamic_semantic_1_4_metrics.json",
        "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_dynamic_semantic/cypher_2hop_prompt_optimization_gpt_1200_1shot_dynamic_semantic_2_0_metrics.json"
    ]


    for prompt_setting1, prompt_setting2, prompt_name in zip(one_shot_static, one_shot_dynamic_similarity, LEGEND_TEXT):

        # zero_shot_file = f"GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/zero_shot/classic_style/normalized/cypher_2hop_prompt_optimization_gpt_1200_{i}_metrics.json"
        # zero_shot_file = f"GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_dynamic_random/cypher_2hop_prompt_optimization_gpt_1200_1shot_dynamic_random_{i}_metrics.json"
        # few_shot_file = f"GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_dynamic_semantic/cypher_2hop_prompt_optimization_gpt_1200_1shot_dynamic_semantic_{i}_metrics.json"


        # d_s_no_correction = f"GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_dynamic_semantic/cypher_2hop_prompt_optimization_gpt_1200_1shot_dynamic_semantic_{i}_metrics.json"
        # d_s_with_correction = f"GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/self_correction/prompt1/cypher_2hop_prompt_optimization_gpt_1200_self_correction_dynamic-similarity-few-shot_{i}_metrics.json"

        with open(prompt_setting1) as f:
            zero_shot = json.load(f)

        with open(prompt_setting2 ) as f:
            few_shot = json.load(f)


   
        all_results[prompt_name] = run_significance_tests(zero_shot, few_shot)
        print(all_results[prompt_name])


    plot_all_prompt_significance(all_results)


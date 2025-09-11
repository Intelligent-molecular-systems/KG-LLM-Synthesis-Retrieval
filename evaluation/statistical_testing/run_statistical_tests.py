import os
from itertools import combinations
import json
import numpy as np
import pandas as pd


import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import seaborn as sns


from statistical_testing.significance_testing import run_significance_tests


def run_all_pairwise_significance_tests(pathways_dict, multi_step=False):
    """Run significance tests between all pairs of pathways"""
    results = {}
    pathway_names = list(pathways_dict.keys())
    
    for pathway1, pathway2 in combinations(pathway_names, 2):
        comparison_name = f"{pathway1} vs {pathway2}"
        print(f"Running significance test: {comparison_name}")
        
        data1 = pathways_dict[pathway1]
        data2 = pathways_dict[pathway2]
        
        # Run significance tests
        test_results = run_significance_tests(data1, data2, multi_step=multi_step)
        results[comparison_name] = test_results
        
        print(f"Completed: {comparison_name} - {len(test_results)} comparisons")
    
    return results



def load_individual_files(pathways_dict, root_dir="/Users/olgabunkova/Documents/MEP", multi_step=False):
    """Load individual JSON files without aggregating them"""
    individual_data = {}
    
    # Define query type mapping
    query_type_mapping = {
        "Multi-product Output": "Multi-Product Reaction",
        "Condition-based": "Condition-based: Agents & Solvents"
    }
    
    for pathway_name, file_paths in pathways_dict.items():
        for i, file_path in enumerate(file_paths):
            # Create individual identifier like ZS-1, ZS-2, etc. (starting from 1)
            if pathway_name == "ZS" and multi_step:
                individual_id = f"{pathway_name}-{i+2}"
            else:
                individual_id = f"{pathway_name}-{i+1}"

            # Create absolute path
            absolute_path = os.path.join(root_dir, file_path)
            
            if not os.path.exists(absolute_path):
                print(f"Warning: File {absolute_path} does not exist, skipping...")
                continue
                
            try:
                with open(absolute_path, 'r') as f:
                    data = json.load(f)
                
                # Apply query type mapping
                mapped_data = {}
                for query_type, metrics in data.items():
                    # Map the query type if it exists in our mapping, otherwise keep original
                    mapped_query_type = query_type_mapping.get(query_type, query_type)
                    mapped_data[mapped_query_type] = metrics
                
                individual_data[individual_id] = mapped_data
                print(f"Loaded individual file: {individual_id} from {os.path.basename(absolute_path)}")
                
            except Exception as e:
                print(f"Error loading {absolute_path}: {e}")
                continue
    
    return individual_data




def create_comprehensive_significance_matrices_by_query_type(results_dict, root_dir, save_path_prefix=None, separate_figures=False):
    """Create comprehensive heatmap matrices organized by query type and metric with prompts on axes
    
    Args:
        results_dict: Dictionary containing significance test results
        save_path_prefix: Prefix for saving plots
        separate_figures: If True, create separate figure for each query type + metric combination
    """
    
    # Set up the plotting parameters
    plt.rcParams.update({'font.size': 10})
    plt.rcParams.update({'axes.labelsize': 10})
    plt.rcParams.update({'xtick.labelsize': 9})
    plt.rcParams.update({'ytick.labelsize': 9})
    plt.rcParams.update({'axes.titlesize': 12})
    
    # Define colors
    significant = '#5c8888'  # Teal for significant
    insignificant = '#2d2238'  # Dark grey for insignificant
    cmap = ListedColormap([significant, insignificant])
    
    # Combine all results into one dataframe
    all_results = []
    for comparison_name, results in results_dict.items():
        if results:
            for result in results:
                result_with_comparison = result.copy()
                result_with_comparison['comparison'] = comparison_name
                # Extract prompt names from comparison
                prompts = comparison_name.split(' vs ')
                result_with_comparison['prompt1'] = prompts[0]
                result_with_comparison['prompt2'] = prompts[1]
                all_results.append(result_with_comparison)
    
    if not all_results:
        print("No results to plot!")
        return None
    
    df = pd.DataFrame(all_results)
    
    # Debug: Print available data
    print(f"Found {len(df)} total comparisons")
    print(f"Query types: {sorted(df['query_type'].unique())}")
    print(f"Metrics: {sorted(df['metric'].unique())}")
    
    # Get unique metrics, query types, and prompts
    metrics = sorted([m for m in df['metric'].unique() if m in ['precision', 'recall', 'f1', 'exact_path_precision', 'exact_path_recall', 'exact_path_f1', 'partial_path_recall']])
    if not metrics:
        metrics = sorted(df['metric'].unique())  # Use all metrics if standard ones not found
    
    query_types = sorted(df['query_type'].unique())
    
    # Define the desired order for prompts
    desired_order = ['ZS', '1S-S', '1S-D-R', '1S-D-S']
    all_prompts = list(set(df['prompt1'].unique().tolist() + df['prompt2'].unique().tolist()))
    
    # Order prompts according to desired sequence, with any extras at the end
    prompts = []
    for desired in desired_order:
        # Look for prompts that start with the desired pattern
        matching = [p for p in all_prompts if p.startswith(desired)]
        prompts.extend(sorted(matching))
    
    # Add any remaining prompts that don't match the desired patterns
    remaining = [p for p in all_prompts if not any(p.startswith(d) for d in desired_order)]
    prompts.extend(sorted(remaining))
    
    print(f"Prompts in order: {prompts}")
    
    # Create separate plots for Wilcoxon and t-test
    test_types = [
        ('wilcoxon', 'Wilcoxon Signed-Rank Test'),
       # ('ttest', 'Paired t-test')
    ]
    
    if separate_figures:
        # Create individual figures for each query type, metric, and test type combination
        for test_type, test_name in test_types:
            for query_type in query_types:
                for metric in metrics:
                    # Create figure for this specific combination
                    fig, ax = plt.subplots(figsize=(14, 12))
                    
                    # Filter data for this query type and metric
                    filtered_df = df[(df['query_type'] == query_type) & (df['metric'] == metric)].copy()
                    
                    if filtered_df.empty:
                        ax.text(0.5, 0.5, f'No data\\nfor {query_type} {metric}', 
                               transform=ax.transAxes, ha='center', va='center', fontsize=12)
                        ax.set_title(f'{test_name}: {query_type} {metric.upper()}', fontsize=14, fontweight='bold')
                        ax.set_xticks([])
                        ax.set_yticks([])
                        continue
                    
                    # Create a matrix with prompts on axes
                    sig_col = f'{test_type}_significant'
                    p_col = f'{test_type}_p'
                    
                    # Initialize matrices
                    n_prompts = len(prompts)
                    sig_matrix = np.ones((n_prompts, n_prompts))  # Default to not significant (1)
                    annot_matrix = np.full((n_prompts, n_prompts), '', dtype=object)
                    
                    # Fill the matrices
                    for _, row in filtered_df.iterrows():
                        prompt1_idx = prompts.index(row['prompt1'])
                        prompt2_idx = prompts.index(row['prompt2'])
                        
                        is_sig = row[sig_col]
                        p_val = row[p_col]
                        direction = row['change_direction']
                        
                        # Fill both triangular parts (symmetric)
                        sig_matrix[prompt1_idx, prompt2_idx] = 0 if is_sig else 1
                        sig_matrix[prompt2_idx, prompt1_idx] = 0 if is_sig else 1
                        
                        # Create annotations
                        if is_sig:
                            symbol = "↑" if direction == "Improvement" else "↓"
                            annot = f"{p_val:.1e}\n{symbol}"
                            flipped_symbol = "↓" if direction == "Improvement" else "↑"
                            flipped_annot = f"{p_val:.1e}\n{flipped_symbol}"
                        else:
                            # Show p-value for non-significant results (shorter format)
                            p_display = f"{p_val:.1e}" if p_val < 1.0 else "1.0e+00"
                            annot = p_display
                            flipped_annot = p_display
                        
                        annot_matrix[prompt1_idx, prompt2_idx] = annot
                        annot_matrix[prompt2_idx, prompt1_idx] = flipped_annot
                    
                    # Fill diagonal with neutral values
                    for k in range(n_prompts):
                        sig_matrix[k, k] = 0.5  # Neutral color
                        annot_matrix[k, k] = "—"
                    
                    # Create heatmap (full matrix, no mask)
                    sns.heatmap(
                        sig_matrix, 
                        ax=ax, 
                        annot=annot_matrix,
                        fmt="",
                        cmap=cmap, 
                        cbar=False,
                        vmin=0, vmax=1,
                        annot_kws={"fontsize": 7, "ha": "center", "va": "center"},
                        linewidths=0.5,
                        linecolor='white',
                        xticklabels=prompts,
                        yticklabels=prompts,
                        square=True
                    )
                    
                    # Customize the plot
                    metric = metric.replace('_', ' ')
                    ax.set_title(f'{test_name}\n{query_type.title()}: {metric.upper()}', fontsize=14, fontweight='bold', pad=20)
                    ax.set_xlabel('Prompt (1st in Comparison)', fontsize=8)
                    ax.set_ylabel('Prompt (2nd in Comparison)', fontsize=8)
                    ax.tick_params(axis='x', rotation=90, labelsize=7)
                    ax.tick_params(axis='y', rotation=0, labelsize=7)
                    
                    #Add legend
                    legend_elements = [
                        mpatches.Patch(color=significant, label='Significant (p < 0.05)'),
                        mpatches.Patch(color=insignificant, label='Not Significant (p ≥ 0.05)')
                    ]
                    # ax.legend(
                    #     handles=legend_elements,
                    #     loc='upper left',
                    #     bbox_to_anchor=(1.05, 1.0),
                    #     ncol=2
                    # )
                    plt.tight_layout()
                    
                    # Save plot if path provided
                    if save_path_prefix:
                        # Create directory if it doesn't exist
                        save_path = f"{save_path_prefix}{query_type.replace(' ', '_')}_{metric}_{test_type}_individual.png"
                        absolute_path = os.path.join(root_dir, save_path)
                        save_dir = os.path.dirname(absolute_path)
            
                        plt.savefig(absolute_path, dpi=300, bbox_inches="tight")
                        print(f"Plot saved to: {save_path}")
                    
                    plt.show()
    else:
        # Original combined subplot behavior
        for test_type, test_name in test_types:
            # Create a figure with subplots: rows = query_types, columns = metrics
            fig, axes = plt.subplots(len(query_types), len(metrics), 
                                    figsize=(8 * len(metrics), 6 * len(query_types)))
            
            # Handle single query type or single metric case
            if len(query_types) == 1 and len(metrics) == 1:
                axes = np.array([[axes]])
            elif len(query_types) == 1:
                axes = axes.reshape(1, -1)
            elif len(metrics) == 1:
                axes = axes.reshape(-1, 1)
            
            print(f"Creating {test_name} plot with {len(query_types)} rows and {len(metrics)} columns")
            
            for i, query_type in enumerate(query_types):
                for j, metric in enumerate(metrics):
                    ax = axes[i, j]
                    
                    # Filter data for this query type and metric
                    filtered_df = df[(df['query_type'] == query_type) & (df['metric'] == metric)].copy()
                    
                    if filtered_df.empty:
                        ax.text(0.5, 0.5, f'No data\\nfor {metric}', 
                               transform=ax.transAxes, ha='center', va='center', fontsize=10)
                        ax.set_title(f'{query_type} {metric.upper()}', fontsize=10, fontweight='bold')
                        ax.set_xticks([])
                        ax.set_yticks([])
                        continue
                    
                    # Create a matrix with prompts on axes
                    sig_col = f'{test_type}_significant'
                    p_col = f'{test_type}_p'
                    
                    # Initialize matrices
                    n_prompts = len(prompts)
                    sig_matrix = np.ones((n_prompts, n_prompts))  # Default to not significant (1)
                    annot_matrix = np.full((n_prompts, n_prompts), '', dtype=object)
                    
                    # Fill the matrices
                    for _, row in filtered_df.iterrows():
                        prompt1_idx = prompts.index(row['prompt1'])
                        prompt2_idx = prompts.index(row['prompt2'])
                        
                        is_sig = row[sig_col]
                        p_val = row[p_col]
                        direction = row['change_direction']
                        
                        # Fill both triangular parts (symmetric)
                        sig_matrix[prompt1_idx, prompt2_idx] = 0 if is_sig else 1
                        sig_matrix[prompt2_idx, prompt1_idx] = 0 if is_sig else 1
                        
                        # Create annotations (shorter for combined view)
                        if is_sig:
                            symbol = "↑" if direction == "Improvement" else "↓"
                            annot = f"{symbol}"
                            flipped_symbol = "↓" if direction == "Improvement" else "↑"
                            flipped_annot = f"{flipped_symbol}"
                        else:
                            annot = "ns"
                            flipped_annot = "ns"
                        
                        annot_matrix[prompt1_idx, prompt2_idx] = annot
                        annot_matrix[prompt2_idx, prompt1_idx] = flipped_annot
                    
                    # Set diagonal to neutral
                    for k in range(n_prompts):
                        sig_matrix[k, k] = 0.5  # Neutral color
                        annot_matrix[k, k] = "—"
                    
                    # Create heatmap (full matrix, no mask)
                    sns.heatmap(
                        sig_matrix, 
                        ax=ax, 
                        annot=annot_matrix,
                        fmt="",
                        cmap=cmap, 
                        cbar=False,
                        vmin=0, vmax=1,
                        annot_kws={"fontsize": 4, "ha": "center", "va": "center"},
                        linewidths=0.5,
                        linecolor='white',
                        xticklabels=prompts,
                        yticklabels=prompts,
                        square=True
                    )
                    
                    # Customize the plot
                    ax.set_title(f'{query_type} {metric.upper()}', fontsize=10, fontweight='bold', pad=10)
                    
                    if i == len(query_types) - 1:  # Bottom row
                        ax.set_xlabel('Prompt (2nd in Comparison)', fontsize=9)
                        ax.tick_params(axis='x', rotation=45, labelsize=8)
                    else:
                        ax.set_xlabel('')
                        ax.tick_params(axis='x', labelbottom=False)
                    
                    if j == 0:  # Left column
                        ax.set_ylabel('Prompt (1st in Comparison)', fontsize=9)
                        ax.tick_params(axis='y', rotation=0, labelsize=8)
                    else:
                        ax.set_ylabel('')
                        ax.tick_params(axis='y', labelleft=False)
            
            # Adjust layout
            plt.tight_layout(rect=[0, 0.05, 0.88, 0.95])
            
            # Add legend
            legend_elements = [
                mpatches.Patch(color=significant, label='Significant (p < 0.05)'),
                mpatches.Patch(color=insignificant, label='Not Significant (p ≥ 0.05)')
            ]
            # fig.legend(handles=legend_elements, loc='lower center', 
            #           bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=9)
            
            # Save plot if path provided
            if save_path_prefix:
                # Create directory if it doesn't exist
                save_path = f"{save_path_prefix}{test_type}.png"
                #save_dir = os.path.dirname(save_path)
                # if save_dir and not os.path.exists(save_dir):
                #     os.makedirs(save_dir, exist_ok=True)
                #     print(f"Created directory: {save_dir}")
                
                plt.savefig(save_path, dpi=300, bbox_inches="tight")
                print(f"Plot saved to: {save_path}")
            
            plt.show()
            
        return fig



        
if __name__ == "__main__":
    pass
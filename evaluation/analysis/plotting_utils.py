import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def insert_blank_row(df, indices=[2, 4]):
    """Insert blank rows at specified indices for visual separation in heatmaps."""
    for index in indices:
        top = df.iloc[:index]
        blank = pd.DataFrame(np.nan, index=[""], columns=df.columns)
        bottom = df.iloc[index:]
        df = pd.concat([top, blank, bottom])
    return df


def plot_analysis_heatmap(
    results: dict,
    title: str = "",
    query_type: str = "",
    figsize: tuple = (12, 4),
    percentage_threshold: int = None,
    blank_row_indices: list = None,
    save_filename: str = None,
    annotation_sizes: dict = None,
    show_dual_sections: bool = False
):
    """
    Create a heatmap visualization for analysis results with flexible configuration.
    
    Args:
        results: Dictionary containing the evaluation results
        title: Title for the plot
        query_type: Query type identifier for filename
        figsize: Figure size tuple (width, height)
        percentage_threshold: Row index where percentage formatting switches to counts
        blank_row_indices: List of indices where to insert blank rows
        save_filename: Custom filename for saving (without extension)
        annotation_sizes: Dict with 'top' and 'bottom' keys for font sizes
        show_dual_sections: Whether to show separate top/bottom sections with different formatting
    """
    df = pd.DataFrame(results)
    
    # Insert blank rows if specified
    if blank_row_indices:
        df = insert_blank_row(df, blank_row_indices)
    
    # Set up color palette
    palette = sns.cubehelix_palette(start=.5, rot=-0.7, light=.85, dark=.15, n_colors=len(df.columns))
    
    # Create figure
    plt.figure(figsize=figsize)
    ax = plt.gca()
    
    if show_dual_sections and percentage_threshold is not None:
        # Dual section mode (for error analysis)
        # Format annotations differently for percentages vs counts
        annot_data = df.copy().astype(object)
        annot_data[:percentage_threshold] = annot_data[:percentage_threshold].map(
            lambda x: f"{x:.2f}%" if not pd.isna(x) else ""
        )
        annot_data.iloc[percentage_threshold:] = annot_data.iloc[percentage_threshold:].map(
            lambda x: f"{int(x)}" if not pd.isna(x) else ""
        )
        
        # Create masks for different sections
        mask_top = np.ones_like(df, dtype=bool)
        mask_top[0:percentage_threshold, :] = False  # percentage rows visible
        
        mask_bottom = np.ones_like(df, dtype=bool)
        mask_bottom[percentage_threshold:, :] = False  # count rows visible
        
        # Set default annotation sizes
        if annotation_sizes is None:
            annotation_sizes = {'top': 4, 'bottom': 4}
        
        # Bottom heatmap (counts)
        sns.heatmap(
            df,
            mask=mask_bottom,
            annot=annot_data,
            fmt="",
            cmap=palette,
            linewidths=0.4,
            annot_kws={"size": annotation_sizes['bottom']},
            cbar=False,
            ax=ax
        )
        
        # Top heatmap (percentages)
        sns.heatmap(
            df,
            mask=mask_top,
            annot=annot_data,
            fmt="",
            cmap=palette,
            linewidths=0.4,
            annot_kws={"size": annotation_sizes['top']},
            cbar=False,
            ax=ax
        )
    else:
        # Single section mode (for simple analysis)
        # Format all values as percentages
        annot_data = df.round(1).astype(str) + "%"
        
        # Set default annotation size
        if annotation_sizes is None:
            annotation_sizes = {'default': 5}
        
        sns.heatmap(
            df,
            annot=annot_data,
            fmt="",
            cmap=palette,
            linewidths=0.4,
            cbar=False,
            annot_kws={"size": annotation_sizes.get('default', 5)},
            ax=ax
        )
    
    # Set title
    if title:
        plt.title(title, fontsize=8)
    elif query_type:
        plt.title(query_type, fontsize=8)
    
    # Axis formatting
    plt.ylabel("Error" if show_dual_sections else "Variation", fontsize=6 if show_dual_sections else 9, y=0.5)
    plt.xlabel("Prompting Strategy & Version" if show_dual_sections else "Prompt", fontsize=6 if show_dual_sections else 9)
    ax.set_xticklabels(ax.get_xticklabels(), fontsize=6 if show_dual_sections else 8)
    
    # Set y-tick positions and labels (filter out empty labels)
    non_empty_indices = [i for i, label in enumerate(df.index.tolist()) if label.strip() != ""]
    y_tick_positions = [i + 0.5 for i in non_empty_indices]
    y_tick_labels = [df.index.tolist()[i] for i in non_empty_indices]
    ax.set_yticks(y_tick_positions)
    ax.set_yticklabels(y_tick_labels, fontsize=7 if show_dual_sections else 8)
    
    # Adjust layout
    if show_dual_sections:
        plt.subplots_adjust(left=0.2, right=0.98, top=0.95, bottom=0.15)
    
    plt.tight_layout()
    
    # Save figure
    if save_filename:
        plt.savefig(f"GReacRAG/evaluation/figures/{save_filename}.png", dpi=300, bbox_inches='tight')
    elif show_dual_sections:
        if "multi_step" in str(figsize):  # Simple heuristic to detect multi-step
            plt.savefig(f"GReacRAG/evaluation/figures/retrieved_result_analysis_multi_step_queries{query_type}{title}.png", dpi=300, bbox_inches='tight')
        else:
            plt.savefig(f"GReacRAG/evaluation/figures/retrieved_result_analysis_single_step_queries_{query_type}{title}.png", dpi=300, bbox_inches='tight')
    else:
        plt.savefig(f"GReacRAG/evaluation/figures/cypher_query_variation_{title}.png", dpi=300)
    
    plt.show()

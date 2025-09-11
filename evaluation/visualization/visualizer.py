# ────────────────────────────────────────────────────────────────
#  plotting_blocks.py
# ────────────────────────────────────────────────────────────────
import glob
import json
import math
import os
from math import sqrt
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT1 = "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/zero_shot/classic_style/normalized"
ROOT2 = "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/zero_shot/pattern_comprehension"
ROOT_1SHOT = "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_static"
ROOT_1SHOT_DYNAMIC_RANDOM = "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_dynamic_random"
ROOT_1SHOT_DYNAMIC_SEMANTIC = "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/few_shot/1shot_dynamic_semantic"


ROOT_SELF_CORRECTION = "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_metrics/self_correction/prompt1"



PATH_MULTI_STEP_ZS = "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/zero_shot"
PATH_MULTI_STEP_1SHOT_STATIC = "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_static_prec"
PATH_MULTI_STEP_1SHOT_DYNAMIC_RANDOM = "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_dynamic_random"
PATH_MULTI_STEP_1SHOT_DYNAMIC_SEMANTIC = "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_dynamic_semantic"
PATH_MULTI_STEP_1SHOT_DYNAMIC_STATIC_INTERM = "GReacRAG/evaluation/multi-hop/cypher_prompt_optimization_metrics/1shot_static_interm"
# ────────────────────────────────────────────────────────────────
#  A. helpers
# ────────────────────────────────────────────────────────────────

QUERY_MAPPING = {
        "Multi-product Output": "Multi-Product Reaction",
        "Condition-based": "Condition-based: Agents & Solvents"
    }


def extract_data_from_json(
    root_dir: str | Path,
    type_comparison: str = "cypher_queries",
    ignore_metrics: set[str] = {"tree_edit_distance", "exact_match", "query_error_rate"}
) -> pd.DataFrame:
    """
    Extracts metric data from JSON files and returns a clean DataFrame.
    If type_comparison == "cypher_queries" → extract raw_scores (boxplot).
    Otherwise → extract mean/std (barplot).
    """
    records = []
    root_dir = Path(root_dir)
    
    print(sorted(root_dir.glob("*.json")))


    for fp in sorted(root_dir.glob("*.json")):
        exp = fp.stem
        with open(fp) as f:
            data = json.load(f)

        for query_type, metric_data in data.items():
            metrics = metric_data.get(type_comparison, {})
            if type_comparison != "cypher_queries":
                metrics = metrics.get("micro_metric", {})

            for metric, values in metrics.items():
                if metric in ignore_metrics:
                    continue
                
                #if type_comparison == "cypher_queries":
                for score in values.get("raw_scores", []):
                    # if query_type == "Best-yielding reaction": 
                    records.append({
                        "experiment": exp,
                        "query_type": query_type.title() if query_type not in QUERY_MAPPING else QUERY_MAPPING[query_type],
                        "metric": metric,
                        "score": score,
                        "plot_type": "box"
                    })
                # else:
                #     records.append({
                #         "experiment": exp,
                #         "query_type": query_type,
                #         "metric": metric,
                #         "mean": values["mean"],
                #         "std": math.sqrt(values.get("variance", 0)),
                #         "plot_type": "bar"
                #     })

    return pd.DataFrame(records)

def extract_multi_data_from_json(
    root_dir: str | Path,
    type_comparison: str = "cypher_queries",
    ignore_metrics: set[str] = {"tree_edit_distance", "exact_match", "query_error_rate"}
) -> pd.DataFrame:
    """
    Extracts metric data from JSON files and returns a clean DataFrame.
    If type_comparison == "cypher_queries" → extract raw_scores (boxplot).
    Otherwise → extract mean/std (barplot).
    """
    records = []
    root_dir = Path(root_dir)
    
    print(sorted(root_dir.glob("*.json")))


    for fp in sorted(root_dir.glob("*.json")):
        exp = fp.stem
        with open(fp) as f:
            data = json.load(f)

        for query_type, metric_data in data.items():
            metrics = metric_data.get(type_comparison, {})
            
            #if type_comparison == "cypher_queries":
            for query_type, metrics_by_type in data.items():
                metrics = metrics_by_type.get(type_comparison, {})
                
                for metric, values in metrics.items():
                    if metric in ignore_metrics:
                        continue
                    for score in values.get("raw_scores", []):
                        records.append({
                            "experiment": exp,
                            "query_type": query_type,
                            "metric": metric,
                            "score": score,
                            "plot_type": "box"
                        })

    return pd.DataFrame(records)


def prepare_axes_info(
        df: pd.DataFrame,
        order_metric: Sequence[str],
        shift: int = 0,
        n_colors: int = None,
        palette_name: str | None = None):
    """
    Adds ordered Categoricals so Seaborn honours our tick order and
    returns everything the plotting function needs.
    """
    # metric order (x-axis)
    df["metric"] = pd.Categorical(df["metric"],
                                  order_metric, ordered=True)

    # query-type order (facets)
    query_order = (df["query_type"]
                   .drop_duplicates()
                   .sort_values(key=lambda s: s.str.lower())
                   .tolist())
    

    df["query_type"] = pd.Categorical(df["query_type"],
                                      query_order, ordered=True)

    # legend order & colours
    experiments = sorted(df["experiment"].unique().tolist())
    
    # Set experiment as ordered categorical to ensure consistent plotting order
    df["experiment"] = pd.Categorical(df["experiment"], experiments, ordered=True)
    
    if not n_colors:
        n_colors = len(experiments)

    palette = sns.cubehelix_palette(start=.5, rot=-0.7,
                                     light=.85, dark=.1,
                                     n_colors=n_colors)
    # palette = sns.light_palette("#ad1457", n_colors=len(experiments)+1, reverse=False)

    # Apply shift to palette and take only the colors we need for experiments
    shifted_palette = palette[shift:shift+len(experiments)]

    return query_order, experiments, shifted_palette


# ────────────────────────────────────────────────────────────────
#  B. the actual plotting
# ────────────────────────────────────────────────────────────────
def plot_prompt_boxes(
        df: pd.DataFrame,
        query_order: list[str],
        experiments: list[str],
        palette: Sequence,
        title="Classic Cypher",
        type_comparison="cypher_queries",
        legend_text: list[str] | None = None,
        n_cols: int = 2,
        save_to: str | Path | None = None):

    sns.set_theme(style="whitegrid")
    sns.set_context("talk", font_scale=0.9)

    n_rows = (len(query_order) + n_cols - 1) // n_cols
    print(f"Creating {n_rows} rows × {n_cols} cols")

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(5.5 * n_cols, 5.0 * n_rows),
        sharey=False,
    )
    axes = axes.flatten()
    fig.suptitle(title,
                 fontsize=18, weight="bold")

    for ax, q in zip(axes, query_order):
        sub = df[df["query_type"] == q]
        if type_comparison == "cypher_queries":
            plot_boxplot(ax, sub, palette, q, df)
        elif type_comparison == "retrieved_results":
            plot_strip_and_bar(ax, sub, palette, q, df)
        else:
            plot_barplot_with_error(ax, sub, palette, experiments, q, df)

    handles = [plt.Rectangle((0, 0), 1, 1, color=palette[i], alpha=0.6)
               for i in range(len(experiments))]
    labels = (legend_text if legend_text and
              len(legend_text) == len(experiments)
              else [f"{i+1} – {exp}" for i, exp in enumerate(experiments)])
    if legend_text:
        fig.legend(handles, labels, title="Prompt version",
                loc="lower center", bbox_to_anchor=(0.5, -0.03),
                ncol=len(experiments), frameon=True)

    for ax in axes:
        if ax.has_data():
            ax.get_legend().remove()
        else:
            ax.set_visible(False)

    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    if save_to:
        fig.savefig(save_to, dpi=300, bbox_inches="tight")
        print(f"Plot saved ➜ {save_to}")

    return fig


def plot_boxplot(ax, sub, palette, q, df):
    # For multi-step with 4 experiments, we want to maintain the same spacing as 5
    n_experiments = len(sub["experiment"].unique())
    width_adjustment = 0.65 if n_experiments < 5 else 0.65
    
    sns.boxplot(
        data=sub,
        x="metric", y="score", hue="experiment",
        palette=palette, ax=ax,
        dodge=True, width=width_adjustment, linewidth=1, fliersize=2,
        medianprops=dict(color='black', linewidth=2),
        boxprops=dict(alpha=0.75),
        whiskerprops=dict(alpha=0.75),
        capprops=dict(alpha=0.75)
    )
    ax.set_title(q, weight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("score distribution")
    ax.set_ylim(0, 1)
    ax.set_yticks(np.linspace(0, 1, 11)) 
    ax.set_xticks(ax.get_xticks()) 
    ax.set_xticks(ax.get_xticks()) 
    ax.set_xticklabels(
        [m.replace("_", "\n") for m in df["metric"].cat.categories],
        rotation=0, ha="center"
    )


def plot_barplot_with_error(ax, sub, palette, experiments, q, df):
    # For multi-step with 4 experiments, maintain consistent spacing
    n_experiments = len(experiments)
    
    sns.barplot(
        data=sub,
        x="metric", y="mean", hue="experiment",
        palette=palette, ax=ax,
        errorbar=None, 
    )

    num_experiments = len(experiments)
    metrics = df["metric"].cat.categories.tolist()

    for i, patch in enumerate(ax.patches):
        height = patch.get_height()
        x = patch.get_x() + patch.get_width() / 2.

        exp_idx = i % num_experiments
        metric_idx = i // num_experiments

        if metric_idx >= len(metrics):
            continue  # safeguard

        metric = metrics[metric_idx]
        experiment = experiments[exp_idx]

        row = sub[
            (sub["metric"] == metric) &
            (sub["experiment"] == experiment)
        ]
        if not row.empty:
            std = row["std"].values[0]
            adjusted_std_lower = min(std, height)  # max allowable downward error
            adjusted_std_upper = min(std, 1-height)  # max allowable upward error
            ax.errorbar(
                x, height, yerr=[[adjusted_std_lower], [adjusted_std_upper]],
                fmt='none', ecolor='black', capsize=4, capthick=1
            )

    ax.set_title(q, weight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("mean ± std")

    ax.set_xticks(ax.get_xticks()) 
    ax.set_xticklabels(
        [m.replace("_", "\n") for m in df["metric"].cat.categories],
        rotation=0, ha="center"
    )




def plot_strip_and_bar(ax, sub, palette, q, df):
    # 1  strip layer
    sns.stripplot(
        data=sub, x="metric", y="score", hue="experiment",
        dodge=True, jitter=0.25, palette=palette,
        size=3, alpha=.75, linewidth=0, ax=ax
    )

    # 2  bar layer (mean ± CI)
    bar_df = (sub
              .groupby(["experiment", "metric"])
              .agg(mean=("score", "mean"))
              .reset_index())
    sns.barplot(
        data=bar_df, x="metric", y="mean", hue="experiment",
        palette=palette, ax=ax,
         err_kws={'linewidth': 1, 'color': 'black'}, edgecolor="black",
        alpha=0.15          # translucent so dots are still visible
    )

  
    ax.set_title(q, weight="bold")
    ax.set_ylabel("score")
    ax.set_xlabel("")
    ax.set_xticklabels(
        [m.replace("_", "\n") for m in df["metric"].cat.categories],
        rotation=0, ha="center"
    )

if __name__ == "__main__":
    # df = extract_data_from_json(ROOT_1SHOT, type_comparison="retrieved_results")


    settings = ["zero_shot", "1shot_static_interm", "1shot_static", "1shot_dynamic_random", "1shot_dynamic_semantic"]
    labels = ["ZS\n",  "1S-S\n(Interm.)", "1S-S\n(Prod.)", "1S-D-R\n", "1S-D-S\n"] #, "1-Shot Semantic"]
    paths = [PATH_MULTI_STEP_ZS, PATH_MULTI_STEP_1SHOT_DYNAMIC_STATIC_INTERM, PATH_MULTI_STEP_1SHOT_STATIC, PATH_MULTI_STEP_1SHOT_DYNAMIC_RANDOM, PATH_MULTI_STEP_1SHOT_DYNAMIC_SEMANTIC]

    # settings = ["zero_shot",  "1shot_static", "1shot_dynamic_random", "1shot_dynamic_semantic"]
    # labels = ["ZS", "1S-S", "1S-D-R", "1S-D-S"] 

    # paths = [ROOT1, ROOT_1SHOT, ROOT_1SHOT_DYNAMIC_RANDOM, ROOT_1SHOT_DYNAMIC_SEMANTIC]
    
    
    #paths = [PATH_MULTI_STEP_ZS, PATH_MULTI_STEP_1SHOT_DYNAMIC_STATIC_INTERM, PATH_MULTI_STEP_1SHOT_STATIC, PATH_MULTI_STEP_1SHOT_DYNAMIC_RANDOM, PATH_MULTI_STEP_1SHOT_DYNAMIC_SEMANTIC]
    #paths = [PATH_MULTI_STEP_1SHOT_DYNAMIC_SEMANTIC]
    # labels = ["1S_S"]
    # paths = [PATH_MULTI_STEP_ZS]
    #paths = [PATH_MULTI_STEP_1SHOT_DYNAMIC_SEMANTIC]
    
    
    #labels = ["ZS\n",  "1S-S\n(Interm.)", "1S-S\n(Prod.)", "1S-D-R\n", "1S-D-S\n"] 

    
    title ="MULTI_HOP" # or "2hop"
    for path, shot, label in zip(paths, settings, labels):


        for type_comparison in ["cypher_queries", "retrieved_results"]:
           
            # Use multi-step extraction function for multi-step paths
            is_multi_step = "MULTI" in str(path) or "multi" in str(path)
            if is_multi_step:
                df = extract_multi_data_from_json(path, type_comparison=type_comparison)
                title = "MULTI_HOP"
                LEGEND_TEXT  = [
                "1 – Minimal",
                "2 – 1 + Instructional with Partial Snippets",
                "3 – 2 + Illustrative with Full Snippets",
                "4 – 3 + SMILES verbatim",
                "5 – 4 + Strict RETURN constraint",
                ]
            else:
                df = extract_data_from_json(path, type_comparison=type_comparison)
                title = "2hop"
                LEGEND_TEXT  = [
                "1 – Base Contextual",
                "2 – 1 + Explicit MATCH Order",
                "3 – 2 + Direction",
                "4 – 3 + Yield",
                "5 – 4 + Full Context Rules",
            ]
      
            print(f"Loaded {len(df)} records from {path}")


            if type_comparison == "cypher_queries":
                ORDER_METRIC = ["bleu", "meteor", "rougeL_f1"]
            elif is_multi_step:
                ORDER_METRIC = ["exact_path_precision", "exact_path_recall", "exact_path_f1", "partial_path_recall"]
            else:
                ORDER_METRIC=["precision", "recall", "f1"]


            n_experiments = len(df["experiment"].unique())
 
            query_order, experiments, palette = prepare_axes_info(
                df=df, order_metric=ORDER_METRIC, n_colors=n_experiments)

            fig = plot_prompt_boxes(
                df, query_order, experiments, palette,
                #legend_text=LEGEND_TEXT,
                type_comparison=type_comparison,
                title=label,
                n_cols=1,  # Always use single column layout
                save_to=f"GReacRAG/evaluation/figures/{type_comparison}_{shot}_{title}.png"
            )










# Evaluation Framework

This module contains a comprehensive evaluation framework for assessing the performance of the Text2Cypher system. The framework evaluates both Cypher query generation and retrieval results across multiple dimensions.

## Overview

The evaluation framework consists of three main components:
1. **Core Evaluation Scripts** - Metrics computation for Cypher queries and retrieval results
2. **Statistical Testing** - Statistical significance testing for comparing different approaches
3. **Analysis & Visualization** - Comprehensive error analysis and result visualization

## Core Evaluation Files

### `run_evaluation.py`
The main orchestrator script that runs comprehensive evaluations on generated results.

**Key Features:**
- Evaluates both Cypher query generation and retrieval results
- Supports both single-step and multi-step retrieval evaluation
- Groups results by query type for detailed analysis
- Outputs structured JSON metrics files

**Usage:**
```bash
# For single-step retrieval evaluation
python run_evaluation.py --gen-dir path/to/generated --out-dir path/to/output --gt-file ground_truth.json

# For multi-step retrieval evaluation
python run_evaluation.py --gen-dir path/to/generated --out-dir path/to/output --gt-file ground_truth.json --multi-step
```

### `cypher_evaluation.py`
Specialized evaluation for Cypher query generation quality.

**Metrics Computed:**
- **Exact Match**: Binary exact string matching after normalization
- **BLEU Score**: Token-level similarity using SMILES-aware tokenization
- **METEOR Score**: Semantic similarity with stemming and synonyms
- **ROUGE-L F1**: Longest common subsequence-based similarity
- **Query Error Rate**: Percentage of syntactically invalid queries

**Key Functions:**
- `tokenize_cypher_preserving_smiles()`: SMILES-aware tokenization for chemical queries
- `normalize_cypher_query()`: Standardizes whitespace and formatting
- `evaluate_cypher_predictions()`: Main evaluation function

### `retrieval_evaluation.py`
Evaluates the quality of retrieved reaction data and chemical information.

**Core Functionality:**
- **Key Matching**: Between predicted and ground truth keys
  - Exact normalized matching
  - Synonym-based matching (e.g., "precursors" → "reactants")
  - Stemming-based matching
  - Embedding-based semantic matching
- **Metrics**: Precision, Recall, F1
- **Context Completeness**: Tracks missing vs. incomplete information

**Key Functions:**
- `flatten_retrieved_results_by_key()`: Extracts and flattens nested result structures
- `match_pred_to_gt_keys()`: Multi-pass key matching algorithm
- `evaluate_retrieved_results()`: Main evaluation with macro/micro averaging

### `multi_step_retrieval_evaluation.py`
Specialized evaluation for multi-step reaction pathway retrieval.

**Pathway-Specific Metrics:**
- **Exact Path Precision/Recall/F1**: Complete pathway matching
- **Partial Path Recall**: Order-sensitive prefix/suffix overlap
- **Path Length Match**: Validates correct pathway length
- **Path Count Match**: Ensures correct number of pathways returned
- **Exact Path-Set Accuracy**: Strict accuracy for complete pathway sets

**Key Functions:**
- `_shared_prefix_len()` / `_shared_suffix_len()`: Order-sensitive overlap calculation
- `_best_pred_to_gt_prefix_or_suffix_recall()`: Flexible pathway matching

## Evaluation Workflow

1. **Data Preparation**: Organize generated results and ground truth files
2. **Metric Computation**: Run `run_evaluation.py` to compute all metrics
3. **Statistical Testing**: Use `statistical_testing/` to assess significance
4. **Error Analysis**: Use `analysis/` tools for detailed failure analysis
5. **Visualization**: Generate plots and reports using visualization tools



## Key Features


### Multi-Level Evaluation
The evaluation framework operates at two complementary levels:
- **Cypher Query Generation**: Evaluates the quality of generated Cypher queries through exact string matching, BLEU, METEOR, ROUGE-L scores, and syntax error detection
- **Retrieved Results Quality**: 
  - **Single-step retrieval**: Precision, Recall, and F1 metrics computed for the values under matched keys between predicted and ground truth results
  - **Multi-step retrieval**: Exact path precision/recall/F1, partial path recall, exact path-set accuracy, path length match, and path count match for pathway validation

### Robust Key Matching
The retrieval evaluation employs a sophisticated multi-pass key matching algorithm:
1. Exact normalized matching 
2. Synonym-based matching
3. Stemming-based matching (many-to-one, the matched key is not removed from the umatched ground truth keys)
4. Embedding-based semantic matching (many-to-one, the matched key is not removed from the umatched ground truth keys)

### Comprehensive Metrics
- Query generation quality (BLEU, METEOR, ROUGE-L)
- Information retrieval performance (Precision, Recall, F1, Jaccard)
- Context completeness tracking
- Pathway structure validation (exact and partial matching)



## Related Documentation
- **Error Analysis**: See `analysis/README.md` for comprehensive failure analysis tools

# Analysis Scripts for Cypher and Retrieval Error Detection

Contains scripts for error detection and analysis in both retrieved results and generated Cypher queries.

## Overview

The analysis toolkit provides comprehensive error detection and analysis capabilities for:
- Cypher query syntax and semantic errors
- Retrieval performance and accuracy issues  

## Scripts

### `analyze_cypher_queries.py`
Analyzes Cypher query generation quality focusing on:
- **Relation directionality errors**: Detects incorrect arrow directions in relationships
- **Relation order validation**: Checks if relations follow expected ordering patterns
- **WITH clause usage**: Identifies queries using intermediate processing steps
- **Query structure analysis**: Extracts and validates Cypher query components

### `analyze_retrieved_results.py` 
Main retrieval error detection script that identifies:

#### Retrieval Error Types Detected:
1. **Empty Retrievals**: Queries that return no results when they should
2. **Incorrect SMILES Entities**: SMILES incorrectly copied from questions to Cypher queries. These include missing brackets for ions, atom substitutions (S→C), or the loss of entire molecule parts. 
3. **Missing Context Retrieval**: Missing chemical entities in results: reactants, agents, solvents, products, co-products.

4. **Incomplete Context Retrieval**: Retrieved results are only partially correct (some but not all)
expected entities. Query is incorrect semantically, commonly due to variable reuse.

5. **Wrong Reactant Directionality**: Incorrect relationship directions for retrieved reactants, or `-[REACTS_IN]->` pointing from reaction node to molecule node, and not vice versa.

6. **Null Yield Values**: Missing or invalid yield information
7. **Duplicate Data**: Redundant entries in retrieved results

#### Detection Mechanisms:
- **SMILES Pattern Matching**: Uses regex patterns and template matching to validate chemical structure identifiers
- **F1 Score Analysis**: Identifies imperfect retrievals (F1 < 1.0) for detailed error categorization  
- **Reaction Component Completeness Checking**: Compares retrieved vs. ground truth entities for each chemical component

### `analyze_retrieved_results_multi_step.py`
Specialized analysis for multi-step chemical reaction pathways:

#### Multi-Step Specific Error Detection:
1. **Wrong Directionality**: Arrows don't point to named nodes correctly in Cypher queries
2. **Incorrect Entity Names**: Molecule names from questions not found in generated Cypher queries  
3. **Incorrect Context**: Intermediate results exist but final results are missing
4. **Invalid Query**: Query execution failed due to syntax or semantic errors
5. **Incorrect Pathway Length**: Wrong number of reaction steps specified in query patterns
6. **Incorrect Number of Paths Retrieved**: Query returned zero paths when multiple expected
7. **Undirected Traversal**: Missing directional arrows in reaction network traversal

#### Advanced Pattern Analysis:
- **Arrow Direction Validation**: Checks if arrows point to nodes with name properties using regex patterns
- **Path Length Pattern Matching**: Validates `*..n` and `*1..n` patterns in Cypher path expressions and checks retrieved sequence length
- **Entities **: Extracts SMILES strings from generated queries based on the template used for generation and verifies their presence within the queries.
- **Relationship Pattern Validation**: Verifies correct usage of `[:REACTS_IN|PRODUCES]` relationship patterns, with the directional arrow poiniting to the quoted entity.

- **Bidirectional Traversal Analysis**: Validates that pathway queries are strictly directional, that is, with explicit `]->` or `<-[`
### `plotting_utils.py`
Visualization utilities for error analysis:
- **Heatmap Generation**: Creates visual representations of error patterns across query types

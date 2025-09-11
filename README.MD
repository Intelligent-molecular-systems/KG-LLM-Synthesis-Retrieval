# Chemical Reaction QA System

This is a comprehensive framework for querying chemical reaction databases using natural language. It converts user questions into Cypher queries, executes them against a Neo4j graph database, and optionally generated responses based on the retrieved information.

## Project Structure

- **[`reaction_planning/`](./reaction_planning/README.md)** - Core Text2Cypher pipeline for converting natural language to Cypher queries
- **[`graph/`](./graph/README.md)** - Tools for building and managing the Neo4j knowledge graph of chemical reactions. In addition, contains functionality to generate reaction datasets by sampling molecules and populating query templates for evaluation.
- **[`evaluation/`](./evaluation/README.md)** - Comprehensive evaluation framework for assessing system performance

## Quick Start

1. Install dependencies: `pip install -r requirements.txt`. 
2. Set up the Neo4j knowledge graph (see [`graph/README.md`](./graph/README.md))
3. Run the Text2Cypher pipeline (see [`reaction_planning/README.md`](./reaction_planning/README.md))
4. Evaluate results (see [`evaluation/README.md`](./evaluation/README.md))

For detailed instructions on each component, please refer to the README files in the respective directories.
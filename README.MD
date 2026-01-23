# Grounding Large Language Models in Reaction Knowledge Graphs for Synthesis Retrieval

This repository is the official implementation of [Grounding Large Language Models in Reaction Knowledge Graphs for Synthesis Retrieval](https://arxiv.org/abs/2601.16038), accepted at [ML4Molecules 2025](https://moleculediscovery.github.io/workshop2025/) (ELLIS UnConference workshop), Copenhagen, Denmark, December 2, 2025 

This is a comprehensive framework for querying chemical reaction databases using natural language. It converts user questions into Cypher queries, executes them against a Neo4j graph database, and optionally generates responses based on the retrieved information.

<p align="center">
<img width="500" alt="Cover" src="https://raw.githubusercontent.com/Intelligent-molecular-systems/KG-LLM-Synthesis-Retrieval/blob/main/cover_pipeline_scheme.png" />

## Table of contents
- [Abstract](#Abstract)
- [Project Structure](#Project-Structure)
- [Quick Start](#Quick-Start)
- [Cite us](#Cite-us)

## Abstract

Large Language Models (LLMs) can aid synthesis planning in chemistry, but standard prompting methods often yield hallucinated or outdated suggestions. We study LLM interactions with a reaction knowledge graph by casting reaction path retrieval as a Text2Cypher (natural language to graph query) generation problem, and define single- and multi-step retrieval tasks. We compare zero-shot prompting to one-shot variants using static, random, and embedding-based exemplar selection, and assess a checklist-driven validator/corrector loop. To evaluate our framework, we consider query validity and retrieval accuracy. We find that one-shot prompting with aligned exemplars consistently performs best. Our checklist-style self-correction loop mainly improves executability in zero-shot settings and offers limited additional retrieval gains once a good exemplar is present. We provide a reproducible Text2Cypher evaluation setup to facilitate further work on KG-grounded LLMs for synthesis planning.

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

## Cite Us
```
@article{BunkovaLLM4retrieval,
  title={Grounding Large Language Models in Reaction Knowledge Graphs for Synthesis Retrieval},
  author={Bunkova, Olga and Di Fruscia, Lorenzo and Rupprecht, Sophia and Schweidtmann, Artur M. and Reinders, Marcel J.T. and Weber, Jana M.},
  journal={arXiv:2601.16038},
  year={2026},
}
```

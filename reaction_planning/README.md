# Reaction Planning Module

The `reaction_planning` module is a Text2Cypher pipeline for chemical reaction querying using Large Language Models (LLMs) and Neo4j knowledge graphs (KGs).

## Overview

This module converts user questions directly into Cypher queries using various prompt engineering strategies, executes them against a Neo4j graph database containing chemical reactions, and optionally generates natural language responses based on the retrieved data.


## Key Features

- **Text2Cypher Generation**: Direct conversion of natural language questions to Cypher queries using LLMs
- **Multi-Strategy Prompt Engineering**: Zero-shot, few-shot (static, dynamic similarity-based, and random)
- **Cypher Query Validation**: Automated syntax checking and LLM-based validation of generated queries
- **Pre-execution Validation**: Uses EXPLAIN statement to verify query syntax before execution
- **LLM Correction**: Automated correction of invalid Cypher queries using LLM feedback
- **Directional Correction**: Automatic correction of relationship directions based on graph schema
- **Comprehensive Evaluation Framework**: Built-in evaluation tools for performance analysis and benchmarking
- **Multiple LLM Support**: Compatible with OpenAI GPT models, Hugging Face models, and Ollama (including local deployment)

## Architecture

### Workflow Overview

The GReacRAG reaction planning module implements a sophisticated LangGraph-based workflow for converting natural language questions into executable Cypher queries and generating meaningful responses. The following diagram illustrates the complete workflow:

![LangGraph QA Workflow](../figures/langgraph_qa_workflow.png)

#### Workflow Steps:

1. **Question Input**: User asks a natural language question about chemical reactions

2. **Cypher Generation**: LLM converts question to Cypher query using selected prompting strategy

3. **Syntax Pre-validation**: Quick syntax check using Neo4j's EXPLAIN statement

4. **LLM Validation** (Optional): LLM validates query syntax and semantics against graph schema

5. **Query Correction** (Optional): LLM automatically fixes invalid queries with error feedback

6. **Directional Correction**: Validates and corrects relationship directions based on schema

7. **Query Execution**: Executes validated query against Neo4j database

8. **Response Generation**: Converts retrieved data into natural language answers

### Core Components

1. **Text2Cypher Pipeline** (`graphQA/`): Main pipeline for converting questions to Cypher queries and generating responses
2. **Prompt Management** (`prompts/`): Four prompting strategies (zero-shot, static few-shot, similarity-based, random) with templates for generation, validation, correction, and QA responses 
3. **Query Processing**: Cypher validation, correction, and execution with advanced multi-step retrieval capabilities
4. **Evaluation Framework** (`../evaluation/`): Comprehensive tools for testing, benchmarking, and analyzing pipeline performance


### Key Classes

**Core Pipeline Classes:**
- `GraphQAPipeline`: Main pipeline orchestrating the entire Text2Cypher workflow, including query generation, validation, correction, execution, and response generation
- `OverallState` & `OutputState`: TypedDict classes defining the workflow state structure for LangGraph-based processing

**Prompt Strategy Classes:**
- `PromptBuilder` (Abstract): Base class for different prompting strategies in Text2Cypher conversion
- `ZeroShotPromptBuilder`: Generates Cypher queries without examples using direct prompt engineering
- `StaticFewShotPromptBuilder`: Uses fixed few-shot example(s) across all queries
- `DynamicFewShotPromptBuilder`: Dynamically selects most relevant examples using semantic similarity
- `RandomFewShotPromptBuilder`: Randomly selects few-shot examples 

**Query Processing Classes:**
- `CypherValidator`: LLM-based validation of generated Cypher queries with structured output
- `CypherCorrector`: Automated correction of invalid Cypher queries using LLM feedback
- `CypherDirectionalityCorrector`: Schema-aware correction of relationship directions in queries

**Workflow Management:**
- `build_graph_qa_workflow()`: Creates and configures the LangGraph workflow for automated query processing
- **Node Functions**: Individual workflow components that can be executed conditionally:
  - `generate_cypher_node`: Converts natural language to Cypher using selected prompting strategy
  - `validate_cypher_node`: Validates generated queries for syntax and semantic correctness
  - `correct_cypher_node`: Automatically fixes invalid queries using LLM feedback
  - `execute_query_node`: Executes validated queries against the Neo4j database
  - `generate_answer_node`: Converts retrieved data into natural language responses
- **Conditional Routing**: Workflow automatically routes between validation, correction, and execution based on query validity
- **State Management**: Maintains query state, validation results, and retrieved data throughout the workflow

## Installation & Setup

### Prerequisites

1. **Neo4j Database**: A running Neo4j instance with chemical reaction data
2. **Python Environment**: Python 3.8+
3. **API Keys**: 
   - OpenAI API key (for GPT models)
   - Hugging Face token (for HF models)


### Configuration

Create a configuration file `config_neo4j.json`:

```json
{
    "NEO4J_URI": "bolt://localhost:7687",
    "NEO4J_USERNAME": "neo4j",
    "NEO4J_PASSWORD": "your_password"
}
```

## Usage


#### Basic Usage

Run the script with default settings (zero-shot prompting):

```bash
python -m GReacRAG.reaction_planning.graphQA.main
```

#### Command Line Arguments

**Input Data:**
- `--input_file`: Path to JSON file containing evaluation questions (default: `GReacRAG/evaluation/2-hop/cypher_2hop_eval_200_corrected.json`)

**Model Selection:**
- `--llama`: Use LLaMA models via Hugging Face
- `--local_model_path`: Path to local model directory (optional for LLaMA)

**Prompt Configuration:**
- Prompts and labels must be specified directly in the code by modifying the `PROMPT_TEMPLATES` mapping and `labels` list in `main.py`

**Prompting Strategies:**
- `--prompting_strategy`: Choose from:
  - `zero-shot`: No examples provided
  - `static-few-shot`: Fixed examples for all queries
  - `dynamic-similarity-few-shot`: Examples selected by semantic similarity
  - `dynamic-random-few-shot`: Randomly selected examples

**Few-Shot Configuration:**
- `--few_shot_examples_bank_path`: Path to JSON file containing few-shot examples

**Retrieval & Validation:**
- `--multi_step_retrieval`: Enable multi-step query processing
- `--use_llm_validation`: Enable LLM-based Cypher validation

#### Example Commands

**Zero-shot with multi-step retrieval:**
```bash
python -m GReacRAG.reaction_planning.graphQA.main \
    --input_file /path/to/input/file \
    --prompting_strategy zero-shot \
    --multi_step_retrieval
```

**Dynamic similarity-based few-shot with validation:**
```bash
python -m GReacRAG.reaction_planning.graphQA.main \
    --prompting_strategy dynamic-similarity-few-shot \
    --use_llm_validation \
    --few_shot_examples_bank_path /path/to/few_shot_example_bank
```

**Static few-shot for multi-hop evaluation:**
```bash
python -m GReacRAG.reaction_planning.graphQA.main \
    --prompting_strategy static-few-shot \
    --input_file GReacRAG/evaluation/multi-hop/cypher_multi_hop_eval_300.json \
    --multi_step_retrieval \
    --few_shot_examples_bank_path path/to/few_shot_example_bank \
    --use_llm_validation
```

**Using LLaMA models:**
```bash
python -m GReacRAG.reaction_planning.graphQA.main \
    --llama \
    --prompting_strategy zero-shot \
    --local_model_path /path/to/local/model
```

**Note:** To test different prompt templates, modify the ``PROMPT_TEMPLATE`` dictionary in the `main.py` file:

#### Performance Features

- **Concurrent Processing**: Configurable concurrency (default: 2 concurrent requests)
- **Chunked Processing**: Processes questions in chunks (400 per chunk) to prevent memory issues
- **Progress Tracking**: Uses tqdm for progress visualization
- **Error Handling**: Continues processing even if individual queries fail
- **Incremental Saving**: Saves progress after each chunk to prevent data loss

#### Configuration Requirements

Before running the main script, ensure you have:

1. **Environment Variables:**
   ```bash
   export OPENAI_API_KEY="your_openai_api_key"
   export HF_TOKEN="your_huggingface_token"  # For LLaMA models
   ```

2. **Neo4j Configuration File:**
   Create `GReacRAG/graph/config_neo4j.json` with your database credentials



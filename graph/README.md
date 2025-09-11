# Data Loading and Preprocessing

Instructions on how to load and preprocess the chemical reaction data can be found at: https://github.com/sustainable-processes/ORDerly

# Neo4j Setup

To set up a Neo4j database, please follow the official installation guide:  
[Neo4j Operations Manual – Installation](https://neo4j.com/docs/operations-manual/current/installation/)

# Graph Module

This module provides tools for building, populating, and visualizing a Neo4j knowledge graph of chemical reactions and molecules.

## Overview

The graph module enables the creation and management of a Neo4j graph database that stores:
- **Molecules**: Chemical compounds (reactants, products, solvents, agents)
- **Reactions**: Chemical transformation processes
- **Relationships**: Connections between molecules and reactions with properties like yields

## Files Description

### Core Files

- **`chemical_reaction_graph.py`**: Main graph builder class that handles Neo4j database operations
- **`graph_visualizer.py`**: 3D visualization tools for exploring the knowledge graph
- **`main.py`**: Entry point script for populating the Neo4j database
- **`generate_data.py`**: Data sampling and query generation tools for evaluation datasets
- **`config_neo4j.json`**: Configuration file containing Neo4j connection parameters

## Key Components

### Neo4jGraphBuilder (`chemical_reaction_graph.py`)

The main class responsible for building and populating the Neo4j graph database.

**Key Features:**
- Thread-safe node creation and relationship management
- Caching mechanism for efficient node reuse
- Parallel processing for large datasets
- Support for different molecule roles (reactants, products, solvents, agents)

**Main Methods:**
- `create_molecule_node()`: Creates molecule nodes with thread safety
- `create_reaction_node()`: Creates reaction nodes
- `create_relationship()`: Establishes relationships between nodes
- `insert_data()`: Processes dataframes in parallel using thread pools
- `process_row()`: Handles individual reaction records

**Node Types:**
- **Molecule**: Represents chemical compounds with `name` property
- **Reaction**: Represents chemical reactions with `id`, `name`, and `type` properties

**Relationship Types:**
- `REACTS_IN`: Connects reactants to reactions
- `PRODUCES`: Connects reactions to products (with optional yield property)
- `USES_SOLVENT`: Connects reactions to solvents
- `USES_AGENT`: Connects reactions to catalysts/agents

### Dataset Generation (`generate_data.py`)

The dataset generation module creates evaluation datasets by sampling molecules from the Neo4j knowledge graph and populating predefined query templates with the sampled data.

**Key Features:**
- **Molecule Sampling**: Extracts molecules from the graph based on various criteria (frequency, yield, pathway complexity)
- **Query Template Population**: Fills predefined query templates with sampled molecules to create realistic evaluation queries
- **Dataset Creation**: Generates structured evaluation datasets for testing graph query performance
- **Multi-step Path Sampling**: Identifies molecules connected through multi-step synthesis pathways

**Main Sampling Functions:**
- `sample_top_products()`: Samples molecules produced in at least two reactions from the graph
- `sample_products()`: General sampling of product molecules 
- `sample_reaction_product_sets()`: Samples sets of products from individual reactions
- `sample_multi_step_products()`: Finds molecules reachable through multi-step synthesis paths
- `sample_multi_step_pairs()`: Identifies start-target molecule pairs connected by synthesis pathways

**Dataset Generation Functions:**
- `generate_filled_queries_single_hop()`: Creates single-step evaluation queries by populating templates
- `generate_filled_queries_multi_hop()`: Generates multi-step synthesis evaluation queries
- `fill_template()`: Populates individual query templates with sampled molecular data
- `run_cypher_query()`: Executes generated queries to validate results


## Setup and Usage

### Prerequisites

1. **Neo4j Database**: Install and configure Neo4j
2. **Python Dependencies**:
   ```bash
   pip install py2neo pandas tqdm networkx plotly
   ```

### Configuration

1. Update `config_neo4j.json` with your Neo4j connection details:
   ```json
   {
       "NEO4J_URI": "bolt://localhost:7687",
       "NEO4J_USERNAME": "your_username",
       "NEO4J_PASSWORD": "your_password"
   }
   ```

### Populating the Database

Run the main script to populate the Neo4j database:

```bash
python -m GReacRAG.graph.main
```

This will:
- Load reaction data from `GReacRAG/data/orderly/orderly_ord_train.parquet`
- Process the first 50,000 reactions
- Create molecule and reaction nodes
- Establish relationships between them


## Data Schema

### Node Properties

**Molecule Nodes:**
- `name`: Chemical compound name/identifier

**Reaction Nodes:**
- `id`: Unique reaction identifier
- `name`: Reaction string representation
- `type`: Always "Reaction"

### Relationship Properties

**PRODUCES Relationships:**
- `yield`: Product yield percentage (when available)

## Performance Features

- **Thread Safety**: All database operations are thread-safe using locks
- **Caching**: Node cache prevents duplicate creation
- **Parallel Processing**: Multi-threaded data insertion for large datasets
- **Progress Tracking**: Real-time progress bars using tqdm

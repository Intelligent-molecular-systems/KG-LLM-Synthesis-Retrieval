import pandas as pd

from GReacRAG.data_loaders import load_json
from GReacRAG.graph.chemical_reaction_graph import Neo4jGraphBuilder


def populate_neo4j():
    config = load_json("GReacRAG/graph/config_neo4j.json")
    print(f"Loading configuration from GReacRAG/graph/config_neo4j.json: {config}")
    df_cleaned=pd.read_parquet("GReacRAG/data/orderly/orderly_ord_train.parquet")

    graph_inserter = Neo4jGraphBuilder(config)
    graph_inserter.insert_data(df_cleaned[:50000])



if __name__ == "__main__":
    populate_neo4j()
    print("Neo4j database populated successfully.")
import json
import os
import pandas as pd
from py2neo import Graph, Node, Relationship
from tqdm import tqdm
import concurrent.futures
import threading

class Neo4jGraphBuilder:
    def __init__(self, config):
        uri = config.get("NEO4J_URI")
        user = config.get("NEO4J_USERNAME")
        password = config.get("NEO4J_PASSWORD")


        self.graph = Graph(uri, auth=(user, password))

        self.node_lock = threading.Lock()  # Lock for thread safety
        self.node_cache = {}  # Cache to track created nodes

    def get_existing_node(self, name):
        """Checks if a node already exists in the graph or local cache."""
        # Check local cache first
        with self.node_lock: # Add this lock
            if name in self.node_cache:
                return self.node_cache[name]
            
        # if name in self.node_cache:
        #     return self.node_cache[name]
        
        # If not in cache, check database
        return self.graph.evaluate("MATCH (n:Molecule {name: $name}) RETURN n", name=name)

    def create_molecule_node(self, name):
        """Creates and merges a molecule node with thread safety."""
        if pd.notna(name) and name != "NULL":
            # Check cache first without lock for efficiency
            if name in self.node_cache:
                return self.node_cache[name]
                
            with self.node_lock:
                # Check again after acquiring lock
                if name in self.node_cache:
                    return self.node_cache[name]
                    
                # Not in cache, check database
                existing_node = self.graph.evaluate("MATCH (n:Molecule {name: $name}) RETURN n", name=name)
                if existing_node:
                    self.node_cache[name] = existing_node
                    return existing_node
                    
                # Create new node
                node = Node("Molecule", name=name)
                self.graph.merge(node, "Molecule", "name")
                self.node_cache[name] = node
                return node
        return None

    def create_reaction_node(self, reaction_id, reaction_name, description=None):
        """Creates and merges a reaction node with thread safety."""
        with self.node_lock:
            reaction = Node("Reaction", id=reaction_id, name=reaction_name, type="Reaction")
            self.graph.merge(reaction, "Reaction", "id")
            return reaction

    def create_relationship(self, node1, relation, node2, properties=None):
        """Creates and merges a relationship between two nodes if both exist."""
        if node1 and node2:
            with self.node_lock: # Lock
                if properties:
                    rel = Relationship(node1, relation, node2, **properties)
                else:
                    rel = Relationship(node1, relation, node2)
                self.graph.merge(rel)
        # if node1 and node2:
        #     if properties:
        #         rel = Relationship(node1, relation, node2, **properties)
        #     else:
        #         rel = Relationship(node1, relation, node2)
        #     self.graph.merge(rel)

    def get_product_yield(self, col, row):
        """Extracts the product yield from the corresponding yield column."""
        product_index = col.split("_")[-1] 
        yield_col = f"yield_{product_index}" 
        return row.get(yield_col) 

    def process_row(self, i, row):
        """Processes a single row to create nodes and relationships."""
        # Reaction node
        reaction = self.create_reaction_node(i, row.get("rxn_str"), row.get("procedure_details"))

        # Mappings of component roles
        role_mapping = {
            "reactant_": "REACTS_IN",
            "product_": "PRODUCES",
            "solvent_": "USES_SOLVENT",
            "agent_": "USES_AGENT",
        }

        for col, molecule in row.items():
            prefix = next((p for p in role_mapping if col.startswith(p)), None)
            if not prefix:
                continue

            relationship = role_mapping[prefix]
            molecule_node = self.create_molecule_node(molecule)
            
            if not molecule_node:
                continue
            
            relationship_properties = {}
            if prefix == "product_": 
                product_yield = self.get_product_yield(col, row)
                relationship_properties["yield"] = product_yield
                # if product_yield is not None:
                #     relationship_properties["yield"] = product_yield
            
            self.create_relationship(
                molecule_node if "reactant_" in col else reaction,
                relationship,
                reaction if "reactant_" in col else molecule_node,
                properties=relationship_properties if relationship_properties else None
            )

    def insert_data(self, df, num_workers=4):
        """Processes the dataframe in parallel using a thread pool."""
        
        total_rows = len(df)
        batch_size = max(1, total_rows // num_workers)
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = []
            

            with tqdm(total=total_rows, desc="Processing all rows") as pbar:
     
                for start_idx in range(0, total_rows, batch_size):
                    end_idx = min(start_idx + batch_size, total_rows)
                    batch_df = df.iloc[start_idx:end_idx]
                    
                    # Submit batch for processing with the progress bar
                    future = executor.submit(self._process_batch, batch_df, start_idx, pbar, batch_size)
                    futures.append(future)
                
        
                for future in concurrent.futures.as_completed(futures):
                    try:
                        future.result()
                    except Exception as e:
                        print(f"Error processing batch: {e}")

    def _process_batch(self, batch_df, start_idx, pbar, batch_size):
        """Process a batch of rows."""
        for i, row in batch_df.iterrows():
            self.process_row(i, row)
           
            pbar.update(1)  # Update the progress bar for each processed row
import networkx as nx
import plotly.graph_objects as go
from py2neo import Graph
from tqdm import tqdm

class GraphVisualizer:
    """Class to visualize a subset of the graph from a Neo4j database."""
    
    def __init__(self, config):
        """Initialize the GraphVisualizer with a Neo4j connection."""
        
        uri = config.get("NEO4J_URI")
        user = config.get("NEO4J_USERNAME")
        password = config.get("NEO4J_PASSWORD")


        self.graph = Graph(uri, auth=(user, password))
        self.node_color_map = {
            "Reactant": "green",
            "Product": "orange",
            "Agent": "red",
            "Solvent": "purple",
            "Reaction": "gray",
        }

    def fetch_random_reactions(self, num_reactions=10):
        """Retrieve random reaction nodes and their connected nodes from Neo4j."""
        query = f"""
        MATCH (r:Reaction)
        WITH r ORDER BY rand() LIMIT {num_reactions}
        MATCH (r)-[rel]-(n)
        RETURN r.name AS reaction, labels(r)[0] AS reaction_type, r.type AS reaction_subtype,
               n.name AS connected_node, labels(n)[0] AS connected_type, n.type AS connected_subtype,
               type(rel) AS relation
        """
        return self.graph.run(query).data()

    def build_graph(self, results):
        """Construct a NetworkX graph from the retrieved data."""
        G = nx.DiGraph()
        for row in tqdm(results, desc="Building Graph"):
            reaction_color = self.node_color_map.get(row["reaction_subtype"], "gray")
            connected_color = self.node_color_map.get(row["connected_subtype"], "blue")

            # Add reaction node
            G.add_node(row["reaction"], label=row["reaction_subtype"], color=reaction_color)
            # Add connected node
            G.add_node(row["connected_node"], label=row["connected_subtype"], color=connected_color)
            # Add edge
            G.add_edge(row["reaction"], row["connected_node"], label=row["relation"])
        return G

    def generate_plot_data(self, G):
        """Generate node and edge data for visualization."""
        pos = nx.spring_layout(G, dim=3, seed=42)

        edge_x, edge_y, edge_z, edge_text = [], [], [], []
        for edge in G.edges(data=True):
            x0, y0, z0 = pos[edge[0]]
            x1, y1, z1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            edge_z.extend([z0, z1, None])
            edge_text.append(f"{edge[2]['label']}")  

        node_traces = {node_type: {"x": [], "y": [], "z": [], "hovertext": []} for node_type in self.node_color_map}
        for node, data in G.nodes(data=True):
            x, y, z = pos[node]
            node_type = data["label"] if "label" in data else "Unknown"
            hovertext = f"{node} ({node_type})"
            
            if node_type in node_traces:
                node_traces[node_type]["x"].append(x)
                node_traces[node_type]["y"].append(y)
                node_traces[node_type]["z"].append(z)
                node_traces[node_type]["hovertext"].append(hovertext)

        return edge_x, edge_y, edge_z, edge_text, node_traces

    def visualize(self, num_reactions=10):
        """Retrieve, process, and visualize the graph."""
        results = self.fetch_random_reactions(num_reactions)
        G = self.build_graph(results)

        if len(G.nodes) == 0:
            print("No nodes to visualize.")
            return

        edge_x, edge_y, edge_z, edge_text, node_traces = self.generate_plot_data(G)

        # Create edge trace (edges should display hover text but NOT appear in legend)
        edge_trace = go.Scatter3d(
            x=edge_x, y=edge_y, z=edge_z, mode='lines',
            line=dict(width=2, color='gray'),
            hoverinfo='text', text=edge_text,  
            showlegend=False  
        )

        # Create separate traces for each node type
        node_trace_list = []
        for node_type, trace_data in node_traces.items():
            if trace_data["x"]: 
                node_trace_list.append(
                    go.Scatter3d(
                        x=trace_data["x"], y=trace_data["y"], z=trace_data["z"], 
                        mode='markers', hoverinfo='text', text=trace_data["hovertext"],
                        marker=dict(size=10, color=self.node_color_map[node_type], opacity=0.9, line=dict(width=2, color='black')),
                        name=node_type  
                    )
                )

       
        fig = go.Figure(
            data=[edge_trace] + node_trace_list,  
            layout=go.Layout(
                title="3D Knowledge Graph",
                titlefont_size=16, showlegend=True, hovermode="closest",
                margin=dict(b=20, l=5, r=5, t=40),
                scene=dict(
                    xaxis=dict(showbackground=False, showticklabels=False, zeroline=False),
                    yaxis=dict(showbackground=False, showticklabels=False, zeroline=False),
                    zaxis=dict(showbackground=False, showticklabels=False, zeroline=False)
                )
            )
        )

        fig.show()


from langchain.vectorstores import Neo4jVector
from langchain_huggingface import HuggingFaceEmbeddings
from py2neo import Graph



class Neo4jNodeVectorizer:
    def __init__(self, config, embeddings, model_name="laituan245/molt5-base"):
        """
        Initializes the Neo4j connection.
        """
        self.uri = config.get("NEO4J_URI")
        self.username = config.get("NEO4J_USERNAME")
        self.password = config.get("NEO4J_PASSWORD")
        self.index_name = config.get("INDEX_NAME", "chemical_embeddings")
        self.graph = Graph(self.uri, auth=(self.username, self.password))
        self.embedding_model=embeddings
        # self.embedding_model = HuggingFaceEmbeddings(
        #     model_name=model_name,
        #     model_kwargs={
        #         "trust_remote_code": True
                
        #     },  
        #     encode_kwargs={
        #         "pooling_mode": "mean"
        #     },  
        # )

    def create_vector_nodes(self):
        """
        Create VectorNodes for both Molecules, store embeddings, and link them.
        """
        query = """
        MATCH (n)
        WHERE n:Molecule 
        MERGE (v:VectorNode {original_id: id(n)})
        SET v.name = n.name
        MERGE (v)-[:EMBEDDING_FOR]->(n)
        """
        # OR n:Reaction
        self.graph.run(query)
        print("Vector nodes for Molecule created successfully.")

    def get_vector_store(self):
        """
        Create a new Neo4jVector store for embeddings.
        """
        db = Neo4jVector.from_existing_graph(
            embedding=self.embedding_model,
            url=self.uri,
            username=self.username,
            password=self.password,
            index_name=self.index_name,
            node_label="VectorNode",
            text_node_properties=["name"],
            embedding_node_property="embedding",
        )
        print(f"Loaded Neo4j vector store '{self.index_name}'.")
        return db

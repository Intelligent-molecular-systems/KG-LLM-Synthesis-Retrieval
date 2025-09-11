import random
from typing import List, Dict, Tuple
import json
from tqdm import tqdm
import pandas as pd
from py2neo import Graph



def load_json(path: str) -> List[Dict[str, str]]:
    with open(path, "r") as f:
        return json.load(f)


def load_templates(path: str) -> List[Dict[str, str]]:
    return pd.read_csv(path, sep=";").to_dict(orient="records")


def sample_top_products(
    graph: Graph, limit=5000, reaction_yield: bool = False
) -> List[str]:
    query = """
    MATCH (m:Molecule)<-[:PRODUCES]-(:Reaction)
    WITH m, COUNT(*) AS cnt
    WHERE cnt >= 2
    RETURN m.name AS mol
    LIMIT $limit
    """

    if reaction_yield:
        query = """
        MATCH (m:Molecule)<-[p:PRODUCES]-(:Reaction)
        WHERE p.yield IS NOT NULL AND NOT isNaN(p.yield)
        WITH m.name AS mol, COUNT(p) AS cnt, MAX(p.yield) AS max_yield
        WHERE cnt >= 2
        RETURN mol, max_yield AS r_yield
        ORDER BY r_yield DESC
        LIMIT $limit
        """

    return [r["mol"] for r in graph.run(query, limit=limit)]


def sample_products(graph: Graph, limit=10000) -> List[str]:
    query = """
    MATCH (m:Molecule)<-[:PRODUCES]-(:Reaction)
    RETURN m.name AS mol
    LIMIT $limit
    """
    return [r["mol"] for r in graph.run(query, limit=limit)]


def sample_reaction_product_sets(
    graph: Graph, product_count: int, limit=1000
) -> List[List[str]]:
    query = """
    MATCH (r:Reaction)-[:PRODUCES]->(m:Molecule)
    WITH r, COLLECT(DISTINCT m.name) AS prods
    WHERE size(prods) = $product_count
    RETURN prods
    LIMIT $limit
    """
    return [
        r["prods"] for r in graph.run(query, product_count=product_count, limit=limit)
    ]


def sample_reaction_product_sets_min_size(
    graph: Graph, min_size: int = 2, limit: int = 1000
) -> List[List[str]]:
    query = """
    MATCH (r:Reaction)-[:PRODUCES]->(m:Molecule)
    WITH r, COLLECT(DISTINCT m.name) AS prods
    WHERE size(prods) >= $min_size
    RETURN prods
    LIMIT $limit
    """
    results = []
    for r in graph.run(query, min_size=min_size, limit=limit):
        results.extend(r["prods"])
    return list(set(results))



def sample_multi_step_products(
    graph: Graph,
    steps: int,
    limit: int = 1000,
    max_paths_per_mol: int = 50
) -> List[str]:
    pattern_parts = ["(m0:Molecule)"]
    for i in range(steps):
        pattern_parts.append(
            f"-[:REACTS_IN]->(r{i}:Reaction)"
            f"-[:PRODUCES]->(m{i+1}:Molecule)"
        )
    
    pattern = "".join(pattern_parts)
    print(pattern)
    final_mol = f"m{steps}"
    
    query = f"""
    MATCH {pattern}
    WITH {final_mol}.name AS mol2, count(*) AS num_paths
    WHERE num_paths <= $max_paths
    RETURN mol2
    ORDER BY rand()
    LIMIT $limit
    """
    result = graph.run(query, max_paths=max_paths_per_mol, limit=limit)
    return [r["mol2"] for r in result]

def sample_multi_step_pairs(
    graph: Graph,
    steps: int,
    max_path_count: int = 100,
    limit: int = 100
) -> List[Tuple[str, str]]:
    """
    Use APOC to find (start_mol, target_mol) pairs connected by exactly `exact_path_count`
    synthesis paths of `steps` length (i.e., 2*steps hops).
    """

    
    query = """
    MATCH (start:Molecule)
    WITH start
    LIMIT 500 
    CALL apoc.path.expandConfig(start, {
        relationshipFilter: 'REACTS_IN>|PRODUCES>',
        minLevel: $hops,
        maxLevel: $hops,
        uniqueness: 'NODE_PATH'
    }) YIELD path
    WITH start.name AS start_mol, last(nodes(path)).name AS target_mol, count(DISTINCT path) AS path_count
    WHERE path_count <= $max_path_count
    ORDER BY rand()
    RETURN start_mol, target_mol
    LIMIT $limit
    """

    results = graph.run(query, hops = 2 * steps, max_path_count=max_path_count, limit=limit)

    return [(r["start_mol"], r["target_mol"]) for r in results]


def generate_filled_queries_multi_hop(
    graph: Graph, templates: List[Dict[str, str]], n_values: List[int], queries_per_n: int = 100
) -> List[Dict[str, str]]:
    filled_queries = []
    used_mol2 = set()

    for n in tqdm(n_values, desc="Generating queries for n values"):

        

        mol_pairs = sample_multi_step_pairs(graph, steps=n, limit=300)
        mol_pairs = list(set(mol_pairs))  # ensure uniqueness
        print(f"Found {len(mol_pairs)} unique mol pairs for n = {n}")


        single_mol_templates = [t for t in templates if "{mol1}" not in t["question"]]
        pair_mol_templates = [t for t in templates if "{mol1}" in t["question"]]
        print(f"Found {len(single_mol_templates)} single-mol templates and {len(pair_mol_templates)} pair-mol templates for n = {n}")


        mol2_list = sample_multi_step_products(graph, steps=n, limit=1000)
        mol2_list = list(set(mol2_list))  # ensure uniqueness
        print(f"Found {len(mol2_list)} unique mol2 candidates for n = {n}")


        # For each single-mol template, randomly select 100 mol2 values

        for t in tqdm(single_mol_templates, desc="Filling single-mol templates"):
            mol2_list = [mol for mol in mol2_list if mol not in used_mol2]
            selected_mols = random.sample(mol2_list, queries_per_n)
            for mol in selected_mols:
                filled_queries.append({
                    "query_type": t["query_type"],
                    "n": n,
                    "question": t["question"].format(mol2=mol, n=n),
                    "cypher_query": t["cypher_query"].format(mol2=mol, n=2 * n)
                })
                used_mol2.add(mol)
           


        # For queries that require both mol1 and mol2
        for t in tqdm(pair_mol_templates, desc="Filling pair-mol templates"):
            print(len(mol_pairs), "mol pairs available for n =", n)
            selected_pairs = random.sample(mol_pairs, queries_per_n)

            #mol_pairs = [(m1, m2) for (m1, m2) in mol_pairs if m2 not in used_mol2]

            for mol1, mol2 in selected_pairs:
                filled_queries.append({
                    "query_type": t["query_type"],
                    "n": n,
                    "question": t["question"].format(mol1=mol1, mol2=mol2, n=n),
                    "cypher_query": t["cypher_query"].format(mol1=mol1, mol2=mol2, n=2 * n)
                })
                #used_mol2.add(mol2)
            

    return filled_queries





# Fill in Templates
def join_with_and(items: List[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def fill_template(
    type: str, nl: str, cypher: str, mol: str, cypher_pc: str
) -> Dict[str, str]:
    return {
        "query_type": type,
        "question": nl.replace("{mol}", mol),
        "cypher_query": cypher.replace("{mol}", mol),
        "cypher_query_pc": cypher_pc.replace("{mol}", mol),
    }


def fill_multi_product_template(
    type: str, nl: str, cypher: str, mols: List[str], cypher_pc: str
) -> Dict[str, str]:
    quoted = ", ".join(f"'{m}'" for m in mols)
    cypher_filled = cypher.replace("$targetMols", f"[{quoted}]")
    cypher_filled_pc = cypher_pc.replace("$targetMols", f"[{quoted}]")
    mol_str = join_with_and(mols)
    return {
        "query_type": type,
        "question": nl.replace("{mol}", mol_str),
        "cypher_query": cypher_filled,
        "cypher_query_pc": cypher_filled_pc,
    }


def generate_filled_queries_single_hop(
    graph: Graph, templates: List[Dict[str, str]]
) -> List[Dict[str, str]]:
    filled = []

    # Pre-sampled molecules and product sets
    products_sampled = sample_products(graph, limit=10000)
    products_produced_in_multiple_reactions = sample_top_products(graph, limit=1000)

    molecule_sets_by_size = {
        k: sample_reaction_product_sets(graph, k, 3000) for k in (2, 3, 4)
    }

    molecules_with_co_products = sample_reaction_product_sets_min_size(
        graph, min_size=2, limit=1000
    )
    single_product_molecules = sample_reaction_product_sets_min_size(
        graph, min_size=0, limit=1000
    )
    products_with_yield = sample_top_products(graph, limit=1000, reaction_yield=True)
    used = set()

    for tpl in templates:
        qtype = tpl["query_type"]
        qsubtype = tpl["query_subtype"]
        nl_template = tpl["question"]
        cy_template = tpl["cypher_query"]
        cy_pc_template = tpl["cypher_query_pc"]
        num_examples = int(tpl.get("example_count"))

        if "Multi-product Output" in qsubtype:

            size = int(qsubtype.split("(")[1].rstrip(")"))
            sets = molecule_sets_by_size.get(size, [])
            print(
                f"Sampling {len(sets)} sets of size {size} for template: {nl_template}"
            )

            for s in sets[:num_examples]:
                filled.append(
                    fill_multi_product_template(
                        qtype, nl_template, cy_template, s, cy_pc_template
                    )
                )

        elif qtype == "Co-product identification":
            num_positive = int(num_examples * 0.8)
            num_negative = num_examples - num_positive
            sampled_pos = set()
            random.shuffle(molecules_with_co_products)
            print(
                f"Sampling {len(molecules_with_co_products)} co-product molecules for template: {nl_template}"
            )

            for mol in molecules_with_co_products:
                if mol not in sampled_pos:
                    filled.append(
                        fill_template(
                            qtype, nl_template, cy_template, mol, cy_pc_template
                        )
                    )
                    sampled_pos.add(mol)
                if len(sampled_pos) >= num_positive:
                    break

            sampled_neg = random.sample(
                single_product_molecules,
                min(num_negative, len(single_product_molecules)),
            )
            for mol in sampled_neg:
                filled.append(
                    fill_template(qtype, nl_template, cy_template, mol, cy_pc_template)
                )

        elif qtype == "Best-yielding reaction":
            sampled_mols = random.sample(
                products_with_yield, min(num_examples, len(products_with_yield))
            )

            for mol in sampled_mols:
                filled.append(
                    fill_template(qtype, nl_template, cy_template, mol, cy_pc_template)
                )

        else:
            available = [
                m
                for m in products_sampled + products_produced_in_multiple_reactions
                if m not in used
            ]
            sampled_mols = random.sample(available, min(num_examples, len(available)))
            used.update(sampled_mols)

            for mol in sampled_mols:
                filled.append(
                    fill_template(qtype, nl_template, cy_template, mol, cy_pc_template)
                )

    return filled


def run_cypher_query(graph: Graph, cypher: str) -> List[Dict[str, str]]:
    """
    Run a Cypher query against the Neo4j graph and return results as a list of dictionaries.
    """
    results = graph.run(cypher).data()
    return results


def generate_multi_step_queries(graph: Graph,  n : List[int] = [4, 6, 10], queries_per_n: int = 100):  
    templates = load_templates("GReacRAG/evaluation/multi-hop/multi_hop_2stage.csv")
    print(f"Loaded {len(templates)} templates for multi-hop queries.")
    filled_queries = generate_filled_queries_multi_hop(graph, templates,  n, queries_per_n=queries_per_n)

    for fq in tqdm(filled_queries):
        fq["results"] = run_cypher_query(graph, fq["cypher_query"])

    print(f"Generated {len(filled_queries)} filled queries.")
    with open("GReacRAG/evaluation/multi-hop/cypher_multi_hop_eval_300.json", "w") as f:
        json.dump(filled_queries, f, indent=4)


def generate_single_step_queries(graph: Graph):
    templates = load_templates("GReacRAG/evaluation/2-hop/cypher_2hop_templates_1.csv")
    filled_queries = generate_filled_queries_single_hop(graph, templates)

    # filled_queries = load_json("GReacRAG/evaluation/2-hop/cypher_2hop_eval_200_corrected.json")
    for fq in tqdm(filled_queries):
        fq["results"] = run_cypher_query(graph, fq["cypher_query"])

    print(f"Generated {len(filled_queries)} filled queries.")
    # with open("GReacRAG/evaluation/2-hop/cypher_2hop_eval_200_corrected_1.json", "w") as f:
    #     json.dump(filled_queries, f, indent=4)



if __name__ == "__main__":
    
    graph = Graph("bolt://localhost:7687", auth=("neo4j", "password_olga"))
    print("Connected to Neo4j graph database.")

    generate_multi_step_queries(graph,  n = [4, 3, 2], queries_per_n=100)
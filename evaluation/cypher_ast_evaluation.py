import subprocess
import json
import re
import logging
from collections import defaultdict
from typing import Dict, List, Tuple
from pathlib import Path

from tqdm import tqdm
from zss import Node, distance
from GReacRAG.data_loaders import load_json, save_json_to_file
from GReacRAG.evaluation.evaluation_util import compute_mean_and_variance


from zss import Node as ZSSNode

class ASTNode(ZSSNode):
    def get_children(self):
        return self.children

    def get_label(self):
        return self.label
    

def get_ast(query: str) -> dict:
    result = subprocess.run(
        ["./parse_cypher"], input=query, capture_output=True, text=True
    )
    if result.stderr:
        print(result.stderr)

    if result.returncode != 0:
        logging.warning(
            "Failed to parse query:\n%s\nError: %s", query, result.stderr.strip()
        )
        return {}

    return json.loads(result.stdout)


# ------------------------------------------------------------------------
#  clauses whose order we consider immaterial
ORDER_INSENSITIVE = {"query", "MATCH", "OPTIONAL MATCH", "WITH", "RETURN"}
# ------------------------------------------------------------------------


def ast_to_zss_tree(d):
    # 1 ─ unwrap {"script": {...}} 
    if isinstance(d, dict) and "script" in d:
        d = d["script"]

    # 2 ─ normal recursion on dicts (your original skeleton)
    if isinstance(d, dict):
        node_type = d.get("type", "")

        # skip variable identifiers in the TED
        if node_type == "identifier":
            return None

        # label construction --------------------------------
        label = node_type
        if "reltype" in d:
            label += f":{d['reltype']}"
        if "direction" in d:
            label += f":{d['direction']}"
        elif "label" in d:
            label += f":{d['label']}"

        node = Node(label)
        children = d.get("children", [])

        # 3 sort children

        if node_type == "query":
            CLAUSE_ORDER = {
                "MATCH": 0, "OPTIONAL MATCH": 0,
                "WITH": 1,
                "RETURN": 2
            }
            children.sort(key=lambda n:
                CLAUSE_ORDER.get(n.get("type", ""), 99)
            )
        
        if node_type.upper() in ORDER_INSENSITIVE: 

            def stable_key(n):
                if isinstance(n, dict):
                    return (
                        n.get("type", ""),
                        n.get("reltype", ""),
                        n.get("label", ""),
                        n.get("direction", ""),
                    )
                return str(n)

            children = sorted(children, key=stable_key)

        # 4 ─ already-present path normalisation (tweak the condition)
        if node_type == "pattern path" and len(children) == 3:
            left, rel, right = children
            left_label = extract_label(left)
            right_label = extract_label(right)
            direction = rel.get("direction")

            # choose canonical order even if one end has no label
            # if (left_label or right_label) and (left_label > right_label):
            key = lambda l: l if l else "~"  # ensure empty string comes last
            if key(left_label) > key(right_label):
                children = [right, rel, left]

                # flip the stored direction
                if direction == "inbound":
                    rel["direction"] = "outbound"
                elif direction == "outbound":
                    rel["direction"] = "inbound"

        # 5 recurse
        for child in children:
            child_node = ast_to_zss_tree(child)
            if child_node is not None:
                node.addkid(child_node)

        return node

    # 6 list handling 
    elif isinstance(d, list):
        node = Node("list")
        for item in d:
            child_node = ast_to_zss_tree(item)
            if child_node is not None:
                node.addkid(child_node)
        return node

    # 7 fallback -----------------------------------
    else:
        return Node(str(d))


# def relaxed_label_dist(label_a: str, label_b: str) -> int:
#     """
#     Treat two labels as equal (cost 0) if their *kinds* match, ignoring
#     any suffix after the first ':'  (e.g. direction or reltype).
#     """
#     kind_a = label_a.split(":", 1)[0]
#     kind_b = label_b.split(":", 1)[0]
#     return 0 if kind_a == kind_b else 1


def extract_label(node_dict):
    if not isinstance(node_dict, dict):
        return ""
    for child in node_dict.get("children", []):
        if isinstance(child, dict) and child.get("type") == "label":
            return child.get("label", "")
    return ""


def print_tree(node, indent=0):
    print("  " * indent + node.label)
    for child in node.children:
        print_tree(child, indent + 1)


# def ast_to_zss_tree(d):
#     if isinstance(d, dict):
#         node = Node(d.get("type", ""))
#         for child in d.get("children", []):
#             node.addkid(ast_to_zss_tree(child))
#         return node
#     elif isinstance(d, list):
#         node = Node("list")
#         for item in d:
#             node.addkid(ast_to_zss_tree(item))
#         return node
#     else:
#         return Node(str(d))



# def custom_update_cost(node1, node2):
#     """
#     Custom cost function for ZSS Tree Edit Distance.
#     Assigns a higher penalty for a direct flip between 'inbound' and 'outbound'
#     directions in 'rel_pattern' nodes.
#     """
#     # If labels are identical, no cost (no edit needed)
#     if node1.label == node2.label:
#         return 0

#     # Check if both nodes are related to relationship patterns and have directional labels
#     is_rel_pattern1 = node1.label.startswith("rel pattern:")
#     is_rel_pattern2 = node2.label.startswith("rel pattern:")

#     if is_rel_pattern1 and is_rel_pattern2:
#         # Extract the directional part of the label
#         # e.g., for "rel pattern:outbound", gets "outbound"
#         dir1 = node1.label.split(':')[-1] if ':' in node1.label else ''
#         dir2 = node2.label.split(':')[-1] if ':' in node2.label else ''

#         # Define the penalty for a directional flip
#         DIRECTION_FLIP_PENALTY = 10.0  # Adjust this value as needed (e.g., 5, 20, etc.)

#         # If one is inbound and the other is outbound (or vice versa), apply high penalty
#         if (dir1 == "inbound" and dir2 == "outbound") or \
#            (dir1 == "outbound" and dir2 == "inbound"):
#             return DIRECTION_FLIP_PENALTY
        
#         # If they are rel_pattern nodes but the difference is not a direct flip
#         # (e.g., one is undirected, or different rel types are merged into label in a way
#         # not solely direction-dependent, though your label construction should avoid this),
#         # apply a standard penalty.
#         return 1.0 # Default cost for general differences between rel patterns

#     # For all other types of node label differences, apply a standard cost
#     return 1.0 # Default cost for all other substitutions



def custom_insert_cost(node: Node) -> float:
    if "optional match" in node.label.lower():
        return 2.0
    if "match" in node.label.lower():
        return 3.0
    if "return" in node.label.lower():
        return 1.0
    return 1.0

def custom_remove_cost(node: Node) -> float:
    if "uses_agent" in node.label.lower() or "uses_solvent" in node.label.lower():
        return 5.0  # Heavy penalty for missing crucial clauses
    if "match" in node.label.lower():
        return 3.0
    return 1.0

def custom_update_cost(node1: Node, node2: Node) -> float:
    if node1.label == node2.label:
        return 0.0

    # Flip in relationship direction (rel pattern)
    if "rel pattern" in node1.label and "rel pattern" in node2.label:
        dir1 = node1.label.split(":")[-1]
        dir2 = node2.label.split(":")[-1]
        if dir1 != dir2:
            return 5.0  # Penalize flips
    return 2.0  


def compute_ted_distances(
    generated_asts: List[dict],
    gt_asts: List[dict],
    gen_data: List[dict],
    gt_data: List[dict],
) -> Dict[Tuple[int, int], int]:
    ted_by_qtype = defaultdict(list)
    error_by_qtype = defaultdict(list)

    for i, (gen_ast, gt_ast, gen_item, gt_item) in tqdm(
    enumerate(zip(generated_asts, gt_asts, gen_data, gt_data)),
    total=len(generated_asts)  # or len(gen_data)
    ):
        query_type = gt_item["query_type"]

        error_by_qtype[query_type].append(gen_item.get("cypher_errors"))

        if not gen_ast or not gt_ast:
            continue
     
        tree_gen = ast_to_zss_tree(gen_ast)
        tree_gt = ast_to_zss_tree(gt_ast)

        ted = distance(
            tree_gen,
            tree_gt,
            update_cost=custom_update_cost,
            insert_cost=custom_insert_cost,
            remove_cost=custom_remove_cost, 
            get_children=Node.get_children,
        )

        if query_type == "Precursor identification" and i == 0:
            print("START")
            print("GEN TREE")
            print_tree(tree_gen, indent=1)
            print("GT TREE")
            print_tree(tree_gt, indent=1)

            print(gen_item["generated_cypher"])
            print(gt_item["cypher_query"])

            print("END")
            print(f"Tree Edit Distance for query {i} ({query_type}): {ted}")
            print()

        ted_by_qtype[query_type].append(ted)

    results = {
        qtype: {
            **compute_mean_and_variance(scores),
            "error_rate": sum(e is not None for e in error_by_qtype[qtype])
            / len(error_by_qtype[qtype]),
            "parse_rate": len(scores) / 200,
        }
        for qtype, scores in ted_by_qtype.items()
    }

    return results


if __name__ == "__main__":

    GT = "GReacRAG/evaluation/2-hop/cypher_2hop_eval_200.json"
    GT_AST = "GReacRAG/evaluation/2-hop/ast/ast.json"
    cypher_type = "classic_style"  # "classic_style"  # or "pattern_comprehension"
    n = 1
    i = 4

    GEN_AST = f"GReacRAG/evaluation/2-hop/ast/{cypher_type}/ast_cypher_2hop_prompt_optimization_gpt_1200_{n}_{i}.json"
    GEN = f"GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_experiments/zero_shot/{cypher_type}/cypher_2hop_prompt_optimization_gpt_1200_{n}_{i}.json"
    OUT_DIR = f"GReacRAG/evaluation/2-hop/ast/{cypher_type}/metrics"

    gen_results = load_json(GEN)
    gt_results = load_json(GT)

    gen_ast = load_json(GEN_AST)
    gt_ast = load_json(GT_AST)

    gen_root = gen_ast[0]["script"]
    gt_root = gt_ast[0]["script"]

    output = compute_ted_distances(
        generated_asts=gen_ast, gt_asts=gt_ast, gt_data=gt_results, gen_data=gen_results
    )

    GEN_FILE = Path(GEN).stem
    output_path = Path(OUT_DIR) / Path(GEN_FILE).stem / "ted_metrics.json"
    save_json_to_file(output, Path(OUT_DIR) / f"{GEN_FILE}_ted_metrics.json")

    # pc = "" #"_pc"
    # PATH = "GReacRAG/evaluation/2-hop/mini1200/cypher_prompt_optimization_experiments/zero_shot/classic_style/"  # or "pattern_comprehension"
    # gen_dir = Path(PATH).expanduser().resolve()
    # gen_files = {f.stem: f for f in gen_dir.glob("*.json")}

    # pattern = r"cypher\n(.*)"

    # gt_queries = load_json("GReacRAG/evaluation/2-hop/cypher_2hop_eval_200_corrected.json")
    # gt_queries = [q[f"cypher_query{pc}"] for q in gt_queries]
    # ast = [get_ast(q) for q in gt_queries]

    # with open(f"GReacRAG/evaluation/2-hop/ast/ast{pc}.json", "w") as f:
    #     json.dump(ast, f, indent=2)

    # for _, gen_file in gen_files.items():

    #     results = load_json(gen_file)
    #     queries = []

    #     for item in results:
    #         if item.get("cypher_error"):
    #             queries.append("")
    #         else:
    #             match = re.search(pattern, item["generated_cypher"], re.DOTALL)
    #             if match:
    #                 queries.append(match.group(1))
    #             else:
    #                 queries.append(match)

    #     print(len(queries), "queries loaded from", gen_file)
    #     ast = []

    #     for q in queries:
    #         if q:
    #             ast.append(get_ast(q))
    #         else:
    #             ast.append({})

    #     print(f"Parsed {len(ast)} queries.")

    #     with open(f"GReacRAG/evaluation/2-hop/ast/ast_{gen_file.stem}{pc}.json", "w") as f:
    #         json.dump(ast, f, indent=2)

from typing import List, Tuple
import re
from langchain_neo4j.chains.graph_qa.cypher_utils import CypherQueryCorrector, Schema

class CypherDirectionalityCorrector:
    """
    Class to correct the directionality of relationships in Cypher queries.
    This class uses a schema to determine the correct direction of relationships.
    It also handles quoted entities to avoid parsing issues.
    1. Mask quoted entities (e.g., SMILES strings) to avoid parsing issues.
    2. Apply directionality correction using the CypherQueryCorrector.
    3. Unmask the quoted entities back to their original form.
    """

    def __init__(self, graph):
        self.graph = graph

    def mask_quoted_entities(self, text: str) -> Tuple[str, List[str]]:
        """
        Replace quoted substrings with placeholders to avoid parsing issues.
        Handles both single and double quotes, as well as lists of quoted strings.
        Returns the modified text and a list of the original quoted substrings.
        Args:
            text (str): The input text containing quoted substrings.    
        Returns:
            Tuple[str, List[str]]: A tuple containing the modified text and a list of original quoted substrings.
        """
     
        pattern = re.compile(
        r"""
        \[                                   # opening bracket
            \s*
            (?:
                (?:"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')   # 1st item
                (?:\s*,\s*(?:"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'))*   # more items
            )
            \s*
        \]                                   # closing bracket
        |
        "(?:[^"\\]|\\.)*"                    # standalone double-quoted string
        |
        '(?:[^'\\]|\\.)*'                    # standalone single-quoted string
        """,
        re.VERBOSE | re.DOTALL,
    )

        matches = []
        def replacer(match):
            matches.append(match.group())
            return f'__SMILES_{len(matches)-1}__'

        masked = pattern.sub(replacer, text)
        return masked, matches

    def unmask_quoted_entities(self, text: str, matches: List[str]) -> str:
        """
        Restore the quoted substrings after processing.
        Args:
            text (str): The text with placeholders.
            matches (List[str]): The list of original quoted substrings.
        Returns:
            str: The text with original quoted substrings restored.
        """
        for i, original in enumerate(matches):
            text = text.replace(f'__SMILES_{i}__', original)
        return text


    def apply_directionaly_correction(self, cypher: str) -> str:
        """Apply directional correction to the Cypher query using the graph schema.
        Args:
            cypher (str): The input Cypher query.
        Returns:
                str: The corrected Cypher query."""
        corrector_schema = [
            Schema(el["start"], el["type"], el["end"])
            for el in self.graph.structured_schema.get("relationships")
        ]
        cypher_query_corrector = CypherQueryCorrector(corrector_schema)

        masked_cypher, matches = self.mask_quoted_entities(cypher)
        corrected_cypher = cypher_query_corrector.correct_query(masked_cypher)
        corrected_cypher = self.unmask_quoted_entities(corrected_cypher, matches)
        
        return corrected_cypher
   


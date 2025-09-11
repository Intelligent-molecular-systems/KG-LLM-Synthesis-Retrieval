from typing import List, Optional
from pydantic import BaseModel, Field
from langchain.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate



VALIDATE_CYPHER_SYSTEM = """
You are a Cypher expert validating queries over a bipartite chemical reaction knowledge graph.
Your job is to check whether the query is syntactically valid, uses only schema-defined elements, retrieves complete reaction context, and is semantically appropriate for the question.
"""



VALIDATE_CYPHER_USER = """You must check the following:
* Are there any syntax errors?
* Does the query return the full reaction context — i.e., all :Molecule nodes connected to each :Reaction via REACTS_IN, PRODUCES, USES_AGENT, and USES_SOLVENT — regardless of the user's intent?
* Are variables reused incorrectly in a way that limits the query’s ability to match all relevant nodes (e.g., using the same variable name for a single product and for collecting all products)?
* If any explicit entity value (e.g., SMILES string) is mentioned in the question, it must appear in the query exactly as given — case-sensitive, with square brackets and other characters preserved. Do not change, normalize, or remove characters. For example, "[Cl-]" in the question must remain exactly "[Cl-]" in the query, not "Cl-".
* If the question does not ask about reaction yield, the query must not include any yield-related filtering or conditions

Schema:
{schema}

Question:
{question}

Cypher:
{cypher}

Make sure you don't make any mistakes!
Return your answer as a JSON object with keys is_valid (boolean) and errors (list of strings) if present. Do not include any additional explanation or formatting."""




VALIDATE_CYPHER_USER_MULTI_ONE_SHOT = """
You are a Cypher expert validating queries over a bipartite chemical reaction knowledge graph.
Your job is to check whether the query is syntactically valid, uses only schema-defined elements, retrieves complete reaction context, and is semantically appropriate for the question.

You must check the following:
Definitions:
- <pathVar> = the variable bound to the variable-length traversal in MATCH (e.g., `MATCH p = (...)`). If multiple, use the one connecting start/target.

Checks:
* Context (reaction-only output):
  - Do the WITH/RETURN clauses project only :Reaction nodes (e.g., `WITH [n IN nodes(<pathVar>) WHERE n:Reaction] AS reaction_nodes RETURN DISTINCT reaction_nodes`)?
  - They must NOT project molecule payloads (e.g., `intermediate_molecules`) or any :Molecule properties.

* Step–hop mapping (only if the question specifies exactly K steps):
  - Extract K from the question. The check PASSES if ANY of the following is true:
      • `size(relationships(<pathVar>)) = 2*K`, OR
      • the pattern uses exact-length `*{{2*K}}`.
    (Do NOT also complain about an upper bound like `*..(2*K)` if equality is asserted.)
  - Additionally require strict Molecule↔Reaction alternation AND `size([n IN nodes(<pathVar>) WHERE n:Reaction]) = K`.


Schema:
{schema}

Question:
{question}

Cypher:
{cypher}

Make sure you don't make any mistakes!
Return your answer as a JSON object with keys is_valid (boolean) and errors (list of strings) if present. Do not include any additional explanation or formatting.
### Example
<question>
What are the intermediate molecules involved in synthesizing {{TARGET_SMILES}} in exactly 4 reaction steps?"
</question>

<cypher>
```
WITH '{{TARGET_SMILES}}' AS targetName
MATCH path = (start:Molecule)-[:REACTS_IN|PRODUCES*..8]->(target:Molecule {{name: targetName}})
...
WITH [n IN nodes(path) WHERE n:Molecule AND n.name <> targetName AND n.name <> start.name] AS intermediate_molecules
RETURN DISTINCT intermediate_molecules;  // ❌ not reaction-only
```
</cypher>

<output>
{{
  "is_valid": false,
  "errors": [
    "Reaction-only output required: the query projects :Molecule nodes via `intermediate_molecules`, which is NOT correct."
  ]
}}
</output>
"""



VALIDATE_CYPHER_EXAMPLES_MULTI_HOP = """
### Example
<question>
What are the intermediate molecules involved in synthesizing {{TARGET_SMILES}} in exactly 4 reaction steps?"
</question>

<cypher>
```
WITH '{{TARGET_SMILES}}' AS targetName
MATCH path = (start:Molecule)-[:REACTS_IN|PRODUCES*..8]->(target:Molecule {{name: targetName}})
...
WITH [n IN nodes(path) WHERE n:Molecule AND n.name <> targetName AND n.name <> start.name] AS intermediate_molecules
RETURN DISTINCT intermediate_molecules;  // ❌ not reaction-only
```
</cypher>

<output>
{{
  "is_valid": false,
  "errors": [
    "Reaction-only output required: the query projects :Molecule nodes via `intermediate_molecules`, which is NOT correct."
  ]
}}
</output>
"""


VALIDATE_CYPHER_EXAMPLES = """
### Example
<question>
What is the reaction that produces X?
</question>

<cypher>
```
MATCH (r:Reaction)-[:PRODUCES]->(target_product:Molecule {{name:$X}})
RETURN
  r.id         AS reaction_id,
  target_product.name AS product;
```
</cypher>

<output>
{{
  "is_valid": false,
  "errors": [
    "The query does not return full reaction context. It omits reactants, agents, solvents, and other products connected to the same reaction."
  ]
}}
</output>
"""



CYPHER_VALIDATOR_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(VALIDATE_CYPHER_SYSTEM),
    HumanMessagePromptTemplate.from_template(
        VALIDATE_CYPHER_USER + "\n\n" + VALIDATE_CYPHER_EXAMPLES
    ),
])


CYPHER_VALIDATOR_PROMPT_MULTI_HOP = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(VALIDATE_CYPHER_SYSTEM),
    HumanMessagePromptTemplate.from_template(
        VALIDATE_CYPHER_USER_MULTI_ONE_SHOT + "\n\n" + VALIDATE_CYPHER_EXAMPLES_MULTI_HOP
    ),
])

class ValidateCypherOutput(BaseModel):
    """
    LLM-based validation result of a Cypher query.
    """
    is_valid: bool = Field(
        description="True if the Cypher statement is valid according to schema and syntax; otherwise False."
    )
    errors: Optional[List[str]] = Field(
        description="List of reasons why the Cypher query is invalid, if any."
    )

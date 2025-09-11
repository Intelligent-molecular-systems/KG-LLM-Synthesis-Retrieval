from langchain.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate

CYPHER_CORRECTOR_SYSTEM = """
You are a Cypher expert assisting a junior developer working with a chemical reaction knowledge graph.
Your job is to correct Cypher queries based on provided error messages and schema structure.

Only return the corrected Cypher query.
Wrap the entire Cypher query in triple backticks, and do not include any other text.
"""

CYPHER_CORRECTOR_USER = """
Check for invalid syntax or semantics and return a corrected Cypher statement.

<schema>
{schema}
</schema>

Ensure the corrected query returns full reaction context (reactants, products, agents, solvents) when :Reaction nodes are queried.
Note: Respond ONLY with the corrected Cypher query, wrapped in triple backticks.
Do not include any explanations or extra text.

<question>
{question}
</question>

<cypher query>
{cypher}
</cypher query>


<errors>
{errors}        
</errors>
"""

CYPHER_CORRECTOR_PROMPT = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(CYPHER_CORRECTOR_SYSTEM),
    HumanMessagePromptTemplate.from_template(CYPHER_CORRECTOR_USER),
])



CYPHER_CORRECTOR_USER_MULTI_HOP = """
Check for invalid syntax or semantics and return a corrected Cypher statement.

<schema>
{schema}
</schema>

Fix ONLY what <errors> describe. Make the smallest edits that fully resolve them. Do not add new logic.
Reaction-only output: the final RETURN must project only :Reaction nodes.
Note: Respond ONLY with the corrected Cypher query, wrapped in triple backticks.
Do not include any explanations or extra text.

<question>
{question}
</question>

</question>

<cypher query>
{cypher}
</cypher query>


<errors>
{errors}        
</errors>
"""


CYPHER_CORRECTOR_USER_MULTI_HOP = """
Check for invalid syntax or semantics and return a corrected Cypher statement.

<schema>
{schema}
</schema>

Fix ONLY what <errors> describe. Make the smallest edits that fully resolve them. Do not add new logic.

# --- Reaction-only output contract ---
- The final projection MUST be a single column named `reaction_nodes` defined from the path variable:
      WITH [x IN nodes(<pathVar>) WHERE x:Reaction] AS reaction_nodes
      RETURN reaction_nodes
- Do NOT use UNWIND anywhere. If present, remove it and return the list directly.
- Do NOT project :Molecule nodes or any molecule properties.
- Preserve the existing path variable from MATCH (e.g., `p`); replace <pathVar> with it.
# --- End contract ---

<question>
{question}
</question>

</question>

<cypher query>
{cypher}
</cypher query>


<errors>
{errors}
</errors>
"""


CYPHER_CORRECTOR_PROMPT_MULTI_HOP = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(CYPHER_CORRECTOR_SYSTEM),
    HumanMessagePromptTemplate.from_template(CYPHER_CORRECTOR_USER_MULTI_HOP),
])
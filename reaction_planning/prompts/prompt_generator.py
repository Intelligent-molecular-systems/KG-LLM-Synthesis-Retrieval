import os
from abc import ABC, abstractmethod
from typing import List, Dict, Optional
import json
import random

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain.prompts.example_selector import SemanticSimilarityExampleSelector

from GReacRAG.reaction_planning.prompts.prompt_templates.cypher_prompts import (
    CYPHER_FEW_SHOT_PROMPT_EXAMPLES_TEMPLATE,
)

EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/all-mpnet-base-v2",  # "NeuML/pubmedbert-base-embeddings"
)


NL = "\n"


class PromptBuilder(ABC):
    """Abstract base class for prompt strategies."""

    def __init__(self, system_template: str, user_template: str, schema: str):
        self.system_template = system_template
        self.user_template = user_template
        self.schema = schema

    def build_prompt_template(self) -> ChatPromptTemplate:
        """Build and return a prompt template."""
        return ChatPromptTemplate.from_messages(
            [
                SystemMessagePromptTemplate.from_template(self.system_template),
                HumanMessagePromptTemplate.from_template(self.user_template),
            ]
        )

    @abstractmethod
    def build_prompt_inputs(self, question: str) -> Dict[str, str]:
        pass

    @abstractmethod
    def create_prompt(self, **kwargs) -> ChatPromptTemplate:
        """Subclasses must override or explicitly accept base behavior."""
        return self.build_prompt_template().partial(schema=self.schema)


class FewShotFormatterMixin:
    def format_few_shots(self, examples: List[Dict[str, str]]) -> str:
        return (2 * NL).join(
            CYPHER_FEW_SHOT_PROMPT_EXAMPLES_TEMPLATE.format(**example)
            for example in examples
        )


class ZeroShotPromptBuilder(PromptBuilder):
    """Generates a Cypher query prompt using few-shot learning."""

    def __init__(self, system_template: str, user_template: str, schema: str):
        """
        Args:
            system_template: Template for system prompt
            user_template: Template for human/user message
            schema: Graph schema passed as context
            few_shot_examples: List of dicts with 'query' and 'cypher_query' entries
        """
        super().__init__(system_template, user_template, schema)

    def create_prompt(self, **kwargs) -> ChatPromptTemplate:
        return super().create_prompt(**kwargs)

    def build_prompt_inputs(self, question: str) -> Dict[str, str]:
        return {"question": question}


class StaticFewShotPromptBuilder(PromptBuilder, FewShotFormatterMixin):
    """Generates a Cypher query prompt using few-shot learning."""

    def __init__(
        self,
        system_template: str,
        user_template: str,
        schema: str,
        few_shot_examples: Optional[List[Dict[str, str]]] = None,
    ):
        """
        Args:
            system_template: Template for system prompt
            user_template: Template for human/user message
            schema: Graph schema passed as context
            few_shot_examples: List of dicts with 'query' and 'cypher_query' entries
        """
        super().__init__(system_template, user_template, schema)
        self.few_shot_examples = few_shot_examples

    def create_prompt(self, **kwargs) -> ChatPromptTemplate:
        """
        Create and return a FewShotPromptTemplate.

        Returns:
            A LangChain FewShotPromptTemplate object
        """
        prompt = self.build_prompt_template()
        return prompt.partial(
            schema=self.schema,
            few_shot_examples=self.format_few_shots(self.few_shot_examples),
        )

    def build_prompt_inputs(self, question: str) -> Dict[str, str]:
        return {
            "question": question,
            "few_shot_examples": self.format_few_shots(self.few_shot_examples),
        }


class DynamicFewShotPromptBuilder(PromptBuilder, FewShotFormatterMixin):
    """Generates a Cypher query prompt using few-shot learning based on semantic similarity to query intent."""

    def __init__(
        self,
        system_template: str,
        user_template: str,
        schema: str,
        few_shot_examples: Optional[List[Dict[str, str]]] = None,
        k: Optional[int] = 1,
        model_name: Optional[str] = None,
    ):
        """
        Args:
            system_template: Template for system prompt
            user_template: Template for human/user message
            schema: Graph schema passed as context
            few_shot_examples: List of dicts with 'query' and 'cypher_query' entries
        """
        super().__init__(system_template, user_template, schema)
        self.few_shot_examples = few_shot_examples

        self.embedding_model = HuggingFaceEmbeddings(
            model_name=model_name or EMBEDDING_MODEL_NAME
        )
        self.example_selector = SemanticSimilarityExampleSelector.from_examples(
            examples=self.few_shot_examples,
            embeddings=self.embedding_model,
            vectorstore_cls=FAISS,
            k=k,
            input_keys=["query_type"],
        )
        self.selected_examples = []

    def mask_smiles_entities():
        pass

    
    def create_prompt(self, **kwargs) -> ChatPromptTemplate:
        return super().create_prompt(**kwargs)

    def build_prompt_inputs(self, question: str) -> Dict[str, str]:
        self.selected_examples = self.example_selector.select_examples(
            {"query_type": question}
        )
        # print(question, self.selected_examples)
        #print(f"Selected {len(selected_examples)} random examples for question: {question}")
        return {
            "question": question,
            "few_shot_examples": self.format_few_shots(self.selected_examples),
        }


class RandomFewShotPromptBuilder(PromptBuilder, FewShotFormatterMixin):
    """Generates a Cypher query prompt using few-shot learning based on random selection."""

    def __init__(
        self,
        system_template: str,
        user_template: str,
        schema: str,
        few_shot_examples: Optional[List[Dict[str, str]]] = None,
        k: Optional[int] = 1,
    ):
        """
        Args:
            system_template: Template for system prompt
            user_template: Template for human/user message
            schema: Graph schema passed as context
            few_shot_examples: List of dicts with 'query' and 'cypher_query' entries
        """
        super().__init__(system_template, user_template, schema)
        self.few_shot_examples = few_shot_examples
        self.k = k
        self.selected_examples = []

    def create_prompt(self, **kwargs) -> ChatPromptTemplate:
        return super().create_prompt(**kwargs)

    def build_prompt_inputs(self, question: str) -> Dict[str, str]:
        self.selected_examples = random.sample(self.few_shot_examples, self.k)

       #print(f"Selected {len(selected_examples)} random examples for question: {question}")
        return {
            "question": question,
            "few_shot_examples": self.format_few_shots(self.selected_examples),
        }
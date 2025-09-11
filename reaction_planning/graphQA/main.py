import argparse
import asyncio
import json
import logging
import os
import sys
from typing import Dict, List, Optional

# Enable debug logging for asyncio
logging.getLogger('asyncio').setLevel(logging.DEBUG)

from langgraph.graph import StateGraph
from tqdm import tqdm
from tqdm.asyncio import tqdm_asyncio

logging.basicConfig(
    filename="prompt_optimization.log",
    filemode="a",  # append mode
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)

import torch
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from langchain_neo4j import Neo4jGraph
from langchain_openai import ChatOpenAI
from transformers import BitsAndBytesConfig

from GReacRAG.data_loaders import load_json
from GReacRAG.reaction_planning.graphQA.cypher_graph_qa_pipeline import GraphQAPipeline
from GReacRAG.reaction_planning.graphQA.graph_cypher_qa_workflow import (
    build_graph_qa_workflow,
)
from GReacRAG.reaction_planning.prompts.prompt_generator import (
    DynamicFewShotPromptBuilder,
    PromptBuilder,
    RandomFewShotPromptBuilder,
    StaticFewShotPromptBuilder,
    ZeroShotPromptBuilder,
)
from GReacRAG.reaction_planning.prompts.prompt_strategy_type import PromptStrategyType
from GReacRAG.reaction_planning.prompts.prompt_templates.cypher_corrector_prompts import *
from GReacRAG.reaction_planning.prompts.prompt_templates.cypher_prompts import *
from GReacRAG.reaction_planning.prompts.prompt_templates.cypher_prompts_multi_hop import *
from GReacRAG.reaction_planning.prompts.prompt_templates.cypher_validator_prompts import *

token = os.environ.get("HF_TOKEN")
print(f"Using Hugging Face token: {token}")


base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../"))
config_path = os.path.join(base_dir, "GReacRAG/graph/config_neo4j.json")
print(f"Loading configuration from {config_path}")
config = load_json(config_path)


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
MAX_CONCURRENT_REQUESTS = 2 
QUERY_TIMEOUT = 20.0  


async def run_workflow(graph: StateGraph, question: str, pipeline: GraphQAPipeline, multi_step_retrieval: bool):
    initial_state = {"question": question, "pipeline": pipeline, "multi_step_retrieval": multi_step_retrieval}
    return await graph.ainvoke(initial_state)


def run_workflow_sync(graph: StateGraph, question: str, pipeline: GraphQAPipeline):
    initial_state = {"question": question, "pipeline": pipeline}
    return graph.invoke(initial_state)


def get_prompt_builder(
    prompt: str, schema: str, prompt_strategy: PromptStrategyType, few_shot_examples: Optional[List[Dict[str, str]]] = None,
):
    if prompt_strategy == PromptStrategyType.FEW_SHOT_SIMILARITY:
        if few_shot_examples is None:
            raise ValueError(
                "Few-shot examples are required for FEW_SHOT_SIMILARITY strategy."
            )
        print("Using embedding-based selected few-shot examples.")
        return DynamicFewShotPromptBuilder(
            system_template=prompt,
            user_template=CYPHER_USER_PROMPT_FEW_SHOT,
            schema=schema,
            few_shot_examples=few_shot_examples,
        )

    elif prompt_strategy == PromptStrategyType.FEW_SHOT_STATIC:
        if few_shot_examples is None:
            raise ValueError(
                "Few-shot examples are required for FEW_SHOT_STATIC strategy."
            )
        print(f"Using static few-shot examples.")
        return StaticFewShotPromptBuilder(
            system_template=prompt,
            user_template=CYPHER_USER_PROMPT_FEW_SHOT,
            schema=schema,
            few_shot_examples=few_shot_examples,
        )
    elif prompt_strategy == PromptStrategyType.FEW_SHOT_RANDOM:
        if few_shot_examples is None:
            raise ValueError(
                "Few-shot examples are required for FEW_SHOT_RANDOM strategy."
            )
        print("Using random few-shot examples for prompt optimization.")
        return RandomFewShotPromptBuilder(
            system_template=prompt,
            user_template=CYPHER_USER_PROMPT_FEW_SHOT,
            schema=schema,
            few_shot_examples=few_shot_examples,
        )
    elif prompt_strategy == PromptStrategyType.ZERO_SHOT:
        return ZeroShotPromptBuilder(
            system_template=prompt,
            user_template=CYPHER_USER_PROMPT,
            schema=schema,
        )
    else:
        raise ValueError(
            f"Unsupported prompt strategy: {prompt_strategy}. "
            "Supported strategies are: ZERO_SHOT, FEW_SHOT_STATIC, FEW_SHOT_DYNAMIC, FEW_SHOT_RANDOM."
        )


async def run_prompt_optimization(
    questions: List[str],
    graph: Neo4jGraph,
    llm: ChatOpenAI,
    prompts: str,
    labels: List[str],
    prompt_strategy: PromptStrategyType, # = PromptStrategyType.ZERO_SHOT,
    llm_validation: bool = False,
    few_shot_examples: Optional[List[Dict[str, str]]] = None,
    multi_step_retrieval: bool = False,
    mode = "single_step"
):

    # Create semaphore once outside the loop to prevent leaks
    semaphore = asyncio.Semaphore(value=MAX_CONCURRENT_REQUESTS)
    
    for i, prompt in enumerate(prompts):

        builder = get_prompt_builder(prompt, schema=graph.schema, few_shot_examples=few_shot_examples, prompt_strategy=prompt_strategy)
        
        
        pipeline = GraphQAPipeline(
            llm=llm, graph=graph, cypher_prompt_builder=builder, use_llm_validation=llm_validation,
            correct_cypher_prompt=CYPHER_CORRECTOR_PROMPT_MULTI_HOP if multi_step_retrieval else CYPHER_CORRECTOR_PROMPT,
            validate_cypher_prompt=CYPHER_VALIDATOR_PROMPT_MULTI_HOP if multi_step_retrieval else CYPHER_VALIDATOR_PROMPT,
        )


        if multi_step_retrieval:
            mode = "multi_step"
   
        
        langgraph = build_graph_qa_workflow()
            
     
        output_file = f"cypher_{mode}_prompt_optimization_gpt_1200_{mode}_{prompt_strategy.value}_{labels[i]}.json"
        
    

        async def semaphore_task(question):
            async with semaphore:
                return await run_workflow(langgraph, question, pipeline, multi_step_retrieval)

        # Process questions in chunks to prevent memory exhaustion
        chunk_size = 400  
        all_results = []
        
        for chunk_start in range(0, len(questions), chunk_size):
            chunk_end = min(chunk_start + chunk_size, len(questions))
            chunk_questions = questions[chunk_start:chunk_end]
            
            print(f"Processing chunk {chunk_start//chunk_size + 1}/{(len(questions) + chunk_size - 1)//chunk_size}: questions {chunk_start+1}-{chunk_end}")
            
            # Simple gather - like the original working code
            try:
                chunk_results = await tqdm_asyncio.gather(
                    *[semaphore_task(q) for q in chunk_questions],
                    desc=f"Chunk {chunk_start//chunk_size + 1} - Prompt {i + 1}/{len(prompts)}",
                )
                all_results.extend(chunk_results)
                
                # Force garbage collection between chunks
                import gc
                gc.collect()
                
                # Save progress after each chunk
                with open(output_file.replace('.json', f'_chunk_{chunk_start//chunk_size + 1}.json'), "w") as f:
                    json.dump(all_results, f, indent=4)
                print(f"Completed chunk {chunk_start//chunk_size + 1}, total processed: {len(all_results)}")
                
            except Exception as e:
                logging.error(f"Error in processing chunk {chunk_start//chunk_size + 1}: {e}")
                # Continue with remaining chunks
                continue
        
        # Final save
        logging.info(f"Processed {len(all_results)} questions with prompt {i+1}/{len(prompts)}")
        
        with open(output_file, "w") as f:
            json.dump(all_results, f, indent=4)
        print(f"Results saved to {output_file}")



def run_prompt_optimization_llama(questions, graph, llm, prompts):
    results = []

    for i, prompt in enumerate(prompts):
        builder = ZeroShotPromptBuilder(
            system_template=prompt,
            user_template=CYPHER_USER_PROMPT,
            schema=graph.schema,
        )

        pipeline = GraphQAPipeline(llm=llm, graph=graph, cypher_prompt_builder=builder)
        langgraph = build_graph_qa_workflow()

        results = []
        for question in tqdm(questions, desc=f"Processing prompt {i+1}/{len(prompts)}"):
            try:
                result = run_workflow_sync(langgraph, question, pipeline)
                results.append(result)
            except Exception as e:
                print(f"Error processing question '{question}': {e}")

        with open(f"cypher_2hop_prompt_optimization_llama_70b_{i}.json", "w") as f:
            json.dump(results, f, indent=2, allow_nan=False)



if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description="Run Cypher 2-hop prompt optimization")
    parser.add_argument(
        "--input_file", 
        type=str, 
        default="GReacRAG/evaluation/2-hop/cypher_2hop_eval_200_corrected.json", 
        help="Path to a JSON file containing questions for prompt optimization."
    )   
    
    parser.add_argument("--ollama", action="store_true", help="Use Ollama Model")
    parser.add_argument(
        "--local_model_path",
        type=str,
        default=None,
        help="Path to a local model directory. If not provided, loads from Hugging Face Hub.",
    )
    parser.add_argument(
        "--multi_step_retrieval",
        action="store_true",
        help="Enable multi-step retrieval for the prompt optimization.",
    )

    parser.add_argument(
        "--prompting_strategy",
        type=PromptStrategyType,
        choices=list(PromptStrategyType),
        help="Prompting strategy to use. Options: ZERO_SHOT, FEW_SHOT_STATIC, FEW_SHOT_SIMILARITY, FEW_SHOT_RANDOM.",
    )
    parser.add_argument("--use_llm_validation", action="store_true", help="Use LLM-based validation for Cypher queries.")
    parser.add_argument("--llama", action="store_true", help="Use LLaMA Model")
    parser.add_argument("--few_shot_examples_bank_path", help="Path to the few-shot examples bank JSON file.", type=str, default=None)

    # "GReacRAG/reaction_planning/prompts/few_shot_examples/few_shot_examples_dynamic_forward.json"
    args = parser.parse_args()

    records = load_json(args.input_file)
    questions = [record["question"] for record in records]
    questions = questions[:4] 



    print(f"Loaded {len(questions)} questions for prompt optimization.")
    print(args.prompting_strategy, args.few_shot_examples_bank_path)
    few_shot_examples = load_json(args.few_shot_examples_bank_path) if args.few_shot_examples_bank_path else None
  
    graph = Neo4jGraph(
        url=config["NEO4J_URI"],
        username=config["NEO4J_USERNAME"],
        password=config["NEO4J_PASSWORD"],
        timeout=QUERY_TIMEOUT
    )

    # Simple mapping of prompt names to actual templates
    PROMPT_TEMPLATES = {
        "contextual_1_1": CYPHER_SYSTEM_PROMPT_CONTEXTUAL_1_1_MD,
        "contextual_1_2": CYPHER_SYSTEM_PROMPT_CONTEXTUAL_1_2_MD,
        "contextual_directional_1_3": CYPHER_SYSTEM_PROMPT_CONTEXTUAL_DIRECTIONAL_1_3_MD,
        "contextual_directional_1_4": CYPHER_SYSTEM_PROMPT_CONTEXTUAL_DIRECTIONAL_1_4_MD,
        "contextual_pre_cot_2": CYPHER_SYSTEM_PROMPT_CONTEXTUAL_PRE_COT_2_MD,
    }
    

    labels =  list(PROMPT_TEMPLATES.keys())
    cypher_prompts = [PROMPT_TEMPLATES[label] for label in labels if label in PROMPT_TEMPLATES]

    if args.llama:
        # model_id = "meta-llama/Llama-3.3-70B-Instruct"
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

        if args.local_model_path:
            model_id = args.local_model_path
            model_kwargs = {
                "quantization_config": quantization_config,
                "low_cpu_mem_usage": True,
                "local_files_only": True,
                "device_map": "auto",
            }
        else:
            model_id = "meta-llama/Llama-3.2-1B-Instruct"
            model_kwargs = {
                "token": token,  # or "use_auth_token": token in older transformers
            }

        hp = HuggingFacePipeline.from_model_id(
            model_id=model_id,
            task="text-generation",
            pipeline_kwargs={"max_new_tokens": 1024, "return_full_text": False},
            model_kwargs=model_kwargs,
        )

        llm = ChatHuggingFace(llm=hp)
        run_prompt_optimization_llama(questions, graph, llm, cypher_prompts)
        # llm = ChatOllama(model="llama3.2-1b-instruct", temperature=0, max_tokens=1024)

    else:

        if OPENAI_API_KEY is None:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        llm = ChatOpenAI(
            model="gpt-4.1-mini-2025-04-14",
            openai_api_key=OPENAI_API_KEY,
            temperature=0,
        )


   
        asyncio.run(
            run_prompt_optimization(
                questions=questions, 
                graph=graph, 
                llm=llm,
                few_shot_examples=few_shot_examples,
                prompts=cypher_prompts,
                labels=labels, 
                llm_validation=args.use_llm_validation,
                prompt_strategy=args.prompting_strategy,
                multi_step_retrieval = args.multi_step_retrieval
            )
        )
# python -m GReacRAG.reaction_planning.graphQA.main --prompting_strategy dynamic-similarity-few-shot --use_llm_validation --few_shot_examples_bank_path GReacRAG/reaction_planning/prompts/few_shot_examples/few_shot_examples_dynamic_forward.json
# python -m GReacRAG.reaction_planning.graphQA.main --prompting_strategy dynamic-random-few-shot --few_shot_examples_bank_path GReacRAG/reaction_planning/prompts/few_shot_examples/few_shot_examples_dynamic_forward.json

# --use_llm_validation 
# python -m GReacRAG.reaction_planning.graphQA.main --prompting_strategy dynamic-similarity-few-shot --use_llm_validation --few_shot_examples_bank_path GReacRAG/reaction_planning/prompts/few_shot_examples/few_shot_examples_dynamic_forward.json --multi_step_retrieval
# python -m GReacRAG.reaction_planning.graphQA.main --prompting_strategy zero-shot --multi_step_retrieval
# python -m GReacRAG.reaction_planning.graphQA.main --prompting_strategy dynamic-random-few-shot --use_llm_validation --few_shot_examples_bank_path GReacRAG/reaction_planning/prompts/few_shot_examples/few_shot_examples_dynamic_forward.json 
# 


# python -m GReacRAG.reaction_planning.graphQA.main --prompting_strategy static-few-shot --input_file GReacRAG/evaluation/multi-hop/cypher_multi_hop_eval_300.json --multi_step_retrieval --few_shot_examples_bank_path GReacRAG/reaction_planning/prompts/few_shot_examples/1shot_examples_multi_step_static_0.json --multi_step_retrieval --use_llm_validation
# python -m GReacRAG.reaction_planning.graphQA.main --prompting_strategy dynamic-random-few-shot --input_file GReacRAG/evaluation/multi-hop/cypher_multi_hop_eval_300.json --multi_step_retrieval --few_shot_examples_bank_path GReacRAG/reaction_planning/prompts/few_shot_examples/1shot_examples_multi_step_dynamic.json --multi_step_retrieval --use_llm_validation



# python -m GReacRAG.reaction_planning.graphQA.main --prompting_strategy static-few-shot --input_file GReacRAG/evaluation/multi-hop/cypher_multi_hop_eval_300.json --multi_step_retrieval

# python -m GReacRAG.reaction_planning.graphQA.main --prompting_strategy dynamic-similarity-few-shot --input_file GReacRAG/evaluation/multi-hop/cypher_multi_hop_eval_300.json --few_shot_examples_bank_path GReacRAG/reaction_planning/prompts/few_shot_examples/1shot_examples_multi_step_dynamic.json --multi_step_retrieval
# python -m GReacRAG.reaction_planning.graphQA.main --prompting_strategy dynamic-random-few-shot --input_file GReacRAG/evaluation/multi-hop/cypher_multi_hop_eval_300.json --few_shot_examples_bank_path GReacRAG/reaction_planning/prompts/few_shot_examples/1shot_examples_multi_step_dynamic.json --multi_step_retrieval
# python -m GReacRAG.reaction_planning.graphQA.main --prompting_strategy dynamic-random-few-shot --input_file GReacRAG/evaluation/multi-hop/cypher_multi_hop_eval_300.json --few_shot_examples_bank_path GReacRAG/reaction_planning/prompts/few_shot_examples/1shot_examples_multi_step_static.json --multi_step_retrieval
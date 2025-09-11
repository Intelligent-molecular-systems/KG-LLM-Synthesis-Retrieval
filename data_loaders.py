from typing import Dict, List
import json
import os
import yaml
from pathlib import Path


QA_PROMPT_PATH =  Path(__file__).parent / "prompts" / "prompt_templates"/ "qa_prompt.yml"
CYPHER_PROMPTS_PATH = Path(__file__).parent / "prompts" / "prompt_templates"/ "cypher_prompts.yml"
FEW_SHOT_EXAMPLES_PATH = Path(__file__).parent / "prompts" / "few_shot_examples.json"




def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)
    

def load_json(filepath: str) -> List[Dict[str, str]]:
    """Loads from a JSON file."""
    try:
        abs_path = os.path.abspath(filepath)
    
        with open(filepath, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        raise
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {filepath}")
        raise

def save_json_to_file(data, filename, indent=4):
    """
    Saves dict or list as a JSON file.
    """
    try:
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=indent, ensure_ascii=False)
        print(f"Data successfully saved to {filename}")
    except IOError as e:
        print(f"Error saving data to {filename}: {e}")
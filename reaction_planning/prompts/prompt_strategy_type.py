from enum import Enum

class PromptStrategyType(Enum):
    ZERO_SHOT = "zero-shot"
    FEW_SHOT_STATIC = "static-few-shot"
    FEW_SHOT_SIMILARITY = "dynamic-similarity-few-shot" 
    FEW_SHOT_RANDOM = "dynamic-random-few-shot"
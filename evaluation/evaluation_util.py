import numpy as np

def compute_mean_and_variance(scores):
        return {
            "mean": float(np.mean(scores)),
            "variance": float(np.var(scores, ddof=1)) if len(scores) > 1 else 0.0,
            "raw_scores": scores
        }
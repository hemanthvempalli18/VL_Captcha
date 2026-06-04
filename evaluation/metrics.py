"""
evaluation/metrics.py
Computes Character Accuracy (CAcc), Sequence Accuracy (SAcc), Length Accuracy (LAcc),
and tracks execution latency for performance profiling.
"""

import time
import torch
import numpy as np
from typing import List, Tuple, Dict

def levenshtein_distance(s1: str, s2: str) -> int:
    """Computes the Levenshtein edit distance between two strings natively."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    return previous_row[-1]

class Evaluator:
    """
    Handles computation of SAcc, CAcc, LAcc, and inference latency.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.total_samples = 0
        self.exact_matches = 0
        self.total_edit_distance = 0
        self.total_chars = 0
        self.correct_lengths = 0
        self.latencies = []

    def update(self, preds: List[str], targets: List[str], pred_lengths: torch.Tensor, target_lengths: torch.Tensor, latency_ms: float = 0.0):
        """
        Updates the running metrics for a batch.
        
        Args:
            preds: Decoded prediction strings.
            targets: Ground truth strings.
            pred_lengths: Predicted length indices (from the length head).
            target_lengths: Ground truth lengths.
            latency_ms: Measured time in milliseconds for the batch forward pass.
        """
        batch_size = len(targets)
        self.total_samples += batch_size
        
        # Sequence Accuracy (SAcc) and Character Accuracy (CAcc)
        for p, t in zip(preds, targets):
            if p == t:
                self.exact_matches += 1
            
            dist = levenshtein_distance(p, t)
            self.total_edit_distance += dist
            self.total_chars += max(len(p), len(t))
            
        # Length Accuracy (LAcc)
        # Assuming pred_lengths are the argmax indices and target_lengths are the raw lengths
        # In our architecture, length class 0 corresponds to length 3
        predicted_lens = pred_lengths + 3
        correct_len_mask = (predicted_lens == target_lengths)
        self.correct_lengths += correct_len_mask.sum().item()
        
        if latency_ms > 0:
            # Append per-image latency
            self.latencies.extend([latency_ms / batch_size] * batch_size)

    def compute(self) -> Dict[str, float]:
        """Returns the aggregated metrics as percentages and milliseconds."""
        sacc = (self.exact_matches / max(1, self.total_samples)) * 100.0
        
        # CAcc = (1 - CER) * 100
        cer = self.total_edit_distance / max(1, self.total_chars)
        cacc = max(0.0, (1.0 - cer)) * 100.0
        
        lacc = (self.correct_lengths / max(1, self.total_samples)) * 100.0
        
        avg_latency = np.mean(self.latencies) if self.latencies else 0.0
        
        return {
            "SAcc": sacc,
            "CAcc": cacc,
            "LAcc": lacc,
            "Latency_ms": avg_latency
        }

class CUDATimer:
    """Context manager for accurate GPU latency tracking."""
    def __init__(self):
        self.start_event = torch.cuda.Event(enable_timing=True)
        self.end_event = torch.cuda.Event(enable_timing=True)
        self.elapsed_ms = 0.0

    def __enter__(self):
        torch.cuda.synchronize()
        self.start_event.record()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_event.record()
        torch.cuda.synchronize()
        self.elapsed_ms = self.start_event.elapsed_time(self.end_event)
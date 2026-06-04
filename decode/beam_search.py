"""
decode/beam_search.py
A specialized Length-and-Boundary-Aware Beam Search decoder that biases 
character emissions during runtime inference based on real-time boundary scores 
and length constraints.
"""

import math
import torch
from collections import defaultdict
from typing import List

def log_add(a: float, b: float) -> float:
    """Numerically stable addition in log space."""
    if a == float('-inf'): return b
    if b == float('-inf'): return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    else:
        return b + math.log1p(math.exp(a - b))

def lad_beam_search(
    logits: torch.Tensor,
    length_logp: torch.Tensor,
    boundary_probs: torch.Tensor,
    beam_width: int = 10,
    lam: float = 0.5,
    mu: float = 0.3,
    blank_idx: int = 0,
    min_len: int = 3
) -> List[int]:
    """
    Executes a Length-and-Boundary-Aware Beam Search for a single sequence.
    
    Args:
        logits: (T, V+1) unnormalized logit scores from CTC head.
        length_logp: (|L|,) log-probabilities from the Length head.
        boundary_probs: (T, 1) probability of character boundary at each step.
        beam_width: Number of paths to keep at each step.
        lam: Weight of the global length prior constraint.
        mu: Weight of the local boundary transition boost.
        blank_idx: Index of the CTC blank token.
        min_len: Minimum allowed CAPTCHA length.
        
    Returns:
        List[int]: The best decoded sequence of token indices.
    """
    # Move inputs to CPU and convert to log-space safely
    log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()
    len_log_probs = length_logp.cpu().numpy()
    
    # Convert boundary probabilities to log-probabilities (+ eps to avoid log(0))
    bound_logp = torch.log(boundary_probs.squeeze(-1) + 1e-7).cpu().numpy()
    
    T, V_plus_1 = log_probs.shape
    
    # Beam state maps a prefix tuple to probabilities.
    # pb = prob ending in blank, pnb = prob ending in non-blank.
    beam = {tuple(): {'pb': 0.0, 'pnb': float('-inf')}}
    
    for t in range(T):
        next_beam = defaultdict(lambda: {'pb': float('-inf'), 'pnb': float('-inf')})
        
        for prefix, probs in beam.items():
            pb, pnb = probs['pb'], probs['pnb']
            p_total = log_add(pb, pnb)
            
            # 1. Transition: Extend with a BLANK token
            next_beam[prefix]['pb'] = log_add(
                next_beam[prefix]['pb'], 
                p_total + log_probs[t, blank_idx]
            )
            
            # 2. Transition: Extend with a NON-BLANK token
            for c in range(V_plus_1):
                if c == blank_idx:
                    continue
                    
                p_c = log_probs[t, c]
                
                # Boundary awareness: boost scores on detected character transitions
                transition_boost = mu * bound_logp[t]
                
                if len(prefix) > 0 and c == prefix[-1]:
                    # Path A: Character is repeated but separated by blank (Transition)
                    new_pnb_transition = pb + p_c + transition_boost
                    
                    # Path B: Character is repeated, NOT separated by blank (Collapse)
                    new_pnb_collapse = pnb + p_c
                    
                    # Track transition
                    new_prefix = prefix + (c,)
                    next_beam[new_prefix]['pnb'] = log_add(next_beam[new_prefix]['pnb'], new_pnb_transition)
                    
                    # Track collapse
                    next_beam[prefix]['pnb'] = log_add(next_beam[prefix]['pnb'], new_pnb_collapse)
                else:
                    # Character explicitly changes (Transition)
                    new_pnb = p_total + p_c + transition_boost
                    new_prefix = prefix + (c,)
                    next_beam[new_prefix]['pnb'] = log_add(next_beam[new_prefix]['pnb'], new_pnb)
        
        # Prune beam
        beam_items = list(next_beam.items())
        beam_items.sort(key=lambda x: log_add(x[1]['pb'], x[1]['pnb']), reverse=True)
        beam = dict(beam_items[:beam_width])
        
    # Global Length Awareness: apply length prior penalty to final prefix scores
    final_scores = {}
    for prefix, probs in beam.items():
        score = log_add(probs['pb'], probs['pnb'])
        
        # Align sequence length to length logit bounds
        l_idx = max(0, min(len(prefix) - min_len, len(len_log_probs) - 1))
        score += lam * len_log_probs[l_idx]
        
        final_scores[prefix] = score
        
    # Return the prefix sequence with the highest adjusted score
    best_sequence = max(final_scores.items(), key=lambda x: x[1])[0]
    return list(best_sequence)
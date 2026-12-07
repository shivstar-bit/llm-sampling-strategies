"""Logit-filtering/sampling strategies for autoregressive text generation.

Each filter takes a 1D logits tensor (one position's vocabulary distribution)
and returns logits with disallowed tokens masked to -inf, so later filters
and the final softmax ignore them.
"""

import torch
import torch.nn.functional as F


NEG_INF = float("-inf")


def apply_temperature(logits, temperature):
    """Rescale logits; temperature < 1 sharpens the distribution, > 1 flattens it."""
    if temperature == 1.0:
        return logits
    return logits / max(temperature, 1e-5)


def top_k_filter(logits, k):
    """Keep only the k highest-probability tokens."""
    if k <= 0 or k >= logits.size(-1):
        return logits
    kth_value = torch.topk(logits, k).values[-1]
    return logits.masked_fill(logits < kth_value, NEG_INF)


def top_p_filter(logits, p):
    """Nucleus sampling: keep the smallest set of tokens whose cumulative probability reaches p."""
    if p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True)
    probs = F.softmax(sorted_logits, dim=-1)
    cum = torch.cumsum(probs, dim=-1)
    remove_sorted = (cum - probs) >= p
    sorted_logits = sorted_logits.masked_fill(remove_sorted, NEG_INF)
    out = torch.empty_like(logits)
    out[sorted_idx] = sorted_logits
    return out


def min_p_filter(logits, min_p):
    """Keep tokens whose probability is at least min_p * (the top token's probability)."""
    if min_p <= 0.0:
        return logits
    probs = F.softmax(logits, dim=-1)
    threshold = min_p * probs.max()
    return logits.masked_fill(probs < threshold, NEG_INF)


def typical_filter(logits, tau):
    """Locally typical sampling: keep tokens closest to the distribution's entropy, not just the most likely ones."""
    if tau >= 1.0:
        return logits
    logp = F.log_softmax(logits, dim=-1)
    p = logp.exp()
    entropy = -(p * logp).nansum()
    shifted = (-logp - entropy).abs()
    order = torch.argsort(shifted)
    sorted_p = p[order]
    cum = torch.cumsum(sorted_p, dim=-1)
    remove_sorted = (cum - sorted_p) >= tau
    remove = torch.zeros_like(remove_sorted)
    remove[order] = remove_sorted
    return logits.masked_fill(remove, NEG_INF)


def sample_next(logits, temperature=1.0, top_k=0, top_p=1.0, min_p=0.0, typical_p=1.0):
    """Apply temperature + filters in sequence, then sample one token id from what remains."""
    if temperature == 0:  # greedy
        return torch.argmax(logits)
    logits = apply_temperature(logits, temperature)
    logits = top_k_filter(logits, top_k)
    logits = top_p_filter(logits, top_p)
    logits = min_p_filter(logits, min_p)
    logits = typical_filter(logits, typical_p)
    probs = F.softmax(logits, dim=-1)
    return categorical_sample(probs.unsqueeze(0))[0, 0]


def categorical_sample(probs):
    """
    probs: Tensor of shape (B, V)
    returns: Tensor of shape (B, 1)
    """

    if probs.dim() != 2:
        raise ValueError("probs must have shape (B, V)")
    if not torch.isfinite(probs).all() or (probs < 0).any():
        raise ValueError("Probabilities must be finite and non-negative")
    row_sums = probs.sum(dim=-1, keepdim=True)
    if (row_sums <= 0).any():
        raise ValueError("Each distribution must have positive probability")
    probs = probs / row_sums
    cdf = torch.cumsum(probs, dim=-1)
    random = torch.rand(
        (probs.shape[0], 1),
        device=probs.device
    )
    indices = (cdf < random).sum(dim=-1, keepdim=True)
    indices = indices.clamp(max=probs.shape[-1] - 1)

    return indices

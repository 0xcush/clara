"""Pure-math core of GRPO (group-relative advantages, PPO clip, k3 KL to the SFT reference).

Plain floats, no torch: a testbed job passes `.tolist()` values. The reference policy is the SFT
policy, i.e. the model with the new adapter disabled.
"""

from __future__ import annotations

import math
from typing import Sequence


def advantages(rewards: Sequence[float]) -> list[float]:
    n = len(rewards)
    if n == 0:
        return []
    mean = sum(rewards) / n
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / n)
    if std == 0.0:
        return [0.0] * n
    return [(r - mean) / (std + 1e-8) for r in rewards]


def kl(logp: Sequence[float], logp_ref: Sequence[float]) -> list[float]:
    """Per-token k3 estimator: exp(ref - p) - (ref - p) - 1, >= 0."""
    if len(logp) != len(logp_ref):
        raise ValueError("logp and logp_ref differ in length")
    return [math.exp(d) - d - 1.0 for d in (r - p for p, r in zip(logp, logp_ref))]


def token_loss(
    logp_new: Sequence[float],
    logp_old: Sequence[float],
    logp_ref: Sequence[float],
    adv: float,
    mask: Sequence[int],
    eps: float = 0.2,
    beta: float = 0.04,
) -> float:
    """Negative clipped surrogate minus beta*KL, averaged over positions where mask is 1."""
    if not (len(logp_new) == len(logp_old) == len(logp_ref) == len(mask)):
        raise ValueError("sequence inputs differ in length")
    kls = kl(logp_new, logp_ref)
    total = 0.0
    count = 0
    for i, m in enumerate(mask):
        if not m:
            continue
        ratio = math.exp(logp_new[i] - logp_old[i])
        clipped = min(max(ratio, 1.0 - eps), 1.0 + eps)
        total += -(min(ratio * adv, clipped * adv) - beta * kls[i])
        count += 1
    return total / count if count else 0.0


def group_loss(
    logp_new: Sequence[Sequence[float]],
    logp_old: Sequence[Sequence[float]],
    logp_ref: Sequence[Sequence[float]],
    rewards: Sequence[float],
    masks: Sequence[Sequence[int]],
    eps: float = 0.2,
    beta: float = 0.04,
) -> float:
    """Mean of the per-sequence token losses, each sequence using its group-relative advantage."""
    n = len(rewards)
    if not (len(logp_new) == len(logp_old) == len(logp_ref) == len(masks) == n):
        raise ValueError("group inputs differ in length")
    if n == 0:
        return 0.0
    advs = advantages(rewards)
    losses = [
        token_loss(logp_new[i], logp_old[i], logp_ref[i], advs[i], masks[i], eps, beta) for i in range(n)
    ]
    return sum(losses) / n

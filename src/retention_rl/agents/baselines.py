"""Section 6.4: three simple rules, each returned as a deterministic (T, S) policy.

1. always_full: never make an offer.
2. low_engagement_partial: partial discount when last month's engagement was low, else full.
   (Month 1 has no engagement history, so full.)
3. one_month_lookahead: argmax_a (1 - d_a) + (1 - p(t, s, a)), the revenue this month plus the
   chance of staying for next month, ignoring everything after that.
"""
from __future__ import annotations

import numpy as np

from retention_rl.mdp import MDP, START, TERM


def always_full(mdp: MDP) -> np.ndarray:
    return np.zeros((mdp.T, mdp.S), dtype=np.int64)


def low_engagement_partial(mdp: MDP) -> np.ndarray:
    pi = np.zeros((mdp.T, mdp.S), dtype=np.int64)
    for s in range(1, 5):          # states 1..4 have eng_prev = low
        pi[:, s] = 1
    return pi


def one_month_lookahead(mdp: MDP) -> np.ndarray:
    score = (1.0 - mdp.d)[None, None, :] + (1.0 - mdp.p_cancel)
    pi = np.argmax(score >= score.max(axis=2, keepdims=True) - 1e-12, axis=2).astype(np.int64)
    pi[:, TERM] = 0
    return pi


BASELINES = {
    "always_full": always_full,
    "low_engagement_partial": low_engagement_partial,
    "one_month_lookahead": one_month_lookahead,
}

"""Section 6.2: exact evaluation of a fixed policy, and the forward state distribution.

A policy is either deterministic, shape (T, S) of action indices, or stochastic, shape (T, S, A).
"""
from __future__ import annotations

import numpy as np

from retention_rl.mdp import MDP


def as_stochastic(mdp: MDP, policy: np.ndarray) -> np.ndarray:
    policy = np.asarray(policy)
    if policy.ndim == 3:
        return policy.astype(float)
    pi = np.zeros((mdp.T, mdp.S, mdp.A))
    np.put_along_axis(pi, policy[..., None].astype(np.int64), 1.0, axis=2)
    return pi


def policy_evaluation(mdp: MDP, policy: np.ndarray) -> np.ndarray:
    """V[t, s] for t = 0..T (V[T] = 0):
    V[t, s] = sum_a pi[t, s, a] * (R[s, a] + gamma * sum_s' P[t, s, a, s'] V[t + 1, s'])."""
    pi = as_stochastic(mdp, policy)
    V = np.zeros((mdp.T + 1, mdp.S))
    for t in range(mdp.T - 1, -1, -1):
        Qt = mdp.R + mdp.gamma * mdp.P[t] @ V[t + 1]
        V[t] = (pi[t] * Qt).sum(axis=1)
    return V


def state_distribution(mdp: MDP, policy: np.ndarray) -> np.ndarray:
    """mu[t, s] = probability of being in state s at the start of month t + 1 (t = 0..T).
    mu[T] is the distribution after the last month."""
    pi = as_stochastic(mdp, policy)
    mu = np.zeros((mdp.T + 1, mdp.S))
    mu[0, mdp.s0] = 1.0
    for t in range(mdp.T):
        mu[t + 1] = np.einsum("s,sa,sap->p", mu[t], pi[t], mdp.P[t])
    return mu


def policy_summary(mdp: MDP, policy: np.ndarray) -> dict:
    """Exact headline numbers for one policy."""
    pi = as_stochastic(mdp, policy)
    V = policy_evaluation(mdp, pi)
    mu = state_distribution(mdp, pi)
    live = np.ones(mdp.S, bool)
    if mdp.terminal >= 0:
        live[mdp.terminal] = False
    offer_prob = pi[:, :, 1:].sum(axis=2)                       # (T, S)
    revenue = (pi * mdp.R[None]).sum(axis=2)                     # (T, S)
    out = {
        "value_s0": float(V[0, mdp.s0]),
        "undiscounted_revenue": float((mu[:-1] * revenue).sum()),
        "offers_per_customer": float((mu[:-1][:, live] * offer_prob[:, live]).sum()),
        "expected_months": float(mu[:-1][:, live].sum()),
    }
    for m in (12, 24):
        if m <= mdp.T:
            out[f"retention_m{m}"] = float(mu[m][live].sum())
    for a in range(1, mdp.A):
        out[f"expected_action_{a}"] = float((mu[:-1][:, live] * pi[:, live, a]).sum())
    return out


def match_share(mdp: MDP, learned: np.ndarray, optimal: np.ndarray) -> float:
    """Share of (month, state) occupancy under the optimal policy where the learned deterministic
    action equals the optimal one (terminal state excluded)."""
    mu = state_distribution(mdp, optimal)[:-1].copy()
    if mdp.terminal >= 0:
        mu[:, mdp.terminal] = 0
    return float((mu * (np.asarray(learned) == np.asarray(optimal))).sum() / mu.sum())

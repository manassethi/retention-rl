"""Section 6.3: simulator built from the same arrays as the MDP.

RetentionEnv is the step-by-step (gym-style) version. simulate_policy runs many customers at once
with NumPy, for Monte Carlo checks. The numba Q-learning loop in agents/q_learning.py samples from
the same cumulative transition arrays.
"""
from __future__ import annotations

import numpy as np

from retention_rl.mdp import MDP


def cumulative(P: np.ndarray) -> np.ndarray:
    C = np.cumsum(P, axis=-1)
    C[..., -1] = 1.0          # guard against round-off in the last bin
    return C


class RetentionEnv:
    """obs = (t, s) with t the month (1-based) and s the state index."""

    def __init__(self, mdp: MDP, seed: int | None = None):
        self.mdp = mdp
        self.C = cumulative(mdp.P)
        self.rng = np.random.default_rng(seed)
        self.t = 1
        self.s = mdp.s0

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t, self.s = 1, self.mdp.s0
        return (self.t, self.s)

    def step(self, action: int):
        m = self.mdp
        reward = float(m.R[self.s, action])
        s_next = int(np.searchsorted(self.C[self.t - 1, self.s, action], self.rng.random(), side="right"))
        s_next = min(s_next, m.S - 1)
        cancelled = m.terminal >= 0 and s_next == m.terminal
        self.t += 1
        self.s = s_next
        done = cancelled or self.t > m.T
        return (self.t, self.s), reward, done, {"cancelled": cancelled}


def simulate_policy(mdp: MDP, policy: np.ndarray, n: int, seed: int,
                    uniforms: np.ndarray | None = None) -> np.ndarray:
    """Discounted return of n customers under a deterministic (T, S) or stochastic (T, S, A)
    policy. `uniforms`, shape (T, n, 2), can be passed in for common random numbers."""
    rng = np.random.default_rng(seed)
    C = cumulative(mdp.P)
    policy = np.asarray(policy)
    if uniforms is None:
        uniforms = rng.random((mdp.T, n, 2))
    s = np.full(n, mdp.s0)
    ret = np.zeros(n)
    disc = 1.0
    for t in range(mdp.T):
        if policy.ndim == 2:
            a = policy[t, s]
        else:
            a = (uniforms[t, :, 0][:, None] > np.cumsum(policy[t, s], axis=1)).sum(1)
            a = np.minimum(a, mdp.A - 1)
        ret += disc * mdp.R[s, a]
        rows = C[t, s, a]                                   # (n, S)
        s = np.minimum((uniforms[t, :, 1][:, None] >= rows).sum(1), mdp.S - 1)
        disc *= mdp.gamma
    return ret

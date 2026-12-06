"""Section 6.2: exact solution of a finite-horizon MDP by backward induction.

V[T] = 0, and for t = T-1 down to 0:
    Q[t, s, a] = R[s, a] + gamma * sum_s' P[t, s, a, s'] * V[t + 1, s']
    V[t, s]    = max_a Q[t, s, a],   policy[t, s] = argmax_a Q[t, s, a]
Ties go to the lowest action index (full price), so an offer is only chosen if it is strictly better.
"""
from __future__ import annotations

import numpy as np

from retention_rl.mdp import MDP


def backward_induction(mdp: MDP) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    T, S, A = mdp.T, mdp.S, mdp.A
    V = np.zeros((T + 1, S))
    Q = np.zeros((T, S, A))
    policy = np.zeros((T, S), dtype=np.int64)
    for t in range(T - 1, -1, -1):
        Q[t] = mdp.R + mdp.gamma * mdp.P[t] @ V[t + 1]
        best = Q[t].max(axis=1, keepdims=True)
        # first action within round-off of the best (ties go to full price)
        policy[t] = np.argmax(Q[t] >= best - 1e-12, axis=1)
        V[t] = best[:, 0]
    return V, Q, policy

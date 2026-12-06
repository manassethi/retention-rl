"""Tabular Q-learning on the simulator (Section 7, Q1). The inner loop is compiled with numba.

Q has shape (T, S, A): one table per month. Each episode is one customer, from the start state
until they cancel or month T ends. After taking action a in (t, s) and seeing reward r and next
state s':
    target = r                                   if s' is terminal or t is the last month
           = r + gamma * max_a' Q[t + 1, s', a'] otherwise
    Q[t, s, a] += alpha * (target - Q[t, s, a])

Learning rate: constant alpha, or 1 / n(t, s, a) (n = number of updates of that entry so far).
Exploration (epsilon-greedy, ties go to the lowest action index):
    fixed:        epsilon = eps0
    linear:       eps0 falls in a straight line to eps_min over the first `decay_frac` of episodes
    exponential:  eps0 * rho^episode, with rho chosen so that it reaches eps_min at the same point
Stopping: run all episodes, or stop at the end of a window of `stop_window` episodes in which the
largest |change in Q| was below `stop_tol`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numba
import numpy as np

from retention_rl.mdp import MDP
from retention_rl.models.continuous import nb_next_x as continuous_next_x
from retention_rl.models.continuous import nb_p_cancel as continuous_p_cancel
from retention_rl.models.continuous import nb_x1 as continuous_x1
from retention_rl.sim import cumulative

ALPHA_MODES = {"constant": 0, "1/n": 1}
EPS_MODES = {"fixed": 0, "linear": 1, "exponential": 2}


@dataclass
class QConfig:
    n_episodes: int = 100_000
    alpha_mode: str = "1/n"
    alpha: float = 0.1
    eps_mode: str = "exponential"
    eps0: float = 1.0
    eps_min: float = 0.01
    decay_frac: float = 0.5
    stop_tol: float = 0.0          # 0 = fixed budget
    stop_window: int = 1000
    snapshot_every: int = 0        # 0 = no learning-curve snapshots


@numba.njit(cache=True)
def _q_loop(C, R, gamma, s0, terminal, n_episodes, alpha_mode, alpha_c, eps_mode, eps0, eps_min,
            decay_frac, stop_tol, stop_window, snapshot_every, seed):
    np.random.seed(seed)
    T, S, A = C.shape[0], C.shape[1], C.shape[2]
    Q = np.zeros((T, S, A))
    N = np.zeros((T, S, A))
    n_snap = n_episodes // snapshot_every if snapshot_every > 0 else 0
    snaps = np.zeros((max(n_snap, 1), T, S, A))
    decay_eps = max(decay_frac * n_episodes, 1.0)
    rho = (eps_min / eps0) ** (1.0 / decay_eps) if eps0 > 0 else 0.0
    window_max = 0.0
    episodes_run = n_episodes
    for ep in range(n_episodes):
        if eps_mode == 0:
            eps = eps0
        elif eps_mode == 1:
            eps = max(eps_min, eps0 - (eps0 - eps_min) * ep / decay_eps)
        else:
            eps = max(eps_min, eps0 * rho ** ep)
        s = s0
        for t in range(T):
            if np.random.random() < eps:
                a = np.random.randint(A)
            else:
                a = 0
                for b in range(1, A):
                    if Q[t, s, b] > Q[t, s, a]:
                        a = b
            r = R[s, a]
            u = np.random.random()
            s2 = 0
            while s2 < S - 1 and C[t, s, a, s2] <= u:
                s2 += 1
            done = (s2 == terminal) or (t == T - 1)
            if done:
                target = r
            else:
                best = Q[t + 1, s2, 0]
                for b in range(1, A):
                    if Q[t + 1, s2, b] > best:
                        best = Q[t + 1, s2, b]
                target = r + gamma * best
            N[t, s, a] += 1.0
            lr = alpha_c if alpha_mode == 0 else 1.0 / N[t, s, a]
            delta = lr * (target - Q[t, s, a])
            Q[t, s, a] += delta
            if abs(delta) > window_max:
                window_max = abs(delta)
            if done:
                break
            s = s2
        if snapshot_every > 0 and (ep + 1) % snapshot_every == 0:
            snaps[(ep + 1) // snapshot_every - 1] = Q
        if stop_tol > 0 and (ep + 1) % stop_window == 0:
            if window_max < stop_tol:
                episodes_run = ep + 1
                break
            window_max = 0.0
    return Q, N, snaps[:n_snap], episodes_run


@numba.njit(cache=True)
def _q_loop_continuous(tb, bx, bs, ba1, ba, bfx, ea, eb, ec, sigma, x1_p0, x1_q, R, cuts, gamma,
                       n_episodes, alpha_mode, alpha_c, eps_mode, eps0, eps_min, decay_frac, seed):
    """Same update and exploration as `_q_loop`, but the customer lives in the continuous simulator
    (models/continuous.py). The agent only sees the 14-state tabular observation:
    0 at t = 1, else 1 + 4 * tercile(x_prev) + (since_offer - 1)."""
    np.random.seed(seed)
    T, S, A = tb.shape[0], 14, 3
    Q = np.zeros((T, S, A))
    N = np.zeros((T, S, A))
    decay_eps = max(decay_frac * n_episodes, 1.0)
    rho = (eps_min / eps0) ** (1.0 / decay_eps) if eps0 > 0 else 0.0
    for ep in range(n_episodes):
        if eps_mode == 0:
            eps = eps0
        elif eps_mode == 1:
            eps = max(eps_min, eps0 - (eps0 - eps_min) * ep / decay_eps)
        else:
            eps = max(eps_min, eps0 * rho ** ep)
        x, k, s = 0.0, 4, 0
        for t in range(T):
            if np.random.random() < eps:
                a = np.random.randint(A)
            else:
                a = 0
                for b in range(1, A):
                    if Q[t, s, b] > Q[t, s, a]:
                        a = b
            r = R[a]
            p = continuous_p_cancel(t, x, k, a, tb, bx, bs, ba1, ba, bfx)
            cancelled = np.random.random() < p
            done = cancelled or (t == T - 1)
            if done:
                target = r
            else:
                x = continuous_x1(np.random.random(), x1_p0, x1_q) if t == 0 else continuous_next_x(x, ea, eb, ec, sigma)
                k = 1 if a > 0 else min(k + 1, 4)
                lvl = (1 if x > cuts[0] else 0) + (1 if x > cuts[1] else 0)
                s2 = 1 + 4 * lvl + (k - 1)
                best = Q[t + 1, s2, 0]
                for b in range(1, A):
                    if Q[t + 1, s2, b] > best:
                        best = Q[t + 1, s2, b]
                target = r + gamma * best
            N[t, s, a] += 1.0
            lr = alpha_c if alpha_mode == 0 else 1.0 / N[t, s, a]
            Q[t, s, a] += lr * (target - Q[t, s, a])
            if done:
                break
            s = s2
    return Q, N


def q_learning_continuous(model, cfg: QConfig, seed: int) -> QResult:
    """Tabular Q-learning on terciles of x in the continuous simulator (Q4)."""
    tb, bx, bs, ba1, ba, bfx, ea, eb, ec, sigma, x1_p0, x1_q, R, cuts = model.nb_args()
    Q, N = _q_loop_continuous(tb, bx, bs, ba1, ba, bfx, ea, eb, ec, sigma, x1_p0, x1_q, R, cuts,
                              float(model.gamma), int(cfg.n_episodes), ALPHA_MODES[cfg.alpha_mode],
                              float(cfg.alpha), EPS_MODES[cfg.eps_mode], float(cfg.eps0), float(cfg.eps_min),
                              float(cfg.decay_frac), int(seed))
    return QResult(Q=Q, visits=N, snapshots=np.zeros((0,) + Q.shape), episodes_run=int(cfg.n_episodes))


@dataclass
class QResult:
    Q: np.ndarray
    visits: np.ndarray
    snapshots: np.ndarray
    episodes_run: int

    @property
    def policy(self) -> np.ndarray:
        return greedy(self.Q)


def greedy(Q: np.ndarray) -> np.ndarray:
    """Greedy policy, ties to the lowest action index (same rule as the solver)."""
    return np.argmax(Q >= Q.max(axis=-1, keepdims=True) - 1e-12, axis=-1).astype(np.int64)


def q_learning(mdp: MDP, cfg: QConfig, seed: int) -> QResult:
    C = cumulative(mdp.P)
    Q, N, snaps, n_run = _q_loop(C, mdp.R.astype(np.float64), float(mdp.gamma), int(mdp.s0), int(mdp.terminal),
                                 int(cfg.n_episodes), ALPHA_MODES[cfg.alpha_mode], float(cfg.alpha),
                                 EPS_MODES[cfg.eps_mode], float(cfg.eps0), float(cfg.eps_min),
                                 float(cfg.decay_frac), float(cfg.stop_tol), int(cfg.stop_window),
                                 int(cfg.snapshot_every), int(seed))
    return QResult(Q=Q, visits=N, snapshots=snaps, episodes_run=int(n_run))

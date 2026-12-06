"""Q4: double DQN in PyTorch on the continuous simulator (models/continuous.py).

Input (6 numbers): [standardized x_prev (0 in month 1), t / 24, one-hot since_offer (4)].
Network: 6 -> 64 -> 64 -> 3 with ReLU; one output per action (full, partial, free).

Training loop
- `n_envs` customers are simulated side by side. Each step every active customer gets an action
  (epsilon-greedy on the online network), pays 1 - d, may cancel, and moves to the next month.
  A customer who cancels or finishes month 24 is replaced by a new one.
- Each transition (obs, action, reward, next obs, done) goes into a replay buffer (FIFO).
- After `warmup` transitions, every step does `updates_per_step` gradient steps on a random batch:
      a*     = argmax_a Q_online(next obs, a)                       (double DQN: online net picks)
      target = r + gamma * (1 - done) * Q_target(next obs, a*)      (target net scores)
      loss   = Huber(Q_online(obs, action) - target)
  Adam optimizer; the target network is a copy of the online network, refreshed every
  `target_sync` gradient steps.
- Epsilon falls in a straight line from eps_start to eps_end over the first eps_frac of the
  transitions, then stays at eps_end.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from retention_rl.models.continuous import ContinuousModel


@dataclass
class DQNConfig:
    hidden: int = 64
    lr: float = 1e-3
    buffer: int = 100_000
    batch: int = 256
    target_sync: int = 1000
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_frac: float = 0.3
    n_envs: int = 32
    total_steps: int = 2_000_000
    warmup: int = 5000
    updates_per_step: int = 1
    huber_delta: float = 1.0
    eval_every: int = 0          # transitions between learning-curve checkpoints (0 = none)


def make_net(hidden: int) -> nn.Module:
    return nn.Sequential(nn.Linear(6, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 3))


@dataclass
class DQNResult:
    net: nn.Module
    model: ContinuousModel
    curve: list = field(default_factory=list)     # (transitions, net state_dict) checkpoints
    losses: list = field(default_factory=list)
    seconds: float = 0.0

    def policy(self, net: nn.Module | None = None):
        net = net or self.net
        m = self.model

        def act(t, x_prev, k):
            with torch.no_grad():
                q = net(torch.from_numpy(m.features(t, x_prev, k))).numpy()
            # ties go to the lowest action index, as in the solver
            return np.argmax(q >= q.max(axis=1, keepdims=True) - 1e-9, axis=1)
        return act


def train_dqn(m: ContinuousModel, cfg: DQNConfig, seed: int) -> DQNResult:
    import time
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make_net(cfg.hidden)
    target = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    loss_fn = nn.HuberLoss(delta=cfg.huber_delta)

    B = cfg.buffer
    obs_buf = np.zeros((B, 6), np.float32)
    nxt_buf = np.zeros((B, 6), np.float32)
    act_buf = np.zeros(B, np.int64)
    rew_buf = np.zeros(B, np.float32)
    done_buf = np.zeros(B, np.float32)
    size, ptr = 0, 0

    n = cfg.n_envs
    t = np.ones(n, np.int64)
    x = np.zeros(n)
    k = np.full(n, 4)
    steps, grad_steps = 0, 0
    eps_steps = max(cfg.eps_frac * cfg.total_steps, 1.0)
    res = DQNResult(net=net, model=m)
    next_eval = cfg.eval_every
    while steps < cfg.total_steps:
        eps = max(cfg.eps_end, cfg.eps_start - (cfg.eps_start - cfg.eps_end) * steps / eps_steps)
        obs = m.features(t, x, k)
        with torch.no_grad():
            q = net(torch.from_numpy(obs)).numpy()
        a = q.argmax(axis=1)
        explore = rng.random(n) < eps
        a[explore] = rng.integers(0, 3, explore.sum())
        r = 1.0 - m.d[a]
        cancelled = rng.random(n) < m.p_cancel_many(t, x, k, a)
        x_next = np.where(t == 1, m.x1_from_uniform(rng.random(n)), m.next_x(x, rng.standard_normal(n)))
        k_next = np.where(a > 0, 1, np.minimum(k + 1, 4))
        t_next = t + 1
        done = cancelled | (t == m.T)
        nxt = m.features(np.minimum(t_next, m.T), x_next, k_next)
        idx = (ptr + np.arange(n)) % B
        obs_buf[idx], nxt_buf[idx], act_buf[idx], rew_buf[idx], done_buf[idx] = obs, nxt, a, r, done
        ptr = (ptr + n) % B
        size = min(size + n, B)
        steps += n
        # move on; replace finished customers with new ones
        t, x, k = np.where(done, 1, t_next), np.where(done, 0.0, x_next), np.where(done, 4, k_next)

        if steps >= cfg.warmup:
            for _ in range(cfg.updates_per_step):
                j = rng.integers(0, size, cfg.batch)
                o = torch.from_numpy(obs_buf[j])
                o2 = torch.from_numpy(nxt_buf[j])
                with torch.no_grad():
                    a2 = net(o2).argmax(dim=1, keepdim=True)
                    y = torch.from_numpy(rew_buf[j]) + m.gamma * (1 - torch.from_numpy(done_buf[j])) * target(o2).gather(1, a2).squeeze(1)
                qa = net(o).gather(1, torch.from_numpy(act_buf[j])[:, None]).squeeze(1)
                loss = loss_fn(qa, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                grad_steps += 1
                if grad_steps % cfg.target_sync == 0:
                    target.load_state_dict(net.state_dict())
                if grad_steps % 1000 == 0:
                    res.losses.append((steps, loss.item()))
        if cfg.eval_every and steps >= next_eval:
            res.curve.append((steps, copy.deepcopy(net.state_dict())))
            next_eval += cfg.eval_every
    res.seconds = time.perf_counter() - t0
    return res

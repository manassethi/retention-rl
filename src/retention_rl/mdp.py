"""Section 6.1: the finite-horizon retention MDP.

Time: months t = 1..T (array index t - 1). States (the same index set every month):
    0            start state (month 1 only; no engagement history, never had an offer)
    1 .. 12      (eng_prev, since_offer): index = 1 + 4 * eng_prev + (since_offer - 1),
                 eng_prev in {0 low, 1 medium, 2 high}, since_offer in {1, 2, 3, 4 = 4+/never}
    13           terminal (cancelled), reward 0, absorbing
Actions: 0 full (d = 0), 1 partial (d = d_partial), 2 free (d = 1).

Within month t the reward 1 - d_a is collected; then the customer cancels with probability
p(t, s, a) (to terminal); otherwise the next state has eng_prev' = e_t, drawn from P(e_1) when t = 1
and from the engagement transition matrix otherwise, and since_offer' = 1 if a != full else
min(since_offer + 1, 4). After month T the episode ends.

States that cannot be reached (the start state after month 1, the 12 regular states in month 1)
still get valid transition rows, built with the same formula, so every row of P sums to 1.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from retention_rl.data.load import ROOT, load_config
from retention_rl.models.cancellation import predict
from retention_rl.models.engagement import transition_matrix

ACTIONS = ["full", "partial", "free"]
START, TERM, N_STATES = 0, 13, 14
ENG = ["low", "medium", "high"]


def state_index(eng_prev: int, since_offer: int) -> int:
    return 1 + 4 * eng_prev + (since_offer - 1)


def state_label(s: int) -> str:
    if s == START:
        return "start"
    if s == TERM:
        return "cancelled"
    e, k = divmod(s - 1, 4)
    return f"{ENG[e]}, {'4+' if k == 3 else k + 1}"


@dataclass
class MDP:
    P: np.ndarray            # (T, S, A, S) transition probabilities for month t = index + 1
    R: np.ndarray            # (S, A) reward
    gamma: float
    s0: int = 0
    terminal: int = -1       # absorbing zero-reward state, or -1 if none
    p_cancel: np.ndarray | None = None   # (T, S, A)
    d: np.ndarray | None = None          # (A,) discount depth of each action
    info: dict = field(default_factory=dict)

    @property
    def T(self) -> int:
        return self.P.shape[0]

    @property
    def S(self) -> int:
        return self.P.shape[1]

    @property
    def A(self) -> int:
        return self.P.shape[2]


def build_retention_mdp(coef: pd.Series, eng_model: dict, d_partial: float, gamma: float,
                        horizon: int = 24, since_scale: float = 1.0,
                        coef_overrides: dict | None = None) -> MDP:
    """coef_overrides replaces individual coefficients (the assumed-effects scenario). Then
    since_scale multiplies the since_1..since_3 coefficients (Q3's lambda)."""
    b = pd.Series(coef, dtype=float).copy()
    for k, v in (coef_overrides or {}).items():
        b[k] = v
    for k in ("since_1", "since_2", "since_3"):
        b[k] *= since_scale
    d = np.array([0.0, d_partial, 1.0])
    A = len(ACTIONS)
    P = np.zeros((horizon, N_STATES, A, N_STATES))
    pc = np.zeros((horizon, N_STATES, A))
    p_e1 = np.array(eng_model["p_e1"])
    for ti in range(horizon):
        t = ti + 1
        for s in range(N_STATES):
            if s == TERM:
                P[ti, s, :, TERM] = 1.0
                continue
            if s == START:
                e_prev, k = 1, 4          # eng_prev is ignored by the model at t = 1
            else:
                e_prev, k = divmod(s - 1, 4)
                k += 1
            p = predict(b, [t] * A, [e_prev] * A, [k] * A, ACTIONS)
            pc[ti, s] = p
            if s == START or t == 1:
                e_next = p_e1
            else:
                e_next = transition_matrix(eng_model, t + 1)[e_prev]
            for a in range(A):
                k_next = 1 if a != 0 else min(k + 1, 4)
                P[ti, s, a, TERM] = p[a]
                for e2 in range(3):
                    P[ti, s, a, state_index(e2, k_next)] += (1 - p[a]) * e_next[e2]
    R = np.tile(1.0 - d, (N_STATES, 1))
    R[TERM] = 0.0
    return MDP(P=P, R=R, gamma=gamma, s0=START, terminal=TERM, p_cancel=pc, d=d,
               info={"since_scale": since_scale, "overrides": dict(coef_overrides or {}), "coef": b.to_dict()})


def load_fitted_mdp(cfg: dict | None = None, gamma: float | None = None, **kw) -> MDP:
    cfg = cfg or load_config()
    res = ROOT / cfg["paths"]["results"]
    coef = pd.read_csv(res / "cancel_model.csv", index_col="term")["coef"]
    eng = json.loads((res / "engagement_model.json").read_text())
    return build_retention_mdp(coef, eng, cfg["actions"]["d_partial"],
                               cfg["mdp"]["gamma"] if gamma is None else gamma, cfg["mdp"]["horizon"], **kw)


def scenario_overrides(name: str, coef: pd.Series, cfg: dict) -> dict:
    """Coefficient replacements for a named scenario.

    fitted:  none; every coefficient is the fitted one.
    assumed: base terms (intercept, tenure bands, engagement) stay fitted. The offer terms are set
             by assumption, anchored to fitted numbers:
               partial effect (all months) = offer_scale * fitted `partial`
               free effect (all months)    = free_multiple * partial effect
               free x engagement terms     = 0
               waiting terms since_1..3    = wait_scale * fitted since_1..3
    """
    if name == "fitted":
        return {}
    a = cfg["scenarios"][name]
    pe = a["offer_scale"] * coef["partial"]
    fe = a["free_multiple"] * pe
    o = {"partial_t1": pe, "partial": pe, "free_t1": fe, "free": fe, "free_x_low": 0.0, "free_x_high": 0.0}
    for k in ("since_1", "since_2", "since_3"):
        o[k] = a["wait_scale"] * coef[k]
    return o


def load_scenario_mdp(name: str, cfg: dict | None = None, gamma: float | None = None,
                      since_scale: float = 1.0) -> MDP:
    cfg = cfg or load_config()
    coef = pd.read_csv(ROOT / cfg["paths"]["results"] / "cancel_model.csv", index_col="term")["coef"]
    mdp = load_fitted_mdp(cfg, gamma=gamma, since_scale=since_scale,
                          coef_overrides=scenario_overrides(name, coef, cfg))
    mdp.info["scenario"] = name
    return mdp

"""Q2: what planning ahead earns. Exact numbers for the optimal policy, the three simple rules and
(once Q1 has run) the best learned policy, for each scenario and each gamma.

Writes:
  results/q2_headline.csv                 one row per scenario x gamma x policy
  results/optimal_policy_<scenario>.csv   action and occupancy by month and state (gamma from config)
  results/scenario_grid.csv               optimal versus simple rules over the assumed-effect grid
  figures/policy_heatmap_<scenario>.pdf
"""
from __future__ import annotations

import itertools
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from retention_rl.agents.baselines import BASELINES
from retention_rl.data.load import ROOT, load_config
from retention_rl.mdp import ACTIONS, START, TERM, build_retention_mdp, load_scenario_mdp, state_label
from retention_rl.solvers.backward_induction import backward_induction
from retention_rl.solvers.policy_eval import policy_summary, state_distribution

POLICY_NAMES = {"optimal": "Optimal (backward induction)", "best_learned": "Best Q-learning run",
                "always_full": "Always full price", "low_engagement_partial": "Partial if low engagement",
                "one_month_lookahead": "One-month look-ahead"}


def learned_policy(cfg: dict, scenario: str, gamma: float) -> np.ndarray | None:
    f = ROOT / cfg["paths"]["results"] / f"q1_best_policy_{scenario}_g{gamma}.npy"
    return np.load(f) if f.exists() else None


def headline(cfg: dict) -> pd.DataFrame:
    rows = []
    gammas = [cfg["mdp"]["gamma"]] + cfg["mdp"]["gamma_alternatives"]
    for scen, g in itertools.product(["fitted", "assumed"], gammas):
        mdp = load_scenario_mdp(scen, cfg, gamma=g)
        V, Q, pi = backward_induction(mdp)
        pols = {"optimal": pi, **{k: f(mdp) for k, f in BASELINES.items()}}
        lp = learned_policy(cfg, scen, g)
        if lp is not None:
            pols["best_learned"] = lp
        v_star = V[0, START]
        for name, pol in pols.items():
            s = policy_summary(mdp, pol)
            rows.append({"scenario": scen, "gamma": g, "policy": name, **s,
                         "gap_to_optimal_pct": 100 * (v_star - s["value_s0"]) / v_star})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / cfg["paths"]["results"] / "q2_headline.csv", index=False)
    return out


def policy_table(cfg: dict, scenario: str) -> pd.DataFrame:
    mdp = load_scenario_mdp(scenario, cfg)
    V, Q, pi = backward_induction(mdp)
    mu = state_distribution(mdp, pi)
    rows = []
    for t in range(mdp.T):
        for s in range(mdp.S):
            if s == TERM or (t == 0) != (s == START):
                continue
            rows.append({"t": t + 1, "state": s, "label": state_label(s), "action": ACTIONS[pi[t, s]],
                         "occupancy": mu[t, s], "V": V[t, s],
                         **{f"Q_{a}": Q[t, s, i] for i, a in enumerate(ACTIONS)}})
    tab = pd.DataFrame(rows)
    tab.to_csv(ROOT / cfg["paths"]["results"] / f"optimal_policy_{scenario}.csv", index=False)
    return tab


def heatmap(cfg: dict, scenario: str, tab: pd.DataFrame) -> None:
    """Rows: the 12 (engagement, months since offer) states plus the month-1 start state.
    Columns: months. Colour: optimal action. Faded cells are never reached under the optimal policy."""
    labels = ["start (month 1)"] + [state_label(s) for s in range(1, 13)]
    act = np.full((13, 24), np.nan)
    occ = np.zeros((13, 24))
    for r in tab.itertuples():
        act[r.state, r.t - 1] = ACTIONS.index(r.action)
        occ[r.state, r.t - 1] = r.occupancy
    cmap = ListedColormap(["#d9d9d9", "#4c78a8", "#f58518"])
    f, ax = plt.subplots(figsize=(9, 4.6))
    ax.imshow(act, cmap=cmap, vmin=0, vmax=2, aspect="auto", interpolation="none")
    reach = occ > 1e-9
    for i in range(13):
        for j in range(24):
            if not np.isnan(act[i, j]) and not reach[i, j]:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color="white", alpha=0.65, lw=0))
    ax.set_yticks(range(13))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels(range(1, 25, 2))
    ax.set_xlabel("Month of subscription (t)")
    ax.set_ylabel("Last month's engagement, months since last offer")
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(i)) for i in range(3)]
    ax.legend(handles, ["full price", "partial discount", "free month"], loc="upper center",
              bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False)
    ax.set_title(f"Optimal action by month and state ({scenario} scenario); faded = never reached")
    f.tight_layout()
    f.savefig(ROOT / cfg["paths"]["figures"] / f"policy_heatmap_{scenario}.pdf")
    plt.close(f)


def scenario_grid(cfg: dict) -> pd.DataFrame:
    res = ROOT / cfg["paths"]["results"]
    coef = pd.read_csv(res / "cancel_model.csv", index_col="term")["coef"]
    eng = json.loads((res / "engagement_model.json").read_text())
    base = cfg["scenarios"]["assumed"]
    rows = []
    for os_, ws in itertools.product(cfg["scenarios"]["grid"]["offer_scale"], cfg["scenarios"]["grid"]["wait_scale"]):
        pe = os_ * coef["partial"]
        fe = base["free_multiple"] * pe
        o = {"partial_t1": pe, "partial": pe, "free_t1": fe, "free": fe, "free_x_low": 0.0, "free_x_high": 0.0,
             **{k: ws * coef[k] for k in ("since_1", "since_2", "since_3")}}
        mdp = build_retention_mdp(coef, eng, cfg["actions"]["d_partial"], cfg["mdp"]["gamma"], cfg["mdp"]["horizon"],
                                  coef_overrides=o)
        V, _, pi = backward_induction(mdp)
        r = {"offer_scale": os_, "wait_scale": ws, "V_optimal": V[0, START],
             "offers_optimal": policy_summary(mdp, pi)["offers_per_customer"]}
        for k, fpol in BASELINES.items():
            r[f"V_{k}"] = policy_summary(mdp, fpol(mdp))["value_s0"]
        r["gain_vs_lookahead_pct"] = 100 * (r["V_optimal"] - r["V_one_month_lookahead"]) / r["V_optimal"]
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(res / "scenario_grid.csv", index=False)
    return out


def run(cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    h = headline(cfg)
    cols = ["value_s0", "gap_to_optimal_pct", "retention_m12", "retention_m24", "offers_per_customer",
            "expected_action_1", "expected_action_2"]
    for (scen, g), part in h.groupby(["scenario", "gamma"]):
        print(f"\n== {scen}, gamma = {g}")
        print(part.set_index("policy")[cols].round(4).to_string())
    for scen in ("fitted", "assumed"):
        tab = policy_table(cfg, scen)
        heatmap(cfg, scen, tab)
        reached = tab[(tab.occupancy > 1e-9) & (tab.action != "full")]
        print(f"\n{scen}: reached (month, state) cells with an offer:")
        print(reached[["t", "label", "action", "occupancy"]].round(4).to_string(index=False))
    print("\n", scenario_grid(cfg).round(3).to_string())


if __name__ == "__main__":
    run()

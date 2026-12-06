"""Q3: how much does the "waiting for a deal" effect matter?

For each lambda, the since_1..since_3 terms of the cancellation model are multiplied by lambda and
the MDP is solved again. Recorded: the optimal value, the one-month look-ahead rule's value, the gap
between them, offers per customer, and where the optimal policy makes offers. Done for the main
(assumed) scenario and, for reference, the fitted one.
Optional grid: lambda x mu, where mu also multiplies the offer terms (partial and free, all months).

Writes results/q3_lambda.csv, results/q3_grid.csv, figures/q3_lambda.pdf, figures/q3_grid.pdf.
"""
from __future__ import annotations

import itertools
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from retention_rl.agents.baselines import BASELINES
from retention_rl.data.load import ROOT, load_config
from retention_rl.mdp import START, TERM, load_fitted_mdp, scenario_overrides
from retention_rl.solvers.backward_induction import backward_induction
from retention_rl.solvers.policy_eval import policy_summary, state_distribution

OFFER_TERMS = ["partial_t1", "partial", "free_t1", "free", "free_x_low", "free_x_high"]


def solve(cfg: dict, scenario: str, lam: float, mu: float = 1.0) -> dict:
    coef = pd.read_csv(ROOT / cfg["paths"]["results"] / "cancel_model.csv", index_col="term")["coef"]
    o = scenario_overrides(scenario, coef, cfg)
    for k in OFFER_TERMS:
        o[k] = mu * o.get(k, coef[k])
    mdp = load_fitted_mdp(cfg, since_scale=lam, coef_overrides=o)
    V, _, pi = backward_induction(mdp)
    opt = policy_summary(mdp, pi)
    la = policy_summary(mdp, BASELINES["one_month_lookahead"](mdp))
    full = policy_summary(mdp, BASELINES["always_full"](mdp))
    low = policy_summary(mdp, BASELINES["low_engagement_partial"](mdp))
    mu_occ = state_distribution(mdp, pi)[:-1]
    on_path_offer = (mu_occ > 1e-9) & (pi > 0)
    on_path_offer[:, TERM] = False
    months = np.where(on_path_offer.any(axis=1))[0] + 1
    return {
        "scenario": scenario, "lambda": lam, "mu": mu,
        "since_1": mdp.info["coef"]["since_1"], "partial_coef": mdp.info["coef"]["partial"],
        "V_optimal": opt["value_s0"], "V_lookahead": la["value_s0"], "V_always_full": full["value_s0"],
        "V_low_engagement_partial": low["value_s0"],
        "gap_lookahead_pct": 100 * (opt["value_s0"] - la["value_s0"]) / opt["value_s0"],
        "gap_always_full_pct": 100 * (opt["value_s0"] - full["value_s0"]) / opt["value_s0"],
        "offers_optimal": opt["offers_per_customer"], "offers_lookahead": la["offers_per_customer"],
        "free_months_optimal": opt["expected_action_2"],
        "retention_m12_optimal": opt["retention_m12"], "retention_m24_optimal": opt["retention_m24"],
        "first_offer_month": int(months.min()) if len(months) else 0,
        "last_offer_month": int(months.max()) if len(months) else 0,
        "month1_action": ["full", "partial", "free"][pi[0, START]],
    }


def plot_lambda(cfg: dict, tab: pd.DataFrame) -> None:
    f, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for scen, style in [("assumed", "o-"), ("fitted", "s--")]:
        p = tab[tab["scenario"] == scen]
        axes[0].plot(p["lambda"], p["V_optimal"], style, label=f"optimal ({scen})")
        axes[0].plot(p["lambda"], p["V_lookahead"], style, alpha=0.5, label=f"look-ahead ({scen})")
        axes[1].plot(p["lambda"], p["gap_lookahead_pct"], style, label=scen)
        axes[2].plot(p["lambda"], p["offers_optimal"], style, label=scen)
    axes[0].set_ylabel("Revenue per customer, V(s0)")
    axes[1].set_ylabel("Optimal minus look-ahead (% of optimal)")
    axes[2].set_ylabel("Offers per customer (optimal policy)")
    titles = ["Value of each policy", "What planning ahead earns", "How often the optimum offers"]
    for ax, t in zip(axes, titles):
        ax.set_xlabel("lambda (scale of the waiting effect)")
        ax.set_title(t)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    f.tight_layout()
    f.savefig(ROOT / cfg["paths"]["figures"] / "q3_lambda.pdf")
    plt.close(f)


def plot_grid(cfg: dict, grid: pd.DataFrame) -> None:
    g = grid[grid["scenario"] == cfg["scenarios"]["main"]]
    m = g.pivot(index="mu", columns="lambda", values="gap_lookahead_pct")
    f, ax = plt.subplots(figsize=(6, 3.8))
    im = ax.imshow(m.to_numpy(), cmap="Blues", aspect="auto", origin="lower")
    ax.set_xticks(range(m.shape[1]))
    ax.set_xticklabels([f"{x:g}" for x in m.columns])
    ax.set_yticks(range(m.shape[0]))
    ax.set_yticklabels([f"{x:g}" for x in m.index])
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.iloc[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.6 * np.nanmax(m.to_numpy()) else "black")
    ax.set_xlabel("lambda (scale of the waiting effect)")
    ax.set_ylabel("mu (scale of the offer effect)")
    ax.set_title("Optimal minus look-ahead, % of optimal (assumed scenario)")
    f.colorbar(im, ax=ax)
    f.tight_layout()
    f.savefig(ROOT / cfg["paths"]["figures"] / "q3_grid.pdf")
    plt.close(f)


def run(cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    res = ROOT / cfg["paths"]["results"]
    lams, mus = cfg["q3"]["lambdas"], cfg["q3"]["mus"]
    tab = pd.DataFrame([solve(cfg, sc, lam) for sc in (cfg["scenarios"]["main"], "fitted") for lam in lams])
    tab.to_csv(res / "q3_lambda.csv", index=False)
    grid = pd.DataFrame([solve(cfg, sc, lam, mu) for sc in (cfg["scenarios"]["main"], "fitted")
                         for lam, mu in itertools.product(lams, mus)])
    grid.to_csv(res / "q3_grid.csv", index=False)
    plot_lambda(cfg, tab)
    plot_grid(cfg, grid)
    cols = ["scenario", "lambda", "since_1", "V_optimal", "V_lookahead", "V_always_full", "gap_lookahead_pct",
            "offers_optimal", "offers_lookahead", "free_months_optimal", "retention_m12_optimal",
            "month1_action", "first_offer_month", "last_offer_month"]
    print(tab[cols].round(3).to_string(index=False))
    print(grid.pivot_table(index=["scenario", "mu"], columns="lambda", values="gap_lookahead_pct").round(2).to_string())
    print(grid.pivot_table(index=["scenario", "mu"], columns="lambda", values="offers_optimal").round(2).to_string())


if __name__ == "__main__":
    run()

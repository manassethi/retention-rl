"""Q1: how close does tabular Q-learning get to the optimum?

One factor at a time around the default (config `q1.default`), 10 seeds per setting:
  learning rate:  constant {0.01, 0.05, 0.1, 0.5} and 1/n(t, s, a)
  exploration:    fixed epsilon {0.05, 0.1, 0.2}, linear decay, exponential decay
  episodes:       {10^3, 10^4, 10^5, 10^6}
  stopping:       fixed budget versus "max |change in Q| over 1,000 episodes below a tolerance"
Every learned (greedy) policy is scored by exact policy evaluation:
  value gap (%) = 100 * (V*(s0) - V^pi(s0)) / V*(s0)
  match share   = share of the optimal policy's (month, state) occupancy where the learned action
                  equals the optimal action
Learning curves: the greedy policy is evaluated every `curve_every` episodes.

Writes results/q1_runs.csv, q1_summary.csv, q1_curves.csv, q1_best_policy_<scenario>_g<gamma>.npy,
figures/q1_*.pdf.
"""
from __future__ import annotations

import sys
import time
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from retention_rl.agents.q_learning import QConfig, greedy, q_learning
from retention_rl.data.load import ROOT, load_config
from retention_rl.mdp import START, load_scenario_mdp
from retention_rl.solvers.backward_induction import backward_induction
from retention_rl.solvers.policy_eval import match_share, policy_evaluation


class ImpossibleResult(RuntimeError):
    pass


def settings(cfg: dict) -> list[tuple[str, str, QConfig]]:
    """(sweep, label, config) for every setting. The default appears once per sweep."""
    q = cfg["q1"]
    d = QConfig(**q["default"])
    out = []
    for a in q["alphas_constant"]:
        out.append(("learning rate", f"constant {a}", replace(d, alpha_mode="constant", alpha=a)))
    out.append(("learning rate", "1/n (default)", d))
    for e in q["eps_fixed"]:
        out.append(("exploration", f"fixed {e}", replace(d, eps_mode="fixed", eps0=e)))
    out.append(("exploration", "linear decay", replace(d, eps_mode="linear")))
    out.append(("exploration", "exponential decay (default)", d))
    for n in q["episodes"]:
        lab = f"{n:,}" + (" (default)" if n == d.n_episodes else "")
        out.append(("episodes", lab, replace(d, n_episodes=n)))
    out.append(("stopping", f"fixed budget {d.n_episodes:,} (default)", d))
    for tol in q["stop_tols"]:
        # same exploration schedule as the default in absolute episodes, so only the stopping
        # rule differs (epsilon reaches eps_min after decay_frac * default budget episodes)
        out.append(("stopping", f"tolerance {tol:g}",
                    replace(d, n_episodes=q["stop_max_episodes"], stop_tol=tol, stop_window=q["stop_window"],
                            decay_frac=same_schedule(d, q["stop_max_episodes"]))))
    return out


def same_schedule(d: QConfig, n_episodes: int) -> float:
    """decay_frac for a run of n_episodes that keeps the default's decay length in episodes."""
    return d.decay_frac * d.n_episodes / n_episodes


def score(mdp, v_star, pi_star, policy) -> tuple[float, float, float]:
    v = policy_evaluation(mdp, policy)[0, START]
    gap = 100 * (v_star - v) / v_star
    if gap < -1e-9:
        raise ImpossibleResult(f"learned policy value {v} beats the optimum {v_star}")
    return v, gap, match_share(mdp, policy, pi_star)


def run_sweeps(cfg: dict, scenario: str) -> pd.DataFrame:
    mdp = load_scenario_mdp(scenario, cfg)
    V, _, pi_star = backward_induction(mdp)
    v_star = V[0, START]
    rows = []
    for sweep, label, qc in settings(cfg):
        for i in range(cfg["q1"]["seeds"]):
            seed = cfg["seed"] * 1000 + i
            t0 = time.perf_counter()
            r = q_learning(mdp, qc, seed)
            secs = time.perf_counter() - t0
            v, gap, match = score(mdp, v_star, pi_star, r.policy)
            rows.append({"scenario": scenario, "sweep": sweep, "setting": label, "seed": seed,
                         "episodes_run": r.episodes_run, "value": v, "v_star": v_star, "gap_pct": gap,
                         "match_share": match, "seconds": secs})
    return pd.DataFrame(rows)


def run_curves(cfg: dict, scenario: str) -> pd.DataFrame:
    q = cfg["q1"]
    mdp = load_scenario_mdp(scenario, cfg)
    V, _, pi_star = backward_induction(mdp)
    v_star = V[0, START]
    rows = []
    for sweep, label, qc in settings(cfg):
        if sweep not in ("learning rate", "exploration"):
            continue
        # keep each setting's exploration schedule in absolute episodes, so the curve at the
        # default budget is the same run as the sweep point
        qc = replace(qc, decay_frac=qc.decay_frac * qc.n_episodes / q["curve_episodes"],
                     n_episodes=q["curve_episodes"], snapshot_every=q["curve_every"])
        for i in range(q["seeds"]):
            r = q_learning(mdp, qc, cfg["seed"] * 1000 + i)
            for j, Qs in enumerate(r.snapshots):
                v, gap, match = score(mdp, v_star, pi_star, greedy(Qs))
                rows.append({"sweep": sweep, "setting": label, "seed": i, "episodes": (j + 1) * q["curve_every"],
                             "gap_pct": gap, "match_share": match})
    return pd.DataFrame(rows)


def best_policies(cfg: dict, summary: pd.DataFrame, scenario: str) -> dict:
    """Train the best setting (lowest mean gap, ties to fewer episodes) at each gamma and keep the
    seed with the median value, so the saved policy is typical rather than the luckiest run."""
    cand = summary[summary["scenario"] == scenario].sort_values(["gap_mean", "episodes_mean"])
    best = cand.iloc[0]
    lookup = {(s, l): c for s, l, c in settings(cfg)}
    qc = lookup[(best["sweep"], best["setting"])]
    out = {"setting": f"{best['sweep']}: {best['setting']}"}
    for g in [cfg["mdp"]["gamma"]] + cfg["mdp"]["gamma_alternatives"]:
        mdp = load_scenario_mdp(scenario, cfg, gamma=g)
        V, _, pi_star = backward_induction(mdp)
        runs = []
        for i in range(cfg["q1"]["seeds"]):
            r = q_learning(mdp, qc, cfg["seed"] * 1000 + i)
            v, gap, match = score(mdp, V[0, START], pi_star, r.policy)
            runs.append((v, gap, match, r.policy))
        order = np.argsort([x[0] for x in runs])
        med = runs[order[len(runs) // 2]]
        np.save(ROOT / cfg["paths"]["results"] / f"q1_best_policy_{scenario}_g{g}.npy", med[3])
        out[g] = {"median_seed_gap_pct": med[1], "median_seed_match": med[2],
                  "gap_mean": float(np.mean([x[1] for x in runs])), "gap_sd": float(np.std([x[1] for x in runs], ddof=1))}
    return out


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    g = runs.groupby(["scenario", "sweep", "setting"], sort=False)
    return g.agg(gap_mean=("gap_pct", "mean"), gap_sd=("gap_pct", "std"), match_mean=("match_share", "mean"),
                 match_sd=("match_share", "std"), episodes_mean=("episodes_run", "mean"),
                 episodes_min=("episodes_run", "min"), episodes_max=("episodes_run", "max"),
                 seconds_mean=("seconds", "mean"), seeds=("seed", "size")).reset_index()


def plot_summary(cfg: dict, summary: pd.DataFrame, scenario: str) -> None:
    s = summary[summary["scenario"] == scenario]
    sweeps = ["learning rate", "exploration", "episodes", "stopping"]
    f, axes = plt.subplots(1, 4, figsize=(12, 3.8), sharey=True)
    for ax, sw in zip(axes, sweeps):
        p = s[s["sweep"] == sw]
        x = np.arange(len(p))
        ax.errorbar(x, p["gap_mean"], yerr=p["gap_sd"], fmt="o", capsize=3)
        ax.set_xticks(x)
        ax.set_xticklabels([l.replace(" (default)", "*") for l in p["setting"]], rotation=40, ha="right", fontsize=8)
        ax.set_title(sw)
        ax.grid(alpha=0.3)
        ax.axhline(0, color="k", lw=0.8)
    axes[0].set_ylabel("Value gap to optimum (%)\nmean and SD over 10 seeds")
    f.suptitle("Q-learning versus the exact optimum, one setting changed at a time (* = default)")
    f.tight_layout()
    f.savefig(ROOT / cfg["paths"]["figures"] / "q1_sweep_summary.pdf")
    plt.close(f)


def plot_curves(cfg: dict, curves: pd.DataFrame) -> None:
    for sw, fname in [("learning rate", "q1_learning_curves_lr.pdf"), ("exploration", "q1_learning_curves_eps.pdf")]:
        c = curves[curves["sweep"] == sw]
        f, ax = plt.subplots(figsize=(6.5, 4))
        for lab, g in c.groupby("setting", sort=False):
            m = g.groupby("episodes")["gap_pct"].agg(["mean", "std"])
            ax.plot(m.index, m["mean"], label=lab)
            ax.fill_between(m.index, (m["mean"] - m["std"]).clip(lower=0), m["mean"] + m["std"], alpha=0.15)
        ax.set_xscale("log")
        ax.set_xlabel("Training episodes (customers simulated)")
        ax.set_ylabel("Value gap to optimum (%)")
        ax.set_title(f"Learning curves by {sw} (mean and SD over 10 seeds)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, which="both")
        f.tight_layout()
        f.savefig(ROOT / cfg["paths"]["figures"] / fname)
        plt.close(f)


def run(cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    res = ROOT / cfg["paths"]["results"]
    t0 = time.perf_counter()
    main = cfg["scenarios"]["main"]
    runs = pd.concat([run_sweeps(cfg, main), run_sweeps(cfg, "fitted")], ignore_index=True)
    runs.to_csv(res / "q1_runs.csv", index=False)
    summary = summarize(runs)
    summary.to_csv(res / "q1_summary.csv", index=False)
    plot_summary(cfg, summary, main)
    curves = run_curves(cfg, main)
    curves.to_csv(res / "q1_curves.csv", index=False)
    plot_curves(cfg, curves)
    best = {sc: best_policies(cfg, summary, sc) for sc in (main, "fitted")}
    pd.DataFrame([{"scenario": sc, "best_setting": b["setting"], "gamma": g, **v}
                  for sc, b in best.items() for g, v in b.items() if g != "setting"]).to_csv(res / "q1_best.csv", index=False)
    print(summary.round(3).to_string())
    print(best)
    print(f"total seconds: {time.perf_counter() - t0:.1f}")


if __name__ == "__main__":
    run()

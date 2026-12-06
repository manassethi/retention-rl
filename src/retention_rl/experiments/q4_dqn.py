"""Q4: deep RL on continuous engagement versus tabular Q-learning and a near-exact benchmark.

Steps
1. Benchmark: put x = log(1 + monthly hours) on grids of 25, 50 and 100 bins, solve each by
   backward induction, and check that the value barely moves. The 50-bin policy is the benchmark.
2. Agents trained in the continuous simulator (main scenario), 5 seeds each:
   - tabular Q-learning on terciles of x (the best Q1 setting, 10^6 episodes);
   - double DQN (agents/dqn.py).
3. Evaluation: 100,000 fresh customers (eval_seed), the same customers and random numbers for
   every policy (common random numbers). Reported: mean discounted revenue per customer, its 95%
   interval, both as % of the benchmark's exact value, and the paired difference from the
   benchmark policy on the same customers. The benchmark policy itself goes through the same
   Monte Carlo, to show it matches its exact value. Simple rules (always full, one-month
   look-ahead) are included for scale.
4. Light DQN tuning: each setting in `q4.dqn_tuning`, one seed, scored on separate tuning
   customers (tune_eval_seed), so the final test customers are never used to pick settings.

Writes results/q4_*.csv and figures/q4_*.pdf.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from retention_rl.agents.q_learning import QConfig, q_learning_continuous
from retention_rl.data.load import ROOT, load_config
from retention_rl.models.continuous import customer_paths, discretize, evaluate, load_continuous
from retention_rl.solvers.backward_induction import backward_induction
from retention_rl.solvers.policy_eval import policy_summary


# ----------------------------------------------------------------------------------------------
# policies as functions (t, x_prev, k) -> action
# ----------------------------------------------------------------------------------------------
def grid_policy(grid, pi):
    return lambda t, x, k: pi[t - 1, grid.state(t, x, k)]


def tabular_policy(m, pi):
    def act(t, x, k):
        if t == 1:
            return np.full(len(x), pi[0, 0])
        return pi[t - 1, 1 + 4 * m.level(x) + (np.asarray(k) - 1)]
    return act


def always_full(t, x, k):
    return np.zeros(len(x), dtype=np.int64)


def lookahead_policy(m):
    def act(t, x, k):
        vals = np.stack([(1 - m.d[a]) + (1 - m.p_cancel(t, x, k, np.full(len(x), a))) for a in range(3)], axis=1)
        return np.argmax(vals >= vals.max(axis=1, keepdims=True) - 1e-12, axis=1)
    return act


def dqn_policy(m, state_dict, hidden):
    from retention_rl.agents.dqn import DQNResult, make_net
    net = make_net(hidden)
    net.load_state_dict(state_dict)
    return DQNResult(net=net, model=m).policy()


# ----------------------------------------------------------------------------------------------
# workers (run in separate processes)
# ----------------------------------------------------------------------------------------------
def _dqn_worker(args):
    over, seed, tag = args
    import torch
    torch.set_num_threads(2)
    from retention_rl.agents.dqn import DQNConfig, train_dqn
    cfg = load_config()
    m = load_continuous(cfg)
    dc = DQNConfig(**{**cfg["q4"]["dqn"], **over})
    r = train_dqn(m, dc, seed)
    tune_paths = customer_paths(m, cfg["q4"]["n_eval"], cfg["q4"]["tune_eval_seed"])
    curve = []
    for steps, sd in r.curve:
        e = evaluate(m, dqn_policy(m, sd, dc.hidden), tune_paths)
        curve.append({"tag": tag, "seed": seed, "steps": steps, "value": float(e["returns"].mean()),
                      "offers": float(e["offers"].mean())})
    return {"tag": tag, "seed": seed, "over": over, "state_dict": r.net.state_dict(), "hidden": dc.hidden,
            "curve": curve, "seconds": r.seconds}


def _tabular_worker(seed):
    cfg = load_config()
    m = load_continuous(cfg)
    t0 = time.perf_counter()
    r = q_learning_continuous(m, QConfig(**cfg["q4"]["tabular"]), seed)
    return {"seed": seed, "policy": r.policy, "seconds": time.perf_counter() - t0}


def _pool(fn, jobs, max_workers=None):
    n = max_workers or max(1, min(len(jobs), (os.cpu_count() or 2) // 2))
    with ProcessPoolExecutor(max_workers=n) as ex:
        return list(ex.map(fn, jobs))


# ----------------------------------------------------------------------------------------------
# steps
# ----------------------------------------------------------------------------------------------
def benchmark(cfg, m, paths) -> tuple[pd.DataFrame, dict]:
    rows, grids = [], {}
    for nb in cfg["q4"]["bins"]:
        g = discretize(m, nb)
        V, _, pi = backward_induction(g.mdp)
        s = policy_summary(g.mdp, pi)
        e = evaluate(m, grid_policy(g, pi), paths)
        se = e["returns"].std(ddof=1) / np.sqrt(len(e["returns"]))
        rows.append({"bins": nb, "states": g.mdp.S, "V_exact": V[0, 0], "offers_exact": s["offers_per_customer"],
                     "retention_m12_exact": s["retention_m12"], "retention_m24_exact": s["retention_m24"],
                     "V_monte_carlo": e["returns"].mean(), "mc_ci_low": e["returns"].mean() - 1.96 * se,
                     "mc_ci_high": e["returns"].mean() + 1.96 * se, "offers_monte_carlo": e["offers"].mean()})
        grids[nb] = (g, pi, V[0, 0])
    return pd.DataFrame(rows), grids


def score(name, seed, e, ref_returns, v_bench) -> dict:
    r = e["returns"]
    n = len(r)
    se = r.std(ddof=1) / np.sqrt(n)
    diff = r - ref_returns
    se_d = diff.std(ddof=1) / np.sqrt(n)
    return {"policy": name, "seed": seed, "value": r.mean(), "se": se,
            "pct_of_benchmark": 100 * r.mean() / v_bench,
            "pct_ci_low": 100 * (r.mean() - 1.96 * se) / v_bench, "pct_ci_high": 100 * (r.mean() + 1.96 * se) / v_bench,
            "diff_vs_benchmark_policy": diff.mean(), "diff_ci_low": diff.mean() - 1.96 * se_d,
            "diff_ci_high": diff.mean() + 1.96 * se_d,
            "offers": e["offers"].mean(), "retention_m12": e["retention_m12"], "retention_m24": e["retention_m24"]}


def tune(cfg) -> pd.DataFrame:
    settings = cfg["q4"]["dqn_tuning"]
    every = cfg["q4"]["dqn_curve_every"]
    jobs = [({**s, "eval_every": every}, cfg["seed"] * 1000, json.dumps(s, sort_keys=True)) for s in settings]
    out = _pool(_dqn_worker, jobs)
    return pd.DataFrame([c for o in out for c in o["curve"]])


def run(cfg: dict | None = None, do_tune: bool = True) -> None:
    cfg = cfg or load_config()
    t0 = time.perf_counter()
    res, fig = ROOT / cfg["paths"]["results"], ROOT / cfg["paths"]["figures"]
    q = cfg["q4"]
    m = load_continuous(cfg)
    paths = customer_paths(m, q["n_eval"], q["eval_seed"])

    bench, grids = benchmark(cfg, m, paths)
    bench.to_csv(res / "q4_benchmark.csv", index=False)
    print(bench.round(4).to_string(index=False))
    g, pi_g, v_bench = grids[q["benchmark_bins"]]

    if do_tune:
        tun = tune(cfg)
        tun.to_csv(res / "q4_dqn_tuning.csv", index=False)
        print(tun.pivot_table(index="tag", columns="steps", values="value").round(4).to_string())

    seeds = [cfg["seed"] * 1000 + i for i in range(q["seeds"])]
    tab = _pool(_tabular_worker, seeds)
    dq = _pool(_dqn_worker, [({"eval_every": q["dqn_curve_every"]}, s, "final") for s in seeds])
    pd.DataFrame([c for o in dq for c in o["curve"]]).to_csv(res / "q4_dqn_curve.csv", index=False)

    ref = evaluate(m, grid_policy(g, pi_g), paths)
    rows = [score(f"benchmark grid ({q['benchmark_bins']} bins)", 0, ref, ref["returns"], v_bench),
            score("always full price", 0, evaluate(m, always_full, paths), ref["returns"], v_bench),
            score("one-month look-ahead", 0, evaluate(m, lookahead_policy(m), paths), ref["returns"], v_bench)]
    for o in tab:
        rows.append({**score("tabular Q-learning (terciles)", o["seed"], evaluate(m, tabular_policy(m, o["policy"]), paths),
                             ref["returns"], v_bench), "train_seconds": o["seconds"]})
    for o in dq:
        rows.append({**score("double DQN", o["seed"], evaluate(m, dqn_policy(m, o["state_dict"], o["hidden"]), paths),
                             ref["returns"], v_bench), "train_seconds": o["seconds"]})
    ev = pd.DataFrame(rows)
    ev["v_benchmark_exact"] = v_bench
    ev.to_csv(res / "q4_eval.csv", index=False)
    summ = ev.groupby("policy", sort=False).agg(
        seeds=("seed", "size"), value_mean=("value", "mean"), value_sd=("value", "std"),
        pct_mean=("pct_of_benchmark", "mean"), pct_sd=("pct_of_benchmark", "std"),
        pct_ci_low_min=("pct_ci_low", "min"), pct_ci_high_max=("pct_ci_high", "max"),
        diff_mean=("diff_vs_benchmark_policy", "mean"), offers_mean=("offers", "mean"),
        retention_m12_mean=("retention_m12", "mean"), retention_m24_mean=("retention_m24", "mean"),
        train_seconds_mean=("train_seconds", "mean")).reset_index()
    summ.to_csv(res / "q4_summary.csv", index=False)
    print(ev.drop(columns=["v_benchmark_exact"]).round(4).to_string(index=False))
    print(summ.round(4).to_string(index=False))

    # median DQN seed (by value) for the policy picture
    d = ev[ev["policy"] == "double DQN"].reset_index(drop=True)
    med = d.sort_values("value").iloc[len(d) // 2]["seed"]
    o_med = next(o for o in dq if o["seed"] == med)
    t_med = sorted(tab, key=lambda o: ev.loc[(ev["policy"].str.startswith("tabular")) & (ev["seed"] == o["seed"]), "value"].iloc[0])[len(tab) // 2]
    plot_policies(cfg, m, g, pi_g, dqn_policy(m, o_med["state_dict"], o_med["hidden"]), tabular_policy(m, t_med["policy"]))
    plot_eval(cfg, ev)
    plot_curve(cfg, pd.read_csv(res / "q4_dqn_curve.csv"), v_bench, ev)
    print(f"total seconds: {time.perf_counter() - t0:.1f}")


# ----------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------
def plot_policies(cfg, m, g, pi_g, dqn_act, tab_act) -> None:
    """Action by month (x axis) and last month's hours (y axis), for a customer whose last offer
    was 4+ months ago (top) or last month (bottom)."""
    xs = np.linspace(0, 6, 121)
    ts = np.arange(2, m.T + 1)
    pols = [("Benchmark (50-bin grid)", grid_policy(g, pi_g)), ("Tabular Q-learning (terciles)", tab_act),
            ("Double DQN", dqn_act)]
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#d9d9d9", "#3182bd", "#e6550d"])
    f, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
    for row, k in enumerate([4, 1]):
        for col, (name, pol) in enumerate(pols):
            A = np.stack([pol(int(t), xs, np.full(len(xs), k)) for t in ts], axis=1)
            ax = axes[row, col]
            ax.imshow(A, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=2,
                      extent=[ts[0] - 0.5, ts[-1] + 0.5, xs[0], xs[-1]])
            for c in m.cuts:
                ax.axhline(c, color="k", lw=0.5, ls=":")
            ax.set_title(f"{name}\nlast offer: {'4+ months ago or never' if k == 4 else 'last month'}", fontsize=9)
            if row == 1:
                ax.set_xlabel("Month t")
            if col == 0:
                ax.set_ylabel("x_prev = log(1 + last month's hours)")
    from matplotlib.patches import Patch
    f.legend(handles=[Patch(color=cmap(i), label=l) for i, l in enumerate(["full price", "partial discount", "free month"])],
             loc="lower center", ncol=3, fontsize=9)
    f.suptitle("Policy maps from month 2 on (dotted lines: tercile cuts)")
    f.tight_layout(rect=(0, 0.05, 1, 1))
    f.savefig(ROOT / cfg["paths"]["figures"] / "q4_policy_maps.pdf")
    plt.close(f)


def plot_eval(cfg, ev) -> None:
    f, ax = plt.subplots(figsize=(7, 3.8))
    names = list(dict.fromkeys(ev["policy"]))
    for i, nme in enumerate(names):
        p = ev[ev["policy"] == nme]
        jit = np.linspace(-0.15, 0.15, len(p)) if len(p) > 1 else [0]
        ax.errorbar(p["pct_of_benchmark"], i + np.asarray(jit),
                    xerr=[p["pct_of_benchmark"] - p["pct_ci_low"], p["pct_ci_high"] - p["pct_of_benchmark"]],
                    fmt="o", capsize=3)
    ax.axvline(100, color="k", lw=0.8)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("Revenue per customer, % of the benchmark's exact value\n(100,000 test customers, 95% intervals; one dot per training seed)")
    ax.grid(alpha=0.3)
    f.tight_layout()
    f.savefig(ROOT / cfg["paths"]["figures"] / "q4_eval.pdf")
    plt.close(f)


def plot_curve(cfg, curve, v_bench, ev) -> None:
    f, ax = plt.subplots(figsize=(6.5, 4))
    for s, c in curve.groupby("seed"):
        ax.plot(c["steps"], 100 * c["value"] / v_bench, "-", alpha=0.6, lw=1)
    m = curve.groupby("steps")["value"].mean()
    ax.plot(m.index, 100 * m / v_bench, "k-", lw=2, label="DQN, mean of seeds")
    full = ev.loc[ev["policy"] == "always full price", "pct_of_benchmark"].iloc[0]
    tab = ev.loc[ev["policy"].str.startswith("tabular"), "pct_of_benchmark"].mean()
    ax.axhline(full, color="grey", ls="--", label="always full price")
    ax.axhline(tab, color="C2", ls=":", label="tabular Q-learning (mean)")
    ax.axhline(100, color="k", lw=0.8)
    ax.set_xlabel("Training experience (customer-months)")
    ax.set_ylabel("Revenue per customer, % of benchmark")
    ax.set_title("Double DQN learning curves (tuning customers)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    f.tight_layout()
    f.savefig(ROOT / cfg["paths"]["figures"] / "q4_dqn_curve.pdf")
    plt.close(f)


if __name__ == "__main__":
    run(do_tune="--no-tune" not in sys.argv)

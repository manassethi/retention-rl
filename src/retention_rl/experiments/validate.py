"""Section 5.4: check the fitted models against the held-out users.

1. Predicted versus observed cancellation rate by month of subscription (Wilson 95% intervals).
2. Calibration by decile of predicted probability.
3. Survival: customers simulated from the fitted models under KKBox's estimated offer behaviour,
   compared with the Kaplan-Meier curve of held-out users (censoring-aware).
Writes results/validation_*.csv and figures/validation_*.pdf.
"""
from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from retention_rl.data.load import ROOT, load_config
from retention_rl.models import logging_policy
from retention_rl.models.cancellation import model_rows, predict
from retention_rl.models.engagement import transition_matrix

ACTIONS = ["full", "partial", "free"]


def wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    ph = k / n
    den = 1 + z**2 / n
    mid = (ph + z**2 / (2 * n)) / den
    half = z * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / den
    return mid - half, mid + half


def kaplan_meier(rows: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Discrete-month KM. At month t the users at risk are those with a known outcome at t;
    censored months (unknown outcome) leave the risk set without an event."""
    out, s, var_sum = [], 1.0, 0.0
    for t in range(1, horizon + 1):
        r = rows[rows["t"] == t]
        n = int(r["cancel"].notna().sum())
        d = int((r["cancel"] == 1).sum())
        if n == 0:
            break
        h = d / n
        s *= 1 - h
        if n > d:
            var_sum += d / (n * (n - d))
        se = s * np.sqrt(var_sum)
        out.append({"t": t, "at_risk": n, "cancels": d, "survival": s,
                    "ci_low": max(s - 1.96 * se, 0), "ci_high": min(s + 1.96 * se, 1)})
    return pd.DataFrame(out)


def simulate_logging(coef, eng, lp_tab, n, horizon, seed) -> pd.DataFrame:
    """Simulate n customers for up to `horizon` months under the logging policy.
    Returns, for each t, the share still subscribed after month t's renewal decision."""
    rng = np.random.default_rng(seed)
    # tables indexed by [t, eng_prev + 1, since_offer - 1, ...]
    LP = np.zeros((horizon + 1, 4, 4, 3))
    CP = np.zeros((horizon + 1, 4, 4, 3))
    for t in range(1, horizon + 1):
        for e in (-1, 0, 1, 2):
            for k in (1, 2, 3, 4):
                LP[t, e + 1, k - 1] = logging_policy.lookup(lp_tab, t, max(e, 0), k)
                CP[t, e + 1, k - 1] = predict(coef, [t] * 3, [max(e, 0)] * 3, [k] * 3, ACTIONS)
    LP = LP / LP.sum(-1, keepdims=True).clip(min=1e-12)
    alive = np.ones(n, bool)
    e_prev = np.full(n, -1)
    since = np.full(n, 4)
    surv = []
    p_e1 = np.array(eng["p_e1"])
    for t in range(1, horizon + 1):
        probs = LP[t, e_prev + 1, since - 1]
        a = (rng.random(n)[:, None] > probs.cumsum(1)).sum(1)
        p = CP[t, e_prev + 1, since - 1, a]
        offer_share = float((a > 0)[alive].mean())
        alive &= rng.random(n) >= p
        surv.append({"t": t, "survival": alive.mean(), "offer_share_among_active": offer_share})
        if t == 1:
            e_now = rng.choice(3, size=n, p=p_e1)
        else:
            P = transition_matrix(eng, t)
            e_now = (rng.random(n)[:, None] > P[e_prev].cumsum(1)).sum(1)
        since = np.where(a > 0, 1, np.minimum(since + 1, 4))
        e_prev = e_now
    return pd.DataFrame(surv)


def run(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    res, figd = ROOT / cfg["paths"]["results"], ROOT / cfg["paths"]["figures"]
    horizon = cfg["mdp"]["horizon"]
    panel = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "panel.parquet")
    coef = pd.read_csv(res / "cancel_model.csv", index_col="term")["coef"]
    eng = json.loads((res / "engagement_model.json").read_text())
    lp_tab = pd.read_csv(res / "logging_policy.csv", dtype={"band": str})

    # 1. by month
    h = model_rows(panel, "heldout").copy()
    h["p"] = predict(coef, h["t"], h["eng_prev"], h["since_offer"], h["action"])
    bm = h.groupby("t").agg(n=("cancel", "size"), cancels=("cancel", "sum"), observed=("cancel", "mean"),
                            predicted=("p", "mean")).reset_index()
    bm["ci_low"], bm["ci_high"] = wilson(bm["cancels"], bm["n"])
    bm["inside_ci"] = (bm["predicted"] >= bm["ci_low"]) & (bm["predicted"] <= bm["ci_high"])
    bm.to_csv(res / "validation_by_month.csv", index=False)
    f, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.fill_between(bm["t"], 100 * bm["ci_low"], 100 * bm["ci_high"], alpha=0.25, label="observed, 95% interval")
    ax.plot(bm["t"], 100 * bm["observed"], "o", ms=4, label="observed (held-out users)")
    ax.plot(bm["t"], 100 * bm["predicted"], "-", label="predicted by the fitted model")
    ax.set_yscale("log")
    ax.set_xlabel("Month of subscription (t)")
    ax.set_ylabel("Cancellation rate (%, log scale)")
    ax.set_title("Cancellation rate by month: model versus held-out users")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    f.tight_layout()
    f.savefig(figd / "validation_by_month.pdf")
    plt.close(f)

    # 2. calibration
    h["decile"] = pd.qcut(h["p"].rank(method="first"), 10, labels=False) + 1
    cal = h.groupby("decile").agg(n=("cancel", "size"), cancels=("cancel", "sum"), observed=("cancel", "mean"),
                                  predicted=("p", "mean")).reset_index()
    cal["ci_low"], cal["ci_high"] = wilson(cal["cancels"], cal["n"])
    cal.to_csv(res / "validation_calibration.csv", index=False)
    f, ax = plt.subplots(figsize=(4.5, 4.2))
    mx = 100 * max(cal["observed"].max(), cal["predicted"].max()) * 1.1
    ax.plot([0, mx], [0, mx], "k--", lw=1, label="perfect calibration")
    ax.errorbar(100 * cal["predicted"], 100 * cal["observed"],
                yerr=[100 * (cal["observed"] - cal["ci_low"]), 100 * (cal["ci_high"] - cal["observed"])],
                fmt="o", ms=4, capsize=2, label="held-out deciles")
    ax.set_xlabel("Predicted cancellation rate (%)")
    ax.set_ylabel("Observed cancellation rate (%)")
    ax.set_title("Calibration by decile of prediction")
    ax.legend()
    ax.grid(alpha=0.3)
    f.tight_layout()
    f.savefig(figd / "validation_calibration.pdf")
    plt.close(f)

    # 3. survival
    km = kaplan_meier(panel[panel["split"] == "heldout"], horizon)
    sim = simulate_logging(coef, eng, lp_tab, cfg["validation"]["n_sim_customers"], horizon, cfg["seed"])
    surv = km.merge(sim.rename(columns={"survival": "simulated"}), on="t", how="left")
    surv["inside_ci"] = (surv["simulated"] >= surv["ci_low"]) & (surv["simulated"] <= surv["ci_high"])
    surv.to_csv(res / "validation_survival.csv", index=False)
    f, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.step(km["t"], km["survival"], where="post", label="Kaplan-Meier, held-out users")
    ax.fill_between(km["t"], km["ci_low"], km["ci_high"], step="post", alpha=0.25)
    ax.plot(sim["t"], sim["survival"], "o-", ms=3, label="simulated from fitted models")
    ax.set_xlabel("Month of subscription (t)")
    ax.set_ylabel("Share still subscribed")
    ax.set_ylim(0, 1)
    ax.set_title("Survival: simulation under KKBox's offer behaviour versus data")
    ax.legend()
    ax.grid(alpha=0.3)
    f.tight_layout()
    f.savefig(figd / "validation_survival.pdf")
    plt.close(f)

    summary = {
        "heldout_rows": int(len(h)),
        "heldout_users": int(h["msno"].nunique()),
        "heldout_observed_rate": float(h["cancel"].mean()),
        "heldout_predicted_rate": float(h["p"].mean()),
        "heldout_auc": float(roc_auc_score(h["cancel"], h["p"])),
        "heldout_brier": float(((h["p"] - h["cancel"]) ** 2).mean()),
        "months_predicted_inside_ci": int(bm["inside_ci"].sum()),
        "months_total": int(len(bm)),
        "deciles_predicted_inside_ci": int(((cal["predicted"] >= cal["ci_low"]) & (cal["predicted"] <= cal["ci_high"])).sum()),
        "survival_months_inside_ci": int(surv["inside_ci"].sum()),
        "survival_max_abs_gap": float((surv["simulated"] - surv["survival"]).abs().max()),
        "survival_t12_km": float(km.loc[km.t == 12, "survival"].iloc[0]),
        "survival_t12_sim": float(sim.loc[sim.t == 12, "survival"].iloc[0]),
        "survival_t24_km": float(km.loc[km.t == km.t.max(), "survival"].iloc[0]),
        "survival_t24_sim": float(sim.loc[sim.t == 24, "survival"].iloc[0]),
        "km_last_month": int(km.t.max()),
    }
    (res / "validation_summary.json").write_text(json.dumps(summary, indent=2))
    print(bm.round(4).to_string(), "\n")
    print(cal.round(4).to_string(), "\n")
    print(surv.round(4).to_string(), "\n")
    for k, v in summary.items():
        print(f"{k}: {v}")
    return summary


if __name__ == "__main__":
    run()

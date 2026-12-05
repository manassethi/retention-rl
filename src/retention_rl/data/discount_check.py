"""Section 4.3: what the discounts in the panel look like.

Writes results/discount_check_*.csv, results/discount_check_summary.csv and
figures/discount_by_month.pdf, and prints the numbers for the checkpoint.
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from retention_rl.data.load import ROOT, load_config


def run(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    res, fig = ROOT / cfg["paths"]["results"], ROOT / cfg["paths"]["figures"]
    fig.mkdir(parents=True, exist_ok=True)
    p = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "panel.parquet")

    shares = p["action"].value_counts().rename("user_months").to_frame()
    shares["share"] = shares["user_months"] / len(p)
    shares.to_csv(res / "discount_check_action_shares.csv")

    part = p.loc[p["action"] == "partial", "d"]
    depth = part.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).rename("partial_d").to_frame()
    depth.to_csv(res / "discount_check_partial_depth.csv")
    common = (part.round(3).value_counts().head(10).rename("user_months").to_frame())
    common.to_csv(res / "discount_check_partial_common_depths.csv")

    by_t = pd.crosstab(p["t"], p["action"])
    by_t = by_t.reindex(columns=["full", "partial", "free"], fill_value=0)
    by_t["n"] = by_t.sum(axis=1)
    for a in ["partial", "free"]:
        by_t[f"{a}_share"] = by_t[a] / by_t["n"]
    by_t.to_csv(res / "discount_check_by_month.csv")

    lp = pd.crosstab(p["t"].clip(upper=13), p["list_price"]).loc[:, lambda d: d.sum() > 0.005 * len(p)]
    lp.to_csv(res / "discount_check_list_price_by_month.csv")

    known = p["cancel"].notna()
    summary = {
        "user_months": len(p),
        "users": p["msno"].nunique(),
        "partial_months": int((p["action"] == "partial").sum()),
        "partial_months_t_ge_2": int(((p["action"] == "partial") & (p["t"] >= 2)).sum()),
        "free_months": int((p["action"] == "free").sum()),
        "free_months_t_ge_2": int(((p["action"] == "free") & (p["t"] >= 2)).sum()),
        "free_months_t_ge_2_outcome_known": int(((p["action"] == "free") & (p["t"] >= 2) & known).sum()),
        "partial_months_t_ge_2_outcome_known": int(((p["action"] == "partial") & (p["t"] >= 2) & known).sum()),
        "d_partial_median": float(part.median()),
        "cancel_rate_known_months": float(p.loc[known, "cancel"].mean()),
    }
    for a in ["full", "partial", "free"]:
        sel = known & (p["action"] == a)
        summary[f"cancel_rate_{a}"] = float(p.loc[sel, "cancel"].mean())
        summary[f"cancel_rate_{a}_t_ge_2"] = float(p.loc[sel & (p["t"] >= 2), "cancel"].mean())
    pd.Series(summary).to_csv(res / "discount_check_summary.csv", header=["value"])

    f, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.plot(by_t.index, 100 * by_t["partial_share"], marker="o", label="partial discount")
    ax.plot(by_t.index, 100 * by_t["free_share"], marker="s", label="free month")
    ax.set_xlabel("Month of subscription (t)")
    ax.set_ylabel("Share of user-months (%)")
    ax.set_title("How often each month is discounted, by month of subscription")
    ax.legend()
    ax.grid(alpha=0.3)
    f.tight_layout()
    f.savefig(fig / "discount_by_month.pdf")

    print(shares.to_string(), "\n")
    print(depth.T.to_string(), "\n")
    print("most common partial depths:\n", common.T.to_string(), "\n")
    print(by_t.head(13).to_string(), "\n")
    print("list price by month (cols = list price):\n", lp.to_string(), "\n")
    for k, v in summary.items():
        print(f"{k}: {v}")
    return summary


if __name__ == "__main__":
    run()

"""Section 5.2: engagement levels over time (not action-dependent).

- P(e_1): month-1 engagement level, fit set, months with known hours.
- P(e_t | e_{t-1}): 3x3 matrix from consecutive months of the same user with both levels known,
  pooled over t. Also estimated separately for t <= 6 and t > 6 (t = the later month). Two matrices
  are used when any entry differs by more than `split_threshold` (config).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from retention_rl.data.load import ROOT, load_config


def transition_counts(p: pd.DataFrame) -> pd.DataFrame:
    q = p[p["eng"].notna() & p["eng_prev"].notna()]
    return pd.crosstab(q["eng_prev"].astype(int), q["eng"].astype(int)).reindex(index=range(3), columns=range(3), fill_value=0)


def fit(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    thr = cfg["engagement"]["split_threshold"]
    panel = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "panel.parquet")
    f = panel[panel["split"] == "fit"]
    e1 = f.loc[(f["t"] == 1) & f["eng"].notna(), "eng"].astype(int).value_counts().reindex(range(3), fill_value=0)
    counts = {"pooled": transition_counts(f[f["t"] >= 2]),
              "early": transition_counts(f[(f["t"] >= 2) & (f["t"] <= 6)]),
              "late": transition_counts(f[f["t"] > 6])}
    probs = {k: c.div(c.sum(axis=1), axis=0) for k, c in counts.items()}
    max_diff = float((probs["early"] - probs["late"]).abs().to_numpy().max())
    use_two = max_diff > thr
    out = {
        "p_e1": (e1 / e1.sum()).tolist(),
        "n_e1": int(e1.sum()),
        "P_pooled": probs["pooled"].to_numpy().tolist(),
        "P_early": probs["early"].to_numpy().tolist(),
        "P_late": probs["late"].to_numpy().tolist(),
        "n_pooled": int(counts["pooled"].to_numpy().sum()),
        "n_early": int(counts["early"].to_numpy().sum()),
        "n_late": int(counts["late"].to_numpy().sum()),
        "max_abs_diff_early_late": max_diff,
        "use_two_matrices": bool(use_two),
        "split_month": 6,
    }
    res = ROOT / cfg["paths"]["results"]
    (res / "engagement_model.json").write_text(json.dumps(out, indent=2))
    rows = []
    for k, pr in probs.items():
        for i in range(3):
            rows.append({"matrix": k, "from_level": i, **{f"to_{j}": pr.iloc[i, j] for j in range(3)},
                         "n_from": int(counts[k].iloc[i].sum())})
    pd.DataFrame(rows).to_csv(res / "engagement_transitions.csv", index=False)
    print("P(e1) =", np.round(out["p_e1"], 4), "n =", out["n_e1"])
    for k, pr in probs.items():
        print(k, f"(n = {int(counts[k].to_numpy().sum()):,})\n", pr.round(4).to_string())
    print(f"max |early - late| = {max_diff:.4f}; use two matrices: {use_two}")
    return out


def transition_matrix(model: dict, t_next: int) -> np.ndarray:
    """Matrix for moving into month t_next (>= 2)."""
    if model["use_two_matrices"]:
        return np.array(model["P_early"] if t_next <= model["split_month"] else model["P_late"])
    return np.array(model["P_pooled"])


if __name__ == "__main__":
    fit()

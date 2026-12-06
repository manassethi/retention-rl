"""Section 5.1: logistic regression for the chance of cancelling at the end of month t.

Design (one column per term; reference levels in brackets):
- tenure band of t: 2, 3, 4-6, 7-12, 13-24  [1]. Month 1 is its own band, which also stands in
  for the "month-1 level" of eng_prev, since eng_prev is undefined at t = 1.
- eng_prev for t >= 2: low, high  [medium]
- since_offer: 1, 2, 3  [4+/never]
- action at t = 1: partial_t1, free_t1  [full]
- action at t >= 2: partial, free  [full]   (proposal risk 2: offer effects use t >= 2 only)
- free x eng_prev for t >= 2: free_x_low, free_x_high. The partial x eng_prev terms are left out
  because those cells have only 2 to 3 cancellations each (see DECISIONS.md).

`design()` builds the same columns for the fitting data and for any grid of MDP states, so the
MDP uses exactly the fitted model.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

from retention_rl.data.load import ROOT, load_config

BANDS = [(1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 6, "4-6"), (7, 12, "7-12"), (13, 24, "13-24")]
COLUMNS = ["const", "band_2", "band_3", "band_4-6", "band_7-12", "band_13-24",
           "eng_low", "eng_high", "since_1", "since_2", "since_3",
           "partial_t1", "free_t1", "partial", "free", "free_x_low", "free_x_high"]


def band_of(t) -> np.ndarray:
    t = np.asarray(t)
    out = np.empty(t.shape, dtype=object)
    for lo, hi, lab in BANDS:
        out[(t >= lo) & (t <= hi)] = lab
    return out


def design(t, eng_prev, since_offer, action) -> pd.DataFrame:
    """t: month (1..24); eng_prev: 0/1/2 (ignored at t = 1); since_offer: 1..4;
    action: 'full' / 'partial' / 'free'."""
    t = np.asarray(t)
    e = np.asarray(eng_prev, dtype=float)
    k = np.asarray(since_offer)
    a = np.asarray(action)
    later = t >= 2
    band = band_of(t)
    X = {"const": np.ones(len(t))}
    for _, _, lab in BANDS[1:]:
        X[f"band_{lab}"] = (band == lab).astype(float)
    X["eng_low"] = (later & (e == 0)).astype(float)
    X["eng_high"] = (later & (e == 2)).astype(float)
    for j in (1, 2, 3):
        X[f"since_{j}"] = (k == j).astype(float)
    X["partial_t1"] = (~later & (a == "partial")).astype(float)
    X["free_t1"] = (~later & (a == "free")).astype(float)
    X["partial"] = (later & (a == "partial")).astype(float)
    X["free"] = (later & (a == "free")).astype(float)
    X["free_x_low"] = X["free"] * X["eng_low"]
    X["free_x_high"] = X["free"] * X["eng_high"]
    return pd.DataFrame(X)[COLUMNS]


def predict(coef: pd.Series | dict, t, eng_prev, since_offer, action) -> np.ndarray:
    b = pd.Series(coef)[COLUMNS].to_numpy()
    z = design(t, eng_prev, since_offer, action).to_numpy() @ b
    return 1.0 / (1.0 + np.exp(-z))


def model_rows(panel: pd.DataFrame, split: str) -> pd.DataFrame:
    """Rows with a known outcome; t >= 2 rows need a known eng_prev."""
    r = panel[(panel["split"] == split) & panel["cancel"].notna()]
    return r[(r["t"] == 1) | r["eng_prev"].notna()]


def fit(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    panel = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "panel.parquet")
    r = model_rows(panel, "fit")
    X = design(r["t"], r["eng_prev"], r["since_offer"], r["action"])
    res = sm.Logit(r["cancel"].to_numpy(), X).fit(disp=False, maxiter=200)
    tab = pd.DataFrame({"coef": res.params, "se": res.bse, "z": res.tvalues, "p_value": res.pvalues,
                        "ci_low": res.conf_int()[0], "ci_high": res.conf_int()[1],
                        "rows_with_term": X.sum(axis=0).astype(int)})
    tab.index.name = "term"
    out = ROOT / cfg["paths"]["results"]
    tab.to_csv(out / "cancel_model.csv")
    meta = {"rows": int(len(r)), "users": int(r["msno"].nunique()), "cancels": int(r["cancel"].sum()),
            "dropped_t_ge_2_no_eng_prev": int(((panel["split"] == "fit") & panel["cancel"].notna()
                                               & (panel["t"] >= 2) & panel["eng_prev"].isna()).sum()),
            "log_likelihood": float(res.llf), "pseudo_r2": float(res.prsquared), "converged": bool(res.mle_retvals["converged"])}
    (out / "cancel_model_meta.json").write_text(json.dumps(meta, indent=2))
    print(tab.round(4).to_string())
    print(meta)
    return tab


if __name__ == "__main__":
    fit()

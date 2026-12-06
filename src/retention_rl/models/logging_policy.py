"""Section 5.3: KKBox's own offer behaviour, P(action | state), estimated from the fit set.

State for this table: (tenure band, eng_prev, since_offer), with eng_prev = -1 at t = 1.
Exact month t is too sparse for a table of rare actions, so tenure bands are used. Cells with fewer
than `min_cell` months fall back to the tenure band's overall action shares.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from retention_rl.data.load import ROOT, load_config
from retention_rl.models.cancellation import BANDS, band_of

ACTIONS = ["full", "partial", "free"]


def fit(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    min_cell = cfg["logging_policy"]["min_cell"]
    p = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "panel.parquet")
    f = p[p["split"] == "fit"].copy()
    f = f[(f["t"] == 1) | f["eng_prev"].notna()]
    f["band"] = band_of(f["t"])
    f["e"] = np.where(f["t"] == 1, -1, f["eng_prev"]).astype(int)
    band_shares = pd.crosstab(f["band"], f["action"], normalize="index").reindex(columns=ACTIONS, fill_value=0)
    rows = []
    for (b, e, k), g in f.groupby(["band", "e", "since_offer"]):
        n = len(g)
        if n >= min_cell:
            sh = g["action"].value_counts(normalize=True).reindex(ACTIONS, fill_value=0)
            src = "cell"
        else:
            sh = band_shares.loc[b]
            src = "band"
        rows.append({"band": b, "eng_prev": e, "since_offer": int(k), "n": n, "source": src,
                     **{f"p_{a}": float(sh[a]) for a in ACTIONS}})
    tab = pd.DataFrame(rows)
    tab.to_csv(ROOT / cfg["paths"]["results"] / "logging_policy.csv", index=False)
    print(tab.round(4).to_string())
    return tab


def lookup(tab: pd.DataFrame, t: int, eng_prev: int, since_offer: int) -> np.ndarray:
    """Action probabilities for one state; states never seen in the data get the band shares
    of the nearest row in the same band (or always-full if the band is missing)."""
    b = band_of([t])[0]
    e = -1 if t == 1 else int(eng_prev)
    m = tab[(tab.band == b) & (tab.eng_prev == e) & (tab.since_offer == since_offer)]
    if len(m) == 0:
        m = tab[tab.band == b]
        if len(m) == 0:
            return np.array([1.0, 0.0, 0.0])
        w = m["n"].to_numpy(float)
        return (m[[f"p_{a}" for a in ACTIONS]].to_numpy() * w[:, None]).sum(0) / w.sum()
    return m[[f"p_{a}" for a in ACTIONS]].to_numpy()[0]


if __name__ == "__main__":
    fit()

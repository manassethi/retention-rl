"""Section 4.2: the monthly panel, one row per user-month.

Rules (each one is logged in DECISIONS.md):
- Month t is the user's t-th priced payment (is_cancel 0, list price > 0), in date order. Payments
  on the same day are merged into one month (the row with the latest expiry is kept).
- Cancel rows (is_cancel 1) dated on or after month t's payment and before month t+1's payment can
  move month t's expiry earlier: effective expiry = min(expiry, cancel row's expiry). This is the
  rule in KKBox's labelling script.
- Renewal: month t+1's payment comes less than `grace` (30) days after month t's effective expiry.
  Otherwise cancel_t = 1 and the user's panel stops there (later returns are not used).
- Censoring: no later payment and effective expiry + (grace - 1) days is after the user's last
  observed date, so the renewal window is not fully seen. cancel_t is missing (NaN).
- Action from the month's payment: d = 1 - paid / list, clipped to [0, 1];
  free if paid == 0, partial if d >= threshold, else full.
- since_offer before month t's action: months since the last earlier month whose action was not
  full, capped at 4 (4 also means never).
- Engagement window for month t: from max(payment date, previous month's raw expiry) up to (not
  including) month t's raw expiry. Hours = sum of clipped daily total_secs / 3600. Missing when the
  window ends after the user's last log date.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from retention_rl.data.load import ROOT, load_config

ACTIONS = ["full", "partial", "free"]


def _to_date(x) -> pd.Series:
    return pd.to_datetime(x.astype("int64").astype(str), format="%Y%m%d", errors="coerce")


def build_user_months(txn: pd.DataFrame, end_date: pd.Series, grace: int = 30,
                      partial_threshold: float = 0.05, max_month: int = 24) -> tuple[pd.DataFrame, dict]:
    """txn: transaction rows for many users (raw columns). end_date: last observed date per msno
    (Timestamp). Returns the month table (without engagement) and counts of edge cases."""
    stats = {"same_day_payments_merged": 0, "users_returning_after_churn": 0,
             "payments_bad_expiry": 0, "cancels_before_first_payment": 0}
    t = txn.copy()
    t["td"] = _to_date(t["transaction_date"])
    t["ed"] = _to_date(t["membership_expire_date"])
    pay = t[(t.is_cancel == 0) & (t.plan_list_price > 0)]
    can = t[t.is_cancel == 1]
    pay = pay.sort_values(["msno", "td", "ed"])
    n0 = len(pay)
    pay = pay.groupby(["msno", "td"], as_index=False).last()
    stats["same_day_payments_merged"] = n0 - len(pay)
    can_by_user = {m: g[["td", "ed"]].to_numpy() for m, g in can.groupby("msno")}

    out = []
    for msno, g in pay.groupby("msno", sort=False):
        td = g["td"].to_numpy()
        ed = g["ed"].to_numpy()
        paid = g["actual_amount_paid"].to_numpy(float)
        lst = g["plan_list_price"].to_numpy(float)
        c = can_by_user.get(msno)
        if c is not None:
            stats["cancels_before_first_payment"] += int((c[:, 0] < td[0]).sum())
        end = end_date.get(msno)
        last_offer = None
        prev_raw_exp = None
        for k in range(len(td)):
            raw_exp = ed[k]
            bad = pd.isna(raw_exp) or raw_exp < td[k] or (raw_exp - td[k]) > np.timedelta64(400, "D")
            if bad:
                stats["payments_bad_expiry"] += 1
                raw_exp = td[k] + np.timedelta64(30, "D")
            eff_exp = raw_exp
            if c is not None:
                nxt = td[k + 1] if k + 1 < len(td) else np.datetime64("2100-01-01")
                m = (c[:, 0] >= td[k]) & (c[:, 0] < nxt)
                if m.any():
                    ce = c[m, 1]
                    ce = ce[~pd.isna(ce)]
                    if len(ce):
                        eff_exp = min(eff_exp, ce.min())
            if k + 1 < len(td):
                gap = (td[k + 1] - eff_exp) / np.timedelta64(1, "D")
                cancel = 0.0 if gap < grace else 1.0
            else:
                known = eff_exp + np.timedelta64(grace - 1, "D") <= np.datetime64(end)
                cancel = 1.0 if known else np.nan
            d = float(np.clip(1 - paid[k] / lst[k], 0, 1))
            action = "free" if paid[k] == 0 else ("partial" if d >= partial_threshold else "full")
            since = 4 if last_offer is None else min(k - last_offer, 4)
            start = td[k] if prev_raw_exp is None else max(td[k], prev_raw_exp)
            out.append((msno, k + 1, td[k], raw_exp, eff_exp, start, max(raw_exp, start + np.timedelta64(1, "D")),
                        cancel, d, action, since, paid[k], lst[k], bool(bad)))
            if action != "full":
                last_offer = k
            prev_raw_exp = raw_exp
            if cancel == 1.0:
                if k + 1 < len(td):
                    stats["users_returning_after_churn"] += 1
                break
            if k + 1 >= max_month:
                break
    cols = ["msno", "t", "pay_date", "expire", "eff_expire", "win_start", "win_end", "cancel", "d",
            "action", "since_offer", "paid", "list_price", "bad_expiry"]
    return pd.DataFrame(out, columns=cols), stats


def add_engagement(months: pd.DataFrame, logs: pd.DataFrame, log_end: pd.Series,
                   clip: tuple[float, float] = (0, 86400)) -> tuple[pd.DataFrame, dict]:
    """Sum clipped daily total_secs over each month's window. logs has msno, date (YYYYMMDD int),
    total_secs. A month whose window ends after the user's last log date gets NaN hours."""
    lg = logs[["msno", "date", "total_secs"]].copy()
    raw = lg["total_secs"].to_numpy()
    clipped = np.clip(raw, *clip)
    stats = {"log_days": len(lg), "log_days_clipped_low": int((raw < clip[0]).sum()),
             "log_days_clipped_high": int((raw > clip[1]).sum())}
    lg["secs"] = clipped
    lg["day"] = _to_date(lg["date"])
    lg = lg.groupby(["msno", "day"], as_index=False)["secs"].sum()  # a user-day can appear twice
    # windows of one user do not overlap, so each log day belongs to the latest window that
    # started on or before it, if the day is also before that window's end
    w = months[["msno", "t", "win_start", "win_end"]].sort_values("win_start")
    m = pd.merge_asof(lg.dropna(subset=["day"]).sort_values("day"), w, left_on="day", right_on="win_start", by="msno")
    inwin = m["t"].notna() & (m["day"] < m["win_end"])
    hours = m[inwin].groupby(["msno", "t"])["secs"].sum() / 3600.0
    hours.index = hours.index.set_levels(hours.index.levels[1].astype(int), level=1)
    out = months.merge(hours.rename("hours").reset_index(), on=["msno", "t"], how="left")
    out["hours"] = out["hours"].fillna(0.0)
    last_log_day = out["msno"].map(log_end)
    missing = (out["win_end"] - pd.Timedelta(days=1)) > last_log_day
    out.loc[missing, "hours"] = np.nan
    stats["months_engagement_missing"] = int(missing.sum())
    return out, stats


def add_levels(panel: pd.DataFrame, fit_mask: pd.Series) -> tuple[pd.DataFrame, list[float]]:
    """Engagement level 0/1/2 = low/medium/high from terciles of monthly hours on the fit set's
    months with known hours. eng_prev = level of month t-1 (NaN at t = 1 or when unknown)."""
    h = panel.loc[fit_mask & panel["hours"].notna(), "hours"]
    cuts = [float(h.quantile(1 / 3)), float(h.quantile(2 / 3))]
    lvl = np.where(panel["hours"].isna(), np.nan, np.digitize(panel["hours"], cuts, right=True))
    panel = panel.assign(eng=lvl).sort_values(["msno", "t"])
    panel["eng_prev"] = panel.groupby("msno")["eng"].shift(1)
    return panel, cuts


def build(cfg: dict | None = None) -> None:
    cfg = cfg or load_config()
    pc = cfg["panel"]
    proc = ROOT / cfg["paths"]["processed"]
    users = pd.read_parquet(proc / "sample_users.parquet")
    txn = pd.read_parquet(proc / "transactions_sample.parquet")
    logs = pd.read_parquet(proc / "user_logs_sample.parquet", columns=["msno", "date", "total_secs"])
    end = pd.Series(np.where(users["in_v2"], pd.Timestamp("2017-03-31"), pd.Timestamp("2017-02-28")),
                    index=users["msno"])
    months, s1 = build_user_months(txn, end, pc["renewal_grace_days"], pc["partial_threshold"], pc["max_month"])
    months, s2 = add_engagement(months, logs, end, tuple(pc["daily_secs_clip"]))
    months = months.merge(users[["msno", "split"]], on="msno")
    panel, cuts = add_levels(months, months["split"] == "fit")
    panel.to_parquet(proc / "panel.parquet", index=False)
    stats = {**s1, **s2, "tercile_cut_hours_low_med": cuts[0], "tercile_cut_hours_med_high": cuts[1],
             "users": panel["msno"].nunique(), "user_months": len(panel),
             "months_cancel_known": int(panel["cancel"].notna().sum()),
             "months_censored": int(panel["cancel"].isna().sum())}
    pd.Series(stats).to_csv(ROOT / cfg["paths"]["results"] / "panel_stats.csv", header=["value"])
    for k, v in stats.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    {"build": build}[sys.argv[1]]()

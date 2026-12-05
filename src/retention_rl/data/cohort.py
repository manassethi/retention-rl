"""Section 4.1: combine the transaction files, pick the cohort of new 30-day subscribers,
sample users, split them into fit and held-out sets, and pull their listening logs.

Usage:
    python -m retention_rl.data.cohort union     # data/processed/transactions_all.parquet
    python -m retention_rl.data.cohort cohort    # cohort counts, sample, split, sample transactions
    python -m retention_rl.data.cohort logs      # sampled users' daily logs
"""
from __future__ import annotations

import sys

import duckdb
import numpy as np
import pandas as pd

from retention_rl.data.load import ROOT, load_config

KEYS = ["msno", "transaction_date", "payment_plan_days", "plan_list_price", "actual_amount_paid", "is_cancel"]


def _paths(cfg: dict) -> dict:
    raw, proc = ROOT / cfg["paths"]["raw"], ROOT / cfg["paths"]["processed"]
    proc.mkdir(parents=True, exist_ok=True)
    (ROOT / cfg["paths"]["results"]).mkdir(parents=True, exist_ok=True)
    return {
        "t1": (raw / "transactions.csv").as_posix(),
        "t2": (raw / "transactions_v2.csv").as_posix(),
        "l1": (raw / "user_logs.csv").as_posix(),
        "l2": (raw / "user_logs_v2.csv").as_posix(),
        "members": (raw / "members_v3.csv").as_posix(),
        "all": (proc / "transactions_all.parquet").as_posix(),
        "users": (proc / "sample_users.parquet").as_posix(),
        "txn": (proc / "transactions_sample.parquet").as_posix(),
        "logs": (proc / "user_logs_sample.parquet").as_posix(),
        "counts": (ROOT / cfg["paths"]["results"] / "cohort_counts.csv").as_posix(),
    }


def build_union(cfg: dict | None = None) -> dict:
    """Step 1. Union both files. Exact duplicates are removed within each file. A row in
    transactions.csv is also dropped when transactions_v2.csv has a row with the same user, date,
    plan length, list price, amount paid and cancel flag (the refreshed file wins)."""
    cfg = cfg or load_config()
    p = _paths(cfg)
    con = duckdb.connect()
    con.execute(f"CREATE TABLE v1 AS SELECT DISTINCT * FROM read_csv_auto('{p['t1']}')")
    con.execute(f"CREATE TABLE v2 AS SELECT DISTINCT * FROM read_csv_auto('{p['t2']}')")
    on = " AND ".join(f"v1.{k} = v2.{k}" for k in KEYS)
    out = {
        "rows_v1": con.execute("SELECT COUNT(*) FROM read_csv_auto(?)", [p["t1"]]).fetchone()[0],
        "rows_v1_distinct": con.execute("SELECT COUNT(*) FROM v1").fetchone()[0],
        "rows_v2_distinct": con.execute("SELECT COUNT(*) FROM v2").fetchone()[0],
        "rows_v1_replaced_by_v2": con.execute(f"SELECT COUNT(*) FROM v1 WHERE EXISTS (SELECT 1 FROM v2 WHERE {on})").fetchone()[0],
    }
    con.execute(
        f"""COPY (
            SELECT *, 1 AS source FROM v1 WHERE NOT EXISTS (SELECT 1 FROM v2 WHERE {on})
            UNION ALL SELECT *, 2 AS source FROM v2
        ) TO '{p['all']}' (FORMAT parquet)"""
    )
    out["rows_union"] = con.execute(f"SELECT COUNT(*) FROM '{p['all']}'").fetchone()[0]
    print(out)
    return out


def cohort(cfg: dict | None = None) -> pd.DataFrame:
    """Steps 2 to 6. Row types:
    payment   = is_cancel 0 and list price > 0 (a priced subscription month)
    unpriced  = is_cancel 0, list price <= 0, paid > 0 (a payment with no plan information)
    trial     = is_cancel 0, list price <= 0, paid 0 (dropped, no effect on months)
    cancel    = is_cancel 1 (kept whatever the price, because it can move the expiry date)
    """
    cfg = cfg or load_config()
    c = cfg["cohort"]
    p = _paths(cfg)
    con = duckdb.connect()
    con.execute(f"CREATE VIEW t AS SELECT * FROM '{p['all']}'")
    first_date = con.execute("SELECT MIN(transaction_date) FROM t").fetchone()[0]
    cutoff = int((pd.Timestamp(str(first_date)) + pd.Timedelta(days=c["new_user_buffer_days"])).strftime("%Y%m%d"))
    con.execute(
        f"""CREATE TABLE u AS
        SELECT msno,
               MIN(transaction_date) AS first_txn,
               SUM((is_cancel = 0 AND plan_list_price > 0)::INT) AS n_pay,
               SUM((is_cancel = 0 AND plan_list_price > 0 AND payment_plan_days <> {c['plan_days']})::INT) AS n_pay_other_len,
               SUM((is_cancel = 0 AND plan_list_price > 0 AND payment_plan_days = 31)::INT) AS n_pay_31,
               SUM((is_cancel = 0 AND plan_list_price > 0 AND payment_plan_days NOT IN ({c['plan_days']}, 31))::INT) AS n_pay_not_30_31,
               SUM((is_cancel = 0 AND plan_list_price <= 0 AND actual_amount_paid > 0)::INT) AS n_unpriced,
               MAX(source) = 2 AS in_v2
        FROM t GROUP BY msno"""
    )
    con.execute(f"CREATE TABLE m AS SELECT msno, registration_init_time FROM read_csv_auto('{p['members']}')")
    con.execute(
        f"""CREATE TABLE u2 AS SELECT u.*, m.registration_init_time,
              datediff('day', strptime(m.registration_init_time::VARCHAR, '%Y%m%d'),
                              strptime(u.first_txn::VARCHAR, '%Y%m%d')) AS reg_to_first_days
            FROM u LEFT JOIN m USING (msno)"""
    )
    rows = []

    def add(step, where):
        n = con.execute(f"SELECT COUNT(*) FROM u2 WHERE {where}").fetchone()[0]
        rows.append({"step": step, "users": n})
        print(f"{n:>10,}  {step}")

    new = f"first_txn >= {cutoff}"
    win = c["registration_window_days"]
    reg = f"reg_to_first_days BETWEEN 0 AND {win}"
    ok_pay = "n_pay > 0 AND n_unpriced = 0"
    only30 = "n_pay_other_len = 0"
    add("all users in combined transactions", "TRUE")
    add(f"A. first transaction on or after {cutoff} (new subscriber by date)", new)
    add(f"B. A and registered 0 to {win} days before first transaction", f"{new} AND {reg}")
    add("   B: registration date missing", f"{new} AND registration_init_time IS NULL")
    add("   B: registered after first transaction", f"{new} AND reg_to_first_days < 0")
    for lab, base in [("A", new), ("B", f"{new} AND {reg}")]:
        add(f"{lab}: has at least one priced payment", f"{base} AND n_pay > 0")
        add(f"{lab}: ... and no unpriced payments", f"{base} AND {ok_pay}")
        add(f"{lab}: ... removed by 30-day filter (any other plan length)", f"{base} AND {ok_pay} AND n_pay_other_len > 0")
        add(f"{lab}: ...... of which only because of 31-day plans", f"{base} AND {ok_pay} AND n_pay_31 > 0 AND n_pay_not_30_31 = 0")
        add(f"{lab}: ... eligible (all priced payments are 30-day)", f"{base} AND {ok_pay} AND {only30}")
    counts = pd.DataFrame(rows)
    counts.to_csv(p["counts"], index=False)

    base = f"{new} AND {reg}" if c["require_registration"] else new
    eligible = con.execute(f"SELECT msno, in_v2 FROM u2 WHERE {base} AND {ok_pay} AND {only30} ORDER BY msno").fetchdf()
    rng = np.random.default_rng(cfg["seed"])
    n = min(c["n_users"], len(eligible))
    users = eligible.iloc[np.sort(rng.choice(len(eligible), size=n, replace=False))].reset_index(drop=True)
    is_fit = np.zeros(n, dtype=bool)
    is_fit[rng.choice(n, size=int(round(c["fit_share"] * n)), replace=False)] = True
    users["split"] = np.where(is_fit, "fit", "heldout")
    users.to_parquet(p["users"], index=False)
    con.register("sample_users", users)
    con.execute(f"COPY (SELECT t.* FROM t SEMI JOIN sample_users s ON t.msno = s.msno) TO '{p['txn']}' (FORMAT parquet)")
    print(f"sampled {n:,} of {len(eligible):,} eligible users; fit {is_fit.sum():,}, held-out {n - is_fit.sum():,}")
    return counts


def pull_logs(cfg: dict | None = None) -> None:
    """Step 7. Semi-join both log files on the sampled users."""
    cfg = cfg or load_config()
    p = _paths(cfg)
    con = duckdb.connect()
    con.execute("SET preserve_insertion_order = false")
    con.execute(f"CREATE TABLE s AS SELECT msno FROM '{p['users']}'")
    con.execute(
        f"""COPY (
            SELECT l.*, 1 AS source FROM read_csv_auto('{p['l1']}') l SEMI JOIN s USING (msno)
            UNION ALL
            SELECT l.*, 2 AS source FROM read_csv_auto('{p['l2']}') l SEMI JOIN s USING (msno)
        ) TO '{p['logs']}' (FORMAT parquet)"""
    )
    n, users = con.execute(f"SELECT COUNT(*), COUNT(DISTINCT msno) FROM '{p['logs']}'").fetchone()
    print(f"log rows {n:,} for {users:,} users")


if __name__ == "__main__":
    {"union": build_union, "cohort": cohort, "logs": pull_logs}[sys.argv[1]]()

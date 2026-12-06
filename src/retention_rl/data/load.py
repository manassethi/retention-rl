"""Extract the raw KKBox archives and inspect every CSV before any pipeline code relies on it.

Usage:
    python -m retention_rl.data.load extract   # unpack data/raw/*.7z (and the Kaggle zip if present)
    python -m retention_rl.data.load inspect   # print headers, dtypes, row counts, date ranges
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import duckdb
import yaml

ROOT = Path(__file__).resolve().parents[3]
DATE_COLS = {"transaction_date", "membership_expire_date", "date", "registration_init_time"}


# Quick checks for known problems, keyed by file stem without the _v2/_v3 suffix.
ODDITY_CHECKS = {
    "transactions": {
        "list_price_le_0": "SUM(CASE WHEN plan_list_price <= 0 THEN 1 ELSE 0 END)",
        "paid_gt_list": "SUM(CASE WHEN actual_amount_paid > plan_list_price THEN 1 ELSE 0 END)",
        "paid_eq_0": "SUM(CASE WHEN actual_amount_paid = 0 THEN 1 ELSE 0 END)",
        "plan_days_30_share": "AVG(CASE WHEN payment_plan_days = 30 THEN 1.0 ELSE 0 END)",
        "is_cancel_share": "AVG(is_cancel::DOUBLE)",
        "is_auto_renew_share": "AVG(is_auto_renew::DOUBLE)",
        "expire_before_txn": "SUM(CASE WHEN membership_expire_date < transaction_date THEN 1 ELSE 0 END)",
    },
    "user_logs": {
        "total_secs_lt_0": "SUM(CASE WHEN total_secs < 0 THEN 1 ELSE 0 END)",
        "total_secs_gt_86400": "SUM(CASE WHEN total_secs > 86400 THEN 1 ELSE 0 END)",
        "total_secs_quantiles": "quantile_cont(total_secs, [0.01, 0.5, 0.99])",
    },
    "members": {
        "bd_outside_10_80": "SUM(CASE WHEN bd < 10 OR bd > 80 THEN 1 ELSE 0 END)",
    },
    "train": {
        "churn_share": "AVG(is_churn::DOUBLE)",
    },
}


def _cols_in(expr: str) -> list[str]:
    known = ["plan_list_price", "actual_amount_paid", "payment_plan_days", "is_cancel", "is_auto_renew",
             "membership_expire_date", "transaction_date", "total_secs", "bd", "is_churn"]
    return [c for c in known if c in expr]


def load_config(path: Path | None = None) -> dict:
    with open(path or ROOT / "configs" / "default.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def raw_dir() -> Path:
    return ROOT / load_config()["paths"]["raw"]


def extract() -> None:
    raw = raw_dir()
    for z in raw.glob("*.zip"):
        print(f"unzipping {z.name}")
        with zipfile.ZipFile(z) as zf:
            zf.extractall(raw)
    seven = shutil.which("7z") or (r"C:\Program Files\7-Zip\7z.exe" if Path(r"C:\Program Files\7-Zip\7z.exe").exists() else None)
    for a in sorted(raw.rglob("*.7z")):
        print(f"extracting {a.name}")
        if seven:
            subprocess.run([seven, "x", "-y", f"-o{raw}", str(a)], check=True)
        else:
            import py7zr

            with py7zr.SevenZipFile(a, "r") as zf:
                zf.extractall(raw)
    # some archives unpack into a subfolder; flatten CSVs into data/raw
    for csv in raw.rglob("*.csv"):
        if csv.parent != raw:
            target = raw / csv.name
            if not target.exists():
                csv.rename(target)


def inspect() -> dict:
    raw = raw_dir()
    con = duckdb.connect()
    report = {}
    for csv in sorted(raw.glob("*.csv")):
        rel = f"read_csv_auto('{csv.as_posix()}', sample_size=200000)"
        schema = con.execute(f"DESCRIBE SELECT * FROM {rel}").fetchall()
        cols = {name: typ for name, typ, *_ in schema}
        # one pass over the file: every aggregate in a single SELECT
        exprs = {"rows": "COUNT(*)"}
        if "msno" in cols:
            exprs["distinct_msno"] = "approx_count_distinct(msno)" if csv.stat().st_size > 5e9 else "COUNT(DISTINCT msno)"
        for c in cols:
            if c in DATE_COLS:
                exprs[f"min_{c}"] = f"MIN({c})"
                exprs[f"max_{c}"] = f"MAX({c})"
                exprs[f"nulls_{c}"] = f"COUNT(*) - COUNT({c})"
        for label, expr in ODDITY_CHECKS.get(re.sub(r"_v\d+$", "", csv.stem), {}).items():
            if all(c in cols for c in _cols_in(expr)):
                exprs[label] = expr
        select = ", ".join(f"{e} AS \"{k}\"" for k, e in exprs.items())
        vals = con.execute(f"SELECT {select} FROM {rel}").fetchone()
        info = {"size_gb": round(csv.stat().st_size / 1e9, 3), "columns": cols}
        info.update(dict(zip(exprs.keys(), vals)))
        report[csv.name] = info
        # sample rows are printed for a quick look but not saved: the results file is public and
        # the competition data may not be redistributed
        head = con.execute(f"SELECT * FROM {rel} LIMIT 3").fetchdf().to_dict(orient="records")
        print(json.dumps({csv.name: {**info, "head": head}}, indent=2, default=str))
    out = ROOT / "results" / "raw_inspection.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


if __name__ == "__main__":
    {"extract": extract, "inspect": inspect}[sys.argv[1]]()

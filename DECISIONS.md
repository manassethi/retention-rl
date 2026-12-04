# Decisions

Each entry: what was chosen, why, and how many rows or users it affected.

## Phase 0: setup

- **Repo location.** `C:\Users\sethi\code\retention-rl`, outside OneDrive, so the roughly 40 GB
  of raw data is never synced.
- **Python.** 3.11.15, installed with `uv`, in `.venv`. The system Python is 3.14.
  The Python install itself lives in `C:\Users\sethi\.uv-python` (set with `UV_PYTHON_INSTALL_DIR`).
  The first attempt used uv's default folder under `AppData\Roaming`, but a sandboxed desktop app on this machine
  redirects writes there into its own private folder, so the venv did not work from a normal
  terminal. Installing outside `AppData` fixed it.
- **Kaggle CLI.** 2.2.5 inside the venv (plus `six`, which it needs but does not declare).
- **Extracting .7z files.** 7-Zip is not installed, so `py7zr` (inside the venv) is the fallback.
  The `_v2` files unpack into a `data/churn_comp_refresh/` subfolder; `load.py extract` moves the
  CSVs up into `data/raw/`. The two sample submission files and `WSDMChurnLabeller.scala` were moved
  to `data/raw/data/` so that `inspect` only reads the files we use.
- **Kaggle account.** The download uses the `mansisethi04` account (signed in with
  `kaggle auth login`), which joined the competition on 2026-12-04.

## Noted for Phase 1 (not yet applied)

- **Renewal rule.** KKBox's labelling script counts a renewal only if the gap after expiry is
  under 30 days (`gap < 30`). The spec says "no later than 30 days" (30 or fewer). The proposal says
  to follow KKBox's own definition, so Phase 1 will use `gap < 30`.
- **Near-duplicate transactions.** 6,348 early rows in `transactions_v2` agree with a
  `transactions` row on user, date, plan length, list price, amount paid and cancel flag, but differ
  in another column. Exact-duplicate removal keeps both, so Phase 1 needs a rule for these.

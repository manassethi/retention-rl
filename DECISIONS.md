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

## Phase 1: cohort and panel

Code: `data/cohort.py`, `data/panel.py`, `data/discount_check.py`. Counts are in
`results/cohort_counts.csv`, `results/panel_stats.csv` and `results/discount_check_*.csv`.

### Combining the transaction files
- Exact duplicates removed within each file: 3,339 rows in `transactions.csv`, 0 in `_v2`.
- Near-duplicates across files: a `transactions.csv` row is dropped when `_v2` has a row with the
  same user, date, plan length, list price, amount paid and cancel flag. The refreshed file wins.
  5,962 rows dropped. Result: 22,969,454 rows.

### Row types and the zero-price rule (spec step 2)
- A **payment** is a row with `is_cancel = 0` and list price above 0. Each payment is one month.
- **Unpriced payments** (`is_cancel = 0`, list price 0 or less, paid above 0): 845,876 rows in the
  full table, almost all with plan length 0 days and about 30 days between payment and expiry. They
  look like ordinary monthly payments with the plan details missing. Simply dropping them would
  leave holes that look like cancellations, so **users with any unpriced payment are excluded**.
  This removed 18,640 users from the chosen cohort (B below).
- **Free trials** (list price 0 or less, paid 0, mostly 7-day plans): dropped; they are not months.
- **Cancel rows** are kept whatever their price, because they can move the expiry date.

### New subscribers (spec step 3)
- First transaction of any kind on or after 2015-03-02 (60 days after 2015-01-01): 1,824,190 users (A).
- A and `registration_init_time` 0 to 60 days before the first transaction: 652,336 users (B).
  378,705 users in A have no registration date (not in `members_v3`) and 57 registered after their
  first transaction.
- **Chosen: B** (`cohort.require_registration: true`). It still leaves far more users than the
  sample needs, and the registration date makes it much more likely that the first transaction in
  the table is really the start of the subscription.

### 30-day plans only (spec step 4)
- In B, 601,816 users have at least one priced payment; 583,176 have no unpriced payment; the 30-day
  filter then removes 83,002 users (only 1,979 of them because of 31-day plans, so the spec's rule
  is kept as is). **500,174 eligible users.** (For A the same steps give 1,069,029.)

### Sample and split (spec steps 5 and 6)
- 60,000 users drawn without replacement with seed 512; 48,000 fit, 12,000 held-out (by user).
- Logs: 7,338,260 daily rows for 59,491 of the 60,000 users (the rest have no listening days).

### Last observed date per user
- `transactions_v2` covers March 2017 for only about 93% of users who were due to renew then.
  So a user's data end on **2017-03-31 if they have any `_v2` transaction, else 2017-02-28**.
  The same date is used as the end of their log coverage. In the sample: 42,135 users end on
  2017-03-31 and 17,865 on 2017-02-28.

### Months, renewal and censoring (Section 4.2)
- **Renewal rule:** the next payment comes less than 30 days after the month's effective expiry
  (`gap < 30`). This is KKBox's rule from `WSDMChurnLabeller.scala`; the spec's wording ("no later
  than 30 days") would allow 30. The proposal says to follow KKBox's definition, and it wins.
- **Cancel rows:** a cancel row dated on or after month t's payment and before month t+1's payment
  sets month t's effective expiry to the earlier of the two expiry dates (KKBox's rule). A cancel row
  on the same day as a payment belongs to that payment's month (subscription first, then cancel).
  In the sample, 67% of cancel rows move the expiry earlier (median shift 4 days, often about 30) and
  65% are never followed by another payment. 29 cancel rows come before a user's first payment and
  are ignored. Tested in `tests/test_panel.py`.
- **Payments on the same day** are merged into one month, keeping the row with the latest expiry
  (1,625 rows merged).
- **Implausible expiry** (missing, before the payment date, or more than 400 days after it): replaced
  by payment date + 30 days. 27 payments.
- **Episode ends at the first cancellation.** 9,654 users paid again later; those later months are
  not used (the MDP has no return path).
- **Censoring:** no later payment and effective expiry + 29 days is after the user's last date.
  36,386 of 472,053 user-months are censored; 435,667 have a known outcome.
- Months 1 to 24 kept. 151 users reach month 24.

### Engagement
- Window for month t: from max(payment date, previous month's expiry) up to month t's expiry.
  This follows the paid service period when a user pays early.
- Daily `total_secs` clipped to [0, 86400]: 259 days raised to 0 and 1,316 lowered to 86,400, out of
  7,338,260. A user-day that appears in both log files is summed.
- Hours are missing when the window ends after the user's last log date: 34,675 months.
- Tercile cut points from the fit set's months with known hours: **3.75 and 25.28 hours per month**.
  Low = up to 3.75, medium = up to 25.28, high = above.

### Actions
- `d = 1 - paid / list`, clipped to [0, 1]; free if paid = 0; partial if d >= 0.05; else full.
- `d_partial` = median observed partial depth = **0.2013** (149 list, 119 paid). The three common
  depths are 0.336 (paid 99), 0.201 (paid 119) and 0.134 (paid 129).

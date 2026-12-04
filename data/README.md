# Raw data: what is there

Source: Kaggle competition `kkbox-churn-prediction-challenge`, downloaded on 2026-12-04 as one zip
(8.95 GB) and extracted into `data/raw/`. The numbers below come from
`python -m retention_rl.data.load inspect`, which writes `results/raw_inspection.json`, plus the
follow-up queries noted at the end. Dates are integers in YYYYMMDD form in every file.

## Files

| File | Size | Rows | Distinct users | Date range |
|---|---|---|---|---|
| `transactions.csv` | 1.73 GB | 21,547,746 | 2,363,626 | transaction_date 2015-01-01 to 2017-02-28 |
| `transactions_v2.csv` | 0.12 GB | 1,431,009 | 1,197,050 | transaction_date 2015-01-01 to 2017-03-31 |
| `user_logs.csv` | 30.5 GB | 392,106,543 | about 5,316,000 (approximate count) | date 2015-01-01 to 2017-02-28 |
| `user_logs_v2.csv` | 1.43 GB | 18,396,362 | 1,103,894 | date 2017-03-01 to 2017-03-31 |
| `members_v3.csv` | 0.43 GB | 6,769,473 | 6,769,473 | registration_init_time 2004-03-26 to 2017-04-29 |
| `train.csv` | 0.05 GB | 992,931 | 992,931 | (labels for Feb 2017) |
| `train_v2.csv` | 0.05 GB | 970,960 | 970,960 | (labels for Mar 2017) |

Also in the download, set aside in `data/raw/data/`: two sample submission files (not used) and
`WSDMChurnLabeller.scala`, the script KKBox used to make the churn labels.

## Columns

All expected columns are present with the expected names.

- **transactions, transactions_v2:** `msno` (text), `payment_method_id`, `payment_plan_days`,
  `plan_list_price`, `actual_amount_paid`, `is_auto_renew`, `transaction_date`,
  `membership_expire_date`, `is_cancel` (all integers).
- **user_logs, user_logs_v2:** `msno`, `date`, `num_25`, `num_50`, `num_75`, `num_985`, `num_100`,
  `num_unq` (integers), `total_secs` (decimal).
- **members_v3:** `msno`, `city`, `bd` (age), `gender` (text, often empty), `registered_via`,
  `registration_init_time`.
- **train, train_v2:** `msno`, `is_churn`. 6.4% churn in `train`, 9.0% in `train_v2`.

## How the files fit together

- The data end on **2017-03-31**: the last transaction in `transactions_v2` and the last log day in
  `user_logs_v2`. The earliest date in the transactions is **2015-01-01**.
- `transactions_v2` is mostly March 2017 (1,069,822 rows), but 361,187 of its rows are dated
  before March 2017. No row in `transactions_v2` is an exact copy of a row in `transactions`.
  Only 9,967 of the early rows share a user and date with a `transactions` row, and 6,348 of those
  also agree on plan length, list price, amount paid and cancel flag (they differ in another
  column). So the early `_v2` rows are mostly extra history, not copies. After the union and
  removal of exact duplicates there are 22,975,416 rows for 2,426,143 users.
- `transactions.csv` contains 3,339 exact duplicate rows.

## Oddities

Counts are on the union of both transaction files after removing exact duplicates, unless noted.

- **List price of zero or less:** 1,516,937 rows (6.6%). Of these, 657,456 also paid 0 and 859,481
  paid more than 0. The spec drops all of them.
- **Paid more than list price** (with list price above 0): 202 rows. The discount `d` is clipped
  to 0 for these.
- **Free payments** (list price above 0, paid 0): 560,754 rows.
- **Partial discounts** (list price above 0, paid more than 0 but at most 95% of list): 306,149 rows.
- **Plan lengths:** 30 days in 20,170,971 rows (88%). Next most common: 0 days (872,339),
  31 days (766,610), 7 days (589,790), 410 days (162,236), 195 days (138,802).
  31-day plans may be the same monthly product; the spec's 30-day-only filter removes those users.
- **Several list prices for a 30-day plan:** 149 (12.4M rows), 99 (5.3M), 129 (1.2M), 180 (0.8M),
  150 (0.4M). A cheaper plan with its own lower list price would not show up as a discount under
  the rule `d = 1 - paid / list`.
- **Expiry dates:** 9,717 rows expire before 2015 (as early as 1970-01-01) and 75,879 rows expire
  after 2018 (as late as 2036-10-15).
- **Cancel rows:** 891,402 rows have `is_cancel = 1` (3.9%). For 152,041 of them the expiry date
  is before the transaction date. KKBox's labelling script treats a cancel row as moving the
  expiry date earlier, and counts a renewal only if it comes less than 30 days after expiry.
- **Listening time:** in `user_logs.csv`, 61,493 daily rows have negative `total_secs` and 142,993
  have more than 86,400 (more seconds than a day has). In `user_logs_v2.csv`: 0 negative and 4,200
  above 86,400. The median day is about 4,600 seconds (77 minutes).
- **Members:** `bd` is outside 10 to 80 for 4,550,558 of 6,769,473 members (mostly 0), and
  `registration_init_time` goes up to 2017-04-29, after the last transaction. Neither column is
  used as a model input.
- **Possible new subscribers:** 1,824,190 users have their first transaction on or after
  2015-03-02 (60 days after the first date). Many of these may be existing members whose first
  record in this table is simply late, which is why Phase 1 also tries the registration-date check.

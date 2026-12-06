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

### Discount check outcome and the user's decision (2026-12-05)
- Partial discounts are 438 of 472,053 user-months (0.09%); 349 are in month 2 or later (309 with a
  known outcome). Free months are 6,899, of which 6,431 are in month 1; 468 are in month 2 or later
  (420 known). Price drops between months are almost all permanent plan switches (1,992 of 2,013).
- **Proposal risk 2 applied:** the offer effects in the cancellation model are estimated on month 2
  onward only. Month-1 offers get their own terms (`partial_t1`, `free_t1`), so free trials do not
  set the effect of a later free month.
- **Proposal risk 3 not triggered by the rule of thumb** (420 free months after month 1 is above 200).
- **Decision (user, 2026-12-05): "Fit + assumed scenario."** Fit the cancellation model from data as
  the spec says and report it. If the fitted model's optimal policy turns out to be trivial (always
  full price), also run a scenario that keeps the fitted base churn and engagement but sets the offer
  effects by assumption, with ranges in the config. Q1 and Q3 then use the scenario where the choice
  matters, and Q2 reports both. To be settled in Phase 3.

## Phase 2: models and validation

### Cancellation model (`models/cancellation.py`, `results/cancel_model.csv`)
- Fit on 347,254 fit-set user-months with a known outcome (46,123 users, 18,878 cancellations).
  87 rows in month 2 or later with unknown `eng_prev` dropped.
- Tenure bands {1, 2, 3, 4-6, 7-12, 13-24} kept as in the spec; every band has at least 30,000 rows.
- Month 1 has no `eng_prev`, so the month-1 tenure band stands in for the "month-1 level" (a
  separate month-1 engagement dummy would duplicate the band term exactly).
- **Partial x eng_prev interaction dropped.** Those cells have 66 to 111 months and only 2 to 3
  cancellations each, which cannot support three interaction terms. Free x eng_prev is kept.
- Converged; pseudo R-squared 0.19.
- Observation: at full price after month 1, users with more listening cancel more often (2.2% low,
  3.2% medium, 4.0% high). The fitted `eng_low` term is negative and `eng_high` positive.

### Engagement (`models/engagement.py`, `results/engagement_model.json`)
- P(e_1) = (0.278, 0.361, 0.361) for low, medium, high, from 46,371 month-1 rows.
- One pooled 3x3 matrix (302,354 transitions). The t <= 6 and t > 6 matrices differ by at most
  0.032, below the 0.05 threshold (`engagement.split_threshold`), so they are not split.

### Logging policy (`models/logging_policy.py`, `results/logging_policy.csv`)
- P(action | tenure band, eng_prev, since_offer). Exact month is too sparse for actions this rare,
  so tenure bands are used. Cells with fewer than 30 months (`logging_policy.min_cell`) use the
  band's overall shares. Partial discounts come in runs: right after an offer month, 30 to 60% of
  the next months in bands 3 to 12 are discounted again.

### Validation (`experiments/validate.py`, `results/validation_*`, `figures/validation_*.pdf`)
- 88,299 held-out user-months from 11,511 users (489 held-out users have no month with a known
  outcome). Observed cancellation rate 5.28%, predicted 5.35%, AUC 0.776, Brier score 0.042.
- By month: the prediction is inside the observed 95% interval in 21 of 24 months (misses at months
  4, 13 and 19).
- Calibration: 7 of 10 deciles inside the interval; the largest miss is decile 3 (predicted 2.04%,
  observed 1.59%).
- Survival under KKBox's estimated offer behaviour (200,000 simulated customers, seed 512) against
  Kaplan-Meier on held-out users: largest gap 1.7 percentage points; inside the interval in 22 of
  24 months. Month 12: 57.2% observed, 57.1% simulated. Month 24: 45.5% observed, 45.3% simulated.

## Phase 3: MDP, solvers, baselines

### MDP state (user's decision, 2026-12-05)
- **The spec's month-by-month state is used, not the proposal's.** The proposal's state was
  engagement x tenure band (<6, 6-12, >12) x months since offer (36 + 1 states). The spec uses the
  exact month t with engagement x months since offer: 1 start state, 12 states per month for
  months 2 to 24, and a terminal state (278 month-state pairs). With a 24-month cap the best action
  depends on the exact month, so tenure bands alone would not give a Markov model; the proposal's
  states are a coarser version of these. Tenure bands still enter through the cancellation model.
- The proposal says "value iteration"; with a fixed 24-month horizon this is backward induction.
- States that cannot be reached (start state after month 1, regular states in month 1) still get
  valid transition rows from the same formula, so every row of P sums to 1.
- Ties in the solver and in greedy learned policies go to full price.

### Fitted scenario result
- Under the fitted cancellation model the optimal policy never makes an offer on any reachable
  state: V*(s0) = 12.900 at gamma 0.98, equal to always-full and to the one-month look-ahead rule.
  It offers only in states that need an earlier offer to be reached. Planning ahead earns nothing,
  which triggers the user's "fit + assumed scenario" decision.

### Assumed scenario (settled 2026-12-05)
- Base terms (intercept, tenure bands, engagement) stay fitted. Offer terms are set by assumption,
  each tied to a fitted number (`configs/default.yaml`, `scenarios.assumed`; code in
  `mdp.scenario_overrides`):
  - partial effect in the month of the offer, all months: 0.5 x fitted `partial` (-1.896) = -0.948.
    Reason: the fitted effect comes from 309 months and is likely inflated by who was offered,
    so only half is credited to the offer.
  - free effect: 2 x the partial effect = -1.896. The fitted free terms have the wrong sign for a
    causal effect (offers go to people already leaving), so they are not used. Free x engagement
    terms set to 0.
  - waiting effect since_1..3: 0.3 x fitted (1.707, 1.473, 0.976) = (0.512, 0.442, 0.293). Reason:
    most of the fitted after-offer increase comes from users ending a month-1 free trial, which is
    not a reaction to a retention offer.
- `results/scenario_grid.csv` shows how the result moves over offer_scale {0.25, 0.5, 0.75} x
  wait_scale {0, 0.15, 0.3, 0.6, 1.0}. With the default values the optimal policy earns 13.511
  against 12.900 for always-full and the look-ahead rule (4.5% more). The gain is 0 once the waiting
  effect reaches 0.6 of the fitted value (at offer_scale 0.5).
- `scenarios.main: assumed` is used for Q1 and Q3; Q2 reports both scenarios.

## Phase 4: Q1 and Q2

### Q1 sweeps (`experiments/q1_sweeps.py`, `results/q1_*.csv`, `figures/q1_*.pdf`)
- Default: learning rate 1/n(t, s, a), epsilon exponential decay from 1.0 to 0.01 over the first half
  of the episodes, 100,000 episodes, fixed budget. 10 seeds per setting (seed 512000 + i). The same
  10 seeds are used for every setting.
- Run on the main (assumed) scenario, and also on the fitted scenario for reference.
- **Exploration schedule held fixed in absolute episodes for the stopping runs and learning curves.**
  A first run gave the tolerance-stopping settings a 1,000,000-episode cap, which also stretched the
  epsilon decay to 500,000 episodes, so those runs explored ten times longer than the default and the
  comparison was not about the stopping rule alone. Now epsilon reaches its floor after 50,000
  episodes in the stopping runs and in the learning curves too. Check: every learning curve at
  100,000 episodes reproduces the matching sweep point exactly.
- The episodes sweep keeps the decay at half of each budget (so a 10^6 budget explores for 500,000
  episodes). This is the spec's "number of episodes" factor as a learner would set it up; the
  learning curves show the other reading (more episodes with the same schedule).
- Tolerances 0.001 and 0.0001 never stop the run before the 1,000,000-episode cap; tolerance 0.01
  stops after 54,000 to 213,000 episodes (assumed scenario).
- No learned policy beat the optimum under exact evaluation (checked in code for every run).
- Q1 took about 4 minutes of compute in total, well inside the 2-hour target; nothing was cut.

### Best learned policy for Q2
- Best setting = lowest mean gap, ties broken by fewer episodes: 1,000,000 episodes (both scenarios).
- Retrained at gamma 0.95, 0.98 and 0.99 with the same 10 seeds. The saved policy
  (`results/q1_best_policy_<scenario>_g<gamma>.npy`) is the seed with the median value, so the Q2
  row shows a typical run rather than the luckiest one.

## Phase 5: Q3 (`experiments/q3_sensitivity.py`, `results/q3_*.csv`, `figures/q3_*.pdf`)

- **What lambda scales.** lambda multiplies the three `since_offer` terms (since_1, since_2, since_3)
  of the cancellation model, then the MDP is solved again by backward induction. In the main
  (assumed) scenario the terms are already 0.3 x fitted, so lambda = 1 means 0.3 x fitted
  (since_1 = 0.512) and lambda = 3 means 0.9 x fitted. The fitted scenario is run too, for reference,
  where lambda = 1 is the estimate itself (since_1 = 1.707).
- lambda values {0, 0.5, 1, 1.5, 2, 3} as in the spec. Check: lambda = 1 reproduces the Q2 optimal
  values (13.511 assumed, 12.900 fitted).
- **Optional 2-D grid done.** mu multiplies every offer term (partial_t1, partial, free_t1, free,
  free_x_low, free_x_high) after the scenario overrides; mu in {0.5, 1, 1.5, 2}. 24 cells per scenario.
- The comparison rule is the one-month look-ahead (spec Section 7). At every lambda and mu in both
  scenarios it charges full price every month, so its value equals always-full-price (12.900). The gap
  "optimal minus look-ahead" is therefore also the gain over never discounting.
- Q3 needs no simulation or seeds: every number is an exact solve or exact policy evaluation.
  Run time is a few seconds.
- Free months are never chosen by the optimal policy in any cell (`free_months_optimal` = 0).

## Phase 6: Q4, continuous engagement and double DQN

### Continuous model (`models/continuous.py`, `results/continuous_model.json`, `results/cancel_model_continuous.csv`)
- x = log(1 + monthly hours). 18% of fit-set month pairs have zero hours in the later month
  (302,354 pairs with both months known), so a plain line `x' = a + b x + sigma eps` does not fit:
  simulated from it, only 9% of months are zero and a zero month is followed by another zero only
  38% of the time (data: 79%).
- **Choice:** censored (Tobit) fit `x' = max(0, a + b x + c [x = 0] + sigma eps)` by maximum
  likelihood. This is the spec's equation with two additions forced by the data: the floor at 0,
  and a term c for a zero month. Fitted a = 0.120, b = 0.917, c = -0.621, sigma = 0.859. Simulated
  share of zero months 15.6% (data 18.1%), zero after zero 72% (data 79%); tercile transition
  rows within 0.1 of the data. The plain linear fit is kept in the JSON for reference.
- x_1: P(x_1 = 0) = 6.5% plus a 2,001-point quantile table of positive x_1 (46,371 fit-set users),
  drawn by the inverse CDF. This reproduces the data's distribution rather than forcing a shape.
- Cancellation refit with x_prev in place of the tercile dummies (and free x x_prev in place of
  free x tercile), same rows as the tercile model (347,254). x_prev coefficient 0.149 (SE 0.007);
  log-likelihood -59,319 versus -59,333 for the tercile model, with one fewer term.
- The assumed scenario uses the same rules on the continuous model's own coefficients (partial =
  0.5 x fitted partial -1.900, free = 2 x partial, free x x_prev = 0, waiting terms 0.3 x fitted).

### Benchmark
- Grid: bin 0 is exactly zero hours (16.5% of months, so quantile bins would collapse there);
  the other bins split positive x at its quantiles. Transitions Tauchen-style from each bin's
  representative point (the bin's middle quantile).
- V*(s0) = 13.565 (25 bins), 13.556 (50), 13.550 (100): a change of under 0.1%. 50 bins is the
  benchmark. Its policy run through the continuous simulator on the 100,000 test customers gives
  13.527 (95% interval 13.486 to 13.568), which contains the exact 13.556.
- The benchmark is near-exact, not exact, so a learned policy could in principle score slightly
  above it in the simulator. None did by a margin that the interval separates from zero.

### Agents and evaluation (`experiments/q4_dqn.py`, `results/q4_*.csv`, `figures/q4_*.pdf`)
- Tabular Q-learning on terciles of x: the best Q1 setting (10^6 episodes, 1/n, exponential decay),
  run inside the continuous simulator (`q_learning_continuous`, same update rule as Q1).
- Double DQN as in the spec (2 x 64 ReLU, Adam, replay 100k, batch 256, target copy every 1,000
  gradient steps, epsilon 1.0 to 0.05 over the first 30%), 2,000,000 customer-months of experience
  with 32 customers simulated side by side and one gradient step per batch of 32 transitions.
- **Huber delta changed from 1 to 25.** With delta 1 the network learned values as if customers
  never cancel and settled on always full price. Check: using the same loop to evaluate the fixed
  always-full policy, the value at month 1 went to 18.6 against the exact 12.94. The reason: a
  cancellation gives a target near 1 while the prediction is near 14, and with delta 1 the Huber
  loss caps the pull of such "outliers", so the fit follows the customers who stay. With delta 25
  (wider than any possible error, since values lie in [0, 24]) the same check settles near the exact
  values. The loss is still Huber, but in practice it is the squared error.
- **Learning rate 1e-4 instead of 1e-3** after light tuning (`results/q4_dqn_tuning.csv`, one seed,
  scored on separate tuning customers every 250,000 transitions). All settings with delta 25 reach
  about 13.5 at some checkpoint, but 1e-3 and 3e-4 drop back to 12.2 to 12.9 at later checkpoints.
  1e-4 stayed at 13.49 to 13.51 from 1,000,000 transitions on in a first trial (seed 1, not saved) and was the
  most stable; in the saved tuning run it ended at 13.41. Tried: lr {1e-3, 3e-4, 1e-4}, batch 1024,
  target copy every 250 steps. Nothing else was tuned.
- Final evaluation: 100,000 test customers (seed 9001) never used in tuning; the same engagement
  paths and cancellation uniforms for every policy (common random numbers). 5 training seeds.
- Results (% of the benchmark's exact value): double DQN 98.9 to 99.8 (mean 99.4); tabular on
  terciles 95.3 to 99.5 (mean 98.0; one seed learned always full price); always full price and the
  one-month look-ahead 95.3. DQN training takes about 160 s per seed; tabular about 2.4 s.
- The DQN reaches nearly the same value with a different policy: it discounts almost everyone in
  months 2 to 7 (4.3 to 5.8 offers per customer, against 3.9 for the benchmark), while the benchmark
  targets by engagement (`figures/q4_policy_maps.pdf`). The value is flat across these policies.

## Phase 7: tables, task runner, report draft

- **LaTeX engine.** No TeX installation on this machine. With the user's approval (2026-12-06),
  Tectonic 0.17.0 (official release, single program) was downloaded to `~/.tools/tectonic/`.
  `retention_rl.run pdf` uses latexmk if present, otherwise Tectonic. The report uses only standard
  packages (geometry, amsmath, graphicx, booktabs, caption, float, hyperref), so it also compiles
  in Overleaf.
- **make.** GNU make is not installed. The user chose a Makefile plus a Python task runner with the
  same targets (`python -m retention_rl.run <target>`), so nothing extra needs installing.
- **Generated numbers.** Every table is written by `retention_rl.tables` from `results/`, and every
  number in the report text is a macro in `report/tables/numbers.tex`. A test checks that every
  macro and table the report uses is generated.
- **One number left out of the report.** The DQN debugging check (with Huber threshold 1, the
  learned month-1 value of always-full-price went to about 18.6 against the exact 12.94) came from a
  scratch run, not a results file, so the report describes it without the numbers and points here.
- **Wide tables** are scaled to the text width (`\genwide`), so a long label never runs into the margin.

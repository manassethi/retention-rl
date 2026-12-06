# Retention offers with dynamic programming and reinforcement learning

IOE 512, Assignment 8. Mansi Sethi.

A music subscription service can offer a customer a discount (or a free month) to keep them from
cancelling. A discount costs money now and may keep the customer longer, but it may also teach them
to wait for the next deal. This project asks: **when should the service make an offer, and how much
does planning ahead earn compared with simple rules?**

The problem is set up as a finite-horizon Markov decision process (MDP) over a customer's first 24
paid months, fitted to the public KKBox subscription data. Then it is:

1. solved exactly by backward induction (the benchmark);
2. learned by tabular Q-learning in a simulator built from the same model (Q1);
3. compared with three simple rules (Q2);
4. stress-tested on the "waiting for a deal" effect (Q3);
5. extended to continuous engagement with a double DQN in PyTorch (Q4).

Every number below comes from a file in `results/` written by the code. Each judgment call (filters,
thresholds, model choices) is recorded with its reason and the rows it affected in
[DECISIONS.md](DECISIONS.md). The approved proposal is in [docs/](docs/).

---

## The model in plain terms

| RL element | In this project |
|---|---|
| Time step | One paid month, t = 1, ..., 24 |
| State | Start state in month 1; after that, last month's engagement (low, medium, high listening hours) and months since the last offer (1, 2, 3, 4 or more / never). 14 states in total, including "cancelled". |
| Actions | Full price, partial discount (20.1% off, the median discount seen in the data), free month |
| Reward | Revenue for the month: 1 at full price, 0.799 with the discount, 0 for a free month |
| Transition | The customer cancels with a probability from a logistic regression fitted to the data; otherwise engagement moves by a fitted 3 x 3 matrix and the "months since offer" counter updates |
| Objective | Expected discounted revenue per customer over 24 months (discount factor 0.98) |

A value of 13.5 means a new customer is worth 13.5 discounted months of full-price revenue.

### Two offer-effect scenarios

The data contain very few discounts: 438 partial-discount months out of 472,053 user-months (0.09%),
and most free months are trials in month 1. So the fitted effect of an offer is uncertain. Two
versions of the model are used:

- **fitted**: every coefficient as estimated. Here the best policy is simply "always charge full
  price", because the fitted "waiting for a deal" effect (customers are more likely to cancel in the
  months after an offer) outweighs the discount's benefit.
- **assumed** (the main scenario): base churn and engagement stay as fitted; the offer terms are set
  by assumption, anchored to the fitted numbers: discount effect = half the fitted one, free-month
  effect = twice the discount effect, waiting effect = 0.3 times the fitted one. This gives a
  problem where offers can pay, so that the learning methods have something to find. Q3 shows how
  the conclusions change as these assumptions move.

The offer effects are associations in historical data, not causal effects.

---

## Results

### Data and model fit

- Cohort: new subscribers whose first transaction is at least 60 days after the start of the data,
  who registered 0 to 60 days before it, and whose paid plans are all 30-day plans: 500,174 users.
  A random sample of 60,000 was split 80/20 by user into fit and held-out sets
  (`results/cohort_counts.csv`).
- Cancellation model on held-out users (`results/validation_summary.json`): predicted monthly cancel
  rate 5.35% versus 5.28% observed; AUC 0.776; the predicted rate falls inside the 95% interval in
  21 of 24 months. A customer simulated under the company's own (estimated) behavior stays to month
  12 with probability 0.571, against 0.572 from the Kaplan-Meier curve of held-out users.

### Q2: what planning ahead earns (assumed scenario, gamma = 0.98)

From `results/q2_headline.csv`, all exact:

| Policy | Revenue per customer V(s0) | Below optimal | Retained at month 12 | Offers per customer |
|---|---|---|---|---|
| Optimal (backward induction) | 13.511 | 0% | 69.8% | 4.05 |
| Best learned (Q-learning, 10^6 episodes) | 13.393 | 0.87% | 66.8% | 1.94 |
| Always full price | 12.900 | 4.52% | 62.6% | 0 |
| One-month look-ahead | 12.900 | 4.52% | 62.6% | 0 |
| Discount when engagement is low | 12.202 | 9.69% | 63.8% | 5.48 |

The optimal policy gives every customer the partial discount in months 1 and 2. In months 3 to 6
it keeps the discount going only for customers whose listening last month was medium or high, and
from month 7 on it charges everyone full price. Once a customer is moved to full price, the
discount does not come back. It never uses free months (`results/optimal_policy_assumed.csv`). The one-month look-ahead rule never makes an offer, because the payoff of
a discount arrives in later months. The gain from planning ahead is 3.2% at gamma 0.95 and 5.0% at
gamma 0.99. In the fitted scenario the optimum is always full price (12.900), so planning ahead earns
nothing there.

### Q1: how close does tabular Q-learning get?

Value gap to the optimum, mean (SD) over 10 seeds, one setting changed at a time around the default
(learning rate 1/n, epsilon decaying exponentially, 100,000 episodes), from `results/q1_summary.csv`:

| Factor | Settings and gap (%) |
|---|---|
| Learning rate | 1/n: 4.29 (2.55); constant 0.01: 8.16; 0.05: 14.77; 0.1: 18.15; 0.5: 33.79 |
| Exploration | exponential decay: 4.29; linear decay: 2.77 (1.95); fixed 0.05: 5.72; 0.1: 5.73; 0.2: 6.58 |
| Episodes | 10^3: 13.33; 10^4: 10.52; 10^5: 4.29; 10^6: 1.52 (1.26) |
| Stopping | fixed budget: 4.29; stop when Q changes by under 0.01: 4.29 |

The learning rate matters most: a fixed step size keeps chasing noise, while 1/n averages it out.
More experience helps steadily. No learned policy ever beat the exact optimum (checked in code).

### Q3: the "waiting for a deal" effect

The waiting terms are scaled by lambda (lambda = 1 is the main scenario), and the model is solved
again each time (`results/q3_lambda.csv`):

| lambda | 0 | 0.5 | 1 | 1.5 | 2 | 3 |
|---|---|---|---|---|---|---|
| Optimal V(s0) | 14.325 | 13.956 | 13.511 | 12.984 | 12.900 | 12.900 |
| Gain over the look-ahead rule | 9.9% | 7.6% | 4.5% | 0.6% | 0 | 0 |
| Offers per customer | 4.64 | 4.49 | 4.05 | 3.38 | 0 | 0 |

Planning ahead pays only while the waiting effect is small. From lambda = 2 (0.6 times the fitted
size) the best policy is never to discount. A stronger discount effect keeps offers worthwhile at
larger lambda (`results/q3_grid.csv`, `figures/q3_grid.pdf`).

### Q4: continuous engagement and a double DQN

Engagement becomes x = log(1 + monthly hours), with a censored autoregressive model fitted to the
data. A 50-bin version of this model is solved exactly as the benchmark (its value changes by under
0.1% between 25, 50 and 100 bins). Every policy is scored on the same 100,000 fresh simulated
customers (`results/q4_summary.csv`):

| Policy | % of the benchmark's exact value | Offers per customer |
|---|---|---|
| Benchmark policy (50 bins), run in the simulator | 99.8 | 3.95 |
| Double DQN, 5 seeds | 99.4 (SD 0.3) | 5.13 |
| Tabular Q-learning on engagement terciles, 5 seeds | 98.0 (SD 1.7) | 1.79 |
| Always full price, and the one-month look-ahead rule | 95.3 | 0 |

The DQN gets close to the benchmark, with a different policy (it discounts almost everyone in months
2 to 7). Two changes to the starting settings were needed and are explained in DECISIONS.md: a wider
Huber loss threshold (with the default, the network learned values as if customers never cancel)
and a smaller learning rate.

---

## How to run it

The pipeline runs on a laptop CPU. Python 3.11 is required.

### 1. Environment

```powershell
uv venv --python 3.11 .venv
uv pip install -r requirements.txt --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu
uv pip install -e .
uv pip install kaggle six
```

Activate it with `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate` (macOS, Linux).
All parameters and random seeds are in [configs/default.yaml](configs/default.yaml).

### 2. Data (not included in this repository)

The data come from the Kaggle competition `kkbox-churn-prediction-challenge`. You need a Kaggle
account that has joined the competition (late submission is enough), and the Kaggle CLI signed in.

```powershell
kaggle competitions download -c kkbox-churn-prediction-challenge -p data/raw
python -m retention_rl.data.load extract
python -m retention_rl.data.load inspect
```

The raw files are about 40 GB once unpacked (`user_logs.csv` alone is about 30 GB).
[data/README.md](data/README.md) lists what each file contains.

### 3. Rebuild everything

```powershell
python -m retention_rl.run all
```

This runs every step below in order, then the tests, then compiles the report. `make all` does the
same on a machine with GNU make. Single targets work too, for example `python -m retention_rl.run q3`
or `make q3`; the targets are `data`, `panel`, `fit`, `validate`, `q1`, `q2`, `q3`, `q4`, `figures`,
`tables`, `test`, `report` and `all`.

The report step needs a LaTeX engine: `latexmk` if installed, otherwise
[Tectonic](https://tectonic-typesetting.github.io) (on the PATH, or in `~/.tools/tectonic/`). Without
either, compile `report/main.tex` in Overleaf.

The individual steps, in order:


| Step | Command | Writes |
|---|---|---|
| Combine transaction files | `python -m retention_rl.data.cohort union` | `data/processed/transactions_all.parquet` |
| Cohort and sample | `python -m retention_rl.data.cohort cohort` | `results/cohort_counts.csv`, sample files |
| Listening logs of sampled users | `python -m retention_rl.data.cohort logs` | `data/processed/user_logs_sample.parquet` |
| Monthly panel | `python -m retention_rl.data.panel build` | `data/processed/panel.parquet`, `results/panel_stats.csv` |
| Discount check | `python -m retention_rl.data.discount_check` | `results/discount_check_*.csv` |
| Cancellation model | `python -m retention_rl.models.cancellation` | `results/cancel_model.csv` |
| Engagement model | `python -m retention_rl.models.engagement` | `results/engagement_model.json` |
| Company's own offer behavior | `python -m retention_rl.models.logging_policy` | `results/logging_policy.csv` |
| Validation on held-out users | `python -m retention_rl.experiments.validate` | `results/validation_*`, `figures/validation_*.pdf` |
| Q1 sweeps (about 4 minutes) | `python -m retention_rl.experiments.q1_sweeps` | `results/q1_*`, `figures/q1_*.pdf` |
| Q2 comparison (needs Q1) | `python -m retention_rl.experiments.q2_compare` | `results/q2_headline.csv`, `figures/policy_heatmap_*.pdf` |
| Q3 sensitivity | `python -m retention_rl.experiments.q3_sensitivity` | `results/q3_*.csv`, `figures/q3_*.pdf` |
| Q4 continuous model | `python -m retention_rl.models.continuous` | `results/continuous_model.json` |
| Q4 agents (about 8 minutes, uses several cores) | `python -m retention_rl.experiments.q4_dqn` | `results/q4_*.csv`, `figures/q4_*.pdf` |
| Report tables and number macros | `python -m retention_rl.tables` | `report/tables/*.tex` |

Steps from "Cancellation model" on need only the files in `results/` and the panel, so the
experiments can be rerun without touching the raw data again.

### 4. Report

`report/main.tex` is the report draft. Every table in it is generated from `results/` by
`retention_rl.tables`, and every number quoted in the text is a macro from
`report/tables/numbers.tex`, so rerunning the experiments and then `python -m retention_rl.run report`
updates the whole report. To edit it in Overleaf, upload the repository (or `report/` and `figures/`)
and set `report/main.tex` as the main document.

### 5. Tests

```powershell
python -m pytest
```

The 28 tests check, among other things:
- the panel builder on hand-made toy customers;
- backward induction against brute-force search on a tiny MDP;
- exact policy evaluation against 100,000 simulated customers;
- that the simulator's transition frequencies match the model;
- that Q-learning reaches within 1% of the optimum on a tiny problem;
- for the continuous model, that the binned transitions match simulated draws;
- that every table and number macro the report uses is generated from `results/`.

---

## Repository layout

```
Makefile                    make targets (same as python -m retention_rl.run)
configs/default.yaml        all parameters and seeds
DECISIONS.md                every judgment call, with reasons and counts
data/README.md              what the raw files contain (raw and processed data are not tracked)
docs/                       approved proposal
src/retention_rl/
  data/                     load.py, cohort.py, panel.py, discount_check.py
  models/                   cancellation.py, engagement.py, logging_policy.py, continuous.py
  mdp.py, sim.py            the MDP arrays and the simulator built from them
  solvers/                  backward_induction.py, policy_eval.py
  agents/                   q_learning.py, dqn.py, baselines.py
  experiments/              validate.py, q1_sweeps.py, q2_compare.py, q3_sensitivity.py, q4_dqn.py
  tables.py                 report tables and number macros, generated from results/
  run.py                    task runner
tests/                      pytest suite
results/                    every number used in the write-up (CSV and JSON)
figures/                    every figure (PDF)
report/                     main.tex (report draft), tables/ (generated), main.pdf
```

## Limits

- The offer effects come from very few discounted months, and they describe who received offers in
  the past, not what an offer would cause. The assumed scenario is a stated assumption, not an
  estimate; Q3 shows how much the answer depends on it.
- Engagement is treated as unaffected by offers.
- The natural next step is off-policy evaluation of the learned policies on the logged data, which
  is outside the scope of this assignment.

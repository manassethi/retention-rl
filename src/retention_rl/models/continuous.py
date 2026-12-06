"""Q4: a continuous-engagement version of the model, its simulator, and a fine-grid benchmark.

Engagement is x = log(1 + monthly hours) instead of a tercile level.

1. Engagement dynamics (fit set, consecutive months of the same user with both hours known):
       x_{t+1} = max(0, a + b x_t + c * [x_t = 0] + sigma * eps),   eps ~ N(0, 1)
   fitted by maximum likelihood as a censored (Tobit) regression, because 18% of months have zero
   hours and x cannot go below 0. The term c lets a zero month be "stickier" than a straight line
   allows. See DECISIONS.md (Phase 6) for the comparison with the plain linear fit.
2. x_1 (month-1 engagement): P(x_1 = 0) plus a table of quantiles of the positive values; draws
   use the inverse CDF with linear interpolation. This reproduces the fit set's distribution.
3. Cancellation: the Section 5.1 logistic regression refit with x_prev (continuous) in place of
   the tercile dummies: x_prev (t >= 2) replaces eng_low/eng_high and free * x_prev replaces
   free_x_low/free_x_high. Every other term is the same.
4. Simulator: customers are independent and engagement does not depend on the action, so a whole
   engagement path can be drawn up front. `customer_paths` draws x and the cancellation uniforms
   for n customers; every policy evaluated on the same paths sees common random numbers.
5. Benchmark: x is put on a grid of n_bins bins (bin 0 = exactly zero hours, the rest quantile
   bins of positive x), transitions Tauchen-style from each bin's representative point, then the
   finite MDP is solved by backward induction.

Writes results/continuous_model.json and results/cancel_model_continuous.csv.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass

import numba
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import optimize, stats

from retention_rl.data.load import ROOT, load_config
from retention_rl.mdp import MDP
from retention_rl.models.cancellation import BANDS, band_of

COLUMNS = ["const", "band_2", "band_3", "band_4-6", "band_7-12", "band_13-24", "x_prev",
           "since_1", "since_2", "since_3", "partial_t1", "free_t1", "partial", "free", "free_x_xprev"]
ACTIONS = ["full", "partial", "free"]


# ----------------------------------------------------------------------------------------------
# fitting
# ----------------------------------------------------------------------------------------------
def add_x(panel: pd.DataFrame) -> pd.DataFrame:
    p = panel.sort_values(["msno", "t"]).copy()
    p["x"] = np.log1p(p["hours"])
    g = p.groupby("msno")
    p["x_prev"] = g["x"].shift(1)
    p.loc[g["t"].shift(1) != p["t"] - 1, "x_prev"] = np.nan
    return p


def fit_dynamics(f: pd.DataFrame) -> dict:
    q = f[(f["t"] >= 2) & f["x"].notna() & f["x_prev"].notna()]
    X, Y = q["x_prev"].to_numpy(), q["x"].to_numpy()
    Z, zero = (X == 0).astype(float), Y == 0

    def nll(th):
        a, b, c, ls = th
        s = np.exp(ls)
        m = a + b * X + c * Z
        return -(stats.norm.logcdf(-m[zero] / s).sum() + stats.norm.logpdf(Y[~zero], m[~zero], s).sum())

    b_ols, a_ols = np.polyfit(X, Y, 1)
    s_ols = float(np.std(Y - a_ols - b_ols * X, ddof=2))
    r = optimize.minimize(nll, [a_ols, b_ols, 0.0, np.log(s_ols)], method="Nelder-Mead",
                          options={"maxiter": 10000, "xatol": 1e-7, "fatol": 1e-7})
    a, b, c, ls = r.x
    # standard errors from a numerical Hessian
    H = _num_hessian(nll, r.x)
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return {"a": a, "b": b, "c": c, "sigma": float(np.exp(ls)), "se_a": se[0], "se_b": se[1], "se_c": se[2],
            "se_log_sigma": se[3], "converged": bool(r.success), "neg_log_lik": float(r.fun), "rows": int(len(q)),
            "share_zero_next": float(zero.mean()), "share_zero_prev": float(Z.mean()),
            "ols": {"a": float(a_ols), "b": float(b_ols), "sigma": s_ols}}


def _num_hessian(f, x, h=1e-4):
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            e_i, e_j = np.eye(n)[i] * h, np.eye(n)[j] * h
            H[i, j] = (f(x + e_i + e_j) - f(x + e_i - e_j) - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * h * h)
    return H


def design(t, x_prev, since_offer, action) -> pd.DataFrame:
    t = np.asarray(t)
    x = np.nan_to_num(np.asarray(x_prev, dtype=float))
    k = np.asarray(since_offer)
    a = np.asarray(action)
    later = t >= 2
    band = band_of(t)
    X = {"const": np.ones(len(t))}
    for _, _, lab in BANDS[1:]:
        X[f"band_{lab}"] = (band == lab).astype(float)
    X["x_prev"] = later * x
    for j in (1, 2, 3):
        X[f"since_{j}"] = (k == j).astype(float)
    X["partial_t1"] = (~later & (a == "partial")).astype(float)
    X["free_t1"] = (~later & (a == "free")).astype(float)
    X["partial"] = (later & (a == "partial")).astype(float)
    X["free"] = (later & (a == "free")).astype(float)
    X["free_x_xprev"] = X["free"] * X["x_prev"]
    return pd.DataFrame(X)[COLUMNS]


def fit(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    res = ROOT / cfg["paths"]["results"]
    nq = cfg["q4"]["quantile_points"]
    panel = add_x(pd.read_parquet(ROOT / cfg["paths"]["processed"] / "panel.parquet"))
    f = panel[panel["split"] == "fit"]
    dyn = fit_dynamics(f)
    grid = np.linspace(0, 1, nq)
    x1 = f.loc[(f["t"] == 1) & f["x"].notna(), "x"].to_numpy()
    xall = f.loc[f["x"].notna(), "x"].to_numpy()
    cuts_h = pd.read_csv(res / "panel_stats.csv", index_col=0)["value"]
    out = {
        "dynamics": dyn,
        "x1_p_zero": float((x1 == 0).mean()), "x1_n": int(len(x1)),
        "x1_pos_quantiles": np.quantile(x1[x1 > 0], grid).tolist(),
        "x_pos_quantiles": np.quantile(xall[xall > 0], grid).tolist(),
        "x_p_zero": float((xall == 0).mean()), "x_n": int(len(xall)),
        "x_mean": float(xall.mean()), "x_sd": float(xall.std()),
        "tercile_cuts_x": [float(np.log1p(cuts_h["tercile_cut_hours_low_med"])),
                           float(np.log1p(cuts_h["tercile_cut_hours_med_high"]))],
    }
    # cancellation model with x_prev (same rows as the tercile model: known outcome, and
    # x_prev known for t >= 2)
    r = f[f["cancel"].notna() & ((f["t"] == 1) | f["x_prev"].notna())]
    Xd = design(r["t"], r["x_prev"], r["since_offer"], r["action"])
    m = sm.Logit(r["cancel"].to_numpy(), Xd).fit(disp=False, maxiter=200)
    tab = pd.DataFrame({"coef": m.params, "se": m.bse, "z": m.tvalues, "p_value": m.pvalues,
                        "ci_low": m.conf_int()[0], "ci_high": m.conf_int()[1],
                        "rows_with_term": (Xd != 0).sum(axis=0).astype(int)})
    tab.index.name = "term"
    tab.to_csv(res / "cancel_model_continuous.csv")
    tercile_meta = json.loads((res / "cancel_model_meta.json").read_text())
    out["cancel"] = {"rows": int(len(r)), "cancels": int(r["cancel"].sum()), "log_likelihood": float(m.llf),
                     "pseudo_r2": float(m.prsquared), "converged": bool(m.mle_retvals["converged"]),
                     "tercile_model_rows": tercile_meta["rows"], "tercile_model_log_likelihood": tercile_meta["log_likelihood"]}
    (res / "continuous_model.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if "quantiles" not in k}, indent=2))
    print(tab.round(4).to_string())
    return out


# ----------------------------------------------------------------------------------------------
# the fitted model as arrays
# ----------------------------------------------------------------------------------------------
@dataclass
class ContinuousModel:
    tb: np.ndarray          # (T,) intercept for month t (const + tenure band)
    bx: float               # x_prev coefficient (t >= 2)
    bs: np.ndarray          # (5,) since_offer effect, index 1..4 (4 = 4+/never = 0)
    ba1: np.ndarray         # (3,) action effect at t = 1
    ba: np.ndarray          # (3,) action effect at t >= 2
    bfx: float              # free x x_prev (t >= 2)
    a: float
    b: float
    c: float
    sigma: float
    x1_p0: float
    x1_q: np.ndarray        # quantiles of positive x_1 at an even probability grid
    x_q: np.ndarray         # quantiles of positive x (all months) for the bins
    x_mean: float
    x_sd: float
    cuts: np.ndarray        # tercile cuts on the x scale
    d: np.ndarray           # (3,) discount depth of each action
    gamma: float
    T: int
    coef: dict

    def p_cancel(self, t: int, x_prev, k, a) -> np.ndarray:
        """t: month 1..T (scalar); x_prev, k (1..4), a (0..2): arrays."""
        x_prev, k, a = np.asarray(x_prev, float), np.asarray(k), np.asarray(a)
        if t == 1:
            z = self.tb[0] + self.bs[k] + self.ba1[a]
        else:
            z = self.tb[t - 1] + self.bx * x_prev + self.bs[k] + self.ba[a] + (a == 2) * self.bfx * x_prev
        return 1.0 / (1.0 + np.exp(-z))

    def p_cancel_many(self, t, x_prev, k, a) -> np.ndarray:
        """Same as p_cancel with t an array (customers in different months)."""
        t, x_prev, k, a = np.asarray(t), np.asarray(x_prev, float), np.asarray(k), np.asarray(a)
        later = t >= 2
        z = self.tb[t - 1] + self.bs[k] + np.where(
            later, self.bx * x_prev + self.ba[a] + (a == 2) * self.bfx * x_prev, self.ba1[a])
        return 1.0 / (1.0 + np.exp(-z))

    def x1_from_uniform(self, u) -> np.ndarray:
        u = np.asarray(u, float)
        q = np.clip((u - self.x1_p0) / (1 - self.x1_p0), 0, 1)
        x = np.interp(q, np.linspace(0, 1, len(self.x1_q)), self.x1_q)
        return np.where(u < self.x1_p0, 0.0, x)

    def next_x(self, x, eps) -> np.ndarray:
        x = np.asarray(x, float)
        return np.maximum(0.0, self.a + self.b * x + self.c * (x == 0) + self.sigma * np.asarray(eps))

    def level(self, x) -> np.ndarray:
        """Tercile level 0/1/2 (same rule as the panel: a value equal to a cut goes below it)."""
        return np.digitize(x, self.cuts, right=True)

    def features(self, t, x_prev, k) -> np.ndarray:
        """DQN input: [standardized x_prev (0 at t = 1), t / T, one-hot since_offer]."""
        t = np.broadcast_to(np.asarray(t), np.shape(x_prev))
        z = np.where(t >= 2, (np.asarray(x_prev) - self.x_mean) / self.x_sd, 0.0)
        oh = np.eye(4)[np.asarray(k) - 1]
        return np.column_stack([z, t / self.T, oh]).astype(np.float32)

    def nb_args(self) -> tuple:
        """Arguments for the numba step function."""
        return (self.tb, self.bx, self.bs, self.ba1, self.ba, self.bfx, self.a, self.b, self.c, self.sigma,
                self.x1_p0, self.x1_q, 1.0 - self.d, self.cuts)


def scenario_overrides_continuous(name: str, coef: pd.Series, cfg: dict) -> dict:
    """Same rules as mdp.scenario_overrides, applied to the continuous model's own coefficients."""
    if name == "fitted":
        return {}
    s = cfg["scenarios"][name]
    pe = s["offer_scale"] * coef["partial"]
    fe = s["free_multiple"] * pe
    o = {"partial_t1": pe, "partial": pe, "free_t1": fe, "free": fe, "free_x_xprev": 0.0}
    for k in ("since_1", "since_2", "since_3"):
        o[k] = s["wait_scale"] * coef[k]
    return o


def load_continuous(cfg: dict | None = None, scenario: str | None = None, gamma: float | None = None) -> ContinuousModel:
    cfg = cfg or load_config()
    res = ROOT / cfg["paths"]["results"]
    js = json.loads((res / "continuous_model.json").read_text())
    coef = pd.read_csv(res / "cancel_model_continuous.csv", index_col="term")["coef"]
    scenario = scenario or cfg["scenarios"]["main"]
    b = coef.copy()
    for k, v in scenario_overrides_continuous(scenario, coef, cfg).items():
        b[k] = v
    T = cfg["mdp"]["horizon"]
    band = band_of(np.arange(1, T + 1))
    tb = np.array([b["const"] + (b[f"band_{lab}"] if lab != "1" else 0.0) for lab in band])
    dyn = js["dynamics"]
    return ContinuousModel(
        tb=tb, bx=float(b["x_prev"]), bs=np.array([0.0, b["since_1"], b["since_2"], b["since_3"], 0.0]),
        ba1=np.array([0.0, b["partial_t1"], b["free_t1"]]), ba=np.array([0.0, b["partial"], b["free"]]),
        bfx=float(b["free_x_xprev"]), a=dyn["a"], b=dyn["b"], c=dyn["c"], sigma=dyn["sigma"],
        x1_p0=js["x1_p_zero"], x1_q=np.array(js["x1_pos_quantiles"]), x_q=np.array(js["x_pos_quantiles"]),
        x_mean=js["x_mean"], x_sd=js["x_sd"], cuts=np.array(js["tercile_cuts_x"]),
        d=np.array([0.0, cfg["actions"]["d_partial"], 1.0]),
        gamma=cfg["mdp"]["gamma"] if gamma is None else gamma, T=T, coef={**b.to_dict(), "scenario": scenario})


# ----------------------------------------------------------------------------------------------
# simulator with common random numbers
# ----------------------------------------------------------------------------------------------
@dataclass
class Paths:
    x_prev: np.ndarray      # (n, T): engagement of the previous month at the start of month t (col 0 unused)
    u: np.ndarray           # (n, T): cancellation uniforms


def customer_paths(m: ContinuousModel, n: int, seed: int) -> Paths:
    rng = np.random.default_rng(seed)
    X = np.zeros((n, m.T))
    X[:, 1] = m.x1_from_uniform(rng.random(n))
    eps = rng.standard_normal((n, m.T))
    for t in range(2, m.T):
        X[:, t] = m.next_x(X[:, t - 1], eps[:, t])
    return Paths(x_prev=X, u=rng.random((n, m.T)))


def evaluate(m: ContinuousModel, policy, paths: Paths) -> dict:
    """policy(t, x_prev, k) -> action array for the customers still active. Returns per-customer
    discounted return and offers, and retention after months 12 and 24."""
    n = paths.u.shape[0]
    alive = np.ones(n, bool)
    k = np.full(n, 4)
    ret = np.zeros(n)
    offers = np.zeros(n)
    retention = {}
    for t in range(1, m.T + 1):
        idx = np.flatnonzero(alive)
        xp = paths.x_prev[idx, t - 1]
        a = np.asarray(policy(t, xp, k[idx]), dtype=np.int64)
        ret[idx] += m.gamma ** (t - 1) * (1.0 - m.d[a])
        offers[idx] += a > 0
        p = m.p_cancel(t, xp, k[idx], a)
        alive[idx[paths.u[idx, t - 1] < p]] = False
        k[idx] = np.where(a > 0, 1, np.minimum(k[idx] + 1, 4))
        if t in (12, 24):
            retention[f"retention_m{t}"] = float(alive.mean())
    return {"returns": ret, "offers": offers, **retention}


@numba.njit(cache=True)
def nb_p_cancel(t, x, k, a, tb, bx, bs, ba1, ba, bfx):
    """t is 0-based month index."""
    if t == 0:
        z = tb[0] + bs[k] + ba1[a]
    else:
        z = tb[t] + bx * x + bs[k] + ba[a]
        if a == 2:
            z += bfx * x
    return 1.0 / (1.0 + np.exp(-z))


@numba.njit(cache=True)
def nb_x1(u, x1_p0, x1_q):
    if u < x1_p0:
        return 0.0
    q = (u - x1_p0) / (1.0 - x1_p0) * (len(x1_q) - 1)
    i = min(int(q), len(x1_q) - 2)
    w = q - i
    return x1_q[i] * (1 - w) + x1_q[i + 1] * w


@numba.njit(cache=True)
def nb_next_x(x, a, b, c, sigma):
    m = a + b * x + sigma * np.random.standard_normal()
    if x == 0.0:
        m += c
    return max(0.0, m)


# ----------------------------------------------------------------------------------------------
# fine-grid benchmark
# ----------------------------------------------------------------------------------------------
@dataclass
class Grid:
    n_bins: int
    edges: np.ndarray       # (n_bins - 2,) inner edges between positive bins
    reps: np.ndarray        # (n_bins,) representative x of each bin (bin 0 = 0)
    mdp: MDP

    def bin_of(self, x) -> np.ndarray:
        x = np.asarray(x, float)
        return np.where(x <= 0, 0, 1 + np.searchsorted(self.edges, x, side="right"))

    def state(self, t, x_prev, k) -> np.ndarray:
        if t == 1:
            return np.zeros(np.shape(x_prev), dtype=np.int64)
        return 1 + 4 * self.bin_of(x_prev) + (np.asarray(k) - 1)


def discretize(m: ContinuousModel, n_bins: int) -> Grid:
    """States: 0 start, 1 + 4 * bin + (k - 1) for bin 0..n_bins-1 and k 1..4, then terminal.
    Bin 0 is x = 0 exactly; bins 1..n_bins-1 split positive x at its quantiles (j / (n_bins - 1)).
    The representative point of positive bin j is the quantile at (j - 0.5) / (n_bins - 1).
    From a representative point r the next x has the censored-normal law, so
        P(next bin 0) = Phi(-mu / sigma),  P(next bin j) = Phi((hi_j - mu) / sigma) - Phi((lo_j - mu) / sigma)
    with mu = a + b r + c [r = 0], lo_1 = 0 and hi_last = infinity."""
    nq = len(m.x_q)
    g = np.linspace(0, 1, nq)
    npos = n_bins - 1
    edges = np.interp(np.arange(1, npos) / npos, g, m.x_q)
    reps = np.concatenate([[0.0], np.interp((np.arange(1, npos + 1) - 0.5) / npos, g, m.x_q)])
    lo = np.concatenate([[0.0], edges])
    hi = np.concatenate([edges, [np.inf]])
    mu = m.a + m.b * reps + m.c * (reps == 0)
    trans = np.zeros((n_bins, n_bins))
    trans[:, 0] = stats.norm.cdf(-mu / m.sigma)
    trans[:, 1:] = stats.norm.cdf((hi[None] - mu[:, None]) / m.sigma) - stats.norm.cdf((lo[None] - mu[:, None]) / m.sigma)
    # x_1 bin shares from its quantile table (CDF of positive x_1 by interpolation)
    F1 = lambda v: np.interp(v, m.x1_q, np.linspace(0, 1, len(m.x1_q)), left=0.0, right=1.0)
    p1 = np.concatenate([[m.x1_p0], (1 - m.x1_p0) * (F1(hi) - F1(lo))])
    S = 2 + 4 * n_bins
    TERM = S - 1
    A = 3
    P = np.zeros((m.T, S, A, S))
    for ti in range(m.T):
        t = ti + 1
        for s in range(S):
            if s == TERM:
                P[ti, s, :, TERM] = 1.0
                continue
            if s == 0:
                xb, k, x = 0, 4, 0.0
            else:
                xb, k = divmod(s - 1, 4)
                k += 1
                x = reps[xb]
            nxt = p1 if (s == 0 or t == 1) else trans[xb]
            for a in range(A):
                p = float(m.p_cancel(t, x, k, a))
                k2 = 1 if a > 0 else min(k + 1, 4)
                P[ti, s, a, TERM] = p
                P[ti, s, a, 1 + 4 * np.arange(n_bins) + (k2 - 1)] += (1 - p) * nxt
    R = np.tile(1.0 - m.d, (S, 1))
    R[TERM] = 0.0
    return Grid(n_bins=n_bins, edges=edges, reps=reps,
                mdp=MDP(P=P, R=R, gamma=m.gamma, s0=0, terminal=TERM, d=m.d, info={"n_bins": n_bins}))


if __name__ == "__main__":
    fit()

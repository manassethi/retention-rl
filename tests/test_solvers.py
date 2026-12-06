"""Solver, simulator and Q-learning tests (spec Section 8)."""
import itertools
from pathlib import Path

import numpy as np
import pytest

from retention_rl.agents.baselines import BASELINES
from retention_rl.agents.q_learning import QConfig, q_learning
from retention_rl.mdp import MDP, START, TERM, load_fitted_mdp
from retention_rl.sim import RetentionEnv, simulate_policy
from retention_rl.solvers.backward_induction import backward_induction
from retention_rl.solvers.policy_eval import policy_evaluation, policy_summary, state_distribution

ROOT = Path(__file__).resolve().parents[1]
HAVE_MODELS = (ROOT / "results" / "cancel_model.csv").exists()


def tiny_mdp(seed=3, gamma=0.9) -> MDP:
    rng = np.random.default_rng(seed)
    T, S, A = 3, 2, 2
    P = rng.dirichlet(np.ones(S), size=(T, S, A))
    R = rng.random((S, A))
    return MDP(P=P, R=R, gamma=gamma, s0=0, terminal=-1)


def brute_force_value(mdp: MDP, policy: np.ndarray, s_start: int) -> float:
    """Sum over every state path of its probability times its discounted reward."""
    total = 0.0
    for path in itertools.product(range(mdp.S), repeat=mdp.T - 1):
        states = (s_start,) + path
        prob, ret = 1.0, 0.0
        for t, s in enumerate(states):
            a = policy[t, s]
            ret += mdp.gamma ** t * mdp.R[s, a]
            if t + 1 < mdp.T:
                prob *= mdp.P[t, s, a, states[t + 1]]
        total += prob * ret
    return total


def test_backward_induction_matches_brute_force():
    mdp = tiny_mdp()
    V, Q, pi = backward_induction(mdp)
    for s0 in range(mdp.S):
        best = -np.inf
        for flat in itertools.product(range(mdp.A), repeat=mdp.T * mdp.S):
            pol = np.array(flat).reshape(mdp.T, mdp.S)
            best = max(best, brute_force_value(mdp, pol, s0))
        assert V[0, s0] == pytest.approx(best, abs=1e-12)
        assert brute_force_value(mdp, pi, s0) == pytest.approx(best, abs=1e-12)


def test_policy_evaluation_of_optimal_equals_v_star():
    mdp = tiny_mdp(seed=7)
    V, _, pi = backward_induction(mdp)
    assert np.allclose(policy_evaluation(mdp, pi), V)


def test_stochastic_policy_evaluation_is_mixture():
    mdp = tiny_mdp(seed=11)
    pi = np.full((mdp.T, mdp.S, mdp.A), 1.0 / mdp.A)
    V = policy_evaluation(mdp, pi)
    # first month by hand
    Q0 = mdp.R + mdp.gamma * mdp.P[0] @ V[1]
    assert np.allclose(V[0], Q0.mean(axis=1))


def test_q_learning_tiny_within_one_percent():
    mdp = tiny_mdp(seed=5)
    V, _, _ = backward_induction(mdp)
    res = q_learning(mdp, QConfig(n_episodes=20_000, alpha_mode="1/n", eps_mode="exponential",
                                  eps0=1.0, eps_min=0.05, decay_frac=0.5), seed=1)
    v_learned = policy_evaluation(mdp, res.policy)[0, mdp.s0]
    assert 100 * (V[0, mdp.s0] - v_learned) / V[0, mdp.s0] <= 1.0


def test_q_learning_stopping_rule_stops_early():
    mdp = tiny_mdp(seed=5)
    res = q_learning(mdp, QConfig(n_episodes=200_000, stop_tol=1e-3, stop_window=1000), seed=2)
    assert res.episodes_run < 200_000 and res.episodes_run % 1000 == 0


@pytest.fixture(scope="module")
def mdp():
    return load_fitted_mdp()


@pytest.mark.skipif(not HAVE_MODELS, reason="fitted models not available")
class TestFittedMDP:
    def test_rows_sum_to_one_and_probabilities_valid(self, mdp):
        assert np.allclose(mdp.P.sum(axis=-1), 1.0)
        assert (mdp.P >= 0).all() and (mdp.p_cancel >= 0).all() and (mdp.p_cancel <= 1).all()
        assert mdp.P.shape == (24, 14, 3, 14)

    def test_values_between_0_and_24(self, mdp):
        V, _, pi = backward_induction(mdp)
        assert (V >= 0).all() and (V <= 24).all()
        for f in BASELINES.values():
            v = policy_evaluation(mdp, f(mdp))
            assert (v >= 0).all() and (v <= V + 1e-12).all()
        V1, _, _ = backward_induction(load_fitted_mdp(gamma=1.0))
        assert V1[0, START] <= 24

    def test_exact_evaluation_matches_monte_carlo(self, mdp):
        _, _, pi = backward_induction(mdp)
        rng = np.random.default_rng(0)
        stochastic = rng.dirichlet(np.ones(3), size=(mdp.T, mdp.S))
        for pol in (pi, stochastic):
            exact = policy_evaluation(mdp, pol)[0, START]
            ret = simulate_policy(mdp, pol, 100_000, seed=42)
            se = ret.std(ddof=1) / np.sqrt(len(ret))
            assert abs(ret.mean() - exact) < 3 * se

    def test_simulator_transition_frequencies(self, mdp):
        env = RetentionEnv(mdp, seed=9)
        n = 40_000
        for t, s, a in [(1, START, 0), (1, START, 2), (5, 1 + 4 * 0 + 3, 1), (13, 1 + 4 * 2 + 0, 0)]:
            counts = np.zeros(mdp.S)
            for _ in range(n):
                env.t, env.s = t, s
                (_, s2), _, _, _ = env.step(a)
                counts[s2] += 1
            p = mdp.P[t - 1, s, a]
            tol = 4 * np.sqrt(p * (1 - p) / n) + 1e-3
            assert (np.abs(counts / n - p) <= tol).all()

    def test_scenario_waiting_effect_is_scaled_after_override(self):
        from retention_rl.data.load import load_config
        from retention_rl.mdp import load_scenario_mdp
        cfg = load_config()
        base = load_scenario_mdp("assumed", cfg)
        off = load_scenario_mdp("assumed", cfg, since_scale=0.0)
        dbl = load_scenario_mdp("assumed", cfg, since_scale=2.0)
        assert off.info["coef"]["since_1"] == 0.0
        assert dbl.info["coef"]["since_1"] == pytest.approx(2 * base.info["coef"]["since_1"])
        assert base.info["coef"]["since_1"] == pytest.approx(cfg["scenarios"]["assumed"]["wait_scale"]
                                                             * load_fitted_mdp().info["coef"]["since_1"])

    def test_state_distribution_mass_and_retention(self, mdp):
        _, _, pi = backward_induction(mdp)
        mu = state_distribution(mdp, pi)
        assert np.allclose(mu.sum(axis=1), 1.0)
        summ = policy_summary(mdp, pi)
        assert 0 <= summ["retention_m24"] <= summ["retention_m12"] <= 1
        assert summ["value_s0"] == pytest.approx(backward_induction(mdp)[0][0, START])

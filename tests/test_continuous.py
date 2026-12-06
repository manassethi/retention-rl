"""Q4 tests: continuous model, simulator, fine-grid benchmark."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
HAVE = (ROOT / "results" / "continuous_model.json").exists()
pytestmark = pytest.mark.skipif(not HAVE, reason="continuous model not fitted")


@pytest.fixture(scope="module")
def m():
    from retention_rl.models.continuous import load_continuous
    return load_continuous()


def test_cancel_probabilities_agree_across_implementations(m):
    from retention_rl.models.continuous import nb_p_cancel
    rng = np.random.default_rng(0)
    n = 500
    t = rng.integers(1, 25, n)
    x = rng.uniform(0, 6, n)
    k = rng.integers(1, 5, n)
    a = rng.integers(0, 3, n)
    many = m.p_cancel_many(t, x, k, a)
    one = np.array([m.p_cancel(int(t[i]), x[i:i + 1], k[i:i + 1], a[i:i + 1])[0] for i in range(n)])
    nb = np.array([nb_p_cancel(int(t[i]) - 1, x[i], int(k[i]), int(a[i]), m.tb, m.bx, m.bs, m.ba1, m.ba, m.bfx)
                   for i in range(n)])
    assert np.allclose(many, one) and np.allclose(many, nb)
    assert ((many > 0) & (many < 1)).all()


def test_grid_mdp_valid_and_values_in_range(m):
    from retention_rl.models.continuous import discretize
    from retention_rl.solvers.backward_induction import backward_induction
    g = discretize(m, 25)
    assert np.allclose(g.mdp.P.sum(axis=-1), 1.0) and (g.mdp.P >= 0).all()
    V, _, _ = backward_induction(g.mdp)
    assert (V >= 0).all() and (V <= 24).all()


def test_grid_transitions_match_simulator(m):
    """Bin frequencies of x' drawn from a bin's representative point match the Tauchen row,
    and x_1 bin frequencies match the start row."""
    from retention_rl.models.continuous import discretize
    g = discretize(m, 25)
    rng = np.random.default_rng(1)
    n = 200_000
    nb = g.n_bins
    for i in (0, 5, 20):
        x2 = m.next_x(np.full(n, g.reps[i]), rng.standard_normal(n))
        freq = np.bincount(g.bin_of(x2), minlength=nb) / n
        s = 1 + 4 * i + 3                    # bin i, since_offer 4+, month 5, full price
        p = g.mdp.P[4, s, 0]
        row = p[1 + 4 * np.arange(nb) + 3] / (1 - p[-1])
        assert np.abs(freq - row).max() < 4 * np.sqrt(0.25 / n) + 1e-3
    x1 = m.x1_from_uniform(rng.random(n))
    freq = np.bincount(g.bin_of(x1), minlength=nb) / n
    p = g.mdp.P[0, 0, 0]
    row = p[1 + 4 * np.arange(nb) + 3] / (1 - p[-1])
    assert np.abs(freq - row).max() < 4 * np.sqrt(0.25 / n) + 1e-3


def test_common_random_numbers_and_evaluation(m):
    from retention_rl.models.continuous import customer_paths, evaluate
    p1, p2 = customer_paths(m, 1000, 5), customer_paths(m, 1000, 5)
    assert np.array_equal(p1.x_prev, p2.x_prev) and np.array_equal(p1.u, p2.u)
    full = evaluate(m, lambda t, x, k: np.zeros(len(x), int), p1)
    assert (full["returns"] >= 0).all() and (full["returns"] <= 24).all()
    assert 0 <= full["retention_m24"] <= full["retention_m12"] <= 1


def test_tabular_q_learning_continuous_runs(m):
    from retention_rl.agents.q_learning import QConfig, q_learning_continuous
    r = q_learning_continuous(m, QConfig(n_episodes=2000), seed=1)
    assert r.Q.shape == (24, 14, 3) and np.isfinite(r.Q).all() and r.visits[0, 0].sum() == 2000

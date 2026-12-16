"""Tests for block-averaged and between-seed standard errors on AR(1) series.

The statistical tests compare estimates with the analytic standard error of the
mean of a stationary AR(1) process (unit innovations): var = 1 / (1 - phi^2),
SE = sqrt(var * (1 + phi) / (1 - phi) / n). Each statistical grid uses 200
repeats and its own fixed generator seed. Do not change a seed to get a pass.
"""

import math

import numpy as np
import pytest
from scipy.signal import lfilter

from q2m3.solvation.ensemble import block_standard_error, ensemble_summary

N_REPEATS = 200
BURN_IN = 1000
LOW, HIGH = 0.8, 1.2


def _ar1(rng: np.random.Generator, n: int, phi: float) -> np.ndarray:
    noise = rng.standard_normal(n + BURN_IN)
    return np.asarray(lfilter([1.0], [1.0, -phi], noise))[BURN_IN:]


def _analytic_se(phi: float, n: int) -> float:
    return math.sqrt((1.0 / (1.0 - phi**2)) * (1.0 + phi) / (1.0 - phi) / n)


def _block_grid(seed: int, phi: float, n: int) -> tuple[float, list[float]]:
    """Return the flag rate and the unflagged estimate/analytic ratios."""
    rng = np.random.default_rng(seed)
    se_true = _analytic_se(phi, n)
    ratios = []
    n_flagged = 0
    for _ in range(N_REPEATS):
        result = block_standard_error(_ar1(rng, n, phi))
        if result.flag == "series_too_short":
            n_flagged += 1
        else:
            assert result.flag is None
            assert result.se is not None
            ratios.append(result.se / se_true)
    return n_flagged / N_REPEATS, ratios


def _direct_sum_tau(x: np.ndarray) -> tuple[float, float]:
    """Sokal self-window tau (c_win = 5) by direct sums; returns (raw, floored)."""
    y = np.asarray(x, dtype=float) - np.mean(x)
    denom = float(np.dot(y, y))
    tau = 0.5
    for w in range(1, len(y)):
        tau += float(np.dot(y[:-w], y[w:])) / denom
        if w >= 5.0 * tau:
            break
    return tau, max(tau, 0.5)


def test_estimates_match_ar1_analytic_for_moderate_correlation():
    """Block and 5-seed between estimates are unbiased for phi = 0.5, n = 2000."""
    phi, n = 0.5, 2000
    flag_rate, block_ratios = _block_grid(20261208, phi, n)
    assert flag_rate == 0.0
    assert LOW <= np.median(block_ratios) <= HIGH

    rng = np.random.default_rng(20261209)
    se_grand = _analytic_se(phi, n) / math.sqrt(5)
    between = [
        ensemble_summary([_ar1(rng, n, phi) for _ in range(5)], n_equil=0).se_between / se_grand
        for _ in range(N_REPEATS)
    ]
    assert LOW <= np.median(between) <= HIGH


def test_short_strongly_correlated_series_is_flagged_or_accurate():
    """phi = 0.9, n = 500: the estimate is accurate or the series is flagged too short."""
    flag_rate, ratios = _block_grid(20261210, 0.9, 500)
    assert flag_rate >= 0.95 or (ratios and LOW <= np.median(ratios) <= HIGH)


@pytest.mark.parametrize(
    ("seed", "phi", "n", "max_flag_rate"),
    [(20261211, 0.5, 500, 0.05), (20261212, 0.9, 2000, 0.95 - 1e-12)],
)
def test_flag_rates_and_unflagged_medians_are_bounded(seed, phi, n, max_flag_rate):
    """Flags stay rare where the series is long enough, and unflagged estimates are unbiased."""
    flag_rate, ratios = _block_grid(seed, phi, n)
    assert flag_rate <= max_flag_rate
    assert LOW <= np.median(ratios) <= HIGH


def test_block_fields_match_direct_sum_recomputation():
    """tau, block length, block count, flag and SE agree with an independent recomputation."""
    rng = np.random.default_rng(20261213)
    cases = [(0.5, 2000), (0.9, 500), (0.9, 2000), (0.0, 777), (0.7, 1234), (0.95, 300)]
    seen_flagged = seen_tail = seen_unusual_count = False
    for phi, n in cases:
        x = _ar1(rng, n, phi)
        result = block_standard_error(x)
        _, tau = _direct_sum_tau(x)
        block_len = math.ceil(10.0 * tau)
        n_blocks = n // block_len
        assert result.tau_int == pytest.approx(tau, abs=1e-10)
        assert result.block_len == block_len
        assert result.n_blocks == n_blocks
        assert result.mean == pytest.approx(float(np.mean(x)), rel=1e-12, abs=0)
        if n_blocks < 20:
            seen_flagged = True
            assert result.flag == "series_too_short"
            assert result.se is None
            continue
        seen_tail |= n % block_len != 0
        seen_unusual_count |= n_blocks not in (10, 12, 15, 20)
        means = x[: n_blocks * block_len].reshape(n_blocks, block_len).mean(axis=1)
        expected = float(np.std(means, ddof=1)) / math.sqrt(n_blocks)
        assert result.flag is None
        assert result.se == pytest.approx(expected, rel=1e-12, abs=0)
    assert seen_flagged and seen_tail and seen_unusual_count


def test_between_seed_se_matches_independent_recomputation():
    """se_between uses post-equilibration seed means, ddof = 1 and sqrt(N_seed)."""
    rng = np.random.default_rng(20261214)
    n_equil, n_total, n_seeds = 100, 400, 5
    trajectories = []
    for k in range(n_seeds):
        drift = np.concatenate([np.linspace(4.0 + 3.0 * k, 0.0, n_equil), np.zeros(300)])
        trajectories.append(0.3 * k + drift + rng.standard_normal(n_total))
    means = np.array([t[n_equil:].mean() for t in trajectories])
    expected = float(np.std(means, ddof=1)) / math.sqrt(n_seeds)
    whole = np.array([t.mean() for t in trajectories])
    # Fixture preconditions: seed means differ and the drift changes the answer.
    assert np.ptp(means) > 0.5
    assert abs(float(np.std(whole, ddof=1)) / math.sqrt(n_seeds) - expected) > 1e-3

    summary = ensemble_summary(trajectories, n_equil=n_equil)
    assert summary.n_seeds == n_seeds
    assert summary.n_equil == n_equil
    assert summary.mean == pytest.approx(float(means.mean()), rel=1e-12, abs=0)
    assert summary.se_between == pytest.approx(expected, rel=1e-12, abs=0)
    assert len(summary.per_seed) == n_seeds
    for traj, block in zip(trajectories, summary.per_seed, strict=True):
        assert block == block_standard_error(traj[n_equil:])


def test_zero_variance_series_is_flagged():
    result = block_standard_error(np.full(500, 3.25))
    assert result.flag == "zero_variance"
    assert result.tau_int is None
    assert result.se is None
    assert result.mean == 3.25


def test_two_point_series_is_too_short():
    raw, _ = _direct_sum_tau(np.array([0.0, 1.0]))
    assert raw == pytest.approx(0.0, abs=1e-12)  # the 0.5 floor is active
    result = block_standard_error([0.0, 1.0])
    assert result.tau_int == 0.5
    assert (result.block_len, result.n_blocks) == (5, 0)
    assert result.flag == "series_too_short"
    assert result.se is None


def test_alternating_series_uses_tau_floor():
    x = np.tile([0.0, 1.0], 50)
    raw, _ = _direct_sum_tau(x)
    assert raw == pytest.approx(-0.49, abs=1e-12)  # the 0.5 floor is active
    result = block_standard_error(x)
    assert result.tau_int == 0.5
    assert (result.block_len, result.n_blocks) == (5, 20)
    assert result.flag is None
    expected = float(np.std(x.reshape(20, 5).mean(axis=1), ddof=1)) / math.sqrt(20)
    assert result.se == pytest.approx(expected, rel=1e-12, abs=0)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_rejects_non_finite_values(bad):
    x = np.linspace(0.0, 1.0, 400)
    x[7] = bad
    with pytest.raises(ValueError, match="finite"):
        block_standard_error(x)
    good = np.linspace(0.0, 1.0, 400)
    # The bad value is inside the equilibration segment; it is still rejected.
    with pytest.raises(ValueError, match="finite"):
        ensemble_summary([good, x], n_equil=100)


@pytest.mark.parametrize("series", [[], [1.0], [[1.0, 2.0], [3.0, 4.0]], 5.0])
def test_rejects_short_or_non_1d_series(series):
    with pytest.raises(ValueError):
        block_standard_error(series)


@pytest.mark.parametrize(
    ("n_seeds", "n_equil"),
    [(1, 0), (0, 0), (3, -1), (3, 49), (3, 50), (3, 1.5), (3, True)],
)
def test_ensemble_rejects_invalid_equilibration_or_seed_count(n_seeds, n_equil):
    trajectories = [np.arange(50, dtype=float) + k for k in range(n_seeds)]
    with pytest.raises(ValueError):
        ensemble_summary(trajectories, n_equil=n_equil)

"""Block-averaged and between-seed standard errors for MC energy series.

The module depends only on NumPy. It does not detect or trim an equilibration
segment: the caller gives the segment length.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

C_WIN = 5.0
BLOCK_TAU_FACTOR = 10.0
MIN_BLOCKS = 20
TAU_FLOOR = 0.5

SERIES_TOO_SHORT = "series_too_short"
ZERO_VARIANCE = "zero_variance"


@dataclass(frozen=True)
class BlockStandardError:
    """Block-averaging result for one series.

    Attributes:
        mean: Mean of the whole series.
        se: Standard error of the mean, or None when ``flag`` is set.
        tau_int: Integrated autocorrelation time (floor 0.5), or None for a
            zero-variance series.
        block_len: Block length ``ceil(10 * tau_int)``, or None for a
            zero-variance series.
        n_blocks: Number of full blocks ``n // block_len``, or None for a
            zero-variance series.
        flag: None, ``"series_too_short"`` (fewer than 20 blocks) or
            ``"zero_variance"``.
    """

    mean: float
    se: float | None
    tau_int: float | None
    block_len: int | None
    n_blocks: int | None
    flag: str | None


@dataclass(frozen=True)
class EnsembleSummary:
    """Multi-seed summary after the equilibration segment.

    Attributes:
        mean: Mean of the per-seed means.
        se_between: Sample standard deviation (ddof=1) of the per-seed means,
            divided by sqrt(n_seeds).
        n_seeds: Number of seeds.
        n_equil: Number of leading points removed from each seed.
        per_seed: Block-averaging result of each seed after ``n_equil``.
    """

    mean: float
    se_between: float
    n_seeds: int
    n_equil: int
    per_seed: tuple[BlockStandardError, ...]


def _as_series(series: Sequence[float] | np.ndarray, name: str = "series") -> np.ndarray:
    x = np.asarray(series, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {x.shape}")
    if x.size < 2:
        raise ValueError(f"{name} must have at least 2 points, got {x.size}")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must contain only finite values")
    return x


def _integrated_autocorrelation_time(y: np.ndarray) -> float:
    """Sokal self-window tau for a centred series with non-zero variance."""
    n = y.size
    spectrum = np.fft.rfft(y, 2 * n)
    acf = np.fft.irfft(spectrum * np.conj(spectrum), 2 * n)[:n]
    rho = acf / acf[0]
    tau = 0.5
    for w in range(1, n):
        tau += float(rho[w])
        if w >= C_WIN * tau:
            break
    return max(tau, TAU_FLOOR)


def block_standard_error(series: Sequence[float] | np.ndarray) -> BlockStandardError:
    """Estimate the standard error of the mean by block averaging.

    The block length is ``ceil(10 * tau_int)``, where ``tau_int`` is the Sokal
    self-window integrated autocorrelation time (c_win = 5, floor 0.5). The
    trailing ``n mod block_len`` points are dropped. The standard error is the
    ddof=1 standard deviation of the block means divided by sqrt(n_blocks).

    Args:
        series: One-dimensional finite series with at least 2 points.

    Returns:
        The estimate. ``flag`` is ``"series_too_short"`` when fewer than 20
        blocks fit, and ``"zero_variance"`` for a constant series. A flagged
        result has ``se`` None.

    Raises:
        ValueError: If the series is not one-dimensional, has fewer than 2
            points or contains a non-finite value.
    """
    x = _as_series(series)
    mean = float(np.mean(x))
    if np.ptp(x) == 0.0:
        return BlockStandardError(mean, None, None, None, None, ZERO_VARIANCE)
    tau = _integrated_autocorrelation_time(x - mean)
    block_len = math.ceil(BLOCK_TAU_FACTOR * tau)
    n_blocks = x.size // block_len
    if n_blocks < MIN_BLOCKS:
        return BlockStandardError(mean, None, tau, block_len, n_blocks, SERIES_TOO_SHORT)
    block_means = x[: n_blocks * block_len].reshape(n_blocks, block_len).mean(axis=1)
    se = float(np.std(block_means, ddof=1)) / math.sqrt(n_blocks)
    return BlockStandardError(mean, se, tau, block_len, n_blocks, None)


def ensemble_summary(
    trajectories: Sequence[Sequence[float] | np.ndarray], n_equil: int
) -> EnsembleSummary:
    """Summarize independent seeds after a given equilibration segment.

    The between-seed standard error is the main result because it does not
    depend on the autocorrelation estimate.

    Args:
        trajectories: One series per independent seed; at least 2 seeds.
        n_equil: Number of leading points to remove from each seed. At least
            2 points must remain in every seed.

    Returns:
        The multi-seed summary.

    Raises:
        ValueError: If there are fewer than 2 seeds, ``n_equil`` is not a
            non-negative integer, a seed has fewer than ``n_equil + 2`` points,
            or a series is not one-dimensional or contains a non-finite value.
    """
    if isinstance(n_equil, bool) or not isinstance(n_equil, int | np.integer):
        raise ValueError(f"n_equil must be an integer, got {n_equil!r}")
    if n_equil < 0:
        raise ValueError(f"n_equil must be non-negative, got {n_equil}")
    if len(trajectories) < 2:
        raise ValueError(f"at least 2 seeds are required, got {len(trajectories)}")
    segments = []
    for k, traj in enumerate(trajectories):
        x = _as_series(traj, name=f"trajectory {k}")
        if x.size - n_equil < 2:
            raise ValueError(
                f"trajectory {k} has {x.size} points; n_equil={n_equil} leaves fewer than 2"
            )
        segments.append(x[n_equil:])
    seed_means = np.array([float(np.mean(s)) for s in segments])
    n_seeds = len(segments)
    se_between = float(np.std(seed_means, ddof=1)) / math.sqrt(n_seeds)
    return EnsembleSummary(
        mean=float(np.mean(seed_means)),
        se_between=se_between,
        n_seeds=n_seeds,
        n_equil=int(n_equil),
        per_seed=tuple(block_standard_error(s) for s in segments),
    )

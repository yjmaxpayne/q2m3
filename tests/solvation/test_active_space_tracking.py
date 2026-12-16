"""Active-space tracking between Monte Carlo steps of the embedded SQD route."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from q2m3.solvation import sqd_mc
from q2m3.sqd.exceptions import ActiveSpaceSwitchError
from tests.solvation.test_sqd_mc_pe import _config, _EmbeddedSpy, _pe_config, _Spy

REJECTED_ENERGY = 10.0  # Ha above every accepted energy, so Metropolis always rejects.


def _orbitals(first: float) -> np.ndarray:
    """Two orthonormal active orbitals; only the first one leaves the reference plane.

    The overlap with the reference ``(e1, e2)`` is diag(first, 1), so the minimum
    singular value is ``first`` and the maximum is 1.
    """
    return np.array([[first, 0.0], [0.0, 1.0], [np.sqrt(1.0 - first**2), 0.0]])


def _rotated(theta: float) -> np.ndarray:
    return _orbitals(np.cos(theta))


def _run_scripted(orbitals: list[np.ndarray], accept: list[bool]):
    """Run with the initial orbitals followed by one scripted orbital set per step."""

    def energy(n: int) -> float:
        return -2.0 - n if n == 1 or accept[n - 2] else REJECTED_ENERGY

    spy = _EmbeddedSpy(
        total_energy=energy,
        active_orbitals_lowdin=lambda n: _orbitals(1.0) if n == 1 else orbitals[n - 2],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = sqd_mc.run_sqd_solvation(_pe_config(n_mc_steps=len(orbitals)), solver=spy)
    assert result.accepted.tolist() == accept
    switch_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    return result, switch_warnings


def test_overlap_at_switch_limit_warns_without_raising():
    result, caught = _run_scripted([_orbitals(0.9)], [True])
    assert result.active_space_overlap.tolist() == [0.9]
    assert len(caught) == 1
    assert "active space" in str(caught[0].message)


def test_overlap_below_switch_limit_raises():
    with pytest.raises(ActiveSpaceSwitchError, match="active space"):
        _run_scripted([_orbitals(0.9 - 1e-6)], [True])


def test_overlap_at_warning_limit_is_silent():
    result, caught = _run_scripted([_orbitals(0.999)], [True])
    assert result.active_space_overlap.tolist() == [0.999]
    assert caught == []


def test_overlap_below_warning_limit_warns():
    result, caught = _run_scripted([_orbitals(0.999 - 1e-6)], [True])
    np.testing.assert_allclose(result.active_space_overlap, [0.999 - 1e-6], rtol=1e-12)
    assert len(caught) == 1


def test_reference_is_last_accepted_step():
    # Against the last trial the third step would read cos(0.08); against the
    # initial state it would read 1. Only the last accepted step gives cos(0.04).
    thetas = [0.04, 0.08, 0.0]
    result, caught = _run_scripted([_rotated(t) for t in thetas], [True, False, True])
    np.testing.assert_allclose(result.active_space_overlap, [np.cos(0.04)] * 3, rtol=1e-12)
    assert caught == []


class _GeometrySpy(_EmbeddedSpy):
    """Rotate the active orbitals by an angle set by the displacement of the MM sites."""

    def __init__(self) -> None:
        super().__init__(
            total_energy=lambda n: -2.0 - n if n % 2 else REJECTED_ENERGY,
        )
        self.initial: np.ndarray | None = None
        self.thetas: list[float] = []

    def __call__(self, *args, **kwargs):
        coords, _ = kwargs["environment"].qmmm_charges()
        coords = np.asarray(coords, dtype=float)
        if self.initial is None:
            self.initial = coords
        theta = 0.05 * float(np.linalg.norm(coords - self.initial))
        self.thetas.append(theta)
        self.fields["active_orbitals_lowdin"] = _rotated(theta)
        return super().__call__(*args, **kwargs)


@pytest.mark.parametrize(
    "steps",
    [dict(rotation_step=1e-9), dict(translation_step=1e-9)],
    ids=["translation", "rotation"],
)
def test_translation_and_rotation_moves_are_tracked(steps):
    spy = _GeometrySpy()
    result = sqd_mc.run_sqd_solvation(_pe_config(n_mc_steps=4, **steps), solver=spy)
    reference = spy.thetas[0]
    expected = []
    for theta, accepted in zip(spy.thetas[1:], result.accepted, strict=True):
        expected.append(abs(np.cos(theta - reference)))
        if accepted:
            reference = theta
    assert result.accepted.tolist() == [False, True, False, True]
    assert min(spy.thetas[1:]) > 1e-4  # every move changes the active space
    np.testing.assert_allclose(result.active_space_overlap, expected, rtol=1e-12)


def test_run_sqd_route_has_no_tracking():
    result = sqd_mc.run_sqd_solvation(_config(n_mc_steps=2), solver=_Spy())
    assert result.active_space_overlap is None
    assert "run_sqd" in result.provenance["active_space_tracking"]


def test_nan_overlap_raises_switch_error():
    """A non-finite Lowdin orbital gives a NaN overlap; NaN is not >= the limit, so it raises."""
    initial = SimpleNamespace(active_orbitals_lowdin=np.array([[1.0]]))
    trial = SimpleNamespace(active_orbitals_lowdin=np.array([[np.inf]]))
    with pytest.raises(ActiveSpaceSwitchError, match="nan"):
        sqd_mc._track_active_space(initial, (trial,), np.array([True]))

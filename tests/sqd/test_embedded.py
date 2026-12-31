"""Self-consistent loop of the embedded workflow."""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

from q2m3.interfaces import embedded_frame
from q2m3.interfaces.embedded_frame import ActiveSpaceSpec, FrameData, IntegralSpec
from q2m3.interfaces.polarizable_embedding import (
    FrameConvergenceError,
    InducedDipoleConvergenceError,
)
from q2m3.molecule import MoleculeConfig
from q2m3.sqd import embedded, orchestrator
from q2m3.sqd.config import ReferenceConfig
from q2m3.sqd.embedded import StepOutput, build_embedded_problem
from q2m3.sqd.exceptions import PELoopConvergenceError
from tests.sqd.conftest import _atoms, _thread_count

N_AO = 6
NELEC = (2, 2)


def _frame() -> FrameData:
    q, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(N_AO, N_AO)))
    return FrameData(q, (1, 2, 3, 4), 1, "fake", -1.0)


def test_embedded_problem_preserves_v050_positional_arguments():
    lucj, reference = object(), object()
    problem = embedded.EmbeddedProblem(
        _h2(),
        SimpleNamespace(nao=N_AO),
        _frame(),
        NELEC,
        None,
        "vacuum",
        "sqd",
        None,
        None,
        None,
        0.0,
        None,
        lucj,
        reference,
        7,
        True,
    )
    assert problem.lucj is lucj
    assert problem.reference is reference
    assert problem.seed == 7
    assert problem.allow_partial_subspace is True
    assert problem.resource_domain is None


def _independent_d0(fd: FrameData, nelec: tuple[int, int]) -> np.ndarray:
    c = fd.active_coeff
    occ = np.zeros(c.shape[1])
    occ[: nelec[0]] += 1.0
    occ[: nelec[1]] += 1.0
    return fd.core_density + c @ np.diag(occ) @ c.T


class ScriptedStep:
    """Return scripted energies and D_out = D0 + c * X; record copies of every D_in."""

    def __init__(self, energies, shifts, fail_at=None):
        self.energies, self.shifts, self.fail_at = energies, shifts, fail_at
        self.d_ins: list[np.ndarray] = []
        self.outputs: list[StepOutput] = []
        self.snapshots: list[np.ndarray] = []

    def __call__(self, problem, d_in, determinants=None):
        i = len(self.d_ins)
        self.d_ins.append(np.array(d_in, copy=True))
        if self.fail_at == i:
            raise InducedDipoleConvergenceError("scripted")
        k = min(i, len(self.energies) - 1)
        x = np.ones((N_AO, N_AO))
        d_out = _independent_d0(problem.frame_data, problem.nelec) + self.shifts[k] * x
        out = StepOutput(
            e_solver=self.energies[k],
            determinants=None,
            gamma=np.eye(4),
            d_out=d_out,  # writable on purpose: the loop must not modify it
            e_total=self.energies[k],
            components=MappingProxyType({"qm": self.energies[k]}),
        )
        self.outputs.append(out)
        self.snapshots.append(d_out.copy())
        return out


def _fake_problem(model="pe", solver="casci"):
    return SimpleNamespace(model=model, solver=solver, frame_data=_frame(), nelec=NELEC)


def _run(monkeypatch, step, **kw):
    monkeypatch.setattr(embedded, "embedded_step", step)
    return embedded._run_program(_fake_problem(**kw))


def test_fixture_reference_density_differs_from_core_density() -> None:
    fd = _frame()
    assert np.max(np.abs(_independent_d0(fd, NELEC) - fd.core_density)) > 0.1


def test_loop_starts_at_reference_density_and_feeds_back_d_out(monkeypatch) -> None:
    step = ScriptedStep([-1.0, -1.001, -1.001], [1e-2, 1e-3, 1e-3])
    stage = _run(monkeypatch, step)
    d0 = _independent_d0(_fake_problem().frame_data, NELEC)
    assert np.max(np.abs(step.d_ins[0] - d0)) <= 1e-12
    for k in range(1, len(step.d_ins)):
        assert np.array_equal(step.d_ins[k], step.snapshots[k - 1])
    assert len(stage.outputs) == len(step.d_ins) == 3


@pytest.mark.parametrize(
    ("energies", "shifts"),
    [
        pytest.param([-1.0, -1.001, -1.001 + 5e-9], [1e-2, 1e-3, 1e-3 + 5e-7], id="both-small"),
        pytest.param([-1.0, -1.0, -1.0], [1e-2, 2e-2, 2e-2 + 5e-7], id="only-delta-e-small"),
        pytest.param([-1.0, -1.1, -1.1], [1e-2, 1e-2, 1e-2], id="only-delta-d-small"),
    ],
)
def test_loop_stops_at_first_converged_iteration(monkeypatch, energies, shifts) -> None:
    step = ScriptedStep(energies, shifts)
    stage = _run(monkeypatch, step)
    assert len(step.d_ins) == 3
    assert abs(stage.last_delta_e) < 1e-8 and stage.delta_d[-1] < 1e-6


def test_loop_density_criterion_uses_last_iteration(monkeypatch) -> None:
    """An earlier small dD must not count when the last dD is large."""
    # dD = (1e-2, 0, 1e-2, 0); dE first drops below 1e-8 at iteration 3.
    step = ScriptedStep([-1.0, -1.1, -1.1], [1e-2, 1e-2, 2e-2])
    stage = _run(monkeypatch, step)
    assert stage.delta_d[1] < 1e-6 and stage.delta_d[2] >= 1e-6
    assert len(step.d_ins) == 4
    assert abs(stage.last_delta_e) < 1e-8 and stage.delta_d[-1] < 1e-6


def test_loop_needs_at_least_two_iterations(monkeypatch) -> None:
    step = ScriptedStep([-1.0], [0.0])
    stage = _run(monkeypatch, step)
    assert stage.delta_d[0] == 0.0
    assert len(step.d_ins) == 2


@pytest.mark.parametrize(
    ("energies", "shifts"),
    [
        pytest.param([-1.0, -1.1] * 8, [1e-2, 2e-2] * 8, id="oscillating"),
        pytest.param([float("nan")], [0.0], id="nan-energy"),
    ],
)
def test_loop_raises_after_fifteen_iterations(monkeypatch, energies, shifts) -> None:
    step = ScriptedStep(energies, shifts)
    with pytest.raises(PELoopConvergenceError):
        _run(monkeypatch, step)
    assert len(step.d_ins) == 15


def test_loop_propagates_induced_dipole_error(monkeypatch) -> None:
    step = ScriptedStep([-1.0, -1.1] * 8, [1e-2, 2e-2] * 8, fail_at=1)
    with pytest.raises(InducedDipoleConvergenceError) as info:
        _run(monkeypatch, step)
    assert type(info.value) is InducedDipoleConvergenceError
    assert len(step.d_ins) == 2


@pytest.mark.parametrize("model", [None, "point_charge"])
def test_fixed_environment_calls_step_once(monkeypatch, model) -> None:
    step = ScriptedStep([-1.0, -1.1], [1e-2, 2e-2])
    stage = _run(monkeypatch, step, model=model)
    d0 = _independent_d0(_fake_problem().frame_data, NELEC)
    assert len(step.d_ins) == 1
    assert np.max(np.abs(step.d_ins[0] - d0)) <= 1e-12
    assert stage.last_delta_e is None
    assert stage.single_shot_energy is None and stage.single_shot_density is None


def test_loop_does_not_modify_step_outputs(monkeypatch) -> None:
    step = ScriptedStep([-1.0, -1.001, -1.001], [1e-2, 1e-3, 1e-3])
    stage = _run(monkeypatch, step)
    assert stage.outputs == tuple(step.outputs)
    for out, snapshot in zip(step.outputs, step.snapshots, strict=True):
        assert np.array_equal(out.d_out, snapshot)


def test_single_shot_differences_are_signed(monkeypatch) -> None:
    step = ScriptedStep([-1.0, -1.25, -1.25], [3e-2, 1e-2, 1e-2])
    stage = _run(monkeypatch, step)
    assert stage.single_shot_energy == pytest.approx(-0.25, abs=1e-15)
    assert stage.single_shot_density == pytest.approx(2e-2, abs=1e-15)


def test_shared_exception_classes() -> None:
    from q2m3.solvation import sqd_mc
    from q2m3.sqd import exceptions

    assert sqd_mc.SubspaceDomainError is exceptions.SubspaceDomainError
    assert issubclass(exceptions.SubspaceDomainError, ValueError)
    assert issubclass(PELoopConvergenceError, RuntimeError)


@pytest.mark.parametrize("solver", ["hf", "casci"])
def test_real_pe_loop_converges(water_env, solver) -> None:
    pytest.importorskip("cppe")
    atoms = _atoms()[3:]
    qm = MoleculeConfig(
        "pyridine", [a for a, _ in atoms], [x.tolist() for _, x in atoms], 0, 4, 4, "sto-3g"
    )
    problem = build_embedded_problem(
        qm,
        active=ActiveSpaceSpec.contiguous(4, 4),
        environment=water_env,
        model="pe",
        frame="relaxed",
        solver=solver,
        pe_options={"iso_pol": True},
    )
    stage = embedded._run_program(problem)
    d0 = _independent_d0(problem.frame_data, problem.nelec)
    assert np.max(np.abs(stage.d_ins[0] - d0)) <= 1e-12
    assert len(stage.outputs) >= 2
    e = [out.e_total for out in stage.outputs]
    assert abs(e[-1] - e[-2]) < 1e-8
    assert np.max(np.abs(stage.outputs[-1].d_out - stage.d_ins[-1])) < 1e-6
    assert all(
        abs(e[k] - e[k - 1]) >= 1e-8
        or np.max(np.abs(stage.outputs[k].d_out - stage.d_ins[k])) >= 1e-6
        for k in range(1, len(e) - 1)
    )


SEED = 3
OSCILLATING = ([-1.0, -1.1] * 8, [1e-2, 2e-2] * 8)
FIRST_SET_CONVERGES = ([-2.0, -2.001, -2.001], [1e-2, 1e-3, 1e-3])
LAST_SET_CONVERGES = ([-2.5, -2.501, -2.501], [2e-2, 1e-3, 1e-3])


class ScriptedSQDStep:
    """Scripted SQD steps.

    Sampled call i returns a set of size (i + 1, i + 2) labelled i and an
    ``SQDResult`` stand-in with seed 100 + i. Injected calls follow the script of
    the injected set label, counted from 0 for each new run from D0.
    """

    def __init__(self, sampled, injected=None, fail_at=None):
        self.sampled, self.injected, self.fail_at = sampled, injected or {}, fail_at
        self.d_ins: list[np.ndarray] = []
        self.injected_sets: list[tuple[np.ndarray, np.ndarray] | None] = []
        self.outputs: list[StepOutput] = []
        self.snapshots: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self._n_sampled = 0
        self._run_counts: dict[int, int] = {}

    def __call__(self, problem, d_in, determinants=None):
        i = len(self.d_ins)
        self.d_ins.append(np.array(d_in, copy=True))
        self.injected_sets.append(
            None if determinants is None else tuple(np.array(s, copy=True) for s in determinants)
        )
        if self.fail_at == i:
            raise InducedDipoleConvergenceError("scripted")
        d0 = _independent_d0(problem.frame_data, problem.nelec)
        if determinants is None:
            label = k = self._n_sampled
            self._n_sampled += 1
            energies, shifts = self.sampled
            strings = (np.arange(label + 1), np.arange(label + 2))
            result = SimpleNamespace(seed=100 + label)
        else:
            label = int(determinants[0][-1])
            starts_at_d0 = np.max(np.abs(d_in - d0)) <= 1e-12
            k = 0 if starts_at_d0 else self._run_counts[label] + 1
            self._run_counts[label] = k
            energies, shifts = self.injected[label]
            strings, result = determinants, None
        k = min(k, len(energies) - 1)
        d_out = d0 + shifts[k] * np.ones((N_AO, N_AO))
        out = StepOutput(
            e_solver=energies[k],
            determinants=strings,
            gamma=np.eye(4),
            d_out=d_out,  # writable on purpose: the loop must not modify it
            e_total=energies[k],
            components=MappingProxyType({"qm": energies[k]}),
            sqd_result=result,
        )
        self.outputs.append(out)
        self.snapshots.append((d_out.copy(), strings[0].copy(), strings[1].copy()))
        return out


def _run_sqd(monkeypatch, step, model="pe"):
    monkeypatch.setattr(embedded, "embedded_step", step)
    problem = SimpleNamespace(
        model=model, solver="sqd", frame_data=_frame(), nelec=NELEC, seed=SEED
    )
    return embedded._run_program(problem)


def _two_phase_step(first=FIRST_SET_CONVERGES, last=LAST_SET_CONVERGES, fail_at=None):
    return ScriptedSQDStep(OSCILLATING, {0: first, 14: last}, fail_at=fail_at)


def _assert_injects(step, calls, label) -> None:
    for i in calls:
        injected = step.injected_sets[i]
        assert injected is not None, f"call {i} sampled instead of injecting set {label}"
        assert np.array_equal(injected[0], np.arange(label + 1))
        assert np.array_equal(injected[1], np.arange(label + 2))


def test_sqd_phase1_converges_without_freezing(monkeypatch) -> None:
    step = ScriptedSQDStep(([-1.0, -1.001, -1.001], [1e-2, 1e-3, 1e-3]))
    loop = _run_sqd(monkeypatch, step)
    assert len(step.d_ins) == 3
    assert all(s is None for s in step.injected_sets)
    assert loop.outputs == tuple(step.outputs)
    assert loop.phase1.outputs == tuple(step.outputs)
    assert loop.determinants_frozen_at is None
    assert loop.sampled_iteration == 3
    assert loop.sampled_result is step.outputs[2].sqd_result
    assert loop.freeze_sensitivity_ha is None and loop.freeze_sensitivity_reason is None
    assert loop.seeds == (100, 101, 102)
    assert loop.set_sizes == ((1, 2), (2, 3), (3, 4))


def test_sqd_phase2_freezes_first_sampled_set(monkeypatch) -> None:
    step = _two_phase_step()
    loop = _run_sqd(monkeypatch, step)
    d0 = _independent_d0(_frame(), NELEC)
    assert all(s is None for s in step.injected_sets[:15])
    _assert_injects(step, range(15, 18), 0)
    assert np.max(np.abs(step.d_ins[15] - d0)) <= 1e-12
    for k in (16, 17):
        assert np.array_equal(step.d_ins[k], step.snapshots[k - 1][0])
    assert loop.phase1.outputs == tuple(step.outputs[:15])
    assert loop.outputs == tuple(step.outputs[15:18])
    assert loop.determinants_frozen_at == 1
    assert loop.sampled_iteration == 1
    assert loop.sampled_result is step.outputs[0].sqd_result
    assert loop.phase1.seeds == tuple(range(100, 115))
    assert loop.seeds == (None, None, None)
    assert loop.set_sizes == ((1, 2),) * 3
    for out, (d_out, alpha, beta) in zip(step.outputs, step.snapshots, strict=True):
        assert np.array_equal(out.d_out, d_out)
        assert np.array_equal(out.determinants[0], alpha)
        assert np.array_equal(out.determinants[1], beta)


def test_sqd_sensitivity_reruns_last_sampled_set(monkeypatch) -> None:
    step = _two_phase_step()
    loop = _run_sqd(monkeypatch, step)
    d0 = _independent_d0(_frame(), NELEC)
    assert len(step.d_ins) == 21
    _assert_injects(step, range(18, 21), 14)
    assert np.max(np.abs(step.d_ins[18] - d0)) <= 1e-12
    expected = step.outputs[-1].e_total - step.outputs[17].e_total
    assert expected == pytest.approx(-0.5, abs=1e-12)
    assert abs(loop.freeze_sensitivity_ha - expected) <= 1e-12
    assert loop.freeze_sensitivity_reason is None
    assert loop.outputs == tuple(step.outputs[15:18])


def test_sqd_phase2_not_converged_raises(monkeypatch) -> None:
    step = _two_phase_step(first=OSCILLATING)
    with pytest.raises(PELoopConvergenceError):
        _run_sqd(monkeypatch, step)
    assert len(step.d_ins) == 30
    _assert_injects(step, range(15, 30), 0)


@pytest.mark.parametrize(
    ("last", "fail_at", "n_rerun"),
    [
        pytest.param(OSCILLATING, None, 15, id="not-converged"),
        pytest.param(LAST_SET_CONVERGES, 18, 1, id="induced-dipole"),
    ],
)
def test_sqd_sensitivity_failure_keeps_main_result(monkeypatch, last, fail_at, n_rerun) -> None:
    step = _two_phase_step(last=last, fail_at=fail_at)
    loop = _run_sqd(monkeypatch, step)
    assert len(step.d_ins) == 18 + n_rerun
    assert loop.freeze_sensitivity_ha is None
    assert isinstance(loop.freeze_sensitivity_reason, str) and loop.freeze_sensitivity_reason
    assert loop.determinants_frozen_at == 1
    assert loop.outputs == tuple(step.outputs[15:18])


def _subclasses(cls):
    for sub in cls.__subclasses__():
        yield sub
        yield from _subclasses(sub)


def _constructible(cls) -> bool:
    # ExceptionGroup and the Unicode*Error classes need more than one argument.
    try:
        return type(cls("scripted rerun failure")) is cls
    except TypeError:
        return False


# Every constructible built-in Exception class, plus the non-built-in neighbours.
OTHER_ERRORS = sorted(
    {
        cls
        for cls in (Exception, *_subclasses(Exception))
        if cls.__module__ == "builtins"
        and not issubclass(cls, InducedDipoleConvergenceError)
        and _constructible(cls)
    },
    key=lambda cls: cls.__name__,
) + [np.linalg.LinAlgError, FrameConvergenceError, PELoopConvergenceError]


@pytest.mark.parametrize("error", [pytest.param(e, id=e.__name__) for e in OTHER_ERRORS])
def test_sqd_sensitivity_propagates_other_errors(monkeypatch, error) -> None:
    """Only the dipole error is a sensitivity failure; other errors reach the caller unchanged."""
    step = _two_phase_step()
    raised = error("scripted rerun failure")

    def failing_rerun(problem, d_in, determinants=None):
        if len(step.d_ins) == 18:
            raise raised
        return step(problem, d_in, determinants)

    with pytest.raises(error, match="scripted rerun failure") as info:
        _run_sqd(monkeypatch, failing_rerun)
    assert info.value is raised
    assert type(info.value) is error
    assert len(step.d_ins) == 18
    _assert_injects(step, range(15, 18), 0)


@pytest.mark.parametrize("fail_at", [pytest.param(1, id="phase-1"), pytest.param(16, id="phase-2")])
def test_sqd_loop_propagates_induced_dipole_error(monkeypatch, fail_at) -> None:
    step = _two_phase_step(fail_at=fail_at)
    with pytest.raises(InducedDipoleConvergenceError) as info:
        _run_sqd(monkeypatch, step)
    assert type(info.value) is InducedDipoleConvergenceError
    assert len(step.d_ins) == fail_at + 1


@pytest.mark.parametrize("model", [None, "point_charge"])
def test_sqd_fixed_environment_samples_once(monkeypatch, model) -> None:
    step = _two_phase_step()
    loop = _run_sqd(monkeypatch, step, model=model)
    assert len(step.d_ins) == 1 and step.injected_sets == [None]
    assert loop.sampled_iteration == 1
    assert loop.sampled_result is step.outputs[0].sqd_result
    assert loop.determinants_frozen_at is None
    assert loop.seeds == (100,)
    assert loop.last_delta_e is None


def test_non_sqd_records_have_no_seed_or_set(monkeypatch) -> None:
    step = ScriptedStep([-1.0, -1.001, -1.001], [1e-2, 1e-3, 1e-3])
    stage = _run(monkeypatch, step)
    assert stage.seeds == (None, None, None)
    assert stage.set_sizes == (None, None, None)


@pytest.mark.sqd
def test_real_sqd_phase1_records_entry_seed(pyridine_631gs, water_env, monkeypatch) -> None:
    pytest.importorskip("cppe")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    problem = build_embedded_problem(
        pyridine_631gs,
        active=ActiveSpaceSpec.avas(("N 2py", "C 2py")),
        environment=water_env,
        model="pe",
        frame="vacuum",
        solver="sqd",
        seed=1,
    )
    threads = _thread_count()
    loop = embedded._run_program(problem)
    # A rayon pool in the parent makes later forks hang: no new parent threads.
    assert _thread_count() == threads
    assert loop.determinants_frozen_at is None, "converged in phase 1 before"
    n = len(loop.outputs)
    assert n >= 2
    assert loop.seeds == (1,) * n
    assert all(out.sqd_result is not None for out in loop.outputs)
    assert loop.sampled_iteration == n
    assert loop.sampled_result is loop.outputs[-1].sqd_result
    assert loop.set_sizes[-1] == tuple(len(s) for s in loop.outputs[-1].determinants)


def _h2() -> MoleculeConfig:
    far = _atoms()[0][1] + np.array([12.0, 0.0, 0.0])
    coords = [far.tolist(), (far + [0.74, 0.0, 0.0]).tolist()]
    return MoleculeConfig("h2", ["H", "H"], coords, 0, 2, 2, "sto-3g")


class EntryStep:
    """Stand-in step for the public entry.

    The energy of call k is ``energies[k]`` plus ``frame_shift`` on the relaxed
    frame. D_out = D0 + shifts[k] * 1. Sampled SQD calls return ``strings`` and
    a result stand-in with seed 100 + k.
    """

    def __init__(self, energies=(-1.0,), shifts=(0.0,), strings=None, frame_shift=0.0):
        self.energies, self.shifts, self.strings = energies, shifts, strings
        self.frame_shift = frame_shift
        self.calls: list[tuple] = []
        self.outputs: list[StepOutput] = []

    def __call__(self, problem, d_in, determinants=None):
        k = min(len(self.calls), len(self.energies) - 1)
        fd = problem.frame_data
        self.calls.append((problem.frame, problem.solver, fd.active_indices, np.array(d_in)))
        n_ao = problem.mol.nao
        e = self.energies[k] + (self.frame_shift if problem.frame == "relaxed" else 0.0)
        result = strings = None
        if problem.solver == "sqd":
            strings = determinants or tuple(np.array(s) for s in self.strings)
            result = SimpleNamespace(seed=100 + k, subspace_dims=tuple(map(len, strings)))
        out = StepOutput(
            e_solver=e - 0.5,
            determinants=strings,
            gamma=np.full((2, 2), 0.1 * (k + 1)),
            d_out=_independent_d0(fd, problem.nelec) + self.shifts[k] * np.ones((n_ao, n_ao)),
            e_total=e,
            components=MappingProxyType({"qm": e}),
            sqd_result=result,
        )
        self.outputs.append(out)
        return out


def _entry(monkeypatch, step, **kw):
    monkeypatch.setattr(embedded, "embedded_step", step)
    args = dict(active=ActiveSpaceSpec.contiguous(2, 2), environment=None, model=None)
    args.update(frame="vacuum", solver="casci")
    args.update(kw)
    return embedded.run_sqd_embedded(_h2(), **args)


SQD_FIELDS = (
    "sampled_iteration",
    "determinants",
    "subspace_dims",
    "full_subspace",
    "sqd_result",
    "determinants_frozen_at",
    "freeze_sensitivity_ha",
    "e_t0",
    "residual",
    "baseline_energy",
)


@pytest.mark.parametrize("solver", ["hf", "casci"])
def test_entry_maps_last_step_without_sqd_fields(monkeypatch, solver) -> None:
    from pyscf import gto, scf

    step = EntryStep()
    result = _entry(monkeypatch, step, solver=solver)
    out = step.outputs[-1]
    assert len(step.calls) == 1
    assert result.total_energy == out.e_total and result.e_solver == out.e_solver
    assert np.array_equal(result.density_in, step.calls[-1][-1])
    assert np.array_equal(result.density_out, out.d_out)
    assert np.array_equal(result.gamma, out.gamma)
    assert dict(result.components) == dict(out.components)
    for name in SQD_FIELDS:
        assert getattr(result, name) is None, name
    assert [h.seeds for h in result.history] == [(None,)]
    assert [h.set_sizes for h in result.history] == [(None,)]
    h2 = _h2()
    mol = gto.M(atom=list(zip(h2.symbols, h2.coords, strict=True)), basis="sto-3g", unit="Angstrom")
    assert abs(result.reference_scf_energy - scf.RHF(mol).run().e_tot) <= 1e-10
    assert (result.frame, result.frame_source, result.solver) == ("vacuum", "vacuum_rhf", solver)
    assert result.active_space == (2, 2, "contiguous")
    assert result.environment_polarization_ha is None and result.frame_loss_ha is None
    assert result.parameter_sources == {} and result.pe_options is None
    assert result.wall_s > 0.0


def test_entry_records_pe_history_and_environment_polarization(monkeypatch, water_env) -> None:
    pytest.importorskip("cppe")
    from q2m3.interfaces import polarizable_embedding

    seen = []
    monkeypatch.setattr(
        polarizable_embedding,
        "environment_polarization",
        lambda potential, options: seen.append(dict(options)) or -0.125,
    )
    step = EntryStep([-1.0, -1.001, -1.001], [1e-2, 1e-3, 1e-3])
    result = _entry(
        monkeypatch, step, environment=water_env, model="pe", pe_options={"iso_pol": True}
    )
    assert len(step.calls) == 3
    assert np.array_equal(result.density_in, step.calls[-1][-1])
    assert not np.array_equal(result.density_in, step.calls[0][-1])
    assert result.environment_polarization_ha == -0.125 and seen == [{"iso_pol": True}]
    (history,) = result.history
    assert history.energies == (-1.0, -1.001, -1.001)
    assert history.delta_d == pytest.approx((1e-2, 9e-3, 0.0), abs=1e-12)
    assert result.last_delta_e == pytest.approx(0.0, abs=1e-15)
    assert result.last_delta_d == history.delta_d[-1]
    assert result.single_shot_energy == pytest.approx(-0.001, abs=1e-12)
    species = water_env.molecules[0].species
    assert result.parameter_sources == {species.name: (species.source, species.pe.source)}
    assert dict(result.pe_options) == {"iso_pol": True}


def test_parameter_sources_lists_every_species(monkeypatch, water_env) -> None:
    """Each species of the environment has one entry, also after the first molecule."""
    from dataclasses import replace

    from q2m3.environment import MMEnvironment, PlacedMolecule

    first = water_env.molecules[0]
    pe_water = first.species
    classical = replace(pe_water, name="classical_water", source="test classical water", pe=None)
    assert classical.name != pe_water.name
    second = PlacedMolecule(classical, first.rotation, first.origin + np.array([0.0, 0.0, 15.0]))
    env = MMEnvironment((first, second))
    result = _entry(monkeypatch, EntryStep(), environment=env, model="point_charge")
    assert dict(result.parameter_sources) == {
        pe_water.name: (pe_water.source, pe_water.pe.source),
        classical.name: ("test classical water", None),
    }


FULL = ([1, 2], [1, 2])


def test_sqd_full_subspace_result(monkeypatch) -> None:
    step = EntryStep(strings=FULL)
    result = _entry(monkeypatch, step, solver="sqd", seed=5)
    assert result.subspace_dims == (2, 2) and result.full_subspace is True
    assert result.sqd_result is step.outputs[0].sqd_result
    assert result.sampled_iteration == 1 and result.determinants_frozen_at is None
    assert all(np.array_equal(a, b) for a, b in zip(result.determinants, FULL, strict=True))
    assert [h.seeds for h in result.history] == [(100,)]
    assert [h.set_sizes for h in result.history] == [((2, 2),)]


@pytest.mark.parametrize(
    "strings",
    [
        pytest.param(([1], [1, 2]), id="alpha-partial"),
        pytest.param(([1, 2], [2]), id="beta-partial"),
    ],
)
def test_partial_subspace_raises_by_default(monkeypatch, strings) -> None:
    from q2m3.sqd.exceptions import SubspaceDomainError

    with pytest.raises(SubspaceDomainError):
        _entry(monkeypatch, EntryStep(strings=strings), solver="sqd")


def test_partial_subspace_allowed_returns_result(monkeypatch) -> None:
    step = EntryStep(strings=([1, 2], [2]))
    result = _entry(monkeypatch, step, solver="sqd", allow_partial_subspace=True)
    assert result.subspace_dims == (2, 1) and result.full_subspace is False
    assert result.total_energy == step.outputs[-1].e_total


class _GrowingStrings(EntryStep):
    """Call 1 returns a partial set; later calls return the full set."""

    def __call__(self, problem, d_in, determinants=None):
        self.strings = ([1, 2], [2]) if not self.calls else FULL
        return super().__call__(problem, d_in, determinants)


def test_sqd_subspace_dims_follow_last_step(monkeypatch, water_env) -> None:
    """The public set sizes come from the last step, not from the first step."""
    pytest.importorskip("cppe")
    from q2m3.interfaces import polarizable_embedding

    monkeypatch.setattr(polarizable_embedding, "environment_polarization", lambda p, o: 0.0)
    monkeypatch.setattr(
        embedded, "_environment_operator", lambda p, d: np.zeros((p.mol.nao, p.mol.nao))
    )
    step = _GrowingStrings([-1.0, -1.001, -1.001], [1e-2, 1e-3, 1e-3], strings=FULL)
    result = _entry(monkeypatch, step, environment=water_env, model="pe", solver="sqd")
    assert len(step.calls) == 3
    assert tuple(map(len, step.outputs[0].determinants)) == (2, 1)
    assert result.subspace_dims == (2, 2) and result.full_subspace is True


class _ShrinkingStrings(EntryStep):
    """Call 1 returns the full set; later calls return a partial set."""

    def __call__(self, problem, d_in, determinants=None):
        self.strings = FULL if not self.calls else ([1, 2], [2])
        return super().__call__(problem, d_in, determinants)


def test_sqd_subspace_check_reads_last_step_set(monkeypatch, water_env) -> None:
    """A larger earlier set does not make the last step's partial set acceptable."""
    pytest.importorskip("cppe")
    from q2m3.interfaces import polarizable_embedding
    from q2m3.sqd.exceptions import SubspaceDomainError

    monkeypatch.setattr(polarizable_embedding, "environment_polarization", lambda p, o: 0.0)
    monkeypatch.setattr(
        embedded, "_environment_operator", lambda p, d: np.zeros((p.mol.nao, p.mol.nao))
    )
    step = _ShrinkingStrings([-1.0, -1.001, -1.001], [1e-2, 1e-3, 1e-3], strings=FULL)
    with pytest.raises(SubspaceDomainError, match=r"\(2, 1\)"):
        _entry(monkeypatch, step, environment=water_env, model="pe", solver="sqd")
    assert len(step.calls) == 3
    assert tuple(map(len, step.outputs[0].determinants)) == (2, 2)


def test_sqd_phase2_subspace_dims_follow_frozen_set(monkeypatch, water_env) -> None:
    """Phase 2 freezes the first sampled set; the public set sizes are its sizes."""
    pytest.importorskip("cppe")
    from q2m3.interfaces import polarizable_embedding

    monkeypatch.setattr(polarizable_embedding, "environment_polarization", lambda p, o: 0.0)
    monkeypatch.setattr(
        embedded, "_environment_operator", lambda p, d: np.zeros((p.mol.nao, p.mol.nao))
    )
    energies = [-1.0, -1.1] * 7 + [-1.0] + [-2.0, -2.001, -2.001]
    shifts = [1e-2, 2e-2] * 7 + [1e-2] + [1e-2, 1e-3, 1e-3]
    step = _GrowingStrings(energies, shifts, strings=FULL)
    result = _entry(
        monkeypatch,
        step,
        environment=water_env,
        model="pe",
        solver="sqd",
        allow_partial_subspace=True,
    )
    assert result.determinants_frozen_at == 1
    assert tuple(map(len, step.outputs[0].determinants)) == (2, 1)
    assert tuple(map(len, step.outputs[14].determinants)) == (2, 2)
    assert result.subspace_dims == (2, 1) and result.full_subspace is False


class _PhaseStrings(EntryStep):
    """Sampled call 0 returns ``first``, sampled call 14 returns ``last``, others the full set."""

    def __init__(self, energies, shifts, first, last):
        super().__init__(energies, shifts, strings=FULL)
        self.first, self.last = first, last

    def __call__(self, problem, d_in, determinants=None):
        self.strings = {0: self.first, 14: self.last}.get(len(self.calls), FULL)
        return super().__call__(problem, d_in, determinants)


@pytest.mark.parametrize(
    ("first", "last"),
    [
        pytest.param(([1, 2], [2]), FULL, id="frozen-partial"),
        pytest.param(FULL, ([1, 2], [2]), id="frozen-full"),
    ],
)
def test_sqd_phase2_subspace_check_reads_frozen_set(monkeypatch, water_env, first, last) -> None:
    """By default, the frozen phase-2 set alone decides acceptance.

    The last phase-1 set has the other size. A check that reads it, or that
    combines it with the frozen set, gives the other verdict for one parameter.
    """
    pytest.importorskip("cppe")
    from q2m3.interfaces import polarizable_embedding
    from q2m3.sqd.exceptions import SubspaceDomainError

    monkeypatch.setattr(polarizable_embedding, "environment_polarization", lambda p, o: 0.0)
    monkeypatch.setattr(
        embedded, "_environment_operator", lambda p, d: np.zeros((p.mol.nao, p.mol.nao))
    )
    energies = [-1.0, -1.1] * 7 + [-1.0] + [-2.0, -2.001, -2.001]
    shifts = [1e-2, 2e-2] * 7 + [1e-2] + [1e-2, 1e-3, 1e-3]
    step = _PhaseStrings(energies, shifts, first, last)
    kw = dict(environment=water_env, model="pe", solver="sqd")
    if first == FULL:
        result = _entry(monkeypatch, step, **kw)
        assert result.determinants_frozen_at == 1
        assert result.subspace_dims == (2, 2) and result.full_subspace is True
    else:
        with pytest.raises(SubspaceDomainError, match=r"\(2, 1\)"):
            _entry(monkeypatch, step, **kw)
    assert tuple(map(len, step.outputs[0].determinants)) == tuple(map(len, first))
    assert tuple(map(len, step.outputs[14].determinants)) == tuple(map(len, last))
    assert len(step.calls) == 20  # 15 phase-1, 3 phase-2 and 2 rerun steps ran before the check


def test_frame_loss_requires_model(monkeypatch) -> None:
    step = EntryStep()
    with pytest.raises(ValueError, match="report_frame_loss"):
        _entry(monkeypatch, step, report_frame_loss=True)
    assert step.calls == []


@pytest.mark.parametrize("frame", ["vacuum", "relaxed"])
def test_frame_loss_is_vacuum_minus_relaxed(monkeypatch, water_env, frame) -> None:
    step = EntryStep(frame_shift=-0.25)
    kw = dict(environment=water_env, model="point_charge", frame=frame, report_frame_loss=True)
    result = _entry(monkeypatch, step, **kw)
    assert sorted(c[0] for c in step.calls) == ["relaxed", "vacuum"]
    assert {c[1] for c in step.calls} == {"casci"}
    assert {len(c[2]) for c in step.calls} == {2}
    assert result.frame_loss_ha == pytest.approx(0.25, abs=1e-15)
    assert result.total_energy == (-1.25 if frame == "relaxed" else -1.0)


class _FrameStrings(EntryStep):
    """Full set on the vacuum frame, partial set on the relaxed frame."""

    def __call__(self, problem, d_in, determinants=None):
        self.strings = FULL if problem.frame == "vacuum" else ([1, 2], [2])
        return super().__call__(problem, d_in, determinants)


def test_frame_loss_other_frame_partial_subspace_raises(monkeypatch, water_env) -> None:
    """The other frame of the frame loss is also checked for a full subspace."""
    from q2m3.sqd.exceptions import SubspaceDomainError

    step = _FrameStrings(strings=FULL)
    kw = dict(environment=water_env, model="point_charge", solver="sqd", report_frame_loss=True)
    with pytest.raises(SubspaceDomainError):
        _entry(monkeypatch, step, **kw)
    assert sorted(c[0] for c in step.calls) == ["relaxed", "vacuum"]


class _OtherFramePhases(EntryStep):
    """Vacuum: full set. Relaxed call 0 returns ``first``, relaxed call 14 ``last``."""

    def __init__(self, energies, shifts, first, last):
        super().__init__(energies, shifts, strings=FULL)
        self.first, self.last = first, last

    def __call__(self, problem, d_in, determinants=None):
        n = sum(c[0] == "relaxed" for c in self.calls)
        relaxed = {0: self.first, 14: self.last} if problem.frame == "relaxed" else {}
        self.strings = relaxed.get(n, FULL)
        return super().__call__(problem, d_in, determinants)


@pytest.mark.parametrize(
    ("first", "last"),
    [
        pytest.param(FULL, ([1, 2], [2]), id="other-frozen-full"),
        pytest.param(([1, 2], [2]), FULL, id="other-frozen-partial"),
    ],
)
def test_frame_loss_other_frame_check_reads_frozen_set(monkeypatch, water_env, first, last) -> None:
    """The other frame is checked on the set of its main result, the frozen set.

    Its last phase-1 set has the other size, so a check that reads it, or that
    combines it with the frozen set, gives the other verdict for one parameter.
    """
    pytest.importorskip("cppe")
    from q2m3.interfaces import polarizable_embedding
    from q2m3.sqd.exceptions import SubspaceDomainError

    monkeypatch.setattr(polarizable_embedding, "environment_polarization", lambda p, o: 0.0)
    monkeypatch.setattr(
        embedded, "_environment_operator", lambda p, d: np.zeros((p.mol.nao, p.mol.nao))
    )
    # Vacuum converges in calls 0-1; relaxed runs 15 phase-1, 3 phase-2 and 2 rerun steps.
    energies = [-1.0, -1.0] + [-1.0, -1.1] * 7 + [-1.0] + [-2.0, -2.001, -2.001]
    shifts = [0.0, 0.0] + [1e-2, 2e-2] * 7 + [1e-2] + [1e-2, 1e-3, 1e-3]
    step = _OtherFramePhases(energies, shifts, first, last)
    kw = dict(environment=water_env, model="pe", solver="sqd", report_frame_loss=True)
    if first == FULL:
        result = _entry(monkeypatch, step, **kw)
        assert result.subspace_dims == (2, 2) and result.full_subspace is True
        assert result.frame_loss_ha == pytest.approx(-1.0 - (-2.001), abs=1e-12)
    else:
        with pytest.raises(SubspaceDomainError, match=r"\(2, 1\)"):
            _entry(monkeypatch, step, **kw)
    relaxed = [o for c, o in zip(step.calls, step.outputs, strict=True) if c[0] == "relaxed"]
    assert len(relaxed) == 20
    assert tuple(map(len, relaxed[0].determinants)) == tuple(map(len, first))
    assert tuple(map(len, relaxed[14].determinants)) == tuple(map(len, last))


class _GridStrings(EntryStep):
    """Target frame: sampled call 0 returns ``first``, later calls ``later``.

    The non-target frame always returns the full set.
    """

    def __init__(self, energies, shifts, target, first, later):
        super().__init__(energies, shifts, strings=FULL)
        self.target, self.first, self.later = target, first, later

    def __call__(self, problem, d_in, determinants=None):
        n = sum(c[0] == self.target for c in self.calls)
        on_target = problem.frame == self.target
        self.strings = (self.first if n == 0 else self.later) if on_target else FULL
        return super().__call__(problem, d_in, determinants)


_PARTIAL = ([1, 2], [2])
# Phase 1 converges at call 3.
_CONVERGED = ([-1.0, -1.001, -1.001], [1e-2, 1e-3, 1e-3])
# 15 phase-1 steps do not converge; 3 phase-2 steps and 2 rerun steps converge.
_FROZEN = (
    [-1.0, -1.1] * 7 + [-1.0] + [-2.0, -2.001, -2.001] + [-2.001, -2.001],
    [1e-2, 2e-2] * 7 + [1e-2] + [1e-2, 1e-3, 1e-3] + [1e-3, 1e-3],
)


@pytest.mark.parametrize("direction", ["grows", "shrinks"])
@pytest.mark.parametrize("path", ["converged", "frozen"])
@pytest.mark.parametrize("role", ["main", "other"])
def test_subspace_check_reads_main_result_set(
    monkeypatch, water_env, role, path, direction
) -> None:
    """Each frame is checked on the set of its own main result.

    The main result uses the last step's set when phase 1 converges, and the
    frozen first set otherwise. The other candidate set (the first step, or
    the last phase-1 step) has the other size in every case, so a check that
    reads it, combines it, or takes the largest or smallest set gives the
    other verdict for at least one case.
    """
    pytest.importorskip("cppe")
    from q2m3.interfaces import polarizable_embedding
    from q2m3.sqd.exceptions import SubspaceDomainError

    monkeypatch.setattr(polarizable_embedding, "environment_polarization", lambda p, o: 0.0)
    monkeypatch.setattr(
        embedded, "_environment_operator", lambda p, d: np.zeros((p.mol.nao, p.mol.nao))
    )
    target = "vacuum" if role == "main" else "relaxed"
    first, later = (_PARTIAL, FULL) if direction == "grows" else (FULL, _PARTIAL)
    energies, shifts = _CONVERGED if path == "converged" else _FROZEN
    # The non-target frame converges in 2 steps on the full set.
    if role == "main":
        energies, shifts = energies + [-1.0, -1.0], shifts + [0.0, 0.0]
    else:
        energies, shifts = [-1.0, -1.0] + energies, [0.0, 0.0] + shifts
    step = _GridStrings(energies, shifts, target, first, later)
    kw = dict(environment=water_env, model="pe", solver="sqd", report_frame_loss=True)
    full = (direction == "grows") == (path == "converged")
    e_target = -1.001 if path == "converged" else -2.001
    if full:
        result = _entry(monkeypatch, step, **kw)
        assert result.subspace_dims == (2, 2) and result.full_subspace is True
        e_vac, e_rel = (e_target, -1.0) if role == "main" else (-1.0, e_target)
        assert result.frame_loss_ha == pytest.approx(e_vac - e_rel, abs=1e-12)
        if role == "main":
            assert result.determinants_frozen_at == (1 if path == "frozen" else None)
    else:
        with pytest.raises(SubspaceDomainError, match=r"\(2, 1\)"):
            _entry(monkeypatch, step, **kw)

    def dims(o):
        return tuple(map(len, o.determinants))

    outs = [o for c, o in zip(step.calls, step.outputs, strict=True) if c[0] == target]
    if path == "converged":
        assert len(outs) == 3
        main_set, other_candidate = dims(outs[-1]), dims(outs[0])
    else:
        assert len(outs) == 20
        assert [dims(o) for o in outs[15:18]] == [dims(outs[0])] * 3
        main_set, other_candidate = dims(outs[0]), dims(outs[14])
    assert main_set == ((2, 2) if full else (2, 1))
    assert other_candidate == ((2, 1) if full else (2, 2))


def test_real_frame_loss_matches_two_entry_calls(water_env) -> None:
    atoms = _atoms()[3:]
    qm = MoleculeConfig(
        "pyridine", [a for a, _ in atoms], [x.tolist() for _, x in atoms], 0, 4, 4, "sto-3g"
    )
    kw = dict(active=ActiveSpaceSpec.contiguous(4, 4), environment=water_env)
    kw.update(model="point_charge", solver="hf")
    result = embedded.run_sqd_embedded(qm, frame="vacuum", report_frame_loss=True, **kw)
    relaxed = embedded.run_sqd_embedded(qm, frame="relaxed", **kw)
    expected = result.total_energy - relaxed.total_energy
    assert expected > 1e-6
    assert abs(result.frame_loss_ha - expected) <= 1e-10


def _symmetric_operator(seen):
    """Stand-in for V(D_in) that depends on D_in; record a copy of every D_in."""

    def operator(problem, d_in):
        seen.append(np.array(d_in, copy=True))
        return 0.05 * (d_in + d_in.T)

    return operator


def _independent_t0(d_in, **kw):
    """Exact CASCI energy and integrals at V = 0.05 (D_in + D_in^T), computed without the entry."""
    from pyscf import fci

    from q2m3.interfaces.embedded_frame import active_integrals

    problem = build_embedded_problem(_h2(), frame="vacuum", **kw)
    v = 0.05 * (d_in + d_in.T)
    h1, h2, vacuum_core, delta_core = active_integrals(
        problem.mol, problem.frame_data, v, problem.delta_nuclear
    )
    e_core = vacuum_core + delta_core
    energy = fci.direct_spin1.FCI().kernel(h1, h2, 2, (1, 1), ecore=e_core)[0]
    return energy, h1, e_core


class SentinelBaselineStep(EntryStep):
    """EntryStep whose SQD result stand-ins carry a wrong baseline of -99 Ha."""

    def __call__(self, problem, d_in, determinants=None):
        out = super().__call__(problem, d_in, determinants)
        if out.sqd_result is not None:
            out.sqd_result.baseline_energy = -99.0
        return out


def _pe_sqd_entry(monkeypatch, water_env, strings, seen, **kw):
    pytest.importorskip("cppe")
    from q2m3.interfaces import polarizable_embedding

    monkeypatch.setattr(polarizable_embedding, "environment_polarization", lambda p, o: 0.0)
    monkeypatch.setattr(embedded, "_environment_operator", _symmetric_operator(seen))
    step = SentinelBaselineStep([-1.0, -1.001, -1.001], [1e-2, 1e-3, 1e-3], strings=strings)
    result = _entry(monkeypatch, step, environment=water_env, model="pe", solver="sqd", **kw)
    return step, result


def _pe_kw(water_env):
    return dict(
        active=ActiveSpaceSpec.contiguous(2, 2), environment=water_env, model="pe", solver="sqd"
    )


def test_sqd_t0_and_residual_use_last_step_integrals(monkeypatch, water_env) -> None:
    seen: list[np.ndarray] = []
    step, result = _pe_sqd_entry(monkeypatch, water_env, FULL, seen)
    assert len(step.calls) == 3 and result.full_subspace is True
    last, first = step.calls[-1][-1], step.calls[0][-1]
    expected = _independent_t0(last, **_pe_kw(water_env))[0]
    # Premise: the first-step V gives a different T0, and E_total differs from E_solver.
    assert abs(_independent_t0(first, **_pe_kw(water_env))[0] - expected) > 1e-6
    assert result.total_energy - result.e_solver == pytest.approx(0.5, abs=1e-12)
    assert [np.array_equal(d, last) for d in seen] == [True]
    assert abs(result.e_t0 - expected) <= 1e-10
    assert result.residual == result.e_solver - result.e_t0


def test_partial_subspace_baseline_uses_last_step_integrals(monkeypatch, water_env) -> None:
    calls = []

    def fake_reference(h1, h2, e_core, **kw):
        calls.append((np.array(h1), e_core, kw))
        return SimpleNamespace(energy=-7.0, tier="T0", method="exact_casci")

    monkeypatch.setattr(embedded, "run_reference", fake_reference)
    seen: list[np.ndarray] = []
    step, result = _pe_sqd_entry(
        monkeypatch, water_env, ([1, 2], [2]), seen, allow_partial_subspace=True, seed=4
    )
    _, h1, e_core = _independent_t0(step.calls[-1][-1], **_pe_kw(water_env))
    assert result.full_subspace is False and len(calls) == 1
    got_h1, got_core, got_kw = calls[0]
    assert np.allclose(got_h1, h1, rtol=0, atol=1e-12) and abs(got_core - e_core) <= 1e-12
    assert (got_kw["norb"], got_kw["nelec"], got_kw["seed"]) == (2, (1, 1), 4)
    assert result.baseline_energy == -7.0
    assert result.sqd_result.seed == 102 and result.history[-1].seeds[-1] == 102
    assert result.e_t0 is not None and result.residual == result.e_solver - result.e_t0


def test_full_subspace_has_no_baseline(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(embedded, "run_reference", lambda *a, **k: calls.append(a))
    result = _entry(monkeypatch, EntryStep(strings=FULL), solver="sqd")
    assert calls == [] and result.baseline_energy is None
    assert result.e_t0 is not None and result.residual == result.e_solver - result.e_t0


def test_real_partial_subspace_baseline_matches_casci(monkeypatch) -> None:
    from pyscf import fci

    from q2m3.interfaces.embedded_frame import active_integrals

    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    threads = _thread_count()
    step = EntryStep(strings=([1, 2], [2]))
    result = _entry(monkeypatch, step, solver="sqd", allow_partial_subspace=True)
    assert _thread_count() == threads
    problem = build_embedded_problem(
        _h2(),
        active=ActiveSpaceSpec.contiguous(2, 2),
        environment=None,
        model=None,
        frame="vacuum",
        solver="sqd",
    )
    h1, h2, vacuum_core, delta_core = active_integrals(
        problem.mol, problem.frame_data, np.zeros((problem.mol.nao,) * 2), 0.0
    )
    expected = fci.direct_spin1.FCI().kernel(h1, h2, 2, (1, 1), ecore=vacuum_core + delta_core)[0]
    assert abs(result.baseline_energy - expected) <= 1e-10
    assert abs(result.e_t0 - expected) <= 1e-10


def test_partial_subspace_baseline_reports_tier_and_method(monkeypatch, water_env) -> None:
    sentinel = SimpleNamespace(energy=-7.0, tier="T1", method="sentinel_hci")
    monkeypatch.setattr(embedded, "run_reference", lambda *a, **k: sentinel)
    seen: list[np.ndarray] = []
    _, result = _pe_sqd_entry(
        monkeypatch, water_env, ([1, 2], [2]), seen, allow_partial_subspace=True
    )
    assert (result.baseline_tier, result.baseline_method) == ("T1", "sentinel_hci")
    full = _entry(monkeypatch, EntryStep(strings=FULL), solver="sqd")
    casci = _entry(monkeypatch, EntryStep(), solver="casci")
    for other in (full, casci):
        assert (other.baseline_tier, other.baseline_method) == (None, None)


# Self-consistent results against PySCF PE-CASCI on the same frame orbitals.
REF_TOL_HA = 1e-8
REF_TOL_DENSITY = 1e-6
SINGLE_SHOT_MIN = 1e-5
# H3O+ (Angstrom); the PE water accepts an H-bond from H1 at H...O = 1.70 Angstrom.
H3O = np.array([[0.0, 0.0, 0.1], [0.0, 0.95, -0.25], [0.82, -0.47, -0.25], [-0.82, -0.47, -0.25]])
H3O_CONTACT = 1.70


def _rand_rot(rng) -> np.ndarray:
    """Proper rotation from a normalized Gaussian quaternion."""
    q = rng.normal(size=4)
    a, b, c, d = q / np.linalg.norm(q)
    return np.array(
        [
            [a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
            [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
            [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d],
        ]
    )


def _water(rotation, o_position):
    """PE water rotated about its O atom, with the O atom at ``o_position``."""
    from q2m3.environment import PE_WATER_PNA6W1, PlacedMolecule

    origin = np.asarray(o_position) - rotation @ PE_WATER_PNA6W1.local_coords[0]
    return PlacedMolecule(PE_WATER_PNA6W1, rotation, origin)


def _shell_waters(qm_xyz, n, rng, r_shell=(3.0, 3.6), min_qm=2.1, min_oo=2.6):
    """Place n waters on a shell around ``qm_xyz`` without clashes (rejection sampling)."""
    out: list = []
    cen = qm_xyz.mean(axis=0)
    while len(out) < n:
        anchor = qm_xyz[rng.integers(len(qm_xyz))]
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        if np.dot(anchor - cen, d) < 0:
            d = -d
        water = _water(_rand_rot(rng), anchor + d * rng.uniform(*r_shell))
        w = water.coords
        if np.min(np.linalg.norm(w[:, None] - qm_xyz[None], axis=2)) < min_qm:
            continue
        if any(np.linalg.norm(w[0] - x.coords[0]) < min_oo for x in out):
            continue
        out.append(water)
    return out


def _h3o_contact():
    """H3O+ (4 electrons in 4 orbitals) STO-3G and one PE water at H...O = 1.70 Angstrom."""
    from q2m3.environment import MMEnvironment

    u = (H3O[1] - H3O[0]) / np.linalg.norm(H3O[1] - H3O[0])
    water = _water(_rand_rot(np.random.default_rng(3)), H3O[1] + H3O_CONTACT * u)
    qm = MoleculeConfig("h3o", ["O", "H", "H", "H"], H3O.tolist(), 1, 4, 4, "sto-3g")
    return qm, MMEnvironment((water,))


def _pyridinium_shell():
    """Pyridinium (N-H at 1.01 Angstrom) in 6-31G* and 8 shell waters (seed 7)."""
    from q2m3.environment import MMEnvironment

    atoms = _atoms()[3:]
    xyz = np.array([x for _, x in atoms])
    u = xyz[0] - xyz.mean(axis=0)
    xyz = np.vstack([xyz, xyz[0] + 1.01 * u / np.linalg.norm(u)])
    symbols = [a for a, _ in atoms] + ["H"]
    qm = MoleculeConfig("pyridinium", symbols, xyz.tolist(), 1, 6, 6, "6-31g*")
    return qm, MMEnvironment(tuple(_shell_waters(xyz, 8, np.random.default_rng(7))))


def _pe_entry(monkeypatch, qm, active, env, frame, solver, **kw):
    """Run the public PE entry and keep the problem it built (same frame orbitals)."""
    built = []
    build = embedded.build_embedded_problem

    def recording_build(*a, **k):
        built.append(build(*a, **k))
        return built[-1]

    monkeypatch.setattr(embedded, "build_embedded_problem", recording_build)
    result = embedded.run_sqd_embedded(
        qm, active=active, environment=env, model="pe", frame=frame, solver=solver, **kw
    )
    return result, built[0]


def _pyscf_pe_casci(problem, tmp_path):
    """PySCF PE-CASCI energy and AO 1-RDM on the frame orbitals of ``problem``."""
    from pyscf import mcscf, scf
    from pyscf.solvent import pol_embed

    from q2m3.interfaces.polarizable_embedding import _write_potfile

    path = tmp_path / "environment.pot"
    _write_potfile(problem.pe_potential, path)
    fd = problem.frame_data
    act = list(fd.active_indices)
    rest = [i for i in range(fd.mo_coeff.shape[1]) if i >= fd.n_core and i not in act]
    mo = fd.mo_coeff[:, list(range(fd.n_core)) + act + rest]
    mc = mcscf.CASCI(scf.RHF(problem.mol), len(act), problem.nelec)
    mc = pol_embed.pe_for_casci(mc, {"potfile": str(path)})
    mc.with_solvent.conv_tol = 1e-12
    mc.with_solvent.max_cycle = 200
    mc.fcisolver.conv_tol = 1e-12
    mc.verbose = 0
    mc.kernel(mo)
    return float(mc.e_tot), np.asarray(mc.make_rdm1())


def _assert_density(result, ref) -> None:
    diff = float(np.max(np.abs(result.density_out - ref[1])))
    print(f"max|D - D_ref| = {diff:.3e}")
    assert diff <= REF_TOL_DENSITY


def _assert_energy(result, ref) -> None:
    diff = result.total_energy - ref[0]
    print(f"E - E_ref = {diff:.3e} Ha")
    assert abs(diff) <= REF_TOL_HA


def _assert_solver(result, solver) -> None:
    if solver == "sqd":
        assert result.sqd_result is not None
        assert result.sqd_result.seed == 1
    else:
        assert result.sqd_result is None


def _assert_discriminating(result) -> None:
    print(f"single-shot density difference = {result.single_shot_density}")
    assert result.single_shot_density >= SINGLE_SHOT_MIN


def _fixture_a(monkeypatch, pyridine, water_env, tmp_path):
    """S66 #18 pyridine, 6-31G*, vacuum frame, AVAS (6e,6o), solver "casci"."""
    pytest.importorskip("cppe")
    active = ActiveSpaceSpec.avas(("N 2py", "C 2py"))
    result, problem = _pe_entry(monkeypatch, pyridine, active, water_env, "vacuum", "casci")
    return result, _pyscf_pe_casci(problem, tmp_path)


def _fixture_b(monkeypatch, tmp_path):
    """H3O+ (4 electrons in 4 orbitals) STO-3G + 1 PE water, vacuum frame, "sqd", seed 1."""
    pytest.importorskip("cppe")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    qm, env = _h3o_contact()
    threads = _thread_count()
    result, problem = _pe_entry(
        monkeypatch, qm, ActiveSpaceSpec.contiguous(4, 4), env, "vacuum", "sqd", seed=1
    )
    # A rayon pool in the parent makes later forks hang: no new parent threads.
    assert _thread_count() == threads
    return result, _pyscf_pe_casci(problem, tmp_path)


def test_casci_pe_loop_matches_pyscf_pe_casci(
    monkeypatch, pyridine_631gs, water_env, tmp_path
) -> None:
    result, ref = _fixture_a(monkeypatch, pyridine_631gs, water_env, tmp_path)
    _assert_solver(result, "casci")
    _assert_density(result, ref)
    _assert_energy(result, ref)
    _assert_discriminating(result)


@pytest.mark.sqd
def test_sqd_pe_loop_matches_pyscf_pe_casci(monkeypatch, tmp_path) -> None:
    result, ref = _fixture_b(monkeypatch, tmp_path)
    assert result.full_subspace is True, "fixture B must span the full CI space"
    _assert_solver(result, "sqd")
    _assert_density(result, ref)
    _assert_energy(result, ref)
    _assert_discriminating(result)


def test_relaxed_frame_pe_loop_matches_pyscf_pe_casci(monkeypatch, tmp_path) -> None:
    pytest.importorskip("cppe")
    qm, env = _pyridinium_shell()
    active = ActiveSpaceSpec.avas(("N 2py", "C 2py"))
    result, problem = _pe_entry(monkeypatch, qm, active, env, "relaxed", "casci")
    ref = _pyscf_pe_casci(problem, tmp_path)
    assert result.sqd_result is None
    _assert_density(result, ref)
    _assert_energy(result, ref)


# Public-entry acceptance: SQD entry identity, frame options and reproducibility.
FRAME_LOSS_MIN_HA = 1e-4
REPEAT_TOL_HA = 1e-10
AVAS_PI = ActiveSpaceSpec.avas(("N 2py", "C 2py"))


def _entry_with_problem(monkeypatch, qm, **kw):
    """Run ``run_sqd_embedded`` and keep the first problem it built."""
    built = []
    build = embedded.build_embedded_problem

    def recording_build(*a, **k):
        built.append(build(*a, **k))
        return built[-1]

    monkeypatch.setattr(embedded, "build_embedded_problem", recording_build)
    return embedded.run_sqd_embedded(qm, **kw), built[0]


def _single_blas_thread(monkeypatch) -> None:
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")


def _pyscf_qmmm_rhf(problem, environment) -> float:
    """PySCF QM/MM RHF total energy with the point charges of ``environment``."""
    from pyscf import qmmm, scf

    coords, charges = (np.asarray(a, dtype=float) for a in environment.qmmm_charges())
    mf = qmmm.mm_charge(scf.RHF(problem.mol), coords, charges, unit="Angstrom")
    mf.conv_tol, mf.verbose = 1e-12, 0
    mf.kernel()
    assert mf.converged
    return float(mf.e_tot)


def _pyscf_pe_rhf(problem, tmp_path) -> float:
    """PySCF PE-RHF total energy with the potential of ``problem``."""
    from pyscf import scf
    from pyscf.solvent import pol_embed

    from q2m3.interfaces.polarizable_embedding import _write_potfile

    path = tmp_path / "environment.pot"
    _write_potfile(problem.pe_potential, path)
    mf = pol_embed.pe_for_scf(scf.RHF(problem.mol), {"potfile": str(path)})
    mf.conv_tol, mf.verbose = 1e-12, 0
    mf.with_solvent.conv_tol = 1e-12
    mf.kernel()
    assert mf.converged
    return float(mf.e_tot)


@pytest.mark.sqd
def test_sqd_entry_reports_subspace_and_matches_pyscf(monkeypatch, tmp_path) -> None:
    result, ref = _fixture_b(monkeypatch, tmp_path)
    _assert_energy(result, ref)
    # Bypassing the SQD entry keeps the energy but loses the subspace fields.
    assert result.subspace_dims == (6, 6)
    assert result.full_subspace is True


@pytest.mark.sqd
@pytest.mark.parametrize("model", [None, "point_charge"], ids=["none", "point_charge"])
def test_vacuum_frame_matches_run_sqd_t0(monkeypatch, model) -> None:
    from q2m3.sqd.orchestrator import run_sqd

    _single_blas_thread(monkeypatch)
    qm, env = _h3o_contact()
    env = env if model else None
    threads = _thread_count()
    result = embedded.run_sqd_embedded(
        qm,
        active=ActiveSpaceSpec.contiguous(4, 4),
        environment=env,
        model=model,
        frame="vacuum",
        solver="casci",
    )
    mm = {}
    if model:
        coords, charges = (np.asarray(a, dtype=float) for a in env.qmmm_charges())
        mm = dict(mm_coords=coords, mm_charges=charges, embedding_mode="full_oneelectron")
    t0 = run_sqd(
        list(qm.symbols),
        np.asarray(qm.coords, dtype=float),
        active_electrons=4,
        active_orbitals=4,
        charge=1,
        basis="sto-3g",
        mode="reference_only",
        verbose=False,
        **mm,
    )
    assert t0.baseline_tier == "T0"
    diff = result.total_energy - t0.baseline_energy
    print(f"E - E_T0(run_sqd) = {diff:.3e} Ha")
    assert abs(diff) <= REF_TOL_HA
    assert _thread_count() == threads


@pytest.mark.parametrize("model", ["point_charge", "pe"])
def test_relaxed_hf_matches_pyscf_rhf(
    monkeypatch, pyridine_631gs, water_env, tmp_path, model
) -> None:
    if model == "pe":
        pytest.importorskip("cppe")
    result, problem = _entry_with_problem(
        monkeypatch,
        pyridine_631gs,
        active=AVAS_PI,
        environment=water_env,
        model=model,
        frame="relaxed",
        solver="hf",
    )
    if model == "pe":
        ref = _pyscf_pe_rhf(problem, tmp_path)
    else:
        ref = _pyscf_qmmm_rhf(problem, water_env)
    diff = result.total_energy - ref
    print(f"E - E_RHF({model}) = {diff:.3e} Ha")
    assert abs(diff) <= REF_TOL_HA


@pytest.mark.parametrize("model", ["point_charge", "pe"])
def test_calibration_frame_loss(pyridine_631gs, water_env, model) -> None:
    if model == "pe":
        pytest.importorskip("cppe")
    result = embedded.run_sqd_embedded(
        pyridine_631gs,
        active=AVAS_PI,
        environment=water_env,
        model=model,
        frame="relaxed",
        solver="casci",
        report_frame_loss=True,
    )
    print(f"frame loss ({model}) = {result.frame_loss_ha} Ha")
    assert result.frame_loss_ha is not None
    # Written as >= so that NaN fails.
    assert result.frame_loss_ha >= FRAME_LOSS_MIN_HA


@pytest.mark.sqd
def test_same_seed_repeats_energy(monkeypatch) -> None:
    pytest.importorskip("cppe")
    _single_blas_thread(monkeypatch)
    qm, env = _h3o_contact()
    energies = [
        embedded.run_sqd_embedded(
            qm,
            active=ActiveSpaceSpec.contiguous(4, 4),
            environment=env,
            model="pe",
            frame="vacuum",
            solver="sqd",
            seed=1,
        ).total_energy
        for _ in range(2)
    ]
    diff = energies[0] - energies[1]
    print(f"E1 - E2 = {diff:.3e} Ha")
    assert abs(diff) <= REPEAT_TOL_HA


def _count_two_electron_builds(monkeypatch) -> dict[str, int]:
    """Count the J/K and MO-integral builds that q2m3 code requests from PySCF.

    PySCF modules call the same functions during an SCF. Those calls do not count.
    """
    from pyscf import ao2mo, scf

    counts = {"get_jk": 0, "full": 0}

    def count(module, name):
        original = getattr(module, name)

        def wrapped(*args, **kw):
            if sys._getframe(1).f_globals["__name__"].startswith("q2m3."):
                counts[name] += 1
            return original(*args, **kw)

        monkeypatch.setattr(module, name, wrapped)

    count(scf.hf, "get_jk")
    count(ao2mo, "full")
    return counts


@pytest.mark.parametrize("solver", ["hf", "casci", pytest.param("sqd", marks=pytest.mark.sqd)])
def test_vacuum_integrals_built_once_per_frame(monkeypatch, pyridine_631gs, solver) -> None:
    """Two frames need two builds, whatever the number of steps and reports.

    All solvers and the baseline run on the shared read-only two-electron array.
    """
    pytest.importorskip("cppe")
    from tests.sqd.test_embedded_baseline import BASELINE, _environment

    waters = json.loads(BASELINE.read_text(encoding="utf-8"))["waters"]
    assert len(waters) == 8
    used = []
    integrals = embedded.active_integrals

    def recording_integrals(mol, frame_data, v_ao, delta_nuclear):
        out = integrals(mol, frame_data, v_ao, delta_nuclear)
        used.append((frame_data, out[1]))
        return out

    monkeypatch.setattr(embedded, "active_integrals", recording_integrals)
    counts = _count_two_electron_builds(monkeypatch)
    result = embedded.run_sqd_embedded(
        pyridine_631gs,
        active=ActiveSpaceSpec.contiguous(6, 6),
        environment=_environment(waters),
        model="pe",
        frame="relaxed",
        solver=solver,
        report_frame_loss=True,
        **({"seed": 0, "allow_partial_subspace": True} if solver == "sqd" else {}),
    )

    uses = [sum(fd is frame for fd, _ in used) for frame in {id(fd): fd for fd, _ in used}.values()]
    print(f"{solver}: uses per frame = {uses}, builds = {counts}")
    assert len(uses) == 2 and min(uses) >= 2
    if solver == "sqd":
        # The main frame runs first. Its last-step report adds one use, and the baseline ran.
        assert uses[0] == 1 + sum(len(stage.energies) for stage in result.history)
        assert result.baseline_energy is not None
    assert counts == {"get_jk": 2, "full": 2}
    for frame_data, h2 in used:
        assert h2 is frame_data.vacuum.h2
        assert not h2.flags.writeable


# Every entry changes one input of the "base" run.
HYDRONIUM_INPUTS = {
    "base": {},
    "geometry": {"shift": 1e-3},
    "basis": {"basis": "6-31g"},
    "charge": {"charge": -1},
    "frame": {"frame": "relaxed"},
    "active space": {"active": (6, 4)},
}
FRESH_RUN = """
import sys
from tests.sqd import test_embedded as t
result = t._run_hydronium(**t.HYDRONIUM_INPUTS[sys.argv[1]])
print(t.embedded.__file__, result.total_energy.hex(), sep="\\n")
"""


def _run_hydronium(
    *, shift=0.0, basis="sto-3g", charge=1, active=(4, 4), frame="vacuum", report_frame_loss=False
):
    """Run CASCI on H3O with one point-charge water. ``shift`` moves one H atom along z (Å)."""
    from q2m3.environment import PE_WATER_PNA6W1, MMEnvironment, PlacedMolecule

    coords = [[0.0, 0.0, 0.1], [0.0, 0.95, -0.25 + shift], [0.82, -0.47, -0.25]]
    coords.append([-0.82, -0.47, -0.25])
    water = PlacedMolecule(PE_WATER_PNA6W1, np.eye(3), np.array([0.0, 0.0, 3.0]))
    return embedded.run_sqd_embedded(
        MoleculeConfig("h3o", ["O", "H", "H", "H"], coords, charge, *active, basis),
        active=ActiveSpaceSpec.contiguous(*active),
        environment=MMEnvironment((water,)),
        model="point_charge",
        frame=frame,
        solver="casci",
        report_frame_loss=report_frame_loss,
    )


@pytest.fixture(scope="module")
def fresh_energies() -> dict[str, float]:
    """Total energy of every input, each from its own interpreter."""
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    pipes = dict(stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    root = Path(__file__).parents[2]
    processes = {
        name: subprocess.Popen([sys.executable, "-c", FRESH_RUN, name], cwd=root, env=env, **pipes)
        for name in HYDRONIUM_INPUTS
    }
    energies = {}
    try:
        for name, process in processes.items():
            out, err = process.communicate(timeout=120)
            assert process.returncode == 0, err
            package, energy = out.splitlines()[-2:]
            assert package == embedded.__file__
            energies[name] = float.fromhex(energy)
    finally:
        for process in processes.values():
            process.kill()
            process.wait()
    return energies


def test_changed_input_matches_fresh_process(fresh_energies) -> None:
    """No run may reuse integrals of an earlier run with another input.

    The base input runs before every change, so two successive runs differ in one input.
    """
    errors = {}
    for name in list(HYDRONIUM_INPUTS)[1:]:
        assert abs(fresh_energies[name] - fresh_energies["base"]) > 1e-6, name
        for label, key in ((f"base before {name}", "base"), (name, name)):
            try:
                energy = _run_hydronium(**HYDRONIUM_INPUTS[key]).total_energy
            except ValueError as error:  # integrals of another basis have the wrong shape
                errors[label] = repr(error)
            else:
                errors[label] = abs(energy - fresh_energies[key])
    print(f"|E - E_fresh| in Ha: {errors}")
    assert len(errors) == 10
    wrong = {k: e for k, e in errors.items() if isinstance(e, str) or not e <= 1e-10}
    assert not wrong


@pytest.mark.parametrize("frame", ["vacuum", "relaxed"])
def test_frame_loss_matches_fresh_processes(fresh_energies, frame) -> None:
    """The two frames of one call must not share integrals."""
    loss = _run_hydronium(frame=frame, report_frame_loss=True).frame_loss_ha
    expected = fresh_energies["base"] - fresh_energies["frame"]
    print(f"frame loss = {loss} Ha, from fresh processes = {expected} Ha")
    assert abs(expected) > 1e-6
    assert abs(loss - expected) <= 1e-10


STAGE_NAMES = {
    "reference_scf",
    "vacuum_integrals",
    "environment_operator",
    "solver",
    "exact_reference",
    "baseline",
    "environment_polarization",
}
# Upper bound for the share of a total time that no stage reports.
MAX_UNREPORTED = 0.10


class FakeClock:
    """Clock that only the wrapped functions move, each by its own number of seconds."""

    def __init__(self, monkeypatch):
        self.now, self.calls, self._monkeypatch = 0.0, {}, monkeypatch
        for module in (embedded, embedded_frame):
            monkeypatch.setattr(module, "time", SimpleNamespace(perf_counter=lambda: self.now))

    def wrap(self, module, name, seconds, replacement=None):
        function = replacement or getattr(module, name)
        self.calls[name] = 0

        def wrapped(*args, **kw):
            self.now += seconds
            self.calls[name] += 1
            return function(*args, **kw)

        self._monkeypatch.setattr(module, name, wrapped)


def test_stage_times_follow_calls(monkeypatch, water_env) -> None:
    """Each stage reports exactly the time of its own calls, summed over both frames."""
    pytest.importorskip("cppe")
    from q2m3.interfaces import polarizable_embedding

    def solve_sqd(problem, h1, h2, vacuum_core, delta_core, determinants):
        energy, gamma = embedded._solve(
            "casci", h1, h2, float(vacuum_core + delta_core), problem.nelec
        )
        return energy, gamma, (np.array([1, 2]), np.array([2])), SimpleNamespace(seed=0)

    def reference(*args, **kw):
        return SimpleNamespace(energy=-7.0, tier="T0", method="exact_casci")

    clock = FakeClock(monkeypatch)
    clock.wrap(embedded_frame, "_reference_scf", 1)
    clock.wrap(embedded, "_environment_operator", 10)
    clock.wrap(polarizable_embedding, "pe_energy_operator", 100)
    clock.wrap(embedded, "_solve_sqd", 10**3, solve_sqd)
    clock.wrap(embedded, "_solve", 10**4)
    clock.wrap(embedded, "run_reference", 10**5, reference)
    clock.wrap(polarizable_embedding, "environment_polarization", 10**6)
    result = embedded.run_sqd_embedded(
        _h2(),
        active=ActiveSpaceSpec.contiguous(2, 2),
        environment=water_env,
        model="pe",
        frame="vacuum",
        solver="sqd",
        seed=0,
        allow_partial_subspace=True,
        report_frame_loss=True,
    )

    calls, times = clock.calls, result.timings_s
    main_steps = sum(len(stage.energies) for stage in result.history)
    steps = calls["_solve_sqd"]
    assert main_steps >= 2 and steps - main_steps >= 2, "both frames must iterate"
    assert calls["run_reference"] == calls["environment_polarization"] == 1
    assert set(times) == STAGE_NAMES
    assert times["reference_scf"] == 2
    assert times["environment_operator"] == 110 * (steps + 1) + 100 * steps
    assert times["solver"] == (10**3 + 10**4) * steps
    assert times["exact_reference"] == 10**4
    assert times["baseline"] == 10**5
    assert times["environment_polarization"] == 10**6
    assert result.wall_s == clock.now == sum(times.values())


@pytest.mark.parametrize("solver", ["hf", "casci"])
def test_stages_without_a_run_are_none(solver) -> None:
    result = embedded.run_sqd_embedded(
        _h2(),
        active=ActiveSpaceSpec.contiguous(2, 2),
        environment=None,
        model=None,
        frame="vacuum",
        solver=solver,
    )
    times = result.timings_s
    assert set(times) == STAGE_NAMES
    absent = {"exact_reference", "baseline", "environment_polarization"}
    assert {name for name, seconds in times.items() if seconds is None} == absent
    assert all(times[name] > 0 for name in STAGE_NAMES - absent)
    with pytest.raises(TypeError):
        times["solver"] = 0.0


def test_vacuum_integrals_have_their_own_stage(monkeypatch) -> None:
    clock = FakeClock(monkeypatch)
    clock.wrap(embedded_frame, "_reference_scf", 1)
    clock.wrap(embedded_frame, "_vacuum_integrals", 10)
    times = _entry(monkeypatch, EntryStep()).timings_s
    assert clock.calls == {"_reference_scf": 1, "_vacuum_integrals": 1}
    assert (times["reference_scf"], times["vacuum_integrals"]) == (1, 10)


def test_nested_stage_raises(monkeypatch) -> None:
    """Stages must not overlap, or their sum counts the same time twice."""

    def nested(problem, d_in):
        with embedded_frame._stage("solver"):
            return np.zeros((problem.mol.nao,) * 2)

    monkeypatch.setattr(embedded, "_environment_operator", nested)
    with pytest.raises(RuntimeError, match="'solver'.*'environment_operator'"):
        embedded.run_sqd_embedded(
            _h2(),
            active=ActiveSpaceSpec.contiguous(2, 2),
            environment=None,
            model=None,
            frame="vacuum",
            solver="hf",
        )


def test_stage_without_a_run_does_nothing() -> None:
    with embedded_frame._stage("solver"), embedded_frame._stage("baseline"):
        assert embedded_frame._CLOCK.get() is None


def test_failed_run_removes_the_clock(monkeypatch) -> None:
    def failed(*args, **kw):
        assert embedded_frame._CLOCK.get() is not None
        raise FrameConvergenceError("scripted")

    monkeypatch.setattr(embedded, "build_frame", failed)
    with pytest.raises(FrameConvergenceError, match="scripted"):
        _entry(monkeypatch, EntryStep())
    assert embedded_frame._CLOCK.get() is None


def test_failed_stage_keeps_its_time_and_frees_the_clock(monkeypatch) -> None:
    """The loop handles some errors of a step, so the next stage must start after an error."""
    fake = FakeClock(monkeypatch)
    with embedded_frame._stage_clock() as clock:
        with pytest.raises(InducedDipoleConvergenceError):
            with embedded_frame._stage("environment_operator"):
                fake.now += 3.0
                raise InducedDipoleConvergenceError("scripted")
        with embedded_frame._stage("solver"):
            fake.now += 5.0
    assert (clock.seconds["environment_operator"], clock.seconds["solver"]) == (3.0, 5.0)


def test_each_thread_has_its_own_clock() -> None:
    both, own = threading.Barrier(2, timeout=20), []

    def work():
        with embedded_frame._stage_clock() as clock:
            both.wait()  # both clocks are installed
            own.append(embedded_frame._CLOCK.get() is clock)
            both.wait()

    threads = [threading.Thread(target=work) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert own == [True, True]


def test_active_space_choice_is_in_reference_scf(monkeypatch) -> None:
    clock = FakeClock(monkeypatch)
    clock.wrap(embedded_frame, "_select_active", 7)
    assert _entry(monkeypatch, EntryStep()).timings_s["reference_scf"] == 7


def _unreported(times, total: float) -> float:
    """Share of ``total`` that no entry of ``times`` reports."""
    return 1 - sum(t for name, t in times.items() if name != "total" and t is not None) / total


SQD_TIMING_KEYS = {
    "geometry",
    "integrals",
    "ccsd",
    "prepare",
    "sample",
    "diagonalize",
    "reference",
    "comparison",
    "total",
    "worker_start",
    "assemble",
    "result_return",
}


@pytest.mark.sqd
def test_real_pe_sqd_run_accounts_for_wall_time(monkeypatch, pyridine_631gs, water_env) -> None:
    """At most 10 % of the call and of the sampled SQD step may be unreported."""
    pytest.importorskip("cppe")
    _single_blas_thread(monkeypatch)
    result = embedded.run_sqd_embedded(
        pyridine_631gs,
        active=ActiveSpaceSpec.contiguous(6, 6),
        environment=water_env,
        model="pe",
        frame="relaxed",
        solver="sqd",
        seed=0,
        allow_partial_subspace=True,
        report_frame_loss=True,
    )
    sqd = result.sqd_result
    first = _unreported(result.timings_s, result.wall_s)
    second = _unreported(sqd.timings_s, sqd.timings_s["total"])
    print(f"wall_s = {result.wall_s:.3f}, unreported = {first:.2%}: {dict(result.timings_s)}")
    print(f"SQD unreported = {second:.2%}: {dict(sqd.timings_s)}")

    assert all(result.timings_s[name] > 0 for name in STAGE_NAMES)
    assert 0 <= first <= MAX_UNREPORTED
    assert 0 <= second <= MAX_UNREPORTED
    assert set(sqd.timings_s) == SQD_TIMING_KEYS
    absent = {name for name, seconds in sqd.timings_s.items() if seconds is None}
    assert absent == {"geometry", "integrals"}
    reasons = {k: v for k, v in sqd.null_reasons.items() if k.startswith("timings_s.")}
    assert reasons == {f"timings_s.{name}": "executed_by_caller" for name in absent}
    assert sqd.validate() is sqd
    assert len(vars(sqd)) == 40
    assert not [key for key in sqd.diagnostics if key.startswith("_")]


@pytest.mark.sqd
def test_worker_stage_boundaries(monkeypatch) -> None:
    """A wait in each worker phase must appear in the stage of that phase."""
    from time import sleep

    from q2m3.sqd import orchestrator

    _single_blas_thread(monkeypatch)
    waits = {"worker_start": 0.3, "ccsd": 0.45, "assemble": 0.6, "result_return": 0.75}

    def delay(module, name, seconds):
        function = getattr(module, name)

        def delayed(*args, **kw):
            sleep(seconds)
            return function(*args, **kw)

        monkeypatch.setattr(module, name, delayed)

    delay(embedded, "_seed_guard", waits["worker_start"])
    delay(embedded, "build_ccsd_seed_from_integrals", waits["ccsd"])
    delay(orchestrator, "_assemble", waits["assemble"])
    delay(orchestrator, "_wire", waits["result_return"])  # encoding, in the worker
    result = embedded.run_sqd_embedded(
        _h2(),
        active=ActiveSpaceSpec.contiguous(2, 2),
        environment=None,
        model=None,
        frame="vacuum",
        solver="sqd",
        allow_partial_subspace=True,
    )
    times = result.sqd_result.timings_s
    print(dict(times))
    assert all(times[name] >= seconds for name, seconds in waits.items())
    assert 0 <= _unreported(times, times["total"]) <= MAX_UNREPORTED


def _sqd_times(monkeypatch, **reference):
    """Stage times of the sampled step of H2, and the time that no stage reports."""
    _single_blas_thread(monkeypatch)
    result = embedded.run_sqd_embedded(
        _h2(),
        active=ActiveSpaceSpec.contiguous(2, 2),
        environment=None,
        model=None,
        frame="vacuum",
        solver="sqd",
        allow_partial_subspace=True,
        reference=ReferenceConfig(**reference),
    )
    times = result.sqd_result.timings_s
    print(dict(times))
    return times, _unreported(times, times["total"]) * times["total"]


@pytest.mark.sqd
def test_sqd_waits_outside_the_worker_stages(monkeypatch) -> None:
    """``worker_start`` holds a wait before the fork. No stage holds a wait between stages."""
    supervise, full_budget = orchestrator._supervise, orchestrator._full_budget

    def late_fork(*args, **kw):
        time.sleep(0.5)
        return supervise(*args, **kw)

    def late_budget(*args, **kw):
        time.sleep(1.0)
        return full_budget(*args, **kw)

    monkeypatch.setattr(orchestrator, "_supervise", late_fork)
    monkeypatch.setattr(orchestrator, "_full_budget", late_budget)
    times, unreported = _sqd_times(monkeypatch)
    assert times["worker_start"] >= 0.5
    assert unreported >= 1.0


@pytest.mark.sqd
@pytest.mark.parametrize(
    ("budget", "phase"),
    [(900.0, 0.0), (1e15, 0.0), (1e16, 0.5), (1e16, 1.5), (1e300, 0.0), (sys.float_info.max, 0.0)],
)
def test_stage_sum_stays_below_total_for_any_budget(monkeypatch, budget, phase) -> None:
    """The deadline loses the start time when the budget is large.

    Floats near 1e16 are 2 s apart. The phase selects rounding down or rounding up.
    """
    run = embedded._run

    def late_run(*args):
        time.sleep(0.3 + (phase - time.monotonic() - 0.3) % 2.0)
        return run(*args)

    monkeypatch.setattr(embedded, "_run", late_run)
    times, unreported = _sqd_times(monkeypatch, wall_budget_s=budget)
    assert times["worker_start"] >= 0
    assert unreported >= 0


FITTED = IntegralSpec.density_fitting()
MODEL_FRAMES = [(None, "vacuum"), ("point_charge", "relaxed"), ("pe", "relaxed")]
MODEL_IDS = ["none", "point_charge", "pe"]


def _pyscf_reference(problem, environment, auxbasis, tmp_path) -> tuple[float, float]:
    """PySCF RHF and CASCI energies in the environment of ``problem``.

    With ``auxbasis``, PySCF builds its own fitted integrals. CASCI uses the frame
    orbitals of ``problem``.
    """
    from pyscf import mcscf, qmmm, scf

    from q2m3.interfaces.polarizable_embedding import _write_potfile

    def rhf():
        mf = scf.RHF(problem.mol)
        if auxbasis is not None:
            mf = mf.density_fit(auxbasis=auxbasis)
        if problem.model == "point_charge":
            coords, charges = environment.qmmm_charges()
            mf = qmmm.mm_charge(mf, coords, charges, unit="Angstrom")
        return mf

    reference, fd = rhf(), problem.frame_data
    mc = mcscf.CASCI(rhf(), len(fd.active_indices), problem.nelec)
    if problem.model == "pe":
        from pyscf.solvent import pol_embed

        path = tmp_path / "environment.pot"
        _write_potfile(problem.pe_potential, path)
        reference = pol_embed.pe_for_scf(reference, {"potfile": str(path)})
        reference.with_solvent.conv_tol = 1e-12
        mc = pol_embed.pe_for_casci(mc, {"potfile": str(path)})
        mc.with_solvent.conv_tol = 1e-12
        mc.with_solvent.max_cycle = 200
    reference.conv_tol, reference.verbose = 1e-12, 0
    reference.kernel()
    assert reference.converged
    mc.verbose, mc.fcisolver.conv_tol = 0, 1e-12
    mc.kernel(fd.mo_coeff)
    return float(reference.e_tot), float(mc.e_tot)


@pytest.mark.parametrize(
    ("model", "frame", "active"),
    [
        *((*row, ActiveSpaceSpec.contiguous(6, 6)) for row in MODEL_FRAMES),
        (None, "vacuum", ActiveSpaceSpec.avas(("N 2py", "C 2py"))),
    ],
    ids=[*MODEL_IDS, "avas"],
)
def test_fitted_run_matches_pyscf(
    monkeypatch, tmp_path, pyridine_631gs, water_env, model, frame, active
) -> None:
    """The reference SCF, the core field and h2 all use the fitted integrals.

    The SCF energy does not show an exact core field or h2. The CASCI energy on
    the frame orbitals does not show an exact SCF. The test needs both.
    """
    if model == "pe":
        pytest.importorskip("cppe")
    environment = None if model is None else water_env
    result, problem = _entry_with_problem(
        monkeypatch,
        pyridine_631gs,
        active=active,
        environment=environment,
        model=model,
        frame=frame,
        solver="casci",
        integrals=FITTED,
    )
    if active.method == "avas":  # the core orbitals must not be the lowest SCF orbitals
        from pyscf import scf

        fd = problem.frame_data
        core = scf.RHF(problem.mol).run(verbose=0).mo_coeff[:, : fd.n_core]
        assert np.max(np.abs(fd.core_density - 2 * core @ core.T)) > 0.1
    fitted = _pyscf_reference(problem, environment, "def2-universal-jkfit", tmp_path)
    exact = _pyscf_reference(problem, environment, None, tmp_path)
    assert min(abs(f - e) for f, e in zip(fitted, exact, strict=True)) > 1e-6

    scf_error = result.reference_scf_energy - fitted[0]
    casci_error = result.total_energy - fitted[1]
    print(f"SCF error = {scf_error:.1e} Ha, CASCI error = {casci_error:.1e} Ha")
    assert abs(scf_error) <= REF_TOL_HA
    assert abs(casci_error) <= REF_TOL_HA


def _run_h3o_water(model, frame, integrals, **kw):
    """Run H3O+ (4e, 4o) in STO-3G with one water, unless ``model`` is None."""
    qm, environment = _h3o_contact()
    options = dict(
        active=ActiveSpaceSpec.contiguous(4, 4),
        environment=None if model is None else environment,
        solver="casci",
    )
    return embedded.run_sqd_embedded(
        qm, model=model, frame=frame, integrals=integrals, **(options | kw)
    )


@pytest.mark.parametrize(("model", "frame"), MODEL_FRAMES, ids=MODEL_IDS)
def test_fitted_run_builds_no_exact_integrals(monkeypatch, model, frame) -> None:
    """A fitted run never builds four-center integrals. An exact run uses every counter."""
    from pyscf.ao2mo import _ao2mo
    from pyscf.gto import moleintor
    from pyscf.scf import _vhf

    if model == "pe":
        pytest.importorskip("cppe")
    counts = {}

    def count(module, name, applies=lambda args: True):
        original = getattr(module, name)

        def wrapped(*args, **kw):
            counts[name] += applies(args)
            return original(*args, **kw)

        counts[name] = 0
        monkeypatch.setattr(module, name, wrapped)

    count(moleintor, "getints", lambda args: "int2e" in args[0])
    count(_vhf, "direct")
    count(_vhf, "incore")
    count(_ao2mo, "nr_e1fill")

    _run_h3o_water(model, frame, FITTED)
    fitted = dict(counts)
    _run_h3o_water(model, frame, IntegralSpec.exact())
    exact = {name: counts[name] - fitted[name] for name in counts}
    print(f"fitted: {fitted}, exact: {exact}")
    assert set(fitted.values()) == {0}
    assert min(exact.values()) > 0


@pytest.mark.parametrize(
    ("model", "frame", "frame_loss", "n_frames"),
    [
        (None, "vacuum", False, 1),
        ("point_charge", "relaxed", False, 1),
        ("pe", "relaxed", False, 1),
        ("point_charge", "relaxed", True, 2),
        ("pe", "vacuum", True, 2),
    ],
)
def test_fitted_tensor_built_once_per_frame(
    monkeypatch, model, frame, frame_loss, n_frames
) -> None:
    """The SCF, the core field and h2 of a frame share one three-center tensor."""
    from pyscf.df import incore

    if model == "pe":
        pytest.importorskip("cppe")
    stages = []
    cholesky_eri = incore.cholesky_eri

    def recording(*args, **kw):
        stages.append(embedded_frame._CLOCK.get().running)
        return cholesky_eri(*args, **kw)

    monkeypatch.setattr(incore, "cholesky_eri", recording)
    _run_h3o_water(model, frame, FITTED, report_frame_loss=frame_loss)
    assert stages == ["reference_scf"] * n_frames


@pytest.mark.sqd
def test_fitted_full_subspace_residual(monkeypatch) -> None:
    """On the full CI space, SQD and the last-step report solve the same integrals."""
    pytest.importorskip("cppe")
    _single_blas_thread(monkeypatch)
    result = _run_h3o_water("pe", "vacuum", FITTED, solver="sqd", seed=1)
    print(f"residual = {result.residual:.1e} Ha")
    assert result.full_subspace is True
    assert abs(result.residual) <= REF_TOL_HA


@pytest.mark.sqd
def test_fitted_baseline_matches_pyscf(monkeypatch, tmp_path, pyridine_631gs, water_env) -> None:
    """The baseline of a partial subspace is the CASCI energy with the fitted integrals."""
    _single_blas_thread(monkeypatch)
    result, problem = _entry_with_problem(
        monkeypatch,
        pyridine_631gs,
        active=ActiveSpaceSpec.contiguous(6, 6),
        environment=water_env,
        model="point_charge",
        frame="relaxed",
        solver="sqd",
        seed=0,
        allow_partial_subspace=True,
        integrals=FITTED,
    )
    assert result.full_subspace is False and result.baseline_energy is not None
    expected = _pyscf_reference(problem, water_env, "def2-universal-jkfit", tmp_path)[1]
    exact = _pyscf_reference(problem, water_env, None, tmp_path)[1]
    assert abs(expected - exact) > 1e-6
    print(f"baseline error = {result.baseline_energy - expected:.1e} Ha")
    assert abs(result.baseline_energy - expected) <= REF_TOL_HA
    assert abs(result.e_t0 - expected) <= REF_TOL_HA


OTHER_AUXBASIS = "weigend"
INTEGRAL_CHOICES = {
    "exact": IntegralSpec.exact(),
    "fitted": FITTED,
    "other auxbasis": IntegralSpec.density_fitting(OTHER_AUXBASIS),
}
FRESH_INTEGRALS_RUN = """
import sys
from tests.sqd import test_embedded as t
spec = t.INTEGRAL_CHOICES[sys.argv[1]]
result = t._run_h3o_water("point_charge", "vacuum", spec)
print(t.embedded.__file__, result.total_energy.hex(), sep="\\n")
"""


def test_changed_integrals_match_fresh_process() -> None:
    """No run may reuse integrals of an earlier run with another method or auxiliary basis."""
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    pipes = dict(stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    root = Path(__file__).parents[2]
    command = [sys.executable, "-c", FRESH_INTEGRALS_RUN]
    processes = {
        name: subprocess.Popen([*command, name], cwd=root, env=env, **pipes)
        for name in INTEGRAL_CHOICES
    }
    fresh = {}
    try:
        for name, process in processes.items():
            out, err = process.communicate(timeout=120)
            assert process.returncode == 0, err
            package, energy = out.splitlines()[-2:]
            assert package == embedded.__file__
            fresh[name] = float.fromhex(energy)
    finally:
        for process in processes.values():
            process.kill()
            process.wait()
    assert np.min(np.diff(sorted(fresh.values()))) > 1e-6

    errors = []
    for name in ("exact", "fitted", "other auxbasis", "exact"):
        energy = _run_h3o_water("point_charge", "vacuum", INTEGRAL_CHOICES[name]).total_energy
        errors.append(abs(energy - fresh[name]))
    print(f"|E - E_fresh| in Ha: {errors}")
    assert all(error <= 1e-10 for error in errors)


def test_fitted_interaction_energy_error() -> None:
    """Counterpoise-corrected HF interaction energy of the S66 #18 water-pyridine dimer."""
    from pyscf import gto, scf

    atoms = _atoms()
    water, pyridine = set(range(3)), set(range(3, len(atoms)))
    fitted, exact = [], []
    for real, active in ((water | pyridine, (6, 6)), (water, (4, 4)), (pyridine, (6, 6))):
        symbols = [s if i in real else f"ghost-{s}" for i, (s, _) in enumerate(atoms)]
        coords = [xyz.tolist() for _, xyz in atoms]
        result = embedded.run_sqd_embedded(
            MoleculeConfig("s66_18", symbols, coords, 0, *active, "6-31g*"),
            active=ActiveSpaceSpec.contiguous(*active),
            environment=None,
            model=None,
            frame="vacuum",
            solver="hf",
            integrals=FITTED,
        )
        fitted.append(result.total_energy)
        mol = gto.M(atom=list(zip(symbols, coords, strict=True)), basis="6-31g*", verbose=0)
        assert mol.nao == 112
        mf = scf.RHF(mol).set(conv_tol=1e-10)
        exact.append(mf.kernel())
        assert mf.converged
    assert abs(fitted[0] - exact[0]) > 1e-6
    interaction = [(e[0] - e[1] - e[2]) * 627.5094740631 for e in (fitted, exact)]
    print(f"interaction energy, fitted and exact = {interaction} kcal/mol")
    assert abs(interaction[0] - interaction[1]) <= 0.05


@pytest.fixture
def fitted_tensors(monkeypatch):
    """Weak references to every three-center tensor of a test that runs without GC."""
    from pyscf import df

    tensors = []
    build = df.DF.build

    def recording_build(self, *args, **kw):
        out = build(self, *args, **kw)
        assert type(self._cderi) is np.ndarray
        tensors.append(weakref.ref(self._cderi))
        return out

    monkeypatch.setattr(df.DF, "build", recording_build)
    enabled = gc.isenabled()
    gc.disable()
    yield tensors
    if enabled:
        gc.enable()


def _alive(tensors) -> int:
    return sum(tensor() is not None for tensor in tensors)


@pytest.mark.parametrize(("model", "frame"), MODEL_FRAMES, ids=MODEL_IDS)
def test_fitted_tensor_released_on_return(monkeypatch, fitted_tensors, model, frame) -> None:
    """The tensor is gone when ``build_frame`` returns, so the loop and SQD run without it."""
    if model == "pe":
        pytest.importorskip("cppe")
    alive = []
    build_frame = embedded.build_frame

    def recording_build_frame(*args, **kw):
        out = build_frame(*args, **kw)
        alive.append(_alive(fitted_tensors))
        return out

    monkeypatch.setattr(embedded, "build_frame", recording_build_frame)
    n_frames = 1 if model is None else 2
    _run_h3o_water(model, frame, FITTED, report_frame_loss=n_frames == 2)
    assert len(fitted_tensors) == n_frames
    assert alive == [0] * n_frames
    assert _alive(fitted_tensors) == 0


SCF_FAILURE = (FrameConvergenceError, "did not converge", {})
ACTIVE_FAILURE = (ValueError, "active", {"active": ActiveSpaceSpec.contiguous(4, 40)})
DIPOLE_FAILURE = (InducedDipoleConvergenceError, "induced dipole", {"pe_options": {"maxiter": 1}})
INTERRUPT = (KeyboardInterrupt, "", {})


@pytest.mark.parametrize(
    ("model", "frame", "failure"),
    [
        pytest.param(*row, failure, id=f"{model_id}-{name}")
        for name, failure in (("scf", SCF_FAILURE), ("active", ACTIVE_FAILURE))
        for row, model_id in zip(MODEL_FRAMES, MODEL_IDS, strict=True)
    ]
    + [pytest.param("pe", "relaxed", DIPOLE_FAILURE, id="pe-dipole")]
    + [
        pytest.param(None, "vacuum", INTERRUPT, id="none-interrupt"),
        pytest.param("pe", "relaxed", INTERRUPT, id="pe-interrupt"),
    ],
)
def test_fitted_tensor_released_on_error(
    monkeypatch, fitted_tensors, model, frame, failure
) -> None:
    """The tensor is gone inside ``except``, where the traceback still holds the frames."""
    from pyscf import df, scf

    from q2m3.environment import MMEnvironment

    if model == "pe":
        pytest.importorskip("cppe")
    expected, message, options = failure
    if failure is SCF_FAILURE:
        monkeypatch.setattr(scf.hf.SCF, "max_cycle", 1)
    if failure is DIPOLE_FAILURE:  # one water has no coupled dipoles, so it always converges
        waters = _shell_waters(H3O, 2, np.random.default_rng(1))
        options = options | {"environment": MMEnvironment(tuple(waters))}
    if failure is INTERRUPT:  # the user stops the SCF after the first J/K build
        get_jk = df.DF.get_jk

        def interrupted(self, *args, **kw):
            if fitted_tensors:
                raise KeyboardInterrupt
            return get_jk(self, *args, **kw)

        monkeypatch.setattr(df.DF, "get_jk", interrupted)
    try:
        _run_h3o_water(model, frame, FITTED, **options)
    except expected as error:
        built, alive = len(fitted_tensors), _alive(fitted_tensors)
        assert type(error) is expected and message in str(error)
    else:
        pytest.fail(f"{expected.__name__} was not raised")
    assert (built, alive) == (1, 0)


@pytest.mark.parametrize(("model", "frame"), MODEL_FRAMES, ids=MODEL_IDS)
def test_user_auxbasis_sets_fitted_energy(
    monkeypatch, tmp_path, pyridine_631gs, water_env, model, frame
) -> None:
    """The run uses the auxiliary basis of the caller, not the default one."""
    if model == "pe":
        pytest.importorskip("cppe")
    environment = None if model is None else water_env
    result, problem = _entry_with_problem(
        monkeypatch,
        pyridine_631gs,
        active=ActiveSpaceSpec.contiguous(6, 6),
        environment=environment,
        model=model,
        frame=frame,
        solver="hf",
        integrals=INTEGRAL_CHOICES["other auxbasis"],
    )
    expected = _pyscf_reference(problem, environment, OTHER_AUXBASIS, tmp_path)[0]
    default = _pyscf_reference(problem, environment, "def2-universal-jkfit", tmp_path)[0]
    errors = [result.reference_scf_energy - e for e in (expected, default)]
    print(f"difference to {OTHER_AUXBASIS} and to the default = {errors} Ha")
    assert abs(errors[0]) <= REF_TOL_HA
    assert abs(errors[1]) > 1e-4


def test_frame_loss_uses_the_auxbasis_of_the_caller(pyridine_631gs, water_env) -> None:
    """Both frames use it. A mixture of two bases can change the sign of the frame loss."""

    def run(frame, choice="other auxbasis", **kw):
        return embedded.run_sqd_embedded(
            pyridine_631gs,
            active=ActiveSpaceSpec.contiguous(6, 6),
            environment=water_env,
            model="point_charge",
            frame=frame,
            solver="hf",
            integrals=INTEGRAL_CHOICES[choice],
            **kw,
        )

    vacuum, relaxed = run("vacuum").total_energy, run("relaxed", report_frame_loss=True)
    assert abs(run("vacuum", "fitted").total_energy - vacuum) > 1e-4
    assert abs(relaxed.frame_loss_ha - (vacuum - relaxed.total_energy)) <= 1e-10


@pytest.mark.sqd
@pytest.mark.parametrize(
    ("choice", "method", "auxbasis"),
    [("exact", "exact", None), ("other auxbasis", "density_fitting", OTHER_AUXBASIS)],
    ids=["exact", "fitted"],
)
def test_sqd_source_names_integrals(monkeypatch, choice, method, auxbasis) -> None:
    """An SQD result records the integral method and the auxiliary basis of its run."""
    _single_blas_thread(monkeypatch)
    result = _run_h3o_water(None, "vacuum", INTEGRAL_CHOICES[choice], solver="sqd", seed=1)
    source = result.sqd_result.provenance["context"]["source"]
    assert source["integral_method"] == method
    assert source["auxbasis"] == auxbasis

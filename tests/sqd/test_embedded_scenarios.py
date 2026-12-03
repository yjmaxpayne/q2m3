"""Public-result scenarios of ``run_sqd_embedded``.

A wrapper replaces the module attribute ``q2m3.sqd.embedded.embedded_step`` and
records copies of every D_in, injected set and output array. The embedded
``SQDResult`` is kept as the original object for identity checks. The criteria
compare the public result only with these records and with independent dense
references built from the public ``density_in`` and set.
"""

from __future__ import annotations

import copy
import dataclasses
import os
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import fci

from q2m3.interfaces.embedded_frame import active_integrals
from q2m3.interfaces.polarizable_embedding import InducedDipoleConvergenceError
from q2m3.sqd import embedded
from q2m3.sqd.config import ReferenceConfig
from q2m3.sqd.embedded import build_embedded_problem, embedded_step, run_sqd_embedded
from q2m3.sqd.exceptions import PELoopConvergenceError
from q2m3.sqd.reference import run_reference
from q2m3.sqd.result import SQDResult
from tests.sqd.test_embedded_step import (
    AVAS_PI,
    PE_631GS_OPTIONS,
    _assert_matches_dense,
    _blas_env,
    _dense_subblock,
    _environment_operator,
    _fixed_charge_dense_reference,
    _pe_dense_reference,
    _pe_operator,
)

SEED = 3
TOL_HA = 1e-8
TOL_D0 = 1e-12
LOOP_TOL_HA = 1e-8
LOOP_TOL_DENSITY = 1e-6
NORB, N_PER_SPIN = 6, 3
STAND_IN_SETS = tuple(
    tuple(fci.cistring.addrs2str(NORB, N_PER_SPIN, range(n)) for n in dims)
    for dims in ((12, 11), (10, 10), (14, 8))
)


def _copy(array):
    return None if array is None else np.array(array, copy=True)


def _same_set(a, b) -> bool:
    return len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def _record(monkeypatch) -> list[SimpleNamespace]:
    """Wrap the module attribute ``embedded_step``; return the list of call records."""
    calls: list[SimpleNamespace] = []
    step = embedded.embedded_step

    def wrapper(problem, d_in, determinants=None):
        d_in_copy = _copy(d_in)
        injected = None if determinants is None else tuple(_copy(s) for s in determinants)
        out = step(problem, d_in, determinants)
        calls.append(
            SimpleNamespace(
                problem=problem,
                d_in=d_in_copy,
                injected=injected,
                e_solver=out.e_solver,
                determinants=(
                    None if out.determinants is None else tuple(_copy(s) for s in out.determinants)
                ),
                gamma=_copy(out.gamma),
                d_out=_copy(out.d_out),
                e_total=out.e_total,
                components=dict(out.components),
                sqd_result=out.sqd_result,
            )
        )
        return out

    monkeypatch.setattr(embedded, "embedded_step", wrapper)
    return calls


def _d0(problem) -> np.ndarray:
    """Independent D0 from the frame: core density plus the doubly occupied active orbitals."""
    fd = problem.frame_data
    c = fd.active_coeff
    occ = np.zeros(c.shape[1])
    occ[: problem.nelec[0]] += 1.0
    occ[: problem.nelec[1]] += 1.0
    return fd.core_density + c @ np.diag(occ) @ c.T


def _thread_count() -> int:
    return len(os.listdir("/proc/self/task"))


def _call(model, frame, env, pyridine, solver):
    # The entry rejects seed and allow_partial_subspace for "casci" and "hf".
    sqd_kwargs = dict(seed=SEED, allow_partial_subspace=True) if solver == "sqd" else {}
    return run_sqd_embedded(
        pyridine,
        active=AVAS_PI,
        environment=env if model else None,
        model=model,
        frame=frame,
        solver=solver,
        pe_options=PE_631GS_OPTIONS,
        **sqd_kwargs,
    )


def _run(model, frame, env, pyridine, monkeypatch, solver="sqd"):
    _blas_env(monkeypatch)
    calls = _record(monkeypatch)
    threads = _thread_count()
    result = _call(model, frame, env, pyridine, solver)
    # The parent process must not start the ffsim thread pool.
    assert _thread_count() == threads
    assert calls, "run_sqd_embedded did not call the module attribute embedded_step"
    if solver == "sqd":
        assert result.full_subspace is False, f"set {result.subspace_dims} is the full space"
    return result, calls


def _assert_main_result(result, call) -> None:
    """Main result: the public main result is the record of the last main-stage call."""
    assert np.array_equal(result.density_in, call.d_in)
    assert np.array_equal(result.density_out, call.d_out)
    assert np.array_equal(result.gamma, call.gamma)
    if call.determinants is None:
        assert result.determinants is None
    else:
        assert _same_set(result.determinants, call.determinants)
    assert result.e_solver == call.e_solver
    assert result.total_energy == call.e_total
    assert dict(result.components) == call.components


def _assert_dense(result, problem, ref, integrals) -> None:
    """Dense reference: E_T0 on the full space and an independent baseline run."""
    view = SimpleNamespace(
        e_solver=result.e_solver,
        gamma=result.gamma,
        d_out=result.density_out,
        e_total=result.total_energy,
        components=result.components,
    )
    _assert_matches_dense(view, ref)
    h1, h2, vacuum_core, delta_core = integrals
    e_core = vacuum_core + delta_core
    full = tuple(fci.cistring.make_strings(range(NORB), n) for n in problem.nelec)
    e_t0 = _dense_subblock(h1, h2, e_core, NORB, problem.nelec, full)[0]
    assert abs(result.e_t0 - e_t0) <= TOL_HA
    assert abs(result.residual - (result.e_solver - e_t0)) <= TOL_HA
    config = ReferenceConfig().validate()
    cap = embedded._host_cap_mb(config)
    baseline = run_reference(
        h1,
        h2,
        float(e_core),
        norb=NORB,
        nelec=problem.nelec,
        context=embedded._integral_context(problem, h1, h2, vacuum_core, delta_core),
        config=config,
        seed=SEED,
        host_available_mb=cap,
        rss_budget_mb=cap,
    )
    assert abs(result.baseline_energy - baseline.energy) <= TOL_HA
    assert (result.baseline_tier, result.baseline_method) == (baseline.tier, baseline.method)


def _assert_seeds(result, calls) -> None:
    """Sampling rounds: every sampling call returned SQDResult.seed == SEED; one record per call."""
    sampled = [c for c in calls if c.injected is None]
    seeds = [c.sqd_result.seed for c in calls if c.sqd_result is not None]
    assert len(seeds) == len(sampled) == len(calls)
    assert seeds == [SEED] * len(calls)
    assert result.sqd_result is calls[result.sampled_iteration - 1].sqd_result


def test_stand_in_sets_meet_premises(pyridine_631gs, water_env) -> None:
    # Scenarios 2, 3, 6 and 10b need three distinct partial sets whose total
    # energies at D0 differ, or the phase-2 and freeze checks cannot tell them apart.
    pytest.importorskip("cppe")
    problem = build_embedded_problem(
        pyridine_631gs,
        active=AVAS_PI,
        environment=water_env,
        model="pe",
        frame="vacuum",
        solver="sqd",
        pe_options=PE_631GS_OPTIONS,
    )
    d0 = _d0(problem)
    energies = [embedded_step(problem, d0, s).e_total for s in STAND_IN_SETS]
    for i, a in enumerate(STAND_IN_SETS):
        assert len(a[0]) * len(a[1]) < 20 * 20
        for j in range(i):
            b = STAND_IN_SETS[j]
            assert not all(
                len(x) == len(y) and np.array_equal(x, y) for x, y in zip(a, b, strict=True)
            )
            assert abs(energies[i] - energies[j]) >= 1e-6


@pytest.mark.sqd
@pytest.mark.parametrize("model", ["point_charge", None], ids=["point_charge", "none"])
def test_scenario_fixed_environment(pyridine_631gs, water_env, model, monkeypatch) -> None:
    # Scenarios 4 and 5: one sampled step at D0 is the whole public result.
    result, calls = _run(model, "vacuum", water_env, pyridine_631gs, monkeypatch)

    # Single call
    assert len(calls) == 1
    call = calls[0]
    problem = call.problem
    assert np.max(np.abs(call.d_in - _d0(problem))) <= TOL_D0
    assert result.last_delta_e is None
    assert result.single_shot_energy is None
    assert result.single_shot_density is None
    # Main result
    _assert_main_result(result, call)
    # Dense reference
    v, delta_nuclear = _environment_operator(problem.mol, model, water_env, None)
    integrals = active_integrals(problem.mol, problem.frame_data, v, delta_nuclear)
    ref = _fixed_charge_dense_reference(problem, water_env, result.determinants)
    _assert_dense(result, problem, ref, integrals)
    # Sampling rounds
    assert result.sampled_iteration == 1
    assert result.determinants_frozen_at is None
    _assert_seeds(result, calls)


def _converged(e_prev, e_last, delta_d) -> bool:
    return abs(e_last - e_prev) < LOOP_TOL_HA and delta_d < LOOP_TOL_DENSITY


@pytest.mark.sqd
@pytest.mark.parametrize("frame", ["vacuum", "relaxed"])
def test_scenario_pe_phase1(pyridine_631gs, water_env, frame, monkeypatch) -> None:
    # Scenario 1: phase 1 converges with real sampling; phase 1 is the main stage.
    pytest.importorskip("cppe")
    result, calls = _run("pe", frame, water_env, pyridine_631gs, monkeypatch)

    assert all(c.injected is None for c in calls), "scenario 1 must not reach phase 2"
    problem = calls[0].problem
    energies = [c.e_total for c in calls]
    delta_d = [float(np.max(np.abs(c.d_out - c.d_in))) for c in calls]
    # Density chain
    assert len(calls) >= 2
    assert np.max(np.abs(calls[0].d_in - _d0(problem))) <= TOL_D0
    for prev, call in zip(calls, calls[1:], strict=False):
        assert np.array_equal(call.d_in, prev.d_out)
    # Convergence record
    assert abs(result.last_delta_e - (energies[-1] - energies[-2])) <= 1e-14
    assert abs(result.last_delta_d - delta_d[-1]) <= 1e-14
    assert _converged(energies[-2], energies[-1], delta_d[-1])
    for k in range(1, len(calls) - 1):
        assert not _converged(energies[k - 1], energies[k], delta_d[k]), f"converged at {k + 1}"
    assert abs(result.single_shot_energy - (energies[-1] - energies[0])) <= 1e-12
    shot_d = float(np.max(np.abs(calls[-1].d_out - calls[0].d_out)))
    assert abs(result.single_shot_density - shot_d) <= 1e-12
    (history,) = result.history
    assert history.energies == tuple(energies)
    assert history.delta_d == tuple(delta_d)
    assert history.set_sizes == tuple(
        (len(c.determinants[0]), len(c.determinants[1])) for c in calls
    )
    assert history.seeds == tuple(c.sqd_result.seed for c in calls)
    # Main result
    _assert_main_result(result, calls[-1])
    # Dense reference
    v_in = _pe_operator(problem, water_env, result.density_in)[1]
    integrals = active_integrals(problem.mol, problem.frame_data, v_in, 0.0)
    ref = _pe_dense_reference(problem, water_env, result.density_in, result.determinants)
    _assert_dense(result, problem, ref, integrals)
    # Sampling rounds
    assert result.sampled_iteration == len(calls)
    assert result.determinants_frozen_at is None
    assert result.sqd_result is calls[-1].sqd_result
    _assert_seeds(result, calls)


def _stand_in(monkeypatch, sets=STAND_IN_SETS) -> list:
    """Install the scenario-2 stand-in; return the SQDResult objects it attaches.

    A sampling call (``determinants=None``) runs the real step on ``sets`` in
    turn (S1, S2, S3 by default) and attaches a new shallow copy of one real
    SQDResult, sampled once at the first call. Calls with an injected set pass
    through unchanged.
    """
    step = embedded.embedded_step
    attached: list = []
    base: list = []

    def stand_in(problem, d_in, determinants=None):
        if determinants is not None:
            return step(problem, d_in, determinants)
        if not base:
            base.append(step(problem, d_in).sqd_result)
        attached.append(copy.copy(base[0]))
        out = step(problem, d_in, sets[(len(attached) - 1) % len(sets)])
        return dataclasses.replace(out, sqd_result=attached[-1])

    monkeypatch.setattr(embedded, "embedded_step", stand_in)
    return attached


def _assert_stage(stage, d0) -> None:
    """Density chain and convergence record of one stage.

    The stage starts at D0, feeds D_out back and stops at the first convergence.
    """
    assert np.max(np.abs(stage[0].d_in - d0)) <= TOL_D0
    for prev, call in zip(stage, stage[1:], strict=False):
        assert np.array_equal(call.d_in, prev.d_out)
    energies = [c.e_total for c in stage]
    delta_d = [float(np.max(np.abs(c.d_out - c.d_in))) for c in stage]
    assert _converged(energies[-2], energies[-1], delta_d[-1])
    for k in range(1, len(stage) - 1):
        assert not _converged(energies[k - 1], energies[k], delta_d[k]), f"converged at {k + 1}"


def _assert_main_stage(result, stage) -> None:
    """Convergence record: the public loop numbers recomputed from the main-stage records."""
    assert len(stage) >= 2
    assert abs(result.last_delta_e - (stage[-1].e_total - stage[-2].e_total)) <= 1e-14
    last_d = float(np.max(np.abs(stage[-1].d_out - stage[-1].d_in)))
    assert abs(result.last_delta_d - last_d) <= 1e-14
    assert abs(result.single_shot_energy - (stage[-1].e_total - stage[0].e_total)) <= 1e-12
    shot_d = float(np.max(np.abs(stage[-1].d_out - stage[0].d_out)))
    assert abs(result.single_shot_density - shot_d) <= 1e-12


def _assert_history(history, stage, seeds) -> None:
    """Convergence record: one history entry equals the records of its stage, step by step."""
    assert history.energies == tuple(c.e_total for c in stage)
    assert history.delta_d == tuple(float(np.max(np.abs(c.d_out - c.d_in))) for c in stage)
    sizes = tuple(
        None if c.determinants is None else (len(c.determinants[0]), len(c.determinants[1]))
        for c in stage
    )
    assert history.set_sizes == sizes
    assert history.seeds == seeds


@pytest.mark.sqd
def test_scenario_pe_phase2(pyridine_631gs, water_env, monkeypatch) -> None:
    # Scenario 2: phase 1 cycles S1 -> S2 -> S3 and cannot converge; phase 2 on the
    # first set is the main stage, and the rerun on S3 gives the freeze sensitivity.
    pytest.importorskip("cppe")
    attached = _stand_in(monkeypatch)
    result, calls = _run("pe", "vacuum", water_env, pyridine_631gs, monkeypatch)

    # Stand-in premises: a different real SQDResult per phase-1 step, seed = SEED.
    assert len(attached) == 15
    assert all(type(r) is SQDResult and r.seed == SEED for r in attached)
    assert len({id(r) for r in attached}) == len(attached)
    # Stages from the records only: every stage starts at D0.
    problem = calls[0].problem
    d0 = _d0(problem)
    starts = [i for i, c in enumerate(calls) if np.max(np.abs(c.d_in - d0)) <= TOL_D0]
    assert len(starts) == 3 and starts[0] == 0, f"stage starts {starts}"
    phase1, phase2, rerun = (calls[a:b] for a, b in zip(starts, starts[1:] + [None], strict=True))
    assert all(c.injected is None for c in phase1)
    assert all(c.injected is not None for c in phase2 + rerun)
    assert _same_set(phase1[-1].determinants, STAND_IN_SETS[2])
    # Phase-2 count
    assert len(phase1) == 15
    assert len(phase2) <= 15 and len(rerun) <= 15
    assert all(_same_set(c.injected, phase1[0].determinants) for c in phase2)
    assert all(_same_set(c.injected, phase1[-1].determinants) for c in rerun)
    sensitivity = rerun[-1].e_total - phase2[-1].e_total
    assert abs(result.freeze_sensitivity_ha - sensitivity) <= 1e-12
    assert result.freeze_sensitivity_reason is None
    # Density chain
    assert np.array_equal(phase1[0].d_in, phase2[0].d_in)
    assert np.array_equal(phase1[0].d_in, rerun[0].d_in)
    for prev, call in zip(phase1, phase1[1:], strict=False):
        assert np.array_equal(call.d_in, prev.d_out)
    _assert_stage(phase2, d0)
    _assert_stage(rerun, d0)
    # Convergence record
    _assert_main_stage(result, phase2)
    assert len(result.history) == 2
    _assert_history(result.history[0], phase1, (SEED,) * 15)
    _assert_history(result.history[1], phase2, (None,) * len(phase2))
    # Main result
    _assert_main_result(result, phase2[-1])
    # Dense reference
    v_in = _pe_operator(problem, water_env, result.density_in)[1]
    integrals = active_integrals(problem.mol, problem.frame_data, v_in, 0.0)
    ref = _pe_dense_reference(problem, water_env, result.density_in, result.determinants)
    _assert_dense(result, problem, ref, integrals)
    # Sampling rounds
    assert result.sampled_iteration == 1
    assert result.determinants_frozen_at == 1
    assert result.sqd_result is phase1[0].sqd_result
    assert result.sqd_result is attached[0]


@pytest.mark.sqd
@pytest.mark.parametrize(
    "solver, frame",
    [("casci", "vacuum"), ("casci", "relaxed"), ("hf", "vacuum")],
    ids=["casci-vacuum", "casci-relaxed", "hf-vacuum"],
)
def test_scenario_pe_fixed_solver(pyridine_631gs, water_env, solver, frame, monkeypatch) -> None:
    # Scenario 8: the "casci" and "hf" loops converge without a stand-in; the one
    # loop is the main stage, and the SQD-only fields stay None.
    pytest.importorskip("cppe")
    result, calls = _run("pe", frame, water_env, pyridine_631gs, monkeypatch, solver=solver)

    assert all(c.injected is None and c.determinants is None for c in calls)
    problem = calls[0].problem
    # Density chain and convergence record
    _assert_stage(calls, _d0(problem))
    _assert_main_stage(result, calls)
    (history,) = result.history
    _assert_history(history, calls, (None,) * len(calls))
    # Main result
    _assert_main_result(result, calls[-1])
    # Dense reference on the full space ("casci") or the HF determinant ("hf")
    if solver == "casci":
        strings = tuple(fci.cistring.make_strings(range(NORB), n) for n in problem.nelec)
    else:
        strings = tuple(fci.cistring.addrs2str(NORB, n, [0]) for n in problem.nelec)
    ref = _pe_dense_reference(problem, water_env, result.density_in, strings)
    view = SimpleNamespace(
        e_solver=result.e_solver,
        gamma=result.gamma,
        d_out=result.density_out,
        e_total=result.total_energy,
        components=result.components,
    )
    _assert_matches_dense(view, ref)
    assert (result.e_t0, result.residual) == (None, None)
    assert (result.baseline_energy, result.baseline_tier, result.baseline_method) == (None,) * 3
    # Sampling rounds
    assert result.sampled_iteration is None
    assert result.determinants_frozen_at is None
    assert result.sqd_result is None
    assert all(c.sqd_result is None for c in calls)


ALT_HA = 1e-7
S1, S3 = STAND_IN_SETS[0], STAND_IN_SETS[2]


def _never(*_) -> bool:
    return False


def _perturb(monkeypatch, alternate=_never, fail=_never) -> SimpleNamespace:
    """Wrap ``embedded_step`` again to shift or fail selected calls.

    Every call, a failed one too, adds a copy of its injected set (or None) to
    ``attempts``. The n-th call with ``alternate(set)`` true gets (-1)**n * 1e-7 Ha
    added to its total energy. A call with ``fail(attempts)`` true raises a new
    InducedDipoleConvergenceError before the step; ``raised`` keeps the objects.
    """
    step = embedded.embedded_step
    log = SimpleNamespace(attempts=[], raised=[], shifted=0)

    def wrapper(problem, d_in, determinants=None):
        log.attempts.append(None if determinants is None else tuple(_copy(s) for s in determinants))
        if fail(log.attempts):
            log.raised.append(InducedDipoleConvergenceError("stand-in induced-dipole failure"))
            raise log.raised[-1]
        out = step(problem, d_in, determinants)
        if not alternate(determinants):
            return out
        log.shifted += 1
        return dataclasses.replace(out, e_total=out.e_total + (-1) ** log.shifted * ALT_HA)

    monkeypatch.setattr(embedded, "embedded_step", wrapper)
    return log


def _count(log, determinants) -> int:
    if determinants is None:
        return sum(a is None for a in log.attempts)
    return sum(a is not None and _same_set(a, determinants) for a in log.attempts)


def _injects(determinants) -> bool:
    return determinants is not None


def _injects_s3(determinants) -> bool:
    return determinants is not None and _same_set(determinants, S3)


def _run_raises(exc_type, solver, env, pyridine, monkeypatch):
    """Run the PE entry on the vacuum frame; return the raised object and the records."""
    _blas_env(monkeypatch)
    calls = _record(monkeypatch)
    threads = _thread_count()
    with pytest.raises(exc_type) as info:
        _call("pe", "vacuum", env, pyridine, solver)
    assert _thread_count() == threads
    return info.value, calls


def _stages(calls, d0) -> tuple[list, list, list]:
    """Phase 1, phase 2 and the rerun from the records: each stage starts at D0."""
    starts = [i for i, c in enumerate(calls) if np.max(np.abs(c.d_in - d0)) <= TOL_D0]
    assert len(starts) == 3 and starts[0] == 0, f"stage starts {starts}"
    bounds = zip(starts, starts[1:] + [None], strict=True)
    return tuple(calls[a:b] for a, b in bounds)


@pytest.mark.sqd
def test_scenario_pe_phase2_diverges(pyridine_631gs, water_env, monkeypatch) -> None:
    # Scenario 3: as scenario 2, but each call on an injected set shifts the energy
    # by an alternating 1e-7 Ha, so phase 2 cannot converge either.
    pytest.importorskip("cppe")
    _stand_in(monkeypatch)
    log = _perturb(monkeypatch, alternate=_injects)
    _, calls = _run_raises(PELoopConvergenceError, "sqd", water_env, pyridine_631gs, monkeypatch)

    assert _same_set(calls[14].determinants, S3)
    # Phase-2 non-convergence: 15 sampling calls, 15 calls on the first set, no rerun on S3
    assert _count(log, None) == 15
    assert _count(log, S1) == 15
    assert len(log.attempts) == 30


@pytest.mark.sqd
@pytest.mark.parametrize("failure", ["not_converged", "induced_dipole"], ids=["6a", "6b"])
def test_scenario_pe_freeze_rerun_fails(pyridine_631gs, water_env, failure, monkeypatch) -> None:
    # Scenario 6: as scenario 2, but the rerun on S3 does not converge (6a) or
    # raises (6b); the entry still returns the phase-2 main result.
    pytest.importorskip("cppe")
    attached = _stand_in(monkeypatch)
    if failure == "not_converged":
        log = _perturb(monkeypatch, alternate=_injects_s3)
    else:
        log = _perturb(monkeypatch, fail=lambda attempts: _injects_s3(attempts[-1]))
    result, calls = _run("pe", "vacuum", water_env, pyridine_631gs, monkeypatch)

    assert all(c.injected is None for c in calls[:15])
    assert _same_set(calls[14].determinants, S3)
    phase2 = [c for c in calls[15:] if c.injected is not None and _same_set(c.injected, S1)]
    assert all(a is b for a, b in zip(phase2, calls[15 : 15 + len(phase2)], strict=True))
    # Sensitivity failure
    assert result.freeze_sensitivity_ha is None
    assert isinstance(result.freeze_sensitivity_reason, str) and result.freeze_sensitivity_reason
    assert _count(log, S3) == (15 if failure == "not_converged" else 1)
    assert len(log.attempts) == 15 + len(phase2) + _count(log, S3)
    # Density chain: every stage starts at the phase-1 D_in; each later D_in is the previous D_out.
    # The 6b rerun raises before its first step, so it leaves no record.
    problem = calls[0].problem
    rerun = calls[15 + len(phase2) :]
    assert len(rerun) == (15 if failure == "not_converged" else 0)
    assert np.max(np.abs(calls[0].d_in - _d0(problem))) <= TOL_D0
    for stage in (calls[:15], phase2, rerun):
        assert not stage or np.array_equal(stage[0].d_in, calls[0].d_in)
        for prev, call in zip(stage, stage[1:], strict=False):
            assert np.array_equal(call.d_in, prev.d_out)
    # Convergence record: phase 2 is the main stage; the history has phase 1 and phase 2 only
    _assert_stage(phase2, _d0(problem))
    _assert_main_stage(result, phase2)
    assert len(result.history) == 2
    _assert_history(result.history[0], calls[:15], (SEED,) * 15)
    _assert_history(result.history[1], phase2, (None,) * len(phase2))
    # Main result
    _assert_main_result(result, phase2[-1])
    # Dense reference
    v_in = _pe_operator(problem, water_env, result.density_in)[1]
    integrals = active_integrals(problem.mol, problem.frame_data, v_in, 0.0)
    ref = _pe_dense_reference(problem, water_env, result.density_in, result.determinants)
    _assert_dense(result, problem, ref, integrals)
    # Sampling rounds
    assert result.sampled_iteration == 1
    assert result.determinants_frozen_at == 1
    assert result.sqd_result is calls[0].sqd_result
    assert result.sqd_result is attached[0]


@pytest.mark.parametrize("solver", ["casci", "hf"])
def test_scenario_pe_fixed_solver_diverges(pyridine_631gs, water_env, solver, monkeypatch) -> None:
    # Scenario 7: every call shifts the energy by an alternating 1e-7 Ha.
    pytest.importorskip("cppe")
    log = _perturb(monkeypatch, alternate=lambda _: True)
    _run_raises(PELoopConvergenceError, solver, water_env, pyridine_631gs, monkeypatch)
    # Fixed-solver non-convergence
    assert len(log.attempts) == 15


@pytest.mark.sqd
def test_scenario_pe_energy_only_phase1(pyridine_631gs, water_env, monkeypatch) -> None:
    # Scenario 9: phase 1 always gets S1 and fails on the energy alone; phase 2 and
    # the rerun on S1 are not shifted and converge.
    pytest.importorskip("cppe")
    attached = _stand_in(monkeypatch, sets=(S1,))
    _perturb(monkeypatch, alternate=lambda d: d is None)
    result, calls = _run("pe", "vacuum", water_env, pyridine_631gs, monkeypatch)

    assert len(attached) == 15
    assert all(type(r) is SQDResult and r.seed == SEED for r in attached)
    assert len({id(r) for r in attached}) == len(attached)
    problem = calls[0].problem
    d0 = _d0(problem)
    phase1, phase2, rerun = _stages(calls, d0)
    # Premise: phase 1 has only S1 and its density converges.
    assert all(c.injected is None and _same_set(c.determinants, S1) for c in phase1)
    assert np.max(np.abs(phase1[-1].d_out - phase1[-1].d_in)) < LOOP_TOL_DENSITY
    assert all(c.injected is not None and _same_set(c.injected, S1) for c in phase2 + rerun)
    # Energy-only non-convergence
    assert len(phase1) == 15
    assert result.determinants_frozen_at == 1
    sensitivity = rerun[-1].e_total - phase2[-1].e_total
    assert abs(result.freeze_sensitivity_ha - sensitivity) <= 1e-12
    # Density chain
    assert np.array_equal(phase1[0].d_in, phase2[0].d_in)
    assert np.array_equal(phase1[0].d_in, rerun[0].d_in)
    for prev, call in zip(phase1, phase1[1:], strict=False):
        assert np.array_equal(call.d_in, prev.d_out)
    _assert_stage(phase2, d0)
    _assert_stage(rerun, d0)
    # Convergence record
    _assert_main_stage(result, phase2)
    assert len(result.history) == 2
    _assert_history(result.history[0], phase1, (SEED,) * 15)
    _assert_history(result.history[1], phase2, (None,) * len(phase2))
    # Main result
    _assert_main_result(result, phase2[-1])
    # Dense reference
    v_in = _pe_operator(problem, water_env, result.density_in)[1]
    integrals = active_integrals(problem.mol, problem.frame_data, v_in, 0.0)
    ref = _pe_dense_reference(problem, water_env, result.density_in, result.determinants)
    _assert_dense(result, problem, ref, integrals)
    # Sampling rounds
    assert result.sampled_iteration == 1
    assert result.sqd_result is phase1[0].sqd_result
    assert result.sqd_result is attached[0]


def _second_call(attempts) -> bool:
    return len(attempts) == 2


def _second_injected_call(attempts) -> bool:
    return attempts[-1] is not None and sum(a is not None for a in attempts) == 2


@pytest.mark.parametrize(
    "solver, phase2, expected",
    [
        pytest.param("sqd", False, 2, marks=pytest.mark.sqd, id="10a"),
        pytest.param("sqd", True, 17, marks=pytest.mark.sqd, id="10b"),
        pytest.param("casci", False, 2, id="10c"),
        pytest.param("hf", False, 2, id="10d"),
    ],
)
def test_scenario_pe_induced_dipole_error(
    pyridine_631gs, water_env, solver, phase2, expected, monkeypatch
) -> None:
    # Scenario 10: a cppe failure in the main loop (phase 1, phase 2, "casci",
    # "hf") leaves the entry unchanged and stops the loop at once.
    pytest.importorskip("cppe")
    if phase2:
        _stand_in(monkeypatch)
    log = _perturb(monkeypatch, fail=_second_injected_call if phase2 else _second_call)
    raised, calls = _run_raises(
        InducedDipoleConvergenceError, solver, water_env, pyridine_631gs, monkeypatch
    )

    if phase2:
        assert _same_set(calls[14].determinants, S3)
    # Dipole error
    assert len(log.raised) == 1
    assert raised is log.raised[0]
    assert len(log.attempts) == expected
    assert len(calls) == expected - 1

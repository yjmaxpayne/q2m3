"""Negative controls of ``run_sqd_embedded`` built on the public entry.

Each test builds one non-conforming implementation with monkeypatch, runs the
public entry and shows that the named check-4 criterion rejects it. The control
test runs the same criteria without a mutant and shows that they pass. Only the
phase-2 gamma test samples; the other setups replace sampling with the injected
set S1.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import fci

from q2m3.interfaces.embedded_frame import active_integrals
from q2m3.sqd import embedded
from q2m3.sqd.exceptions import PELoopConvergenceError
from tests.sqd.test_embedded_scenarios import (
    ALT_HA,
    LOOP_TOL_DENSITY,
    N_PER_SPIN,
    NORB,
    S1,
    S3,
    SEED,
    _assert_dense,
    _assert_history,
    _assert_main_result,
    _assert_main_stage,
    _assert_seeds,
    _assert_stage,
    _call,
    _count,
    _d0,
    _injects,
    _injects_s3,
    _perturb,
    _run,
    _run_raises,
    _same_set,
    _second_call,
    _stages,
    _stand_in,
)
from tests.sqd.test_embedded_step import (
    _environment_operator,
    _fixed_charge_dense_reference,
    _pe_dense_reference,
    _pe_operator,
)

pytestmark = [pytest.mark.sqd, pytest.mark.slow]

FULL = (fci.cistring.make_strings(range(NORB), N_PER_SPIN),) * 2
GAMMA_LINE = 'out.gamma - ref["gamma"]'


def _fails_at(check, *args, text: str) -> None:
    """Assert that ``check`` fails on a statement that contains ``text``."""
    with pytest.raises(AssertionError) as info:
        check(*args)
    entry = info.traceback[-1]
    statement = str(entry.statement).strip()
    print(f"FAILED-AT {entry.path.name}:{entry.lineno + 1}: {statement}")
    assert text in statement, statement


def _no_sampling(monkeypatch) -> None:
    """Replace every sampling call by a call on the injected set S1."""
    step = embedded.embedded_step

    def no_sampling(problem, d_in, determinants=None):
        return step(problem, d_in, S1 if determinants is None else determinants)

    monkeypatch.setattr(embedded, "embedded_step", no_sampling)


def _dense(result, calls, model, env):
    """Dense-reference inputs: the problem, the dense reference and the integrals at the public D_in."""
    problem = calls[0].problem
    if model == "pe":
        v, delta_nuclear = _pe_operator(problem, env, result.density_in)[1], 0.0
        ref = _pe_dense_reference(problem, env, result.density_in, result.determinants)
    else:
        v, delta_nuclear = _environment_operator(problem.mol, model, env, None)
        ref = _fixed_charge_dense_reference(problem, env, result.determinants)
    return problem, ref, active_integrals(problem.mol, problem.frame_data, v, delta_nuclear)


def _run_phase1(model, env, pyridine, monkeypatch, *mutants):
    """Setups A to C: S1 in every step; the PE loop converges in phase 1."""
    if model == "pe":
        pytest.importorskip("cppe")
    _no_sampling(monkeypatch)
    for mutant in mutants:
        mutant(monkeypatch)
    return _run(model, "vacuum", env, pyridine, monkeypatch)


def _check_4f(result, calls, d0) -> None:
    phase1, phase2, rerun = _stages(calls, d0)
    assert len(phase1) == 15
    assert len(phase2) <= 15 and len(rerun) <= 15
    assert all(_same_set(c.injected, phase1[0].determinants) for c in phase2)
    assert all(_same_set(c.injected, phase1[-1].determinants) for c in rerun)
    assert abs(result.freeze_sensitivity_ha - (rerun[-1].e_total - phase2[-1].e_total)) <= 1e-12


def _check_4g(log) -> None:
    assert _count(log, None) == 15
    assert _count(log, S1) == 15
    assert len(log.attempts) == 30


def _phase2_mutant(kind):
    """Phase-2 mutants: change only the second ``_run_stage`` call, which is phase 2."""

    def install(monkeypatch) -> None:
        real = embedded._run_stage
        stages: list = []

        def iterate(problem, determinants=None):
            if len(stages) != 1:
                out = real(problem, determinants)
                stages.append(out[0])
                return out
            phase1 = stages[0]
            saved = embedded._LOOP_MAX_ITER, embedded._reference_density
            if kind == "w10a":
                determinants = phase1.outputs[-1].determinants
            elif kind == "w10b":
                embedded._reference_density = lambda _problem: phase1.outputs[-1].d_out
            elif kind == "w10c":
                embedded._LOOP_MAX_ITER = max(saved[0] - len(phase1.outputs), 1)
            else:
                embedded._LOOP_MAX_ITER = saved[0] + 1
            try:
                out = real(problem, determinants)
            finally:
                embedded._LOOP_MAX_ITER, embedded._reference_density = saved
            stages.append(out[0])
            return out

        monkeypatch.setattr(embedded, "_run_stage", iterate)

    return install


def _run_phase2(env, pyridine, monkeypatch, *mutants):
    """Setup D: scenario 2 with S1 instead of the one real sample."""
    pytest.importorskip("cppe")
    _no_sampling(monkeypatch)
    _stand_in(monkeypatch)
    for mutant in mutants:
        mutant(monkeypatch)
    return _run("pe", "vacuum", env, pyridine, monkeypatch)


def _run_diverges(env, pyridine, monkeypatch, *mutants):
    """Setup E: scenario 3 with S1 instead of the one real sample."""
    pytest.importorskip("cppe")
    _no_sampling(monkeypatch)
    _stand_in(monkeypatch)
    log = _perturb(monkeypatch, alternate=_injects)
    for mutant in mutants:
        mutant(monkeypatch)
    _run_raises(PELoopConvergenceError, "sqd", env, pyridine, monkeypatch)
    return log


def _energy_bound(monkeypatch) -> None:
    """Setup A': shift E by +-1e-7 Ha up to the first step with dD < 1e-6.

    The density then allows a stop one step before the energy does, so the
    stop step is bound by the energy criterion.
    """
    step = embedded.embedded_step
    state = {"n": 0, "done": False}

    def shifted(problem, d_in, determinants=None):
        out = step(problem, d_in, determinants)
        if state["done"]:
            return out
        state["done"] = float(np.max(np.abs(out.d_out - d_in))) < LOOP_TOL_DENSITY
        state["n"] += 1
        return dataclasses.replace(out, e_total=out.e_total + (-1) ** state["n"] * ALT_HA)

    monkeypatch.setattr(embedded, "embedded_step", shifted)


def _assert_energy_bound(calls) -> None:
    """Premise of setup A': the density had converged one step before the stop."""
    assert float(np.max(np.abs(calls[-2].d_out - calls[-2].d_in))) < LOOP_TOL_DENSITY
    assert abs(calls[-2].e_total - calls[-3].e_total) > 1e-8


def _check_4e_object(result, calls) -> None:
    # Sampling rounds, scenario 2: the embedded SQDResult is the object of the first phase-1 step.
    phase1 = _stages(calls, _d0(calls[0].problem))[0]
    assert result.sampled_iteration == 1
    assert result.determinants_frozen_at == 1
    assert result.sqd_result is phase1[0].sqd_result


def _run_phase2_sampled(env, pyridine, monkeypatch, *mutants):
    """Setup F: scenario 2 with one real sample, so every step carries an SQDResult."""
    pytest.importorskip("cppe")
    _stand_in(monkeypatch)
    for mutant in mutants:
        mutant(monkeypatch)
    return _run("pe", "vacuum", env, pyridine, monkeypatch)


def _run_fixed_diverges(solver, env, pyridine, monkeypatch, *mutants):
    """Setup G: scenario 7; return the perturbation log and the entry call."""
    pytest.importorskip("cppe")
    log = _perturb(monkeypatch, alternate=lambda _: True)
    for mutant in mutants:
        mutant(monkeypatch)
    return log, lambda: _run_raises(PELoopConvergenceError, solver, env, pyridine, monkeypatch)


def _run_rerun_fails(failure, env, pyridine, monkeypatch, *mutants):
    """Setup H: scenario 6 with S1 instead of the one real sample.

    6a shifts every call on S3 by an alternating 1e-7 Ha; 6b raises on the first
    call on S3. Return the perturbation log and the entry call.
    """
    pytest.importorskip("cppe")
    _no_sampling(monkeypatch)
    _stand_in(monkeypatch)
    if failure == "6a":
        log = _perturb(monkeypatch, alternate=_injects_s3)
    else:
        log = _perturb(monkeypatch, fail=lambda attempts: _injects_s3(attempts[-1]))
    for mutant in mutants:
        mutant(monkeypatch)
    return log, lambda: _run("pe", "vacuum", env, pyridine, monkeypatch)


def _entry_result(entry):
    """Sensitivity failure: the entry returns the main result; an exception of any type fails."""
    try:
        outcome = entry()
    except Exception as exc:  # noqa: BLE001
        print(f"RAISED {type(exc).__name__}: {exc}")
        outcome = None
    assert outcome is not None, "the entry raised"
    return outcome


def _check_4i(result, log, failure) -> None:
    assert result.freeze_sensitivity_ha is None
    assert isinstance(result.freeze_sensitivity_reason, str) and result.freeze_sensitivity_reason
    assert _count(log, S3) == (15 if failure == "6a" else 1)


def _check_4b(result, calls) -> None:
    assert len(calls) == 1
    assert result.last_delta_e is None
    assert result.single_shot_energy is None
    assert result.single_shot_density is None


def _check_4d_history(result, calls) -> None:
    # Convergence record, scenario 2: phase 1 and phase 2 only, step by step against the records.
    phase1, phase2, _ = _stages(calls, _d0(calls[0].problem))
    assert len(result.history) == 2
    _assert_history(result.history[0], phase1, (SEED,) * 15)
    _assert_history(result.history[1], phase2, (None,) * len(phase2))


CONTROL_SETUPS = ["pe", "pe_energy", "point_charge", "none", "phase2", "diverges"]
CONTROL_SETUPS += ["phase2_sampled", "casci_diverges", "hf_diverges", "rerun_6a", "rerun_6b"]
CONTROL_SETUPS += ["casci_converges", "hf_converges", "energy_only"]


def _run_fixed(solver, env, pyridine, monkeypatch, *mutants):
    """Setup I: scenario 8, the real "casci" or "hf" loop without a stand-in."""
    pytest.importorskip("cppe")
    for mutant in mutants:
        mutant(monkeypatch)
    return _run("pe", "vacuum", env, pyridine, monkeypatch, solver=solver)


def _check_4e_fixed(result) -> None:
    # Sampling rounds, scenario 8: no sampled step, no frozen set, no embedded SQDResult.
    assert result.sampled_iteration is None
    assert result.determinants_frozen_at is None
    assert result.sqd_result is None


@pytest.mark.parametrize("setup", CONTROL_SETUPS)
def test_control_setups_pass(pyridine_631gs, water_env, setup, monkeypatch) -> None:
    # The criteria that reject the mutants below pass on the same setups unchanged.
    if setup.endswith("_diverges"):
        log, entry = _run_fixed_diverges(setup[:-9], water_env, pyridine_631gs, monkeypatch)
        entry()
        assert len(log.attempts) == 15
        return
    if setup.endswith("_converges"):
        result, calls = _run_fixed(setup[:-10], water_env, pyridine_631gs, monkeypatch)
        _check_4e_fixed(result)
        _assert_main_result(result, calls[-1])
        return
    if setup.startswith("rerun_"):
        failure = setup[6:]
        log, entry = _run_rerun_fails(failure, water_env, pyridine_631gs, monkeypatch)
        result, calls = _entry_result(entry)
        _check_4i(result, log, failure)
        _assert_main_result(result, _phase2_of_rerun_fails(calls)[-1])
        _check_4a_4d_rerun_fails(result, calls, water_env)
        return
    if setup == "energy_only":
        result, calls = _run_energy_only(water_env, pyridine_631gs, monkeypatch)
        _check_4e_energy_only(result)
        _check_4l(result, calls)
        return
    if setup == "phase2_sampled":
        result, calls = _run_phase2_sampled(water_env, pyridine_631gs, monkeypatch)
        _check_4e_object(result, calls)
        _check_4d_history(result, calls)
        _check_4f(result, calls, _d0(calls[0].problem))
        _assert_main_result(result, _stages(calls, _d0(calls[0].problem))[1][-1])
        return
    if setup == "pe_energy":
        _, calls = _run_phase1("pe", water_env, pyridine_631gs, monkeypatch, _energy_bound)
        _assert_energy_bound(calls)
        _assert_stage(calls, _d0(calls[0].problem))
        return
    if setup == "diverges":
        _check_4g(_run_diverges(water_env, pyridine_631gs, monkeypatch))
        return
    if setup == "phase2":
        result, calls = _run_phase2(water_env, pyridine_631gs, monkeypatch)
        d0 = _d0(calls[0].problem)
        _check_4f(result, calls, d0)
        _check_4e_object(result, calls)
        _assert_stage(_stages(calls, d0)[1], d0)
        _assert_main_result(result, _stages(calls, d0)[1][-1])
        _assert_dense(result, *_dense(result, calls, "pe", water_env))
        return
    model = None if setup == "none" else setup
    result, calls = _run_phase1(model, water_env, pyridine_631gs, monkeypatch)
    if model == "pe":
        _assert_stage(calls, _d0(calls[0].problem))
        _assert_main_stage(result, calls)
    else:
        _check_4b(result, calls)
    _assert_main_result(result, calls[-1])
    _assert_dense(result, *_dense(result, calls, model, water_env))


def _t0_gamma_result(monkeypatch) -> None:
    """The public gamma is the full-space CASCI gamma at the last D_in."""
    seen = {}
    report, cls = embedded._last_step_report, embedded.EmbeddedSQDResult

    def capture(problem, loop, full):
        seen["problem"] = problem
        return report(problem, loop, full)

    def build(**fields):
        p = seen["problem"]
        v = embedded._environment_operator(p, fields["density_in"])
        h1, h2, vacuum_core, delta_core = active_integrals(p.mol, p.frame_data, v, p.delta_nuclear)
        gamma = embedded._solve("casci", h1, h2, float(vacuum_core + delta_core), p.nelec)[1]
        assert np.max(np.abs(gamma - fields["gamma"])) > 1e-5, "T0 gamma equals the SQD gamma"
        return cls(**{**fields, "gamma": gamma})

    monkeypatch.setattr(embedded, "_last_step_report", capture)
    monkeypatch.setattr(embedded, "EmbeddedSQDResult", build)


@pytest.mark.parametrize("model", ["pe", "point_charge", None], ids=["pe", "point_charge", "none"])
def test_w6_public_gamma_from_t0(pyridine_631gs, water_env, model, monkeypatch) -> None:
    result, calls = _run_phase1(model, water_env, pyridine_631gs, monkeypatch, _t0_gamma_result)
    _fails_at(_assert_dense, result, *_dense(result, calls, model, water_env), text=GAMMA_LINE)


def _wrong_step_gamma(monkeypatch) -> None:
    step = embedded.embedded_step

    def wrong(problem, d_in, determinants=None):
        out = step(problem, d_in, determinants)
        return dataclasses.replace(out, gamma=out.gamma + 1e-3 * np.eye(len(out.gamma)))

    monkeypatch.setattr(embedded, "embedded_step", wrong)


def test_r6_wrong_step_gamma_fails_only_dense_check(pyridine_631gs, water_env, monkeypatch) -> None:
    # The step itself returns a wrong gamma and the loop passes it on faithfully:
    # The main-result check cannot see it, so the dense gamma comparison must.
    result, calls = _run_phase1("pe", water_env, pyridine_631gs, monkeypatch, _wrong_step_gamma)
    _assert_main_result(result, calls[-1])
    _fails_at(_assert_dense, result, *_dense(result, calls, "pe", water_env), text=GAMMA_LINE)


def test_w7_phase2_gamma_from_sqd_result(pyridine_631gs, water_env, monkeypatch) -> None:
    # Real sampling once: the embedded SQDResult must carry a gamma of another state.
    pytest.importorskip("cppe")
    _stand_in(monkeypatch)
    cls = embedded.EmbeddedSQDResult

    def build(**fields):
        assert fields["determinants_frozen_at"] == 1, "phase 2 was not reached"
        gamma = np.asarray(fields["sqd_result"].diagnostics["rdm1_active"], dtype=float)
        assert np.max(np.abs(gamma - fields["gamma"])) > 1e-5, "SQDResult gamma equals phase 2"
        return cls(**{**fields, "gamma": gamma})

    monkeypatch.setattr(embedded, "EmbeddedSQDResult", build)
    result, calls = _run("pe", "vacuum", water_env, pyridine_631gs, monkeypatch)
    _fails_at(_assert_dense, result, *_dense(result, calls, "pe", water_env), text=GAMMA_LINE)


def _t0_density_loop(monkeypatch) -> None:
    """Feed the full-space D_out back and judge convergence with it."""
    step = embedded.embedded_step

    def iterate(problem, determinants=None):
        d_in, d_ins, outputs = embedded._reference_density(problem), [], []
        for _ in range(embedded._LOOP_MAX_ITER):
            d_ins.append(d_in)
            out = embedded.embedded_step(problem, d_in, determinants)
            outputs.append(dataclasses.replace(out, d_out=step(problem, d_in, FULL).d_out))
            stage = embedded._StageRecord(tuple(d_ins), tuple(outputs))
            if embedded._stage_converged(stage):
                return stage, True
            d_in = outputs[-1].d_out
        return stage, False

    monkeypatch.setattr(embedded, "_run_stage", iterate)


def test_w8_t0_density_fed_back(pyridine_631gs, water_env, monkeypatch) -> None:
    _, calls = _run_phase1("pe", water_env, pyridine_631gs, monkeypatch, _t0_density_loop)
    _fails_at(_assert_stage, calls, _d0(calls[0].problem), text="prev.d_out")


def _stale_convergence(kind):
    """Judge convergence with the |dE|, the dD or both of the step before."""

    def install(monkeypatch) -> None:
        def converged(stage) -> bool:
            if len(stage.outputs) < 3:
                return False
            prev = embedded._StageRecord(stage.d_ins[:-1], stage.outputs[:-1])
            energy = prev if kind in ("energy", "both") else stage
            density = prev if kind in ("density", "both") else stage
            return (
                abs(energy.last_delta_e) < embedded._LOOP_TOL_HA
                and density.delta_d[-1] < embedded._LOOP_TOL_DENSITY
            )

        monkeypatch.setattr(embedded, "_stage_converged", converged)

    return install


@pytest.mark.parametrize("kind", ["both", "energy", "density"])
def test_w9_stale_convergence(pyridine_631gs, water_env, kind, monkeypatch) -> None:
    # Setup A stops on the density, so a stale |dE| needs setup A' to change the stop step.
    setup = (_energy_bound,) if kind == "energy" else ()
    mutant = _stale_convergence(kind)
    _, calls = _run_phase1("pe", water_env, pyridine_631gs, monkeypatch, *setup, mutant)
    _fails_at(_assert_stage, calls, _d0(calls[0].problem), text="converged at")


def test_w10a_phase2_freezes_last_set(pyridine_631gs, water_env, monkeypatch) -> None:
    result, calls = _run_phase2(water_env, pyridine_631gs, monkeypatch, _phase2_mutant("w10a"))
    _fails_at(_check_4f, result, calls, _d0(calls[0].problem), text="phase1[0].determinants")


def test_w10b_phase2_not_from_d0(pyridine_631gs, water_env, monkeypatch) -> None:
    _, calls = _run_phase2(water_env, pyridine_631gs, monkeypatch, _phase2_mutant("w10b"))
    phase2 = [c for c in calls[15:] if _same_set(c.injected, S1)]
    assert phase2 and all(c.injected is None for c in calls[:15])
    _fails_at(_assert_stage, phase2, _d0(calls[0].problem), text="TOL_D0")


def test_w10c_phase2_count_not_reset(pyridine_631gs, water_env, monkeypatch) -> None:
    # Scenario 2 must return a result; the mutant raises an exception of any type instead.
    pytest.importorskip("cppe")
    _no_sampling(monkeypatch)
    _stand_in(monkeypatch)
    _phase2_mutant("w10c")(monkeypatch)
    with pytest.raises(Exception) as info:  # noqa: B017
        _call("pe", "vacuum", water_env, pyridine_631gs, "sqd")
    entry = info.traceback[-1]
    print(f"RAISED {info.typename}: {info.value} at {entry.path.name}:{entry.lineno + 1}")


def _single_step(monkeypatch) -> None:
    """Every stage counts as converged, so the PE loop returns after one step."""
    monkeypatch.setattr(embedded, "_stage_converged", lambda stage: True)


def _assert_rounds(calls) -> None:
    # Density chain, as in scenario 1: a PE loop has at least two steps.
    assert len(calls) >= 2


def test_w11_pe_single_step(pyridine_631gs, water_env, monkeypatch) -> None:
    _, calls = _run_phase1("pe", water_env, pyridine_631gs, monkeypatch, _single_step)
    _fails_at(_assert_rounds, calls, text="len(calls) >= 2")


def _t0_self_consistent_residual(monkeypatch) -> None:
    """The residual uses E_T0 of a full-space loop at its own self-consistent V."""
    report = embedded._last_step_report

    def mutant(problem, loop, full):
        e_t0, _, baseline = report(problem, loop, full)
        own = embedded._run_stage(problem, FULL)[0].outputs[-1].e_solver
        assert abs(own - e_t0) > 1e-8, "the two T0 energies are equal"
        return e_t0, loop.outputs[-1].e_solver - own, baseline

    monkeypatch.setattr(embedded, "_last_step_report", mutant)


def test_w14_residual_from_t0_self_consistent(pyridine_631gs, water_env, monkeypatch) -> None:
    mutant = _t0_self_consistent_residual
    result, calls = _run_phase1("pe", water_env, pyridine_631gs, monkeypatch, mutant)
    _fails_at(
        _assert_dense, result, *_dense(result, calls, "pe", water_env), text="result.residual"
    )


def test_w10d_phase2_cap_above_15(pyridine_631gs, water_env, monkeypatch) -> None:
    log = _run_diverges(water_env, pyridine_631gs, monkeypatch, _phase2_mutant("w10d"))
    _fails_at(_check_4g, log, text="_count(log, S1) == 15")


def _patch_result(monkeypatch, change) -> None:
    """Build the public result with the fields that ``change`` returns replaced."""
    cls = embedded.EmbeddedSQDResult
    monkeypatch.setattr(embedded, "EmbeddedSQDResult", lambda **f: cls(**{**f, **change(f)}))


def _seed_per_round(monkeypatch) -> None:
    """Sampling call k (from 0) runs with seed + k."""
    step = embedded.embedded_step
    count = [0]

    def derived(problem, d_in, determinants=None):
        if determinants is None:
            problem = dataclasses.replace(problem, seed=problem.seed + count[0])
            count[0] += 1
        return step(problem, d_in, determinants)

    monkeypatch.setattr(embedded, "embedded_step", derived)


def test_w12_seed_per_round(pyridine_631gs, water_env, monkeypatch) -> None:
    # Scenario 1 with real sampling in every step.
    pytest.importorskip("cppe")
    _seed_per_round(monkeypatch)
    result, calls = _run("pe", "vacuum", water_env, pyridine_631gs, monkeypatch)
    assert len(calls) >= 2 and all(c.injected is None for c in calls), "not scenario 1"
    _fails_at(_assert_seeds, result, calls, text="[SEED] * len(calls)")


def _single_shot(kind):
    """The public single-shot energy has the wrong sign, or the density is 0."""
    field = "single_shot_energy" if kind == "energy_sign" else "single_shot_density"

    def change(f):
        assert abs(f[field]) > 1e-12, f"{field} is 0"
        return {field: -f[field] if kind == "energy_sign" else 0.0}

    return lambda monkeypatch: _patch_result(monkeypatch, change)


@pytest.mark.parametrize("kind", ["energy_sign", "density_zero"])
def test_w18_single_shot(pyridine_631gs, water_env, kind, monkeypatch) -> None:
    result, calls = _run_phase1("pe", water_env, pyridine_631gs, monkeypatch, _single_shot(kind))
    text = "single_shot_energy" if kind == "energy_sign" else "single_shot_density"
    _fails_at(_assert_main_stage, result, calls, text=text)


def _sqd_result_last_round(monkeypatch) -> None:
    """The embedded SQDResult is the one of the last phase-1 step."""
    last = property(lambda self: self.phase1.outputs[-1].sqd_result)
    monkeypatch.setattr(embedded._SQDRecord, "sampled_result", last)


def test_w19_sqd_result_other_round(pyridine_631gs, water_env, monkeypatch) -> None:
    mutant = _sqd_result_last_round
    result, calls = _run_phase2_sampled(water_env, pyridine_631gs, monkeypatch, mutant)
    phase1 = _stages(calls, _d0(calls[0].problem))[0]
    assert phase1[-1].sqd_result is not phase1[0].sqd_result, "one SQDResult object"
    _fails_at(_check_4e_object, result, calls, text="phase1[0].sqd_result")


def _freeze_sensitivity(kind):
    """The public freeze sensitivity has the wrong sign, or is 0."""

    def change(f):
        value = f["freeze_sensitivity_ha"]
        assert abs(value) > 1e-12, "the freeze sensitivity is 0"
        return {"freeze_sensitivity_ha": -value if kind == "sign" else 0.0}

    return lambda monkeypatch: _patch_result(monkeypatch, change)


@pytest.mark.parametrize("kind", ["sign", "zero"])
def test_w20_freeze_sensitivity(pyridine_631gs, water_env, kind, monkeypatch) -> None:
    mutant = _freeze_sensitivity(kind)
    result, calls = _run_phase2(water_env, pyridine_631gs, monkeypatch, mutant)
    _fails_at(_check_4f, result, calls, _d0(calls[0].problem), text="freeze_sensitivity_ha")


STEP_OF = {"rerun_last": (2, -1), "phase2_first": (1, 0), "phase1_last": (0, -1)}


def _main_from(stage_index, step_index):
    """The main-result fields of the public result all come from another step."""

    def install(monkeypatch) -> None:
        real = embedded._run_stage
        stages: list = []

        def iterate(problem, determinants=None):
            out = real(problem, determinants)
            stages.append(out[0])
            return out

        def change(f):
            stage = stages[stage_index]
            o = stage.outputs[step_index]
            return dict(
                total_energy=o.e_total,
                components=o.components,
                density_in=stage.d_ins[step_index],
                density_out=o.d_out,
                gamma=o.gamma,
                e_solver=o.e_solver,
                determinants=o.determinants,
            )

        monkeypatch.setattr(embedded, "_run_stage", iterate)
        _patch_result(monkeypatch, change)

    return install


@pytest.mark.parametrize("kind", list(STEP_OF))
def test_w21_main_result_from_other_step(pyridine_631gs, water_env, kind, monkeypatch) -> None:
    mutant = _main_from(*STEP_OF[kind])
    result, calls = _run_phase2(water_env, pyridine_631gs, monkeypatch, mutant)
    phase2 = _stages(calls, _d0(calls[0].problem))[1]
    _fails_at(_assert_main_result, result, phase2[-1], text="result.density_in")


def _density_in_is_out(f):
    assert np.max(np.abs(f["density_out"] - f["density_in"])) > 0, "D_out equals D_in"
    return {"density_in": f["density_out"]}


@pytest.mark.parametrize("model", ["point_charge", None], ids=["point_charge", "none"])
def test_w22_single_step_density_in_is_out(pyridine_631gs, water_env, model, monkeypatch) -> None:
    def mutant(mp):
        _patch_result(mp, _density_in_is_out)

    result, calls = _run_phase1(model, water_env, pyridine_631gs, monkeypatch, mutant)
    assert len(calls) == 1
    _fails_at(_assert_main_result, result, calls[0], text="result.density_in")


def _always_converged(monkeypatch) -> None:
    """A loop that does not converge in 15 steps returns its 15th step."""
    real = embedded._run_stage
    monkeypatch.setattr(embedded, "_run_stage", lambda p, d=None: (real(p, d)[0], True))


@pytest.mark.parametrize("solver", ["casci", "hf"])
def test_w23_fixed_solver_returns_last_step(pyridine_631gs, water_env, solver, monkeypatch):
    log, entry = _run_fixed_diverges(
        solver, water_env, pyridine_631gs, monkeypatch, _always_converged
    )
    with pytest.raises(pytest.fail.Exception) as info:
        entry()
    print(f"FAILED-AT fixed-solver non-convergence: {info.value}")
    assert "DID NOT RAISE" in str(info.value)
    assert len(log.attempts) == 15


def _rerun_failure(kind):
    """A failed rerun raises, or still gives the energy difference."""

    def sensitivity(problem, determinants, e_main):
        stage, converged = embedded._run_stage(problem, determinants)
        if kind == "raise" and not converged:
            raise embedded._stage_error("rerun on the last sampled set", stage)
        return stage.outputs[-1].e_total - e_main, None

    return lambda monkeypatch: monkeypatch.setattr(embedded, "_rerun_sensitivity", sensitivity)


@pytest.mark.parametrize(
    ("kind", "failure"),
    [("raise", "6a"), ("raise", "6b"), ("value", "6a")],
    ids=["raise-6a", "raise-6b", "value-6a"],
)
def test_w24_rerun_failure(pyridine_631gs, water_env, kind, failure, monkeypatch) -> None:
    mutant = _rerun_failure(kind)
    log, entry = _run_rerun_fails(failure, water_env, pyridine_631gs, monkeypatch, mutant)
    if kind == "raise":
        _fails_at(_entry_result, entry, text="outcome is not None")
        return
    result, _ = _entry_result(entry)
    _fails_at(_check_4i, result, log, failure, text="freeze_sensitivity_ha is None")


def _sampled_last_round(monkeypatch) -> None:
    """The sampled step, and so the embedded SQDResult, is the last phase-1 step."""
    last = property(lambda self: len(self.phase1.outputs))
    monkeypatch.setattr(embedded._SQDRecord, "sampled_iteration", last)


def test_w25_sampled_round_other(pyridine_631gs, water_env, monkeypatch) -> None:
    mutant = _sampled_last_round
    result, calls = _run_phase2_sampled(water_env, pyridine_631gs, monkeypatch, mutant)
    phase1 = _stages(calls, _d0(calls[0].problem))[0]
    assert result.sqd_result is phase1[-1].sqd_result, "the mutant did not act"
    assert phase1[-1].sqd_result is not phase1[0].sqd_result, "one SQDResult object"
    _fails_at(_check_4e_object, result, calls, text="sampled_iteration == 1")


@pytest.mark.parametrize("tol", [1e-4, 1e-6], ids=["1e-4", "1e-6"])
def test_w26_relaxed_energy_tolerance(pyridine_631gs, water_env, tol, monkeypatch) -> None:
    # Setup E; the injected energies alternate by 2e-7 Ha, above 1e-8 and below tol.
    pytest.importorskip("cppe")
    _no_sampling(monkeypatch)
    _stand_in(monkeypatch)
    log = _perturb(monkeypatch, alternate=_injects)
    monkeypatch.setattr(embedded, "_LOOP_TOL_HA", tol)
    with pytest.raises(pytest.fail.Exception) as info:
        _run_raises(PELoopConvergenceError, "sqd", water_env, pyridine_631gs, monkeypatch)
    sampled, on_s1 = _count(log, None), _count(log, S1)
    print(
        f"FAILED-AT phase-2 non-convergence: {info.value}; {sampled} sampling calls, {on_s1} calls on S1"
    )
    assert "DID NOT RAISE" in str(info.value)


SINGLE_STEP_FIELDS = ["last_delta_e", "single_shot_energy", "single_shot_density"]


@pytest.mark.parametrize("field", SINGLE_STEP_FIELDS)
@pytest.mark.parametrize("model", ["point_charge", None], ids=["point_charge", "none"])
def test_w27_single_step_differences_zero(
    pyridine_631gs, water_env, model, field, monkeypatch
) -> None:
    def mutant(mp) -> None:
        _patch_result(mp, lambda f: {field: 0.0})

    result, calls = _run_phase1(model, water_env, pyridine_631gs, monkeypatch, mutant)
    _fails_at(_check_4b, result, calls, text=f"result.{field} is None")


def test_w28_frozen_at_none(pyridine_631gs, water_env, monkeypatch) -> None:
    def mutant(mp) -> None:
        _patch_result(mp, lambda f: {"determinants_frozen_at": None})

    result, calls = _run_phase2(water_env, pyridine_631gs, monkeypatch, mutant)
    _fails_at(_check_4e_object, result, calls, text="determinants_frozen_at == 1")


def _misaligned_history(kind):
    """Every history entry has ``kind`` shifted by one step, or the entries swap."""

    def change(f):
        if kind == "stages":
            return {"history": f["history"][::-1]}
        history = tuple(
            dataclasses.replace(h, **{kind: getattr(h, kind)[1:] + getattr(h, kind)[:1]})
            for h in f["history"]
        )
        assert history != f["history"], f"shifting {kind} changes nothing"
        return {"history": history}

    return lambda monkeypatch: _patch_result(monkeypatch, change)


HISTORY_LINE = {
    "energies": "history.energies",
    "delta_d": "history.delta_d",
    "set_sizes": "history.set_sizes",
    "stages": "history.energies",
}


@pytest.mark.parametrize("kind", list(HISTORY_LINE))
def test_w29_history_misaligned(pyridine_631gs, water_env, kind, monkeypatch) -> None:
    mutant = _misaligned_history(kind)
    result, calls = _run_phase2_sampled(water_env, pyridine_631gs, monkeypatch, mutant)
    _fails_at(_check_4d_history, result, calls, text=HISTORY_LINE[kind])


def test_w30_hf_is_equivalent_mutant(pyridine_631gs, water_env, monkeypatch):
    """The "hf" density depends only on the fixed frame orbitals, so every step is identical."""
    result, calls = _run_fixed("hf", water_env, pyridine_631gs, monkeypatch, _main_from(0, 0))
    first, last = calls[0], calls[-1]
    assert len(calls) >= 2
    for name in ("d_in", "d_out", "gamma"):
        assert np.array_equal(getattr(first, name), getattr(last, name)), name
    assert first.determinants is None and last.determinants is None
    assert first.e_solver == last.e_solver and first.e_total == last.e_total
    assert first.components == last.components
    _assert_main_result(result, last)


@pytest.mark.parametrize("solver", ["casci"])
def test_w30_fixed_solver_main_from_first_step(pyridine_631gs, water_env, solver, monkeypatch):
    result, calls = _run_fixed(solver, water_env, pyridine_631gs, monkeypatch, _main_from(0, 0))
    assert len(calls) >= 2 and not np.array_equal(calls[0].d_in, calls[-1].d_in), "one step"
    _fails_at(_assert_main_result, result, calls[-1], text="result.density_in")


@pytest.mark.parametrize("solver", ["casci", "hf"])
def test_w33_fixed_solver_relaxed_tolerance(pyridine_631gs, water_env, solver, monkeypatch):
    # Setup G; the energies alternate by 2e-7 Ha, above 1e-8 and below 1e-4.
    def relaxed(mp) -> None:
        mp.setattr(embedded, "_LOOP_TOL_HA", 1e-4)

    log, entry = _run_fixed_diverges(solver, water_env, pyridine_631gs, monkeypatch, relaxed)
    with pytest.raises(pytest.fail.Exception) as info:
        entry()
    print(f"FAILED-AT fixed-solver non-convergence: {info.value}; {len(log.attempts)} calls")
    assert "DID NOT RAISE" in str(info.value)


def _swallow_dipole_error(monkeypatch) -> None:
    """The loop catches the cppe failure and runs the step again."""
    step = embedded.embedded_step

    def swallow(problem, d_in, determinants=None):
        try:
            return step(problem, d_in, determinants)
        except embedded.InducedDipoleConvergenceError:
            return step(problem, d_in, determinants)

    monkeypatch.setattr(embedded, "embedded_step", swallow)


def _convert_dipole_error(monkeypatch) -> None:
    """The loop raises PELoopConvergenceError instead of the cppe failure."""
    real = embedded._run_program

    def run_loop(problem):
        try:
            return real(problem)
        except embedded.InducedDipoleConvergenceError as exc:
            raise PELoopConvergenceError("the induced dipoles did not converge") from exc

    monkeypatch.setattr(embedded, "_run_program", run_loop)


@pytest.mark.parametrize("form", ["swallow", "convert"])
def test_w34_dipole_error_swallowed(pyridine_631gs, water_env, form, monkeypatch) -> None:
    # Setup J: scenario 10c, the second "casci" call raises.
    pytest.importorskip("cppe")
    log = _perturb(monkeypatch, fail=_second_call)
    mutant = _swallow_dipole_error if form == "swallow" else _convert_dipole_error
    mutant(monkeypatch)
    expected = pytest.fail.Exception if form == "swallow" else PELoopConvergenceError
    with pytest.raises(expected) as info:
        _run_raises(
            embedded.InducedDipoleConvergenceError, "casci", water_env, pyridine_631gs, monkeypatch
        )
    print(f"FAILED-AT dipole error: {info.typename}: {info.value}; {len(log.attempts)} calls")
    assert len(log.raised) == 1
    if form == "swallow":
        assert "DID NOT RAISE" in str(info.value)


def _d_out_edited_in_place(monkeypatch) -> None:
    """The loop adds 1e-9 to D_out[0, 0] in place before it feeds D_out back."""
    step, converged = embedded.embedded_step, embedded._stage_converged

    def writable(problem, d_in, determinants=None):
        out = step(problem, d_in, determinants)
        return dataclasses.replace(out, d_out=np.array(out.d_out))

    def edit(stage) -> bool:
        done = converged(stage)
        if not done:
            stage.outputs[-1].d_out[0, 0] += 1e-9
        return done

    monkeypatch.setattr(embedded, "embedded_step", writable)
    monkeypatch.setattr(embedded, "_stage_converged", edit)


def test_w36_loop_edits_d_out_in_place(pyridine_631gs, water_env, monkeypatch) -> None:
    _, calls = _run_phase1("pe", water_env, pyridine_631gs, monkeypatch, _d_out_edited_in_place)
    assert len(calls) >= 2, "one step"
    _fails_at(_assert_stage, calls, _d0(calls[0].problem), text="prev.d_out")


@pytest.mark.parametrize("solver", ["casci", "hf"])
def test_w39_fixed_solver_sampled_iteration(pyridine_631gs, water_env, solver, monkeypatch):
    def mutant(mp) -> None:
        _patch_result(mp, lambda f: {"sampled_iteration": 1})

    result, _ = _run_fixed(solver, water_env, pyridine_631gs, monkeypatch, mutant)
    _fails_at(_check_4e_fixed, result, text="sampled_iteration is None")


def _two_convergent_steps(monkeypatch) -> None:
    """The loop stops only when two steps in a row meet the criteria."""
    converged = embedded._stage_converged

    def late(stage) -> bool:
        prev = embedded._StageRecord(stage.d_ins[:-1], stage.outputs[:-1])
        return len(stage.outputs) >= 3 and converged(prev) and converged(stage)

    monkeypatch.setattr(embedded, "_stage_converged", late)


def test_w40_runs_past_first_convergence(pyridine_631gs, water_env, monkeypatch) -> None:
    _, calls = _run_phase1("pe", water_env, pyridine_631gs, monkeypatch, _two_convergent_steps)
    assert len(calls) >= 3, "the loop stopped before the extra step"
    _fails_at(_assert_stage, calls, _d0(calls[0].problem), text="converged at")


@pytest.mark.parametrize("kind", ["all_missing", "one_missing"])
def test_w41_seed_records_missing(kind) -> None:
    # The check itself: two sampling calls, with seed records complete or missing.
    def records(missing):
        return [
            SimpleNamespace(
                injected=None, sqd_result=None if k in missing else SimpleNamespace(seed=SEED)
            )
            for k in range(2)
        ]

    complete = records(())
    result = SimpleNamespace(sampled_iteration=1, sqd_result=complete[0].sqd_result)
    _assert_seeds(result, complete)
    calls = records((0, 1) if kind == "all_missing" else (1,))
    _fails_at(_assert_seeds, result, calls, text="len(seeds) == len(sampled) == len(calls)")


def _phase2_of_rerun_fails(calls) -> list:
    """Scenario 6: the phase-2 calls, on S1 after the 15 phase-1 calls."""
    return [c for c in calls[15:] if c.injected is not None and _same_set(c.injected, S1)]


def _check_4a_4d_rerun_fails(result, calls, env) -> None:
    # Dense reference and convergence record, scenario 6: the failed rerun leaves the phase-2 report unchanged.
    _assert_dense(result, *_dense(result, calls, "pe", env))
    _assert_main_stage(result, _phase2_of_rerun_fails(calls))


def _run_energy_only(env, pyridine, monkeypatch, *mutants):
    """Setup K: scenario 9 with S1 in every sampling call, shifted by +-1e-7 Ha."""
    pytest.importorskip("cppe")
    _no_sampling(monkeypatch)
    _perturb(monkeypatch, alternate=lambda d: d is None)
    for mutant in mutants:
        mutant(monkeypatch)
    return _run("pe", "vacuum", env, pyridine, monkeypatch)


def _check_4e_energy_only(result) -> None:
    # Sampling rounds, scenario 9: phase 2 runs, so the sampled step is the first one.
    assert result.sampled_iteration == 1


def _check_4l(result, calls) -> None:
    # Energy-only non-convergence, scenario 9: phase 1 is the 15 sampling calls; phase 2 freezes step 1.
    assert sum(c.injected is None for c in calls) == 15
    assert result.determinants_frozen_at == 1
    _, phase2, rerun = _stages(calls, _d0(calls[0].problem))
    assert abs(result.freeze_sensitivity_ha - (rerun[-1].e_total - phase2[-1].e_total)) <= 1e-12


def _relaxed_rerun(tol):
    """The rerun on the last sampled set uses an energy tolerance of ``tol``."""

    def install(monkeypatch) -> None:
        real = embedded._rerun_sensitivity

        def sensitivity(problem, determinants, e_main):
            saved = embedded._LOOP_TOL_HA
            embedded._LOOP_TOL_HA = tol
            try:
                return real(problem, determinants, e_main)
            finally:
                embedded._LOOP_TOL_HA = saved

        monkeypatch.setattr(embedded, "_rerun_sensitivity", sensitivity)

    return install


@pytest.mark.parametrize("tol", [1e-4, 1e-6], ids=["1e-4", "1e-6"])
def test_w31_rerun_relaxed_tolerance(pyridine_631gs, water_env, tol, monkeypatch) -> None:
    # Setup H, 6a: the calls on S3 alternate by 2e-7 Ha, above 1e-8 and below tol.
    mutant = _relaxed_rerun(tol)
    log, entry = _run_rerun_fails("6a", water_env, pyridine_631gs, monkeypatch, mutant)
    result, _ = _entry_result(entry)
    _fails_at(_check_4i, result, log, "6a", text="freeze_sensitivity_ha is None")


def _phase1_ignores_energy(monkeypatch) -> None:
    """Phase 1 (the sampling stage) stops on the density criterion alone."""
    real_iterate, real_converged = embedded._run_stage, embedded._stage_converged

    def density_only(stage) -> bool:
        return stage.last_delta_e is not None and stage.delta_d[-1] < embedded._LOOP_TOL_DENSITY

    def iterate(problem, determinants=None):
        if determinants is not None:
            return real_iterate(problem, determinants)
        embedded._stage_converged = density_only
        try:
            return real_iterate(problem, determinants)
        finally:
            embedded._stage_converged = real_converged

    monkeypatch.setattr(embedded, "_run_stage", iterate)


def test_w32_phase1_ignores_energy(pyridine_631gs, water_env, monkeypatch) -> None:
    mutant = _phase1_ignores_energy
    result, calls = _run_energy_only(water_env, pyridine_631gs, monkeypatch, mutant)
    sampled = sum(c.injected is None for c in calls)
    assert 2 <= sampled < 15, f"the mutant did not act: {sampled} sampling calls"
    _fails_at(_check_4e_energy_only, result, text="sampled_iteration == 1")
    _fails_at(_check_4l, result, calls, text="== 15")


W37_LINE = {
    "e_t0": "result.e_t0 - e_t0",
    "residual": "result.residual",
    "baseline_energy": "result.baseline_energy",
    "last_delta_e": "result.last_delta_e",
    "last_delta_d": "result.last_delta_d",
    "single_shot_energy": "result.single_shot_energy",
    "single_shot_density": "result.single_shot_density",
}
W37_CASES = [(field, "6b") for field in W37_LINE] + [("all", "6a")]


@pytest.mark.parametrize(("field", "failure"), W37_CASES, ids=[f"{f}-{x}" for f, x in W37_CASES])
def test_w37_rerun_failure_zeroes_report(
    pyridine_631gs, water_env, field, failure, monkeypatch
) -> None:
    fields = list(W37_LINE) if field == "all" else [field]

    def mutant(mp) -> None:
        def change(f):
            return {} if f["freeze_sensitivity_ha"] is not None else dict.fromkeys(fields, 0.0)

        _patch_result(mp, change)

    _, entry = _run_rerun_fails(failure, water_env, pyridine_631gs, monkeypatch, mutant)
    result, calls = _entry_result(entry)
    assert result.freeze_sensitivity_ha is None, "the rerun did not fail"
    text = W37_LINE["e_t0" if field == "all" else field]
    _fails_at(_check_4a_4d_rerun_fails, result, calls, water_env, text=text)


def _report_at_d0(kind):
    """E_T0 and the residual, or the baseline, use V(D0) instead of the last V."""

    def install(monkeypatch) -> None:
        real = embedded._last_step_report

        def report(problem, loop, full):
            e_t0, residual, baseline = real(problem, loop, full)
            first = SimpleNamespace(d_ins=loop.d_ins[:1], outputs=loop.outputs)
            at_d0 = real(problem, first, full)
            if kind == "e_t0":
                return at_d0[0], at_d0[1], baseline
            return e_t0, residual, at_d0[2]

        monkeypatch.setattr(embedded, "_last_step_report", report)

    return install


@pytest.mark.parametrize("kind", ["e_t0", "baseline"])
def test_w38_report_at_d0(pyridine_631gs, water_env, kind, monkeypatch) -> None:
    result, calls = _run_phase2(water_env, pyridine_631gs, monkeypatch, _report_at_d0(kind))
    d0 = _d0(calls[0].problem)
    phase2 = _stages(calls, d0)[1]
    assert np.max(np.abs(phase2[-1].d_in - d0)) > 1e-6, "the last D_in is D0"
    text = "result.e_t0 - e_t0" if kind == "e_t0" else "result.baseline_energy"
    _fails_at(_assert_dense, result, *_dense(result, calls, "pe", water_env), text=text)


@pytest.mark.parametrize("fixture", ["a", "b"])
def test_w11_single_step_fails_pyscf_density(
    pyridine_631gs, water_env, fixture, monkeypatch, tmp_path
) -> None:
    from tests.sqd.test_embedded import _assert_density, _fixture_a, _fixture_b

    _single_step(monkeypatch)
    if fixture == "a":
        result, ref = _fixture_a(monkeypatch, pyridine_631gs, water_env, tmp_path)
    else:
        result, ref = _fixture_b(monkeypatch, tmp_path)
    assert len(result.history[-1].energies) == 1
    _fails_at(_assert_density, result, ref, text="diff <= REF_TOL_DENSITY")


def _casci_runs_sqd(monkeypatch) -> None:
    """The step of a ``"casci"`` problem samples an SQD set (seed 1)."""
    step = embedded.embedded_step

    def wrong_solver(problem, d_in, determinants=None):
        if problem.solver == "casci":
            problem = dataclasses.replace(problem, solver="sqd", seed=1)
        return step(problem, d_in, determinants)

    monkeypatch.setattr(embedded, "embedded_step", wrong_solver)


def test_w16_casci_runs_sqd(pyridine_631gs, water_env, monkeypatch, tmp_path) -> None:
    from tests.sqd.test_embedded import _assert_energy, _fixture_a

    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    _casci_runs_sqd(monkeypatch)
    result, ref = _fixture_a(monkeypatch, pyridine_631gs, water_env, tmp_path)
    _fails_at(_assert_energy, result, ref, text="abs(diff) <= REF_TOL_HA")


def _sqd_runs_casci(monkeypatch) -> None:
    """The SQD solve runs CASCI on the full set and returns no ``SQDResult``."""

    def casci(problem, h1, h2, vacuum_core, delta_core, determinants):
        energy, gamma = embedded._solve("casci", h1, h2, vacuum_core + delta_core, problem.nelec)
        full = fci.cistring.make_strings(range(h1.shape[0]), problem.nelec[0])
        return energy, gamma, (full, full.copy()), None

    monkeypatch.setattr(embedded, "_solve_sqd", casci)


def test_w16_sqd_runs_casci(monkeypatch, tmp_path) -> None:
    from tests.sqd.test_embedded import (
        _assert_density,
        _assert_energy,
        _assert_solver,
        _fixture_b,
    )

    _sqd_runs_casci(monkeypatch)
    result, ref = _fixture_b(monkeypatch, tmp_path)
    # Premise: on the full subspace the energy and density checks cannot see the swap.
    assert result.full_subspace is True
    _assert_density(result, ref)
    _assert_energy(result, ref)
    _fails_at(_assert_solver, result, "sqd", text="result.sqd_result is not None")


# Public-entry negative controls of the solver entry, the frame orbitals and the
# MM-nuclear energy. Each one calls the
# positive test of tests/sqd/test_embedded.py under one injection. The positive
# tests are imported inside the functions so that pytest does not collect them here.
def _bypass_sqd(monkeypatch) -> list:
    """The entry solves an SQD request with PySCF CASCI."""
    build = embedded.build_embedded_problem
    swapped = []

    def casci_build(qm, **kw):
        if kw["solver"] == "sqd":
            swapped.append(kw["solver"])
            sqd_only = dict(lucj=None, reference=None, seed=None, allow_partial_subspace=False)
            kw = {**kw, "solver": "casci", **sqd_only}
        return build(qm, **kw)

    monkeypatch.setattr(embedded, "build_embedded_problem", casci_build)
    return swapped


def test_bypassing_sqd_entry_lacks_subspace(monkeypatch, tmp_path) -> None:
    from tests.sqd.test_embedded import test_sqd_entry_reports_subspace_and_matches_pyscf

    swapped = _bypass_sqd(monkeypatch)
    # The energy line passes first: the stop is on the subspace line.
    _fails_at(
        test_sqd_entry_reports_subspace_and_matches_pyscf,
        monkeypatch,
        tmp_path,
        text="result.subspace_dims == (6, 6)",
    )
    assert swapped == ["sqd"]


def _wrap_frame(monkeypatch, rewrite) -> list:
    """Build each frame with ``rewrite(frame, model)`` and record the changed calls."""
    build = embedded.build_frame
    rewritten = []

    def wrapped(mol, frame, model, environment, active, options, integrals):
        new = rewrite(frame, model)
        if new != (frame, model):
            rewritten.append((frame, model))
        return build(mol, *new, environment, active, options, integrals)

    monkeypatch.setattr(embedded, "build_frame", wrapped)
    return rewritten


@pytest.mark.parametrize("model", ["point_charge", "pe"])
def test_relaxed_frame_on_vacuum_orbitals(pyridine_631gs, water_env, model, monkeypatch) -> None:
    from tests.sqd.test_embedded import test_calibration_frame_loss

    rewritten = _wrap_frame(monkeypatch, lambda frame, m: ("vacuum", m))
    _fails_at(
        test_calibration_frame_loss,
        pyridine_631gs,
        water_env,
        model,
        text="result.frame_loss_ha >= FRAME_LOSS_MIN_HA",
    )
    assert rewritten == [("relaxed", model)]


def test_pe_relaxed_frame_on_qmmm_hf_orbitals(
    pyridine_631gs, water_env, monkeypatch, tmp_path
) -> None:
    from tests.sqd.test_embedded import test_relaxed_hf_matches_pyscf_rhf

    def qmmm_orbitals(frame, model):
        return (frame, "point_charge") if (frame, model) == ("relaxed", "pe") else (frame, model)

    rewritten = _wrap_frame(monkeypatch, qmmm_orbitals)
    # One-sided injection: the point-charge branch still passes.
    test_relaxed_hf_matches_pyscf_rhf(
        monkeypatch, pyridine_631gs, water_env, tmp_path, "point_charge"
    )
    assert rewritten == []
    _fails_at(
        test_relaxed_hf_matches_pyscf_rhf,
        monkeypatch,
        pyridine_631gs,
        water_env,
        tmp_path,
        "pe",
        text="abs(diff) <= REF_TOL_HA",
    )
    assert rewritten == [("relaxed", "pe")]


def _edit_delta_nuclear(monkeypatch, form) -> list:
    """Drop or negate the MM-nuclear energy of a point-charge problem."""
    build = embedded.build_embedded_problem
    originals = []

    def wrapped(qm, **kw):
        problem = build(qm, **kw)
        if problem.model == "point_charge":
            originals.append(problem.delta_nuclear)
            new = 0.0 if form == "dropped" else -problem.delta_nuclear
            problem = dataclasses.replace(problem, delta_nuclear=new)
        return problem

    monkeypatch.setattr(embedded, "build_embedded_problem", wrapped)
    return originals


@pytest.mark.parametrize("criterion", ["vacuum_frame", "relaxed_frame"])
@pytest.mark.parametrize("form", ["dropped", "flipped"])
def test_w15_entry_delta_nuclear(
    pyridine_631gs, water_env, form, criterion, monkeypatch, tmp_path
) -> None:
    from tests.sqd.test_embedded import (
        test_relaxed_hf_matches_pyscf_rhf,
        test_vacuum_frame_matches_run_sqd_t0,
    )

    originals = _edit_delta_nuclear(monkeypatch, form)
    text = "abs(diff) <= REF_TOL_HA"
    if criterion == "vacuum_frame":
        # Without a model delta_nuclear is 0 and the row still passes.
        test_vacuum_frame_matches_run_sqd_t0(monkeypatch, None)
        assert originals == []
        _fails_at(test_vacuum_frame_matches_run_sqd_t0, monkeypatch, "point_charge", text=text)
    else:
        args = (monkeypatch, pyridine_631gs, water_env, tmp_path, "point_charge")
        _fails_at(test_relaxed_hf_matches_pyscf_rhf, *args, text=text)
    print(f"delta_nuclear before the edit = {originals}")
    # Premise: delta_nuclear != 0, so both edits change the energy.
    assert len(originals) == 1
    assert abs(originals[0]) > 1e-6

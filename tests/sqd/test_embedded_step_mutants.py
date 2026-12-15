"""Negative controls: the dense-reference checks reject faulty steps.

Each mutant patches an ``embedded`` internal inside a monkeypatch context, or
rewrites the returned ``StepOutput``. The dense reference is computed with no
mutant active. The set of fields outside tolerance must equal the expected set.
"""

from __future__ import annotations

from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pytest

import q2m3.interfaces.polarizable_embedding as pe_mod
from q2m3.interfaces.embedded_frame import active_integrals
from q2m3.sqd import embedded
from q2m3.sqd.embedded import build_embedded_problem, embedded_step
from q2m3.sqd.exceptions import ProvenanceMismatchError
from tests.sqd.test_embedded_step import (
    AVAS_PI,
    INJECTED,
    PE_631GS_OPTIONS,
    TOL_DENSITY,
    TOL_HA,
    _assert_matches_dense,
    _blas_env,
    _densities,
    _far_d_in,
    _fixed_charge_dense_reference,
    _pe_dense_reference,
)

ALL_FIELDS = {"e_solver", "gamma", "d_out", "e_total", "qm", "electrostatic", "induction"}
PE_PARTS = {"qm", "electrostatic", "induction"}
EXPECTED = {
    "none": set(),
    "casci_gamma": {"gamma", "d_out", "e_total"} | PE_PARTS,
    "casci_accounting": {"e_total"} | PE_PARTS,
    "v_at_d_out": {"e_total", "qm"},
    "pe_first_density": {"e_total", "electrostatic", "induction"},
    "pe_shift": {"electrostatic", "induction"},
    "v_cached_at_d0": ALL_FIELDS,
    "sci_strings": ALL_FIELDS,
    "foreign_gamma": ALL_FIELDS - {"e_solver"},
    "nuclear_drop_parts": {"qm", "electrostatic"},
    "nuclear_negate_parts": {"qm", "electrostatic"},
    "nuclear_drop_full": {"e_solver", "e_total", "electrostatic"},
    "nuclear_negate_full": {"e_solver", "e_total", "electrostatic"},
}


def _pe(problem, dm):
    return pe_mod.pe_energy_operator(problem.mol, problem.pe_potential, dm, problem.pe_options)


def _integrals(problem, d):
    v = embedded._environment_operator(problem, d)
    return active_integrals(problem.mol, problem.frame_data, v, problem.delta_nuclear)


def _accounting(problem, out, d_acc, v_at):
    """PE total energy and components of ``out`` with D_acc and the V at ``v_at``."""
    v = _pe(problem, v_at)[1]
    e_pe, _, parts = _pe(problem, d_acc)
    qm = out.e_solver - float(np.einsum("ij,ji->", v, d_acc))
    comps = {"qm": qm, "electrostatic": parts["electrostatic"], "induction": parts["induction"]}
    return replace(out, e_total=float(qm + e_pe), components=MappingProxyType(comps))


def _with_components(out, **changes):
    comps = dict(out.components)
    comps.update(changes)
    return replace(out, components=MappingProxyType(comps))


def _wrap_solve_sqd(m, gamma_and_strings):
    original = embedded._solve_sqd

    def mutant(problem, h1, h2, vc, dc, determinants):
        e, gamma, strings, result = original(problem, h1, h2, vc, dc, determinants)
        gamma, strings = gamma_and_strings(problem, h1, h2, vc + dc, gamma, strings, result)
        return e, gamma, strings, result

    m.setattr(embedded, "_solve_sqd", mutant)


def _casci_gamma(m, problem, d_in, d0):
    """gamma of the exact CASCI on the step integrals."""
    _wrap_solve_sqd(
        m, lambda p, h1, h2, e, g, s, r: (embedded._solve("casci", h1, h2, e, p.nelec)[1], s)
    )
    return problem, None


def _casci_accounting(m, problem, d_in, d0):
    """gamma and D_out unchanged; the energy accounting uses the exact CASCI density."""
    h1, h2, vc, dc = _integrals(problem, d_in)
    gamma_casci = embedded._solve("casci", h1, h2, vc + dc, problem.nelec)[1]
    fd = problem.frame_data
    d_casci = fd.core_density + fd.active_coeff @ gamma_casci @ fd.active_coeff.T
    return problem, lambda out: _accounting(problem, out, d_casci, d_in)


def _v_at_d_out(m, problem, d_in, d0):
    """Correction term -Tr[V(D_out) D_out] instead of -Tr[V(D_in) D_out]."""
    return problem, lambda out: _accounting(problem, out, out.d_out, out.d_out)


def _pe_first_density(m, problem, d_in, d0):
    """Every PE evaluation uses the first density: E_PE and its parts at D_in."""
    original, seen = pe_mod.pe_energy_operator, []

    def mutant(mol, potential, dm, options=None):
        seen.append(dm)
        return original(mol, potential, seen[0], options)

    m.setattr(pe_mod, "pe_energy_operator", mutant)
    return problem, None


def _pe_shift(m, problem, d_in, d0):
    """Move 1e-6 Ha from induction to electrostatic; the total energy is unchanged."""

    def post(out):
        c = out.components
        return _with_components(
            out, electrostatic=c["electrostatic"] + 1e-6, induction=c["induction"] - 1e-6
        )

    return problem, post


def _v_cached_at_d0(m, problem, d_in, d0):
    """V is cached at D0 and never updated to D_in."""
    original = embedded._environment_operator
    m.setattr(embedded, "_environment_operator", lambda p, d: original(p, d0))
    return problem, None


def _sci_strings(result):
    return tuple(
        np.array(s, dtype=np.int64) for s in result.diagnostics["comparison_ci_strings"]["sci"]
    )


def _mismatched_set(kind):
    def gamma_and_strings(problem, h1, h2, e_core, gamma, strings, result):
        sci = _sci_strings(result)
        if kind == "sci_strings":
            return gamma, sci
        # kernel_fixed_space only builds the mutant; the reference is the dense block.
        from pyscf.fci import selected_ci

        from q2m3.sqd.diagonalize import kernel_fixed_space

        norb, nelec = h1.shape[0], problem.nelec
        fixed = kernel_fixed_space(
            h1, h2, e_core, sci, norb=norb, nelec=nelec, host_available_mb=4096.0
        )
        civec = selected_ci._as_SCIvector(fixed.amplitudes, fixed.ci_strings)
        return np.asarray(selected_ci.make_rdm1(civec, norb, nelec)), strings

    def apply(m, problem, d_in, d0):
        _wrap_solve_sqd(m, gamma_and_strings)
        return problem, None

    return apply


def _nuclear_term(kind, scope):
    """Drop or negate the nuclear-environment term in the parts or in the whole step."""

    def apply(m, problem, d_in, d0):
        x = problem.delta_nuclear
        new = 0.0 if kind == "drop" else -x
        if scope == "full":
            return replace(problem, delta_nuclear=new), None

        def post(out):
            electrostatic = out.components["electrostatic"] + new - x
            return _with_components(
                out, electrostatic=electrostatic, qm=out.e_solver - electrostatic
            )

        return problem, post

    return apply


MUTANTS = {
    "none": lambda m, p, d_in, d0: (p, None),
    "casci_gamma": _casci_gamma,
    "casci_accounting": _casci_accounting,
    "v_at_d_out": _v_at_d_out,
    "pe_first_density": _pe_first_density,
    "pe_shift": _pe_shift,
    "v_cached_at_d0": _v_cached_at_d0,
    "sci_strings": _mismatched_set("sci_strings"),
    "foreign_gamma": _mismatched_set("foreign_gamma"),
    "nuclear_drop_parts": _nuclear_term("drop", "parts"),
    "nuclear_negate_parts": _nuclear_term("negate", "parts"),
    "nuclear_drop_full": _nuclear_term("drop", "full"),
    "nuclear_negate_full": _nuclear_term("negate", "full"),
}


def _exceeded(out, ref) -> set[str]:
    diffs = {
        "e_solver": abs(out.e_solver - ref["e_solver"]),
        "gamma": np.max(np.abs(out.gamma - ref["gamma"])),
        "d_out": np.max(np.abs(out.d_out - ref["d_out"])),
        "e_total": abs(out.e_total - ref["e_total"]),
    }
    diffs.update({k: abs(out.components[k] - v) for k, v in ref["components"].items()})
    tol = {"gamma": TOL_DENSITY, "d_out": TOL_DENSITY}
    return {k for k, d in diffs.items() if d > tol.get(k, TOL_HA)}


def _step(monkeypatch, name, problem, d_in, determinants=None):
    with monkeypatch.context() as m:
        mutated, post = MUTANTS[name](m, problem, d_in, _densities(problem)[0])
        out = embedded_step(mutated, d_in, determinants)
    return post(out) if post else out


def _check(name, out, ref) -> None:
    if name == "none":
        _assert_matches_dense(out, ref)
    else:
        with pytest.raises(AssertionError):
            _assert_matches_dense(out, ref)
    assert _exceeded(out, ref) == EXPECTED[name]


@pytest.fixture(scope="module")
def pe_problems(pyridine_631gs, water_env):
    pytest.importorskip("cppe")
    return {
        frame: build_embedded_problem(
            pyridine_631gs,
            active=AVAS_PI,
            environment=water_env,
            model="pe",
            frame=frame,
            solver="sqd",
            pe_options=PE_631GS_OPTIONS,
        )
        for frame in ("vacuum", "relaxed")
    }


@pytest.fixture(scope="module")
def pc_vacuum(pyridine_631gs, water_env):
    return build_embedded_problem(
        pyridine_631gs,
        active=AVAS_PI,
        environment=water_env,
        model="point_charge",
        frame="vacuum",
        solver="sqd",
    )


FRAMES = ("vacuum", "relaxed")
PE_INJECTED = [
    (n, f)
    for n in (
        "none",
        "casci_gamma",
        "casci_accounting",
        "v_at_d_out",
        "pe_first_density",
        "pe_shift",
        "v_cached_at_d0",
    )
    for f in FRAMES
]
PE_SAMPLED = [(n, f) for n in ("casci_gamma", "casci_accounting") for f in FRAMES] + [
    ("v_cached_at_d0", "relaxed")
]


@pytest.mark.parametrize(("name", "frame"), PE_INJECTED)
def test_pe_injected_step_mutant_fails_expected_fields(
    pe_problems, water_env, name, frame, monkeypatch
) -> None:
    problem = pe_problems[frame]
    d_in = _far_d_in(problem, water_env)
    ref = _pe_dense_reference(problem, water_env, d_in, INJECTED)

    _check(name, _step(monkeypatch, name, problem, d_in, INJECTED), ref)


@pytest.mark.sqd
@pytest.mark.parametrize(("name", "frame"), PE_SAMPLED)
def test_pe_sampled_step_mutant_fails_expected_fields(
    pe_problems, water_env, name, frame, monkeypatch
) -> None:
    _blas_env(monkeypatch)
    problem = pe_problems[frame]
    d_in = _far_d_in(problem, water_env)

    out = _step(monkeypatch, name, problem, d_in)

    _check(name, out, _pe_dense_reference(problem, water_env, d_in, out.determinants))


@pytest.mark.sqd
@pytest.mark.parametrize("frame", FRAMES)
@pytest.mark.parametrize("name", ["sci_strings", "foreign_gamma"])
def test_mismatched_set_and_gamma_fail_gamma(
    pe_problems, water_env, name, frame, monkeypatch
) -> None:
    _blas_env(monkeypatch)
    problem = pe_problems[frame]
    d_in = _far_d_in(problem, water_env)

    out = _step(monkeypatch, name, problem, d_in)

    sqd = out.sqd_result.diagnostics["sqd_ci_strings"]
    sci = _sci_strings(out.sqd_result)
    assert not all(np.array_equal(a, b) for a, b in zip(sqd, sci, strict=True))
    gamma_sqd = _pe_dense_reference(problem, water_env, d_in, sqd)["gamma"]
    gamma_sci = _pe_dense_reference(problem, water_env, d_in, sci)["gamma"]
    assert np.max(np.abs(gamma_sqd - gamma_sci)) > TOL_DENSITY
    _check(name, out, _pe_dense_reference(problem, water_env, d_in, out.determinants))


@pytest.mark.sqd
def test_stale_ccsd_seed_fails_hash_check(pe_problems, water_env, monkeypatch) -> None:
    # The seed comes from V(D0) integrals; the worker builds it (no ffsim pool in pytest).
    _blas_env(monkeypatch)
    problem = pe_problems["vacuum"]
    d_in = _far_d_in(problem, water_env)
    h1, h2, vc, dc = _integrals(problem, _densities(problem)[0])
    stale = embedded._integral_context(problem, h1, h2, vc, dc)
    original = embedded.build_ccsd_seed_from_integrals

    def stale_seed(_h1, _h2, _e_core, **kwargs):
        return original(h1, h2, vc + dc, **{**kwargs, "context": stale})

    monkeypatch.setattr(embedded, "build_ccsd_seed_from_integrals", stale_seed)

    with pytest.raises(ProvenanceMismatchError, match="CCSD seed frame or Hamiltonian mismatch"):
        embedded_step(problem, d_in)


NUCLEAR_INJECTED = [
    "none",
    "nuclear_drop_parts",
    "nuclear_negate_parts",
    "nuclear_drop_full",
    "nuclear_negate_full",
]


@pytest.mark.sqd
@pytest.mark.parametrize("name", NUCLEAR_INJECTED)
def test_w15_point_charge_nuclear_term_fails_decomposition(
    pc_vacuum, water_env, name, monkeypatch
) -> None:
    ref = _fixed_charge_dense_reference(pc_vacuum, water_env, INJECTED)
    assert abs(pc_vacuum.delta_nuclear) >= 1e-4

    _check(name, _step(monkeypatch, name, pc_vacuum, _densities(pc_vacuum)[1], INJECTED), ref)


@pytest.mark.sqd
@pytest.mark.parametrize("name", ["nuclear_drop_parts", "nuclear_negate_parts"])
def test_sampled_nuclear_term_mutants_fail_decomposition(
    pc_vacuum, water_env, name, monkeypatch
) -> None:
    _blas_env(monkeypatch)

    out = _step(monkeypatch, name, pc_vacuum, _densities(pc_vacuum)[1])

    _check(name, out, _fixed_charge_dense_reference(pc_vacuum, water_env, out.determinants))

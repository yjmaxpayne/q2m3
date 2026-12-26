# SPDX-License-Identifier: MIT
"""Tests for the embedded single-step solver with HF and CASCI."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import fci, gto, qmmm, scf

from q2m3.interfaces.embedded_frame import ActiveSpaceSpec, active_integrals
from q2m3.molecule import MoleculeConfig
from q2m3.sqd import embedded
from q2m3.sqd.config import ReferenceConfig
from q2m3.sqd.diagonalize import kernel_fixed_space
from q2m3.sqd.embedded import build_embedded_problem, embedded_step
from q2m3.sqd.exceptions import ReferenceTimeoutError, ResourceLimitError
from q2m3.sqd.integrals import _frame_id
from tests.sqd.conftest import _atoms, _thread_count

ACTIVE = ActiveSpaceSpec.contiguous(4, 4)
PE_OPTIONS = {"iso_pol": True}
TOL_HA = 1e-8
TOL_DENSITY = 1e-5
CASES = [
    (None, "vacuum"),
    ("point_charge", "vacuum"),
    ("point_charge", "relaxed"),
    ("pe", "vacuum"),
    ("pe", "relaxed"),
]


@pytest.fixture(scope="module")
def pyridine() -> MoleculeConfig:
    atoms = _atoms()[3:]
    return MoleculeConfig(
        "pyridine", [a for a, _ in atoms], [x.tolist() for _, x in atoms], 0, 4, 4, "sto-3g"
    )


def _problem(qm, env, model, frame, solver="casci"):
    if model == "pe":
        pytest.importorskip("cppe")
    return build_embedded_problem(
        qm,
        active=ACTIVE,
        environment=env if model else None,
        model=model,
        frame=frame,
        solver=solver,
        pe_options=PE_OPTIONS,
    )


def _densities(problem) -> tuple[np.ndarray, np.ndarray]:
    fd = problem.frame_data
    c = fd.active_coeff
    n_occ = problem.nelec[0]
    occ = np.zeros(c.shape[1])
    occ[:n_occ] = 2.0
    d0 = fd.core_density + c @ np.diag(occ) @ c.T
    occ[[n_occ - 1, n_occ]] = occ[[n_occ, n_occ - 1]]
    return d0, fd.core_density + c @ np.diag(occ) @ c.T


def _environment_operator(mol: gto.Mole, model, env, dm) -> tuple[np.ndarray, float]:
    """Independent V and nuclear-environment constant for the accounting check."""
    if model is None:
        return np.zeros((mol.nao, mol.nao)), 0.0
    if model == "point_charge":
        coords, charges = env.qmmm_charges()
        mf = qmmm.mm_charge(scf.RHF(mol), coords, charges, unit="Angstrom")
        return mf.get_hcore() - scf.hf.get_hcore(mol), mf.energy_nuc() - mol.energy_nuc()
    from q2m3.interfaces.polarizable_embedding import pe_energy_operator

    return pe_energy_operator(mol, env.pe_potential(), dm, PE_OPTIONS)[1], 0.0


def _dense_reference(h1, h2, e_core, norb, nelec, solver):
    n_alpha = fci.cistring.num_strings(norb, nelec[0])
    n_beta = fci.cistring.num_strings(norb, nelec[1])
    addr, hmat = fci.direct_spin1.pspace(h1, h2, norb, nelec, np=n_alpha * n_beta)
    if solver == "casci":
        energies, vectors = np.linalg.eigh(hmat)
        energy, vector = energies[0], vectors[:, 0]
    else:
        index = int(np.flatnonzero(np.asarray(addr) == 0)[0])
        energy, vector = hmat[index, index], np.eye(len(addr))[:, index]
    civec = np.zeros(n_alpha * n_beta)
    civec[np.asarray(addr)] = vector
    gamma = fci.direct_spin1.make_rdm1(civec.reshape(n_alpha, n_beta), norb, nelec)
    return float(energy) + e_core, gamma


@pytest.mark.parametrize("solver", ["hf", "casci"])
@pytest.mark.parametrize(("model", "frame"), CASES)
def test_single_step_matches_dense_reference(pyridine, water_env, model, frame, solver):
    problem = _problem(pyridine, water_env, model, frame, solver)
    mol, fd = problem.mol, problem.frame_data
    d0, d_in = _densities(problem)
    assert np.max(np.abs(d_in - d0)) >= 0.1
    v_in, delta_nuclear = _environment_operator(mol, model, water_env, d_in)
    if model == "pe":
        v_d0, _ = _environment_operator(mol, model, water_env, d0)
        assert np.max(np.abs(v_in - v_d0)) >= 1e-6

    h1, h2, vacuum_core, delta_core = active_integrals(mol, fd, v_in, delta_nuclear)
    e_solver, gamma = _dense_reference(
        h1, h2, vacuum_core + delta_core, h1.shape[0], problem.nelec, solver
    )
    c = fd.active_coeff
    d_out = fd.core_density + c @ gamma @ c.T
    if model == "pe":
        from q2m3.interfaces.polarizable_embedding import pe_energy_operator

        e_pe, _, parts = pe_energy_operator(mol, water_env.pe_potential(), d_out, PE_OPTIONS)
        qm_term = e_solver - np.einsum("ij,ji->", v_in, d_out)
        e_total = qm_term + e_pe
        expected = {"qm": qm_term, "electrostatic": parts["electrostatic"]}
        expected["induction"] = parts["induction"]
    elif model == "point_charge":
        electrostatic = np.einsum("ij,ji->", v_in, d_out) + delta_nuclear
        e_total = e_solver
        expected = {"qm": e_solver - electrostatic, "electrostatic": electrostatic}
        expected["induction"] = 0.0
    else:
        e_total = e_solver
        expected = {"qm": e_solver, "electrostatic": 0.0, "induction": 0.0}

    out = embedded_step(problem, d_in)

    assert out.determinants is None and out.sqd_result is None
    assert abs(out.e_solver - e_solver) <= TOL_HA
    assert np.max(np.abs(out.gamma - gamma)) <= TOL_DENSITY
    assert np.max(np.abs(out.d_out - d_out)) <= TOL_DENSITY
    assert abs(out.e_total - e_total) <= TOL_HA
    for key, value in expected.items():
        assert abs(out.components[key] - value) <= TOL_HA, key


def test_step_output_arrays_are_read_only(pyridine, water_env) -> None:
    problem = _problem(pyridine, water_env, "point_charge", "vacuum")
    out = embedded_step(problem, _densities(problem)[1])
    for array in (out.gamma, out.d_out):
        with pytest.raises(ValueError):
            array[0, 0] = 1.0


def test_non_sqd_solver_rejects_injected_determinants(pyridine) -> None:
    problem = _problem(pyridine, None, None, "vacuum")
    strings = (np.array([3, 5]), np.array([3, 5]))
    with pytest.raises(ValueError, match="determinants"):
        embedded_step(problem, _densities(problem)[1], strings)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"model": None, "environment": "env"}, "environment"),
        ({"model": None, "frame": "relaxed"}, "frame"),
        ({"model": "point_charge", "environment": None}, "environment"),
        ({"model": "point_charge", "environment": "env", "frame": "frozen"}, "frame"),
        ({"model": "mm", "environment": "env"}, "model"),
        ({"solver": "ccsd"}, "solver"),
        ({"solver": "casci", "seed": 3}, "seed"),
        ({"solver": "hf", "allow_partial_subspace": True}, "allow_partial_subspace"),
    ],
)
def test_build_problem_rejects_invalid_combinations(pyridine, water_env, overrides, match):
    kwargs = {"active": ACTIVE, "environment": None, "model": None, "frame": "vacuum"}
    kwargs |= {"solver": "sqd"} | overrides
    if kwargs["environment"] == "env":
        kwargs["environment"] = water_env
    with pytest.raises(ValueError, match=match):
        build_embedded_problem(pyridine, **kwargs)


@pytest.mark.parametrize(
    ("model", "frame", "mode", "flag", "source"),
    [
        (None, "vacuum", "vacuum", True, "vacuum_rhf"),
        ("point_charge", "relaxed", "full_oneelectron", False, "qmmm_rhf"),
        ("pe", "relaxed", "polarizable", False, "pe_rhf"),
    ],
)
def test_integral_context_follows_frame(pyridine, water_env, model, frame, mode, flag, source):
    problem = _problem(pyridine, water_env, model, frame)
    h1, h2, vacuum_core, delta_core = active_integrals(
        problem.mol, problem.frame_data, np.zeros((problem.mol.nao,) * 2), 0.0
    )
    context = embedded._integral_context(problem, h1, h2, vacuum_core, delta_core)
    fd = problem.frame_data
    assert context.frame_id == _frame_id(pyridine, fd.mo_coeff, fd.active_indices, fd.n_core)
    assert (context.embedding_mode, context.source["frame_source"]) == (mode, source)
    assert context.fixed_mo is flag and context.two_electron_tensor_fixed is flag
    assert context.hf_reference_kind == "fixed_frame_determinant"


def test_multi_molecule_qm_is_merged_in_input_order(pyridine) -> None:
    coords = np.asarray(pyridine.coords)
    parts = [
        MoleculeConfig("a", pyridine.symbols[:5], coords[:5].tolist(), 1, 4, 4, "sto-3g"),
        MoleculeConfig("b", pyridine.symbols[5:], coords[5:].tolist(), -1, 4, 4, "sto-3g"),
    ]
    merged = embedded._merge_qm(parts)
    assert list(merged.symbols) == list(pyridine.symbols) and merged.charge == 0
    assert np.array_equal(merged.coords_array, pyridine.coords_array)


def _solvation_imports(
    source: str, package: str = "q2m3.sqd", target: str = "q2m3.solvation"
) -> list[str]:
    """Return the resolved module names under ``target`` that the source imports."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            parts = package.split(".")
            base = parts[: len(parts) - node.level + 1] if node.level else []
            module = ".".join([*base, *([node.module] if node.module else [])])
            names = [module, *(f"{module}.{alias.name}" for alias in node.names)]
        else:
            continue
        found += [n for n in names if n == target or n.startswith(f"{target}.")]
    return found


@pytest.mark.parametrize(
    ("source", "imports_solvation"),
    [
        ("import q2m3.solvation.config as c", True),
        ("from q2m3 import solvation", True),
        ("from q2m3.solvation.config import X", True),
        ("from ..solvation import config", True),
        ("from . import integrals", False),
        ("from .integrals import _frame_id", False),
        ("import q2m3.solvationx", False),
    ],
)
def test_solvation_import_scan_detects_import_forms(source, imports_solvation) -> None:
    assert bool(_solvation_imports(source)) is imports_solvation


def test_embedded_module_does_not_import_solvation() -> None:
    source = Path(embedded.__file__).read_text()
    assert "import" in source and _solvation_imports(source) == []


@pytest.mark.parametrize(
    ("source", "forbidden"),
    [
        ("import q2m3.sqd.embedded", True),
        ("import q2m3.sqd.embedded as e", True),
        ("from q2m3.sqd import embedded", True),
        ("from q2m3.sqd.embedded import run_sqd_embedded", True),
        ("from . import embedded", True),
        ("from .embedded import StepOutput", True),
        ("from q2m3.sqd.embedded_contract import EmbeddedInput", False),
    ],
)
def test_import_scan_detects_forbidden_target(source, forbidden) -> None:
    assert bool(_solvation_imports(source, target="q2m3.sqd.embedded")) is forbidden


@pytest.mark.parametrize("target", ["q2m3.solvation", "q2m3.sqd.embedded"])
def test_contract_module_imports_neither_solvation_nor_embedded(target) -> None:
    source = Path(embedded.__file__).with_name("embedded_contract.py").read_text()
    assert "import" in source and _solvation_imports(source, target=target) == []


# All 2-electron strings of 4 orbitals. The test sets drop one string per spin,
# so every determinant set below is a non-full subspace of the (4e, 4o) space.
ALL_STRINGS = np.array([3, 5, 6, 9, 10, 12])
PARTIAL = (ALL_STRINGS[:5].copy(), ALL_STRINGS[1:].copy())


def _forbid(name):
    def call(*args, **kwargs):
        raise AssertionError(f"{name} must not be called")

    return call


def _blas_env(monkeypatch) -> None:
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")


def _dense_subblock(h1, h2, e_core, norb, nelec, strings):
    """Lowest state of the dense Hamiltonian block on the given determinant set."""
    n_alpha = fci.cistring.num_strings(norb, nelec[0])
    n_beta = fci.cistring.num_strings(norb, nelec[1])
    addr, hmat = fci.direct_spin1.pspace(h1, h2, norb, nelec, np=n_alpha * n_beta)
    ia = fci.cistring.strs2addr(norb, nelec[0], strings[0])
    ib = fci.cistring.strs2addr(norb, nelec[1], strings[1])
    wanted = (ia[:, None] * n_beta + ib[None, :]).ravel()
    position = {int(a): k for k, a in enumerate(addr)}
    index = [position[int(w)] for w in wanted]
    energies, vectors = np.linalg.eigh(hmat[np.ix_(index, index)])
    civec = np.zeros(n_alpha * n_beta)
    civec[wanted] = vectors[:, 0]
    gamma = fci.direct_spin1.make_rdm1(civec.reshape(n_alpha, n_beta), norb, nelec)
    return float(energies[0]) + e_core, gamma


@pytest.mark.sqd
@pytest.mark.parametrize(("model", "frame"), [(None, "vacuum"), ("pe", "relaxed")])
def test_sqd_injected_set_matches_dense_subblock(pyridine, water_env, model, frame, monkeypatch):
    monkeypatch.setattr(embedded, "build_ccsd_seed_from_integrals", _forbid("CCSD seed"))
    monkeypatch.setattr(embedded, "_run", _forbid("_run"))
    problem = _problem(pyridine, water_env, model, frame, "sqd")
    mol, fd = problem.mol, problem.frame_data
    d_in = _densities(problem)[1]
    v_in, delta_nuclear = _environment_operator(mol, model, water_env, d_in)
    h1, h2, vacuum_core, delta_core = active_integrals(mol, fd, v_in, delta_nuclear)
    e_solver, gamma = _dense_subblock(
        h1, h2, vacuum_core + delta_core, h1.shape[0], problem.nelec, PARTIAL
    )
    d_out = fd.core_density + fd.active_coeff @ gamma @ fd.active_coeff.T

    out = embedded_step(problem, d_in, PARTIAL)

    assert out.sqd_result is None
    assert all(np.array_equal(a, b) for a, b in zip(out.determinants, PARTIAL, strict=True))
    assert abs(out.e_solver - e_solver) <= TOL_HA
    assert np.max(np.abs(out.gamma - gamma)) <= TOL_DENSITY
    assert np.max(np.abs(out.d_out - d_out)) <= TOL_DENSITY


def _strings_case(name):
    a, b = (s.copy() for s in PARTIAL)
    return {
        "not_pair": (a,),
        "float": (a.astype(float), b),
        "unsorted": (a[::-1].copy(), b),
        "duplicate": (np.array([3, 3, 5, 6, 9]), b),
        "particles": (np.array([3, 5, 7, 9, 10]), b),
        "range": (np.array([3, 5, 6, 9, 17]), b),
    }[name]


STRING_FORMS = {
    "not_pair": "pair",
    "float": "integer",
    "unsorted": "ascending",
    "duplicate": "ascending",
    "particles": "particle",
    "range": "orbital range",
}


@pytest.mark.parametrize("form", list(STRING_FORMS))
def test_injected_set_rejects_corruption(pyridine, form) -> None:
    problem = _problem(pyridine, None, None, "vacuum", "sqd")
    with pytest.raises(ValueError, match=f"^determinants.*{STRING_FORMS[form]}"):
        embedded_step(problem, _densities(problem)[1], _strings_case(form))


def _fake_result():
    sci = (ALL_STRINGS[:4].copy(), ALL_STRINGS[:4].copy())
    diagnostics = {
        "rdm1_active": np.array(
            [[1.9, 0.1, 0, 0], [0.1, 1.8, 0, 0], [0, 0, 0.2, 0], [0, 0, 0, 0.1]]
        ),
        "sqd_ci_strings": tuple(s.copy() for s in PARTIAL),
        "comparison_ci_strings": {"sqd": tuple(s.copy() for s in PARTIAL), "sci": sci},
    }
    return SimpleNamespace(sqd_energy=-245.5, subspace_dims=(5, 5), diagnostics=diagnostics)


def test_sampled_branch_reads_diagnostics(pyridine, monkeypatch) -> None:
    fake = _fake_result()
    monkeypatch.setattr(embedded, "_run", lambda *args, **kwargs: fake)
    problem = _problem(pyridine, None, None, "vacuum", "sqd")
    fd = problem.frame_data

    out = embedded_step(problem, _densities(problem)[1])

    gamma = fake.diagnostics["rdm1_active"]
    assert out.sqd_result is fake and out.e_solver == fake.sqd_energy
    assert np.array_equal(out.gamma, gamma)
    assert np.allclose(out.d_out, fd.core_density + fd.active_coeff @ gamma @ fd.active_coeff.T)
    assert all(np.array_equal(a, b) for a, b in zip(out.determinants, PARTIAL, strict=True))
    assert not out.determinants[0].flags.writeable


def _corrupt_diagnostics(form, diagnostics):
    gamma = np.array(diagnostics["rdm1_active"])
    edits = {
        "rdm1_nan": (0, 0, np.nan),
        "rdm1_inf": (3, 3, np.inf),
        "rdm1_asymmetric": (0, 1, 0.101),
        "rdm1_trace": (3, 3, 0.6),
    }
    if form in edits:
        i, j, value = edits[form]
        gamma[i, j] = value
        return diagnostics | {"rdm1_active": gamma}
    if form.startswith("missing_"):
        return {k: v for k, v in diagnostics.items() if k != form.removeprefix("missing_")}
    if form == "rdm1_shape":
        return diagnostics | {"rdm1_active": np.eye(5)}
    if form == "length":
        return diagnostics | {"sqd_ci_strings": (PARTIAL[0][:4].copy(), PARTIAL[1].copy())}
    return diagnostics | {"sqd_ci_strings": _strings_case(form)}


DIAGNOSTIC_FORMS = {
    "missing_rdm1_active": "lack 'rdm1_active'",
    "missing_sqd_ci_strings": "lack 'sqd_ci_strings'",
    "rdm1_shape": "shape",
    "rdm1_nan": "finite",
    "rdm1_inf": "finite",
    "rdm1_asymmetric": "symmetric",
    "rdm1_trace": "trace",
    "length": "subspace_dims",
} | STRING_FORMS


@pytest.mark.parametrize("form", list(DIAGNOSTIC_FORMS))
def test_sampled_branch_rejects_corrupt_diagnostics(pyridine, monkeypatch, form) -> None:
    fake = _fake_result()
    fake.diagnostics = _corrupt_diagnostics(form, fake.diagnostics)
    monkeypatch.setattr(embedded, "_run", lambda *args, **kwargs: fake)
    problem = _problem(pyridine, None, None, "vacuum", "sqd")
    with pytest.raises(RuntimeError, match=f"^SQD diagnostics.*{DIAGNOSTIC_FORMS[form]}"):
        embedded_step(problem, _densities(problem)[1])


def test_ccsd_seed_is_built_in_worker_process(pyridine, monkeypatch, tmp_path) -> None:
    _blas_env(monkeypatch)
    pid_file = tmp_path / "seed.pid"

    def record_pid(*args, **kwargs):
        pid_file.write_text(str(os.getpid()))
        raise RuntimeError("seed stub")

    monkeypatch.setattr(embedded, "build_ccsd_seed_from_integrals", record_pid)
    problem = _problem(pyridine, None, None, "vacuum", "sqd")
    with pytest.raises(RuntimeError, match="seed stub"):
        embedded_step(problem, _densities(problem)[1])
    assert int(pid_file.read_text()) != os.getpid()


def test_ccsd_seed_creation_is_time_bounded(pyridine, monkeypatch) -> None:
    _blas_env(monkeypatch)
    real_seed = embedded.build_ccsd_seed_from_integrals

    def slow_seed(*args, **kwargs):
        time.sleep(20.0)
        return real_seed(*args, **kwargs)

    monkeypatch.setattr(embedded, "build_ccsd_seed_from_integrals", slow_seed)
    problem = build_embedded_problem(
        pyridine,
        active=ACTIVE,
        environment=None,
        model=None,
        frame="vacuum",
        solver="sqd",
        reference=ReferenceConfig(wall_budget_s=2.0),
    )
    d_in = _densities(problem)[1]
    start = time.monotonic()
    with pytest.raises(ReferenceTimeoutError):
        embedded_step(problem, d_in)
    assert time.monotonic() - start < 10.0


PARENT_PID = 424242


def _guard_value(monkeypatch, parent_mb, worker_mb):
    rss = {PARENT_PID: parent_mb, os.getpid(): worker_mb}
    monkeypatch.setattr(embedded, "_rss_mb", lambda pid: rss[pid])
    return embedded._seed_guard(4, (2, 2), parent_pid=PARENT_PID, total_cap=8000.0)


def test_seed_guard_counts_parent_rss(monkeypatch) -> None:
    # The parent stays resident while the worker builds the seed.
    low = _guard_value(monkeypatch, 100.0, 50.0)
    high = _guard_value(monkeypatch, 600.0, 50.0)
    assert high - low == pytest.approx(500.0, abs=1e-9)


def test_seed_guard_counts_worker_rss(monkeypatch) -> None:
    # The forked worker holds its own copy of the parent pages.
    low = _guard_value(monkeypatch, 100.0, 50.0)
    high = _guard_value(monkeypatch, 100.0, 450.0)
    assert high - low == pytest.approx(400.0, abs=1e-9)


def test_seed_guard_rejects_before_seed_allocation(pyridine, monkeypatch, tmp_path) -> None:
    _blas_env(monkeypatch)
    marker = tmp_path / "seed.called"
    real_rss = embedded._rss_mb
    parent = os.getpid()

    def seed_stub(*args, **kwargs):
        marker.write_text("called")
        raise RuntimeError("seed stub")

    # Only the worker-side guard reads this patch: ``_run`` reads the real parent RSS.
    monkeypatch.setattr(embedded, "_rss_mb", lambda pid: 1e6 if pid == parent else real_rss(pid))
    monkeypatch.setattr(embedded, "build_ccsd_seed_from_integrals", seed_stub)
    problem = _problem(pyridine, None, None, "vacuum", "sqd")
    with pytest.raises(ResourceLimitError):
        embedded_step(problem, _densities(problem)[1])
    assert not marker.exists()


@contextmanager
def _extra_thread(linger_s: float = 0.0):
    """Run one more thread. It ends ``linger_s`` after the yielded event is set."""
    release = threading.Event()
    thread = threading.Thread(target=lambda: (release.wait(), time.sleep(linger_s)))
    thread.start()
    try:
        yield release
    finally:
        release.set()
        thread.join()


def test_thread_count_ignores_a_finishing_thread() -> None:
    before = _thread_count()
    with _extra_thread(linger_s=0.02) as release:
        assert len(os.listdir("/proc/self/task")) == before + 1
        release.set()
        assert _thread_count() == before


def test_thread_count_sees_a_running_thread() -> None:
    before = _thread_count()
    with _extra_thread():
        assert _thread_count() == before + 1


POOL_PROBE = """
import ffsim, numpy
from tests.sqd.conftest import _thread_count

state = ffsim.hartree_fock_state(4, (2, 2))
before = _thread_count()
ffsim.apply_diag_coulomb_evolution(state, numpy.ones((4, 4)), 1.0, norb=4, nelec=(2, 2))
print(_thread_count() - before)
"""


@pytest.mark.sqd
def test_thread_count_sees_the_ffsim_pool() -> None:
    # A separate interpreter: a pool in this process makes later forks hang.
    process = subprocess.run(
        [sys.executable, "-c", POOL_PROBE],
        cwd=Path(__file__).parents[2],
        env={**os.environ, "RAYON_NUM_THREADS": "7"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert process.returncode == 0, process.stderr
    assert process.stdout.split() == ["7"]


@pytest.mark.sqd
def test_real_steps_keep_ffsim_pool_out_of_parent(pyridine, monkeypatch) -> None:
    # A rayon pool in the parent makes later forks hang: no new parent threads.
    _blas_env(monkeypatch)
    problem = _problem(pyridine, None, None, "vacuum", "sqd")
    d_in = _densities(problem)[1]
    before = _thread_count()
    embedded_step(problem, d_in, PARTIAL)
    assert _thread_count() == before
    sampled = embedded_step(problem, d_in)
    assert _thread_count() == before
    assert sampled.sqd_result is not None


def test_build_problem_rejects_odd_active_electrons(monkeypatch) -> None:
    # Public inputs cannot reach this guard: PySCF rejects odd electrons at spin 0.
    real_m = gto.M
    monkeypatch.setattr(gto, "M", lambda **kw: real_m(**kw, spin=kw["charge"] % 2))
    qm = MoleculeConfig("h2+", ["H", "H"], [[0, 0, 0], [0, 0, 0.74]], 1, 1, 2, "sto-3g")
    with pytest.raises(ValueError, match="closed-shell active space needs even electrons"):
        build_embedded_problem(
            qm,
            active=ActiveSpaceSpec.contiguous(1, 2),
            environment=None,
            model=None,
            frame="vacuum",
            solver="casci",
        )


@pytest.mark.parametrize("form", ["shape", "nan", "inf"])
def test_step_rejects_invalid_d_in(pyridine, form) -> None:
    problem = _problem(pyridine, None, None, "vacuum")
    d_in = np.array(_densities(problem)[1])
    if form == "shape":
        d_in = d_in[:-1, :-1]
    else:
        d_in[0, 1] = np.nan if form == "nan" else np.inf
    with pytest.raises(ValueError, match="^d_in must be a finite"):
        embedded_step(problem, d_in)


# Checks 2 and 3 of the PE accounting: pyridine 6-31G*, AVAS pi space (6e, 6o).
AVAS_PI = ActiveSpaceSpec.avas(("N 2py", "C 2py"))
# With iso_pol=True, cppe does not converge the 6-31G* induced dipoles (PE-RHF of
# the relaxed frame, and V at the vacuum-frame D0), so both frames use the defaults.
PE_631GS_OPTIONS = None
FULL_DIM = 400
INJECTED = (fci.cistring.addrs2str(6, 3, range(12)), fci.cistring.addrs2str(6, 3, range(11)))


@pytest.fixture(scope="module", params=["vacuum", "relaxed"])
def pe_631gs(request, pyridine_631gs, water_env):
    pytest.importorskip("cppe")
    return build_embedded_problem(
        pyridine_631gs,
        active=AVAS_PI,
        environment=water_env,
        model="pe",
        frame=request.param,
        solver="sqd",
        pe_options=PE_631GS_OPTIONS,
    )


def _pe_operator(problem, env, dm):
    from q2m3.interfaces.polarizable_embedding import pe_energy_operator

    return pe_energy_operator(problem.mol, env.pe_potential(), dm, PE_631GS_OPTIONS)


def _far_d_in(problem, env) -> np.ndarray:
    """D_in after the active occupation swap; it must be far from D0 and move V."""
    d0, d_in = _densities(problem)
    assert np.max(np.abs(d_in - d0)) >= 0.1
    v_shift = _pe_operator(problem, env, d_in)[1] - _pe_operator(problem, env, d0)[1]
    assert np.max(np.abs(v_shift)) >= 1e-6
    return d_in


def _pe_dense_reference(problem, env, d_in, strings) -> dict:
    """Independent PE step on a determinant set from the dense 400-determinant Hamiltonian."""
    mol, fd = problem.mol, problem.frame_data
    v_in = _pe_operator(problem, env, d_in)[1]
    h1, h2, vacuum_core, delta_core = active_integrals(mol, fd, v_in, 0.0)
    norb = h1.shape[0]
    assert fci.cistring.num_strings(norb, problem.nelec[0]) ** 2 == FULL_DIM
    e_solver, gamma = _dense_subblock(
        h1, h2, vacuum_core + delta_core, norb, problem.nelec, strings
    )
    d_out = fd.core_density + fd.active_coeff @ gamma @ fd.active_coeff.T
    e_pe, _, parts = _pe_operator(problem, env, d_out)
    qm_term = e_solver - np.einsum("ij,ji->", v_in, d_out)
    return {
        "e_solver": e_solver,
        "gamma": gamma,
        "d_out": d_out,
        "e_total": qm_term + e_pe,
        "components": {
            "qm": qm_term,
            "electrostatic": parts["electrostatic"],
            "induction": parts["induction"],
        },
    }


def _assert_matches_dense(out, ref) -> None:
    assert abs(out.e_solver - ref["e_solver"]) <= TOL_HA
    assert np.max(np.abs(out.gamma - ref["gamma"])) <= TOL_DENSITY
    assert np.max(np.abs(out.d_out - ref["d_out"])) <= TOL_DENSITY
    assert abs(out.e_total - ref["e_total"]) <= TOL_HA
    for key, value in ref["components"].items():
        assert abs(out.components[key] - value) <= TOL_HA, key


def test_pe_injected_set_matches_dense_reference(pe_631gs, water_env, monkeypatch) -> None:
    # The injected branch builds no CCSD seed and starts no worker.
    monkeypatch.setattr(embedded, "build_ccsd_seed_from_integrals", _forbid("CCSD seed"))
    monkeypatch.setattr(embedded, "_run", _forbid("_run"))
    assert len(INJECTED[0]) * len(INJECTED[1]) < FULL_DIM
    d_in = _far_d_in(pe_631gs, water_env)

    out = embedded_step(pe_631gs, d_in, INJECTED)

    assert all(np.array_equal(a, b) for a, b in zip(out.determinants, INJECTED, strict=True))
    _assert_matches_dense(out, _pe_dense_reference(pe_631gs, water_env, d_in, INJECTED))


@pytest.mark.sqd
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pe_sampled_set_matches_dense_reference(pe_631gs, water_env, seed, monkeypatch) -> None:
    # The dense reference on the returned set must reproduce gamma: the returned
    # determinants are the set that produced gamma.
    _blas_env(monkeypatch)
    problem = replace(pe_631gs, seed=seed)
    d_in = _far_d_in(problem, water_env)

    out = embedded_step(problem, d_in)

    dims = tuple(len(s) for s in out.determinants)
    assert dims[0] * dims[1] < FULL_DIM, f"sampled set {dims} is the full space"
    _assert_matches_dense(out, _pe_dense_reference(problem, water_env, d_in, out.determinants))


FD_STEP = 1e-4
FD_TOL = 1e-6


def _probe_direction(norb: int) -> np.ndarray:
    """Traceless real symmetric X with nonzero off-diagonal elements and unit norm."""
    a = np.random.default_rng(7).normal(size=(norb, norb))
    x = a + a.T
    x -= np.trace(x) / norb * np.eye(norb)
    x /= np.linalg.norm(x)
    assert abs(np.trace(x)) <= 1e-12
    assert np.min(np.abs(x[np.triu_indices(norb, 1)])) > 0.0
    return x


@pytest.mark.sqd
def test_sampled_gamma_passes_finite_difference_check(pe_631gs, water_env, monkeypatch) -> None:
    # On a fixed set, dE/d(delta) of E(h1 + delta X) is Tr(X gamma) only for the
    # gamma of that set and eigenvector; the reference-determinant gamma fails.
    _blas_env(monkeypatch)
    problem = pe_631gs
    d_in = _far_d_in(problem, water_env)

    out = embedded_step(problem, d_in)

    gamma = np.asarray(out.sqd_result.diagnostics["rdm1_active"])
    strings, norb = out.determinants, gamma.shape[0]
    assert len(strings[0]) * len(strings[1]) < FULL_DIM
    assert np.array_equal(out.gamma, gamma)
    v_in = _pe_operator(problem, water_env, d_in)[1]
    h1, h2, vacuum_core, delta_core = active_integrals(problem.mol, problem.frame_data, v_in, 0.0)
    x = _probe_direction(norb)
    energies = [
        kernel_fixed_space(
            h1 + sign * FD_STEP * x,
            h2,
            vacuum_core + delta_core,
            strings,
            norb=norb,
            nelec=problem.nelec,
            host_available_mb=4096.0,
        ).energy
        for sign in (1.0, -1.0)
    ]
    finite_difference = (energies[0] - energies[1]) / (2 * FD_STEP)
    assert abs(finite_difference - np.einsum("ij,ji->", x, gamma)) <= FD_TOL


@pytest.fixture(
    scope="module",
    params=[(None, "vacuum"), ("point_charge", "vacuum"), ("point_charge", "relaxed")],
    ids=["none-vacuum", "pc-vacuum", "pc-relaxed"],
)
def fixed_charge_631gs(request, pyridine_631gs, water_env):
    model, frame = request.param
    return build_embedded_problem(
        pyridine_631gs,
        active=AVAS_PI,
        environment=water_env if model else None,
        model=model,
        frame=frame,
        solver="sqd",
    )


def _fixed_charge_dense_reference(problem, env, strings) -> dict:
    """Independent point-charge or vacuum step; V and the nuclear term come from PySCF."""
    mol, fd = problem.mol, problem.frame_data
    v, delta_nuclear = _environment_operator(mol, problem.model, env, None)
    if problem.model:
        assert abs(delta_nuclear) >= 1e-4
    h1, h2, vacuum_core, delta_core = active_integrals(mol, fd, v, delta_nuclear)
    norb = h1.shape[0]
    e_solver, gamma = _dense_subblock(
        h1, h2, vacuum_core + delta_core, norb, problem.nelec, strings
    )
    d_out = fd.core_density + fd.active_coeff @ gamma @ fd.active_coeff.T
    electrostatic = np.einsum("ij,ji->", v, d_out) + delta_nuclear
    return {
        "e_solver": e_solver,
        "gamma": gamma,
        "d_out": d_out,
        "e_total": e_solver,
        "components": {
            "qm": e_solver - electrostatic,
            "electrostatic": electrostatic,
            "induction": 0.0,
        },
    }


@pytest.mark.sqd
def test_fixed_charge_injected_set_matches_dense_reference(
    fixed_charge_631gs, water_env, monkeypatch
) -> None:
    monkeypatch.setattr(embedded, "build_ccsd_seed_from_integrals", _forbid("CCSD seed"))
    monkeypatch.setattr(embedded, "_run", _forbid("_run"))
    d_in = _densities(fixed_charge_631gs)[1]

    out = embedded_step(fixed_charge_631gs, d_in, INJECTED)

    assert all(np.array_equal(a, b) for a, b in zip(out.determinants, INJECTED, strict=True))
    _assert_matches_dense(
        out, _fixed_charge_dense_reference(fixed_charge_631gs, water_env, INJECTED)
    )
    assert out.components["induction"] == 0.0


@pytest.mark.sqd
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fixed_charge_sampled_set_matches_dense_reference(
    fixed_charge_631gs, water_env, seed, monkeypatch
) -> None:
    _blas_env(monkeypatch)
    problem = replace(fixed_charge_631gs, seed=seed)

    out = embedded_step(problem, _densities(problem)[1])

    dims = tuple(len(s) for s in out.determinants)
    assert dims[0] * dims[1] < FULL_DIM, f"sampled set {dims} is the full space"
    _assert_matches_dense(out, _fixed_charge_dense_reference(problem, water_env, out.determinants))
    assert out.components["induction"] == 0.0


@pytest.mark.parametrize("frame", ["vacuum", "relaxed"])
def test_m0_only_pe_casci_matches_point_charge_casci(pyridine, water_env, frame) -> None:
    """With M0 only and no polarizabilities, PE equals point charges of the same M0."""
    pytest.importorskip("cppe")
    full = water_env.pe_potential()
    charges_only = replace(
        full,
        m1=np.zeros_like(full.m1),
        m2=np.zeros_like(full.m2),
        polarizability=np.zeros_like(full.polarizability),
    )
    coords, charges = water_env.qmmm_charges()
    assert np.array_equal(charges, charges_only.m0) and np.array_equal(coords, charges_only.coords)
    m0_env = SimpleNamespace(pe_potential=lambda: charges_only)
    pe = build_embedded_problem(
        pyridine, active=ACTIVE, environment=m0_env, model="pe", frame=frame, solver="casci"
    )
    pc = build_embedded_problem(
        pyridine,
        active=ACTIVE,
        environment=water_env,
        model="point_charge",
        frame=frame,
        solver="casci",
    )
    d_in = _densities(pe)[1]

    assert abs(embedded_step(pe, d_in).e_total - embedded_step(pc, d_in).e_total) <= TOL_HA


@pytest.mark.parametrize("frame", ["vacuum", "relaxed"])
def test_self_consistent_pe_casci_matches_pyscf(frame) -> None:
    """Repeated steps (D_in <- D_out) reproduce PySCF PE-CASCI on the same orbitals."""
    pytest.importorskip("cppe")
    from pyscf import mcscf, solvent

    from tests.interfaces.test_polarizable_embedding import RAW_POTFILE, _read_raw_potential

    raw = _read_raw_potential(RAW_POTFILE)
    o = np.array([8.051, 1.156, -0.935])
    xyz = [o, o + [0.9572, 0.0, 0.0], o + [-0.24, 0.927, 0.0]]
    water = MoleculeConfig("water", ["O", "H", "H"], [x.tolist() for x in xyz], 0, 4, 4, "sto-3g")
    problem = build_embedded_problem(
        water,
        active=ACTIVE,
        environment=SimpleNamespace(pe_potential=lambda: raw),
        model="pe",
        frame=frame,
        solver="casci",
    )
    # The loop lives in this test only: the production PE loop is a later task.
    d_in, e_old = _densities(problem)[0], None
    for _ in range(50):
        out = embedded_step(problem, d_in)
        converged = e_old is not None and abs(out.e_total - e_old) < 1e-11
        if converged and np.max(np.abs(out.d_out - d_in)) < 1e-9:
            break
        d_in, e_old = np.array(out.d_out), out.e_total
    else:
        pytest.fail("the test-side PE-CASCI iteration did not converge")
    mc = solvent.PE(mcscf.CASCI(scf.RHF(problem.mol), 4, 4), {"potfile": str(RAW_POTFILE)})
    mc.with_solvent.conv_tol = 1e-12
    mc.with_solvent.max_cycle = 200
    mc.kernel(problem.frame_data.mo_coeff)

    assert abs(out.e_total - mc.e_tot) <= TOL_HA

"""Return channel for the sampled 1-RDM and determinant set.

Both values must come from the same final SQD state and survive process transport.
"""

import pickle
import subprocess
import sys
from dataclasses import fields
from itertools import pairwise
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest

import q2m3
from q2m3.molecule import MoleculeConfig
from q2m3.sqd.config import LUCJConfig, ReferenceConfig
from q2m3.sqd.transport import decode_result, encode_result

pytestmark = pytest.mark.sqd

KEYS = ("rdm1_active", "sqd_ci_strings")
SEED = 1
LUCJ = LUCJConfig(shots=200)
WATER = MoleculeConfig(
    "water", ["O", "H", "H"], [[0, 0, 0], [0, 0.95, 0.6], [0, -0.76, 0.59]], 0, 8, 6, "sto-3g"
)


def bits(value):
    """Describe nested values with their types and exact floating-point bits."""
    if isinstance(value, tuple):
        return tuple(bits(item) for item in value)
    return type(value), value.hex() if isinstance(value, float) else value


def channel(result):
    return {key: bits(result.diagnostics[key]) for key in KEYS if key in result.diagnostics}


def density_from_amplitudes(state, norb):
    """Contract amplitudes with explicit string bit operations and fermion signs."""
    density = np.zeros((norb, norb))
    sectors = (
        (state.ci_strs_a, np.asarray(state.amplitudes)),
        (state.ci_strs_b, np.asarray(state.amplitudes).T),
    )
    for strings, rows in sectors:
        index = {int(string): i for i, string in enumerate(strings)}
        for string, source in index.items():
            for q in (q for q in range(norb) if string >> q & 1):
                removed = string ^ (1 << q)
                for p in (p for p in range(norb) if not removed >> p & 1):
                    target = index.get(removed | (1 << p))
                    if target is not None:
                        low, high = sorted((p, q))
                        between = removed >> (low + 1) & ((1 << max(high - low - 1, 0)) - 1)
                        sign = (-1) ** between.bit_count()
                        density[p, q] += sign * (rows[target] @ rows[source])
    return density


def build_problem():
    """Build integrals and a CCSD seed without starting the ffsim thread pool."""
    from q2m3.sqd.ansatz import build_ccsd_seed
    from q2m3.sqd.integrals import build_integrals

    data = build_integrals(WATER, host_available_mb=4096)
    options = dict(
        norb=data.norb,
        nelec=data.nelec,
        context=data.context,
        seed_data=build_ccsd_seed(data, host_available_mb=4096),
        lucj=LUCJ,
        seed=SEED,
    )
    return (data.h1, data.h2, data.e_core), options


def save_sample(path):
    """Sample in this interpreter and save the channel before and after transport."""
    from qiskit_addon_sqd import fermion

    from q2m3.sqd.orchestrator import _execute

    inputs, options = build_problem()
    real = fermion.diagonalize_fermionic_hamiltonian
    states = []

    def capture(*args, **kwargs):
        solved = real(*args, **kwargs)
        states.append(solved.sci_state)
        return solved

    fermion.diagonalize_fermionic_hamiltonian = capture
    result = _execute(
        *inputs,
        **options,
        reference=ReferenceConfig(),
        allow_large=False,
        mode="full",
        cap=4096.0,
        deadline=monotonic() + 60,
        timings={},
        provenance={"entry": "integrals"},
    )
    (state,) = states
    decoded = decode_result(pickle.loads(pickle.dumps(encode_result(result))))
    record = dict(
        package=q2m3.__file__,
        ci_strs_a=state.ci_strs_a,
        ci_strs_b=state.ci_strs_b,
        amplitudes=np.asarray(state.amplitudes),
        values={key: result.diagnostics[key] for key in KEYS if key in result.diagnostics},
        comparison=result.diagnostics["comparison_ci_strings"]["sci"],
        subspace_dim=result.subspace_dim,
        subspace_dims=result.subspace_dims,
        full_ci_dim=result.full_ci_dim,
        sent=channel(result),
        received=channel(decoded),
        received_fields=len(fields(decoded)),
    )
    Path(path).write_bytes(pickle.dumps(record))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Sample in a separate interpreter.

    Sampling starts the ffsim thread pool. A fork does not copy its threads, so a later
    supervised run in the same process would wait forever in its forked worker.
    """
    path = tmp_path_factory.mktemp("sample") / "record.pickle"
    subprocess.run([sys.executable, __file__, str(path)], check=True, timeout=120)
    record = SimpleNamespace(**pickle.loads(path.read_bytes()))
    assert record.package == q2m3.__file__
    return record


@pytest.fixture(scope="module")
def problem():
    return build_problem()


def test_ci_strings_come_from_sampled_state(run):
    sampled = tuple(tuple(int(s) for s in strings) for strings in (run.ci_strs_a, run.ci_strs_b))
    # A full, spin-symmetric or comparison space would hide a wrong source.
    assert run.subspace_dim < run.full_ci_dim
    assert sampled[0] != sampled[1]
    assert run.comparison != sampled

    strings = run.values["sqd_ci_strings"]
    assert strings == sampled
    assert all(type(s) is int for sector in strings for s in sector)
    assert all(low < high for sector in strings for low, high in pairwise(sector))
    assert tuple(map(len, strings)) == run.subspace_dims


def test_active_rdm_matches_sampled_state(run):
    norb, electrons = WATER.active_orbitals, WATER.active_electrons
    expected = density_from_amplitudes(run, norb)
    # The Hartree-Fock density has the same trace, so correlation must be visible.
    assert np.max(np.abs(expected - np.diag(np.diag(expected)))) > 1e-3

    rows = run.values["rdm1_active"]
    assert type(rows) is tuple and all(type(row) is tuple for row in rows)
    assert all(type(value) is float for row in rows for value in row)
    density = np.array(rows)
    assert density.shape == (norb, norb)
    assert np.all(np.isfinite(density))
    np.testing.assert_allclose(density, density.T, atol=1e-12, rtol=0)
    assert np.trace(density) == pytest.approx(electrons, abs=1e-10, rel=0)
    np.testing.assert_allclose(density, expected, atol=1e-12, rtol=0)


def test_channel_survives_transport(run):
    assert run.received_fields == 40
    assert set(run.sent) == set(KEYS)
    assert run.received == run.sent


def test_public_run_returns_channel(run, problem):
    from q2m3.sqd.orchestrator import run_sqd_from_integrals

    inputs, options = problem
    result = run_sqd_from_integrals(*inputs, **options)
    assert result.status == "completed"
    assert set(channel(result)) == set(KEYS)
    assert channel(result) == run.sent


def test_reference_only_run_has_no_channel(problem):
    from q2m3.sqd.orchestrator import run_sqd_from_integrals

    inputs, options = problem
    result = run_sqd_from_integrals(*inputs, **options, mode="reference_only")
    assert result.status == "reference_only"
    assert not set(KEYS) & set(result.diagnostics)


GEOMETRY = Path(__file__).parents[1] / "data" / "third_party" / "s66_18_water_pyridine.xyz"
PI_NORB, PI_NELEC = 6, (3, 3)
DELTA = 1e-4


def build_pyridine_problem():
    """Build vacuum-frame pyridine pi (6e, 6o) integrals with PySCF AVAS.

    The basis has more AOs than ``build_integrals`` accepts, so PySCF builds the frame.
    """
    from pyscf import ao2mo, gto, mcscf, scf
    from pyscf.mcscf import avas

    from q2m3.sqd.ansatz import build_ccsd_seed_from_integrals
    from q2m3.sqd.config import IntegralContext
    from q2m3.sqd.integrals import hamiltonian_id

    rows = [line.split() for line in GEOMETRY.read_text().splitlines()[2:]]
    assert [row[0] for row in rows[:3]] == ["O", "H", "H"]
    atoms = [(row[0], tuple(map(float, row[1:]))) for row in rows[3:]]
    assert sorted(symbol for symbol, _ in atoms) == sorted("CCCCCHHHHHN")
    mf = scf.RHF(gto.M(atom=atoms, basis="6-31g*", unit="Angstrom", verbose=0))
    mf.conv_tol = 1e-10
    mf.kernel()
    assert mf.converged
    ncas, nelecas, mo = avas.avas(mf, ["N 2py", "C 2py"], canonicalize=True, verbose=0)
    assert (ncas, nelecas) == (PI_NORB, sum(PI_NELEC))
    cas = mcscf.CASCI(mf, PI_NORB, PI_NELEC)
    h1, e_core = cas.get_h1eff(mo)
    h2 = ao2mo.restore(1, cas.get_h2eff(mo), PI_NORB)
    e_core = float(e_core)
    shape = dict(norb=PI_NORB, nelec=PI_NELEC)
    context = IntegralContext(
        frame_id="pyridine-vacuum",
        hamiltonian_id=hamiltonian_id(h1, h2, e_core, **shape),
        active_indices=tuple(range(cas.ncore, cas.ncore + PI_NORB)),
        n_core_orbitals=cas.ncore,
        vacuum_core_constant=e_core,
        delta_core_constant=0.0,
        embedding_mode="vacuum",
        fixed_mo=True,
        two_electron_tensor_fixed=True,
        hf_reference_kind="fixed_frame_determinant",
        source={},
    )
    seed_data = build_ccsd_seed_from_integrals(
        h1, h2, e_core, **shape, context=context, host_available_mb=4096.0
    )
    return (h1, h2, e_core), dict(**shape, context=context, seed_data=seed_data)


def dense_ground_state(h1, h2, strings):
    """Diagonalize the full determinant Hamiltonian restricted to a product set.

    The full matrix comes from ``direct_spin1.pspace``. The density uses explicit
    string bit operations, so no fixed-space solver enters the reference.
    """
    from pyscf.fci import cistring, direct_spin1

    n = cistring.num_strings(PI_NORB, PI_NELEC[0])
    addresses, block = direct_spin1.pspace(h1, h2, PI_NORB, PI_NELEC, np=n * n)
    assert sorted(addresses) == list(range(n * n))
    full = np.empty_like(block)
    full[np.ix_(addresses, addresses)] = block
    alpha, beta = (np.asarray(sector, dtype=np.int64) for sector in strings)
    rows, cols = (np.asarray(cistring.strs2addr(PI_NORB, PI_NELEC[0], s)) for s in (alpha, beta))
    index = (rows[:, None] * n + cols[None]).ravel()
    energies, vectors = np.linalg.eigh(full[np.ix_(index, index)])
    state = SimpleNamespace(
        ci_strs_a=alpha, ci_strs_b=beta, amplitudes=vectors[:, 0].reshape(len(alpha), len(beta))
    )
    return energies[0], density_from_amplitudes(state, PI_NORB)


@pytest.fixture(scope="module")
def pyridine_problem():
    return build_pyridine_problem()


@pytest.fixture(scope="module", params=(0, 1, 2))
def pyridine(request, pyridine_problem):
    from q2m3.sqd.orchestrator import run_sqd_from_integrals

    inputs, options = pyridine_problem
    result = run_sqd_from_integrals(*inputs, **options, seed=request.param)
    assert result.status == "completed"
    return SimpleNamespace(
        inputs=inputs,
        result=result,
        strings=result.diagnostics["sqd_ci_strings"],
        gamma=np.array(result.diagnostics["rdm1_active"]),
    )


def test_finite_difference_matches_sampled_rdm(pyridine):
    from pyscf.fci import cistring

    from q2m3.sqd.diagonalize import kernel_fixed_space

    h1, h2, e_core = pyridine.inputs
    n = cistring.num_strings(PI_NORB, PI_NELEC[0])
    dims = tuple(map(len, pyridine.strings))
    # A full space makes every exact solver agree, so the set must be a strict subspace.
    assert max(dims) < n and dims[0] * dims[1] < n * n

    x = np.random.default_rng(7).normal(size=(PI_NORB, PI_NORB))
    x = x + x.T
    x -= np.trace(x) / PI_NORB * np.eye(PI_NORB)
    x /= np.linalg.norm(x)
    assert np.trace(x) == pytest.approx(0.0, abs=1e-14)
    assert np.min(np.abs(x[~np.eye(PI_NORB, dtype=bool)])) > 1e-3

    strings = tuple(np.asarray(sector, dtype=np.int64) for sector in pyridine.strings)
    energies = [
        kernel_fixed_space(
            h1 + sign * DELTA * x,
            h2,
            e_core,
            strings,
            norb=PI_NORB,
            nelec=PI_NELEC,
            host_available_mb=4096.0,
        ).energy
        for sign in (1, -1)
    ]
    fd = (energies[0] - energies[1]) / (2 * DELTA)

    full = cistring.make_strings(range(PI_NORB), PI_NELEC[0])
    _, t0_gamma = dense_ground_state(h1, h2, (full, full))
    # The exact full-space density must fail the same check by a wide margin.
    assert abs(np.trace(x @ (t0_gamma - pyridine.gamma))) > 1e-5

    gamma = pyridine.gamma
    assert abs(fd - np.trace(x @ gamma)) <= 1e-6


def test_sampled_rdm_matches_dense_reference(pyridine):
    h1, h2, _ = pyridine.inputs
    comparison = pyridine.result.diagnostics["comparison_ci_strings"]["sci"]
    comparison = tuple(tuple(int(s) for s in sector) for sector in comparison)
    assert comparison != pyridine.strings
    _, comparison_gamma = dense_ground_state(h1, h2, comparison)
    assert np.max(np.abs(comparison_gamma - pyridine.gamma)) > 1e-5

    strings = pyridine.strings
    energy, gamma = dense_ground_state(h1, h2, strings)
    assert np.max(np.abs(gamma - pyridine.gamma)) <= 1e-5
    assert energy + pyridine.inputs[2] == pytest.approx(pyridine.result.sqd_energy, abs=1e-8, rel=0)


if __name__ == "__main__":
    save_sample(sys.argv[1])

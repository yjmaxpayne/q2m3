"""Routing of the polarizable embedding label.

The integral context and the result accept the label. Entries that support only
static point charges must reject it in their own guard.
"""

import importlib
from pathlib import Path
from time import monotonic
from typing import get_args, get_type_hints

import numpy as np
import pytest

from q2m3.molecule import MoleculeConfig
from q2m3.sqd.config import (
    IntegralContext,
    LUCJConfig,
    ReferenceConfig,
    SQDConfig,
    validate_molecular_inputs,
)
from q2m3.sqd.result import SQDResult
from tests.sqd.test_config import context
from tests.sqd.test_result import result_data

STATIC_MODES = ("diagonal", "full_oneelectron")
CONTEXT_MODES = ("vacuum", *STATIC_MODES, "polarizable")
FIXED_FRAME = "fixed_frame_determinant"
MM = {
    "mm_charges": np.array([0.3]),
    "mm_coords": np.array([[0.4, 0.0, 2.5]]),
}
H2 = MoleculeConfig("h2", ["H", "H"], [[0, 0, 0], [0, 0, 0.74]], 0, 2, 2, "sto-3g")
HEH = MoleculeConfig("heh", ["He", "H"], [[0, 0, 0], [0, 0, 0.77]], 1, 2, 2, "sto-3g")
WATER = MoleculeConfig(
    "water", ["O", "H", "H"], [[0, 0, 0], [0, 0.76, 0.59], [0, -0.76, 0.59]], 0, 4, 4, "sto-3g"
)


def raised_at(excinfo):
    """Return the package, file and function of the frame that raised."""
    entry = excinfo.traceback[-1]
    path = Path(entry.path)
    return f"{path.parent.name}/{path.name}:{entry.name}"


def result_with(**updates):
    return SQDResult(**(result_data() | updates))


@pytest.mark.parametrize("mode", CONTEXT_MODES)
def test_context_accepts_each_declared_mode(mode):
    declared = get_args(get_type_hints(IntegralContext)["embedding_mode"])
    assert set(declared) == set(CONTEXT_MODES)
    assert context(embedding_mode=mode, hf_reference_kind=FIXED_FRAME).embedding_mode == mode


def test_context_rejects_unknown_mode():
    with pytest.raises(ValueError, match="Invalid integral embedding mode"):
        context(embedding_mode="unknown", hf_reference_kind=FIXED_FRAME)


@pytest.mark.parametrize("mode", CONTEXT_MODES)
def test_result_accepts_each_mode(mode):
    result = result_with(embedding_mode=mode, hf_reference_kind=FIXED_FRAME)
    assert result.validate().embedding_mode == mode


def test_result_rejects_unknown_mode():
    result = result_with(embedding_mode="unknown", hf_reference_kind=FIXED_FRAME)
    with pytest.raises(ValueError, match="invalid embedding_mode"):
        result.validate()


@pytest.mark.parametrize(
    "build",
    [context, lambda **updates: result_with(**updates).validate()],
    ids=["context", "result"],
)
def test_polarizable_requires_fixed_frame_determinant(build):
    build(embedding_mode="polarizable", hf_reference_kind=FIXED_FRAME)
    with pytest.raises(ValueError, match="MM embedding requires"):
        build(embedding_mode="polarizable", hf_reference_kind="canonical_rhf")


def embedded_h1(mode):
    from q2m3.sqd.integrals import _embedded_integrals

    return _embedded_integrals(HEH, MM["mm_charges"], MM["mm_coords"], mode, (0, 1), 0, 2)[0]


def test_embedded_integrals_select_requested_perturbation():
    from q2m3.interfaces.fixed_mo_embedding import build_fixed_mo_embedding_integrals

    expected = build_fixed_mo_embedding_integrals(
        HEH.symbols,
        HEH.coords_array,
        charge=HEH.charge,
        basis=HEH.basis,
        active_electrons=2,
        active_orbitals=2,
        **MM,
    )
    # The two perturbations must differ, or swapped branches would pass.
    assert abs(expected.delta_h_active[0, 1]) > 1e-4
    assert expected.delta_h_diag[0, 1] == 0
    vacuum = expected.one_electron_vacuum
    np.testing.assert_array_equal(embedded_h1("diagonal"), vacuum + expected.delta_h_diag)
    np.testing.assert_array_equal(embedded_h1("full_oneelectron"), vacuum + expected.delta_h_active)


@pytest.mark.parametrize("mode", ["vacuum", "polarizable", "unknown"])
def test_embedded_integrals_reject_other_modes(mode):
    with pytest.raises(ValueError, match=f"Unsupported embedded integral mode: '{mode}'"):
        embedded_h1(mode)


def validate_qpe(hamiltonian_mode, mode):
    from q2m3.solvation.config import QPEConfig, SolvationConfig

    SolvationConfig(
        molecule=H2,
        qpe_config=QPEConfig(),
        hamiltonian_mode=hamiltonian_mode,
        embedding_mode=mode,
    ).validate()


def convert(method, mode):
    from q2m3.interfaces.pyscf_pennylane import PySCFPennyLaneConverter

    getattr(PySCFPennyLaneConverter(), method)(
        symbols=H2.symbols,
        coords=H2.coords_array,
        charge=0,
        active_electrons=2,
        active_orbitals=2,
        embedding_mode=mode,
        **MM,
    )


def validate_sqd_mc(mode):
    from q2m3.solvation.sqd_mc import SQDSolvationConfig

    SQDSolvationConfig(molecule=WATER, embedding_mode=mode).validate()


# name: (call, accepted modes, guard message, guard location)
ENTRIES = {
    "molecular_inputs": (
        lambda mode: validate_molecular_inputs(H2, embedding_mode=mode, **MM),
        STATIC_MODES,
        "Unsupported embedding_mode",
        "sqd/config.py:validate_molecular_inputs",
    ),
    "sqd_config": (
        lambda mode: SQDConfig(H2, embedding_mode=mode).validate(),
        STATIC_MODES,
        "Unsupported embedding_mode",
        "sqd/config.py:validate",
    ),
    "qpe_fixed": (
        lambda mode: validate_qpe("fixed", mode),
        STATIC_MODES,
        "embedding_mode must be one of",
        "solvation/config.py:validate",
    ),
    "qpe_hf_corrected": (
        lambda mode: validate_qpe("hf_corrected", mode),
        ("diagonal",),
        "embedding_mode must be one of",
        "solvation/config.py:validate",
    ),
    "qpe_dynamic": (
        lambda mode: validate_qpe("dynamic", mode),
        ("diagonal",),
        "embedding_mode must be one of",
        "solvation/config.py:validate",
    ),
    "converter": (
        lambda mode: convert("pyscf_to_pennylane_hamiltonian_with_mm", mode),
        STATIC_MODES,
        "embedding_mode must be one of",
        "interfaces/pyscf_pennylane.py:pyscf_to_pennylane_hamiltonian_with_mm",
    ),
    "resources": (
        lambda mode: convert("estimate_qpe_resources", mode),
        STATIC_MODES,
        "embedding_mode must be one of",
        "interfaces/pyscf_pennylane.py:estimate_qpe_resources",
    ),
    "sqd_mc": (
        validate_sqd_mc,
        STATIC_MODES,
        "embedding_mode must be one of",
        "solvation/sqd_mc.py:validate",
    ),
}


@pytest.mark.parametrize("entry", ENTRIES)
def test_entry_rejects_polarizable(entry, monkeypatch):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "1")
    call, accepted, message, location = ENTRIES[entry]
    for mode in accepted:
        call(mode)
    with pytest.raises(ValueError, match=message) as excinfo:
        call("polarizable")
    assert raised_at(excinfo) == location


@pytest.fixture
def started(monkeypatch):
    """Replace the supervised run and record its positional and keyword inputs."""
    engine = importlib.import_module("q2m3.sqd.orchestrator")
    calls = []

    def record(function, args, kwargs, *rest, **options):
        calls.append((args, kwargs))

    monkeypatch.setattr(engine, "_run", record)
    return calls


@pytest.mark.sqd
def test_run_sqd_rejects_polarizable(started):
    from q2m3.sqd import run_sqd

    def call(mode):
        run_sqd(
            H2.symbols,
            H2.coords_array,
            active_electrons=2,
            active_orbitals=2,
            embedding_mode=mode,
            verbose=False,
            **MM,
        )

    for mode in STATIC_MODES:
        call(mode)
    assert [args[0].embedding_mode for args, _ in started] == list(STATIC_MODES)
    with pytest.raises(ValueError, match="Unsupported embedding_mode"):
        call("polarizable")
    assert len(started) == len(STATIC_MODES)


def integral_context(mode, **updates):
    return context(embedding_mode=mode, hf_reference_kind=FIXED_FRAME, **updates)


def assert_only_polarizable_rejected(call, started):
    static = CONTEXT_MODES[:-1]
    for mode in static:
        call(mode)
    assert [kwargs["context"].embedding_mode for _, kwargs in started] == list(static)
    with pytest.raises(ValueError, match="does not accept polarizable embedding") as excinfo:
        call("polarizable")
    assert raised_at(excinfo) == "sqd/orchestrator.py:run_sqd_from_integrals"
    assert len(started) == len(static)


@pytest.mark.sqd
def test_public_integral_entry_rejects_polarizable(started):
    from q2m3.sqd import run_sqd_from_integrals

    def call(mode):
        run_sqd_from_integrals(
            np.eye(2),
            np.zeros((2,) * 4),
            0.5,
            norb=2,
            nelec=(1, 1),
            context=integral_context(mode),
            seed_data=None,
        )

    assert_only_polarizable_rejected(call, started)


@pytest.mark.sqd
def test_public_integral_entry_leaves_invalid_context_to_validation(started):
    from q2m3.sqd import run_sqd_from_integrals

    run_sqd_from_integrals(
        np.eye(2),
        np.zeros((2,) * 4),
        0.5,
        norb=2,
        nelec=(1, 1),
        context=None,
        seed_data=None,
    )
    assert [kwargs["context"] for _, kwargs in started] == [None]


@pytest.mark.sqd
def test_fragment_job_rejects_polarizable(started, monkeypatch):
    import q2m3.sqd
    from q2m3.fragments._sqd_child import solve
    from q2m3.sqd.transport import encode_result

    monkeypatch.setattr(q2m3.sqd, "build_ccsd_seed_from_integrals", lambda *a, **k: None)

    def call(mode):
        solve(
            {
                "h1": np.eye(2),
                "h2": np.zeros((2,) * 4),
                "e_core": 0.5,
                "norb": 2,
                "nelec": (1, 1),
                "context": encode_result(integral_context(mode)),
                "lucj": encode_result(LUCJConfig()),
                "reference": encode_result(ReferenceConfig()),
                "seed": 0,
            }
        )

    assert_only_polarizable_rejected(call, started)


@pytest.mark.sqd
def test_internal_execution_keeps_polarizable():
    """The polarizable loop uses the internal path, so only the public entry may reject."""
    from q2m3.sqd.integrals import hamiltonian_id
    from q2m3.sqd.orchestrator import _execute

    integrals = (np.diag([-1.0, -0.2]), np.zeros((2,) * 4), 0.5)
    digest = hamiltonian_id(*integrals, norb=2, nelec=(1, 1))
    result = _execute(
        *integrals,
        norb=2,
        nelec=(1, 1),
        context=integral_context("polarizable", hamiltonian_id=digest),
        seed_data=None,
        lucj=LUCJConfig(),
        reference=ReferenceConfig(),
        seed=0,
        allow_large=False,
        mode="reference_only",
        cap=4096.0,
        deadline=monotonic() + 60,
        timings={},
        provenance={"entry": "integrals"},
    )
    assert result.status == "reference_only"
    assert result.embedding_mode == "polarizable"

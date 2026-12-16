"""Routing and validation of SQD Monte Carlo across solvents and embedding models."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from q2m3.environment import PE_WATER_PNA6W1
from q2m3.interfaces.embedded_frame import ActiveSpaceSpec
from q2m3.molecule import MoleculeConfig
from q2m3.solvation import sqd_mc
from q2m3.solvation.solvent import (
    SPC_E_SPECIES,
    SPC_E_WATER,
    TIP3P_SPECIES,
    TIP3P_WATER,
    get_mm_embedding_data,
    initialize_solvent_ring,
    model_from_species,
    molecules_to_state_array,
    state_array_to_molecules,
)

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
RUN_SQD_KEYS = {"mm_charges", "mm_coords", "embedding_mode", "active_electrons"}
EMBEDDED_KEYS = {"active", "environment", "model", "frame", "solver", "pe_options"}


@pytest.fixture(autouse=True)
def _single_thread_env(monkeypatch):
    for name in THREAD_VARS:
        monkeypatch.setenv(name, "1")


def _h3o() -> MoleculeConfig:
    # (4e, 3o) differs from every library default, so a fixed window is detectable.
    return MoleculeConfig(
        name="H3O+",
        symbols=["O", "H", "H", "H"],
        coords=[
            [0.0, 0.0, 0.1],
            [0.95, 0.0, -0.25],
            [-0.475, 0.823, -0.25],
            [-0.475, -0.823, -0.25],
        ],
        charge=1,
        active_electrons=4,
        active_orbitals=3,
        basis="sto-3g",
    )


def _config(**overrides) -> sqd_mc.SQDSolvationConfig:
    fields: dict[str, Any] = dict(molecule=_h3o(), n_waters=2, n_mc_steps=1)
    fields.update(overrides)
    return sqd_mc.SQDSolvationConfig(**fields)


class _Spy:
    """Record the arguments of one solver call and return a complete result."""

    def __init__(self) -> None:
        self.args: tuple = ()
        self.kwargs: dict = {}

    def __call__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs
        return SimpleNamespace(
            status="completed",
            sqd_energy=-1.0,
            total_energy=-1.0,
            environment_polarization_ha=-1e-3,
            hf_energy=-0.9,
            reference_scf_energy=-0.9,
            subspace_dim=1,
            full_ci_dim=1,
            unique_dets_vs_shots=None,
        )


def _states(species, n=2):
    molecules = initialize_solvent_ring(model_from_species(species), n, np.zeros(3), 3.5, 7)
    return molecules, molecules_to_state_array(molecules)


def _thread_count() -> int:
    """Threads of this process, from /proc."""
    status = Path("/proc/self/status").read_text()
    return int(next(line.split()[1] for line in status.splitlines() if line.startswith("Threads:")))


def _call(config):
    spy = _Spy()
    _, states = _states(config.solvent)
    sqd_mc.create_sqd_step_callback(config, solver=spy)(states, config.molecule.coords_array)
    return spy


@pytest.mark.parametrize("species", [TIP3P_SPECIES, SPC_E_SPECIES], ids=["tip3p", "spce"])
@pytest.mark.parametrize("mode", ["diagonal", "full_oneelectron"])
def test_default_combinations_call_run_sqd(species, mode):
    spy = _call(_config(solvent=species, embedding_mode=mode))
    assert RUN_SQD_KEYS <= set(spy.kwargs)
    assert not EMBEDDED_KEYS & set(spy.kwargs)
    assert spy.kwargs["embedding_mode"] == mode


def test_default_route_passes_solvent_charges():
    spy = _call(_config(solvent=SPC_E_SPECIES))
    charges = np.asarray(spy.kwargs["mm_charges"])
    np.testing.assert_array_equal(charges[::3], [-0.8476, -0.8476])
    np.testing.assert_array_equal(charges[1::3], [0.4238, 0.4238])


def test_default_species_reproduces_tip3p_model():
    molecules, states = _states(TIP3P_SPECIES)
    reference = state_array_to_molecules(TIP3P_WATER, states)
    for got, want in zip(
        get_mm_embedding_data(molecules), get_mm_embedding_data(reference), strict=True
    ):
        np.testing.assert_array_equal(got, want)
    assert _config().solvent is TIP3P_SPECIES


def test_pe_model_routes_to_embedded():
    options = {"maxiter": 50}
    spy = _call(_config(solvent=PE_WATER_PNA6W1, model="pe", pe_options=options))
    assert EMBEDDED_KEYS <= set(spy.kwargs)
    assert spy.kwargs["model"] == "pe"
    assert spy.kwargs["frame"] == "vacuum"
    assert spy.kwargs["solver"] == "sqd"
    assert spy.kwargs["pe_options"] is options


def test_relaxed_frame_routes_to_embedded():
    spy = _call(_config(frame="relaxed"))
    assert EMBEDDED_KEYS <= set(spy.kwargs)
    assert spy.kwargs["model"] == "point_charge"
    assert spy.kwargs["frame"] == "relaxed"


def test_active_none_uses_contiguous_window():
    spy = _call(_config(frame="relaxed"))
    assert spy.kwargs["active"] == ActiveSpaceSpec.contiguous(4, 3)


def test_avas_active_passes_through():
    active = ActiveSpaceSpec.avas(("O 2p",))
    spy = _call(_config(active=active))
    assert spy.kwargs["active"] is active
    assert spy.kwargs["frame"] == "vacuum"
    assert spy.kwargs["model"] == "point_charge"


def test_embedded_environment_matches_mm_sites():
    config = _config(solvent=SPC_E_SPECIES, frame="relaxed")
    spy = _Spy()
    molecules, states = _states(SPC_E_SPECIES)
    sqd_mc.create_sqd_step_callback(config, solver=spy)(states, config.molecule.coords_array)
    coords, charges = spy.kwargs["environment"].qmmm_charges()
    want_coords, want_charges = get_mm_embedding_data(molecules)
    np.testing.assert_allclose(coords, want_coords, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(charges, want_charges)
    assert spy.args[0] is config.molecule


def test_config_rejects_unknown_embedding_mode():
    _config(embedding_mode="full_oneelectron").validate()
    with pytest.raises(ValueError, match="embedding_mode must be one of"):
        _config(embedding_mode="polarizable").validate()


def test_config_rejects_active_with_diagonal():
    active = ActiveSpaceSpec.avas(("O 2p",))
    _config(active=active).validate()
    with pytest.raises(ValueError, match="active space requires embedding_mode"):
        _config(active=active, embedding_mode="diagonal").validate()


@pytest.mark.parametrize(
    "overrides",
    [dict(solvent=PE_WATER_PNA6W1, model="pe"), dict(frame="relaxed")],
    ids=["pe", "relaxed"],
)
def test_config_rejects_diagonal_with_pe_or_relaxed(overrides):
    _config(**overrides).validate()
    with pytest.raises(ValueError, match="diagonal embedding requires"):
        _config(embedding_mode="diagonal", **overrides).validate()


# Written out, not read from sqd_mc, so a changed row set in the source fails here.
_LEGAL = {
    ("diagonal", "point_charge", "vacuum"),
    ("full_oneelectron", "point_charge", "vacuum"),
    ("full_oneelectron", "point_charge", "relaxed"),
    ("full_oneelectron", "pe", "vacuum"),
    ("full_oneelectron", "pe", "relaxed"),
}


@pytest.mark.parametrize("frame", ["vacuum", "relaxed"])
@pytest.mark.parametrize("model", ["point_charge", "pe"])
@pytest.mark.parametrize("mode", ["diagonal", "full_oneelectron"])
def test_config_row_grid_accepts_only_legal_rows(mode, model, frame):
    """Every (embedding_mode, model, frame) row is accepted if and only if it is legal."""
    config = _config(solvent=PE_WATER_PNA6W1, embedding_mode=mode, model=model, frame=frame)
    if (mode, model, frame) in _LEGAL:
        config.validate()
    else:
        with pytest.raises(ValueError, match="diagonal embedding requires"):
            config.validate()


@pytest.mark.parametrize(
    "overrides, message",
    [(dict(model="none"), "model must be one of"), (dict(frame="frozen"), "frame must be one of")],
    ids=["model", "frame"],
)
def test_config_rejects_unknown_model_or_frame(overrides, message):
    with pytest.raises(ValueError, match=message):
        _config(**overrides).validate()


def test_config_rejects_pe_without_parameters():
    _config(solvent=PE_WATER_PNA6W1, model="pe").validate()
    with pytest.raises(ValueError, match="has no PE parameters"):
        _config(solvent=TIP3P_SPECIES, model="pe").validate()


def test_config_rejects_pe_options_without_pe():
    _config(solvent=PE_WATER_PNA6W1, model="pe", pe_options={"maxiter": 50}).validate()
    with pytest.raises(ValueError, match="pe_options requires"):
        _config(pe_options={"maxiter": 50}).validate()


@pytest.mark.parametrize(
    "system, machine", [("Darwin", "x86_64"), ("Linux", "aarch64")], ids=["darwin", "aarch64"]
)
def test_config_rejects_non_linux_x86_64_platform(monkeypatch, system, machine):
    monkeypatch.setattr(sqd_mc.platform, "system", lambda: "Linux")
    monkeypatch.setattr(sqd_mc.platform, "machine", lambda: "x86_64")
    _config().validate()
    monkeypatch.setattr(sqd_mc.platform, "system", lambda: system)
    monkeypatch.setattr(sqd_mc.platform, "machine", lambda: machine)
    with pytest.raises(ValueError, match="requires Linux x86_64"):
        _config().validate()


# --- acceptance energy terms and failure semantics ----------------------------------------

# Independent TIP3P values (Jorgensen et al., J. Chem. Phys. 79, 926 (1983)); the
# classical charges and site LJ of PE_WATER_PNA6W1 are TIP3P.
_TIP3P_Q = np.array([-0.834, 0.417, 0.417])
_TIP3P_SIGMA_OO = 3.15061
_TIP3P_EPS_OO = 0.152
_COULOMB_KCAL = 332.0637
_HARTREE_KCAL = 627.5094


def _pe_config(**overrides) -> sqd_mc.SQDSolvationConfig:
    return _config(solvent=PE_WATER_PNA6W1, model="pe", **overrides)


def _fake_e_pol(environment) -> float:
    # Depends on the placed sites, so a cached value from another configuration differs.
    coords, _ = environment.qmmm_charges()
    return -1e-4 * float(np.abs(coords).sum())


class _EmbeddedSpy:
    """Stand in for ``run_sqd_embedded``; fields follow ``EmbeddedSQDResult``."""

    def __init__(self, *, fail_at: int | None = None, error: Exception | None = None, **fields):
        self.calls: list[dict] = []
        self.fail_at, self.error, self.fields = fail_at, error, fields

    def __call__(self, *args, **kwargs):
        self.calls.append(kwargs)
        n = len(self.calls)
        if n == self.fail_at:
            assert self.error is not None
            raise self.error
        result: dict[str, Any] = dict(
            total_energy=-2.0,
            environment_polarization_ha=(
                _fake_e_pol(kwargs["environment"]) if kwargs["model"] == "pe" else None
            ),
            components={"qm": -2.1, "electrostatic": 0.15, "induction": -0.05},
            reference_scf_energy=-1.9,
            full_subspace=True,
            e_solver=-3.0,
            baseline_energy=None,
            e_t0=-3.0,
            active_orbitals_lowdin=np.eye(3, 2),
            history=(SimpleNamespace(energies=(-2.0,)),),
        )
        result.update({k: (v(n) if callable(v) else v) for k, v in self.fields.items()})
        return SimpleNamespace(**result)


def test_pe_quantum_term_subtracts_environment_polarization():
    config = _pe_config()
    spy = _EmbeddedSpy()
    step = sqd_mc.create_sqd_step_callback(config, solver=spy)
    _, states = _states(PE_WATER_PNA6W1)
    moved = states.copy()
    moved[0, :3] += [0.3, -0.2, 0.1]
    e_pols = []
    for s in (states, moved):
        result = step(s, config.molecule.coords_array)
        e_pol = _fake_e_pol(spy.calls[-1]["environment"])
        assert abs(e_pol) >= 1e-6
        assert result.e_qpe == pytest.approx(-2.0 - e_pol, abs=1e-14)
        e_pols.append(e_pol)
    assert abs(e_pols[0] - e_pols[1]) >= 1e-7


@pytest.mark.parametrize("e_pol", [None, np.nan, np.inf, -np.inf], ids=str)
def test_pe_step_rejects_missing_environment_polarization(e_pol):
    spy = _EmbeddedSpy(environment_polarization_ha=e_pol)
    step = sqd_mc.create_sqd_step_callback(_pe_config(), solver=spy)
    _, states = _states(PE_WATER_PNA6W1)
    with pytest.raises(RuntimeError, match="environment-only polarization"):
        step(states, _h3o().coords_array)


@pytest.mark.parametrize("energy", [np.nan, np.inf, -np.inf], ids=str)
@pytest.mark.parametrize(
    "overrides",
    [dict(solvent=PE_WATER_PNA6W1, model="pe"), dict(model="point_charge", frame="relaxed")],
    ids=["pe", "point_charge"],
)
def test_embedded_step_rejects_non_finite_total_energy(overrides, energy):
    """A non-finite solver energy ends the run instead of entering the acceptance energy."""
    config = _config(**overrides)
    step = sqd_mc.create_sqd_step_callback(config, solver=_EmbeddedSpy(total_energy=energy))
    _, states = _states(config.solvent)
    with pytest.raises(RuntimeError, match="non-finite energy"):
        step(states, config.molecule.coords_array)


def test_point_charge_embedded_term_is_total_energy():
    spy = _EmbeddedSpy()
    step = sqd_mc.create_sqd_step_callback(_config(frame="relaxed"), solver=spy)
    _, states = _states(TIP3P_SPECIES)
    assert step(states, _h3o().coords_array).e_qpe == -2.0


def _independent_solvent_solvent(coords: np.ndarray, charges: np.ndarray) -> float:
    sites = coords.reshape(-1, 3, 3)
    q = np.asarray(charges).reshape(-1, 3)
    energy = 0.0
    for i in range(len(sites)):
        for j in range(i + 1, len(sites)):
            r = np.linalg.norm(sites[i][:, None, :] - sites[j][None, :, :], axis=-1)
            energy += _COULOMB_KCAL * float((np.outer(q[i], q[j]) / r).sum())
            sr6 = (_TIP3P_SIGMA_OO / r[0, 0]) ** 6
            energy += 4 * _TIP3P_EPS_OO * (sr6**2 - sr6)
    return energy / _HARTREE_KCAL


def test_solvent_solvent_term_uses_classical_charges():
    config = _pe_config(n_waters=3)
    spy = _EmbeddedSpy()
    _, states = _states(PE_WATER_PNA6W1, n=3)
    result = sqd_mc.create_sqd_step_callback(config, solver=spy)(
        states, config.molecule.coords_array
    )
    environment = spy.calls[-1]["environment"]
    coords, m0 = environment.qmmm_charges()
    assert np.abs(m0[::3] - _TIP3P_Q[0]).max() > 1e-3  # M0 differs from the classical charges
    want = _independent_solvent_solvent(coords, np.tile(_TIP3P_Q, 3))
    # The M0 charges give a different energy, so a mix-up is detectable at 1e-10 Ha.
    assert abs(_independent_solvent_solvent(coords, m0) - want) > 1e-8
    assert abs(result.e_mm_sol_sol - want) <= 1e-10


def test_run_records_parameter_sets():
    result = sqd_mc.run_sqd_solvation(_pe_config(), solver=_EmbeddedSpy())
    sets = result.provenance["parameter_sets"]
    assert PE_WATER_PNA6W1.pe is not None
    assert PE_WATER_PNA6W1.pe.source in sets["quantum"]
    assert PE_WATER_PNA6W1.source in sets["solvent_solvent"]
    assert PE_WATER_PNA6W1.pe.source not in sets["solvent_solvent"]
    assert sets["qm_mm_lj"] == sqd_mc.LJ_MODEL


@pytest.mark.parametrize(
    "species, reference",
    [
        (TIP3P_SPECIES, TIP3P_WATER.reference),
        (SPC_E_SPECIES, SPC_E_WATER.reference),
        (PE_WATER_PNA6W1, PE_WATER_PNA6W1.source),
    ],
    ids=["tip3p", "spce", "pe_water"],
)
def test_species_source_reaches_model_and_parameter_sets(species, reference):
    """The literature source survives species -> model and reaches the run record."""
    assert reference != species.name
    assert species.source == reference
    assert model_from_species(species).reference == reference
    result = sqd_mc.run_sqd_solvation(_config(solvent=species), solver=_Spy())
    assert reference in result.provenance["parameter_sets"]["solvent_solvent"]


def test_run_sqd_route_solvent_solvent_uses_classical_charges():
    """The run_sqd route passes M0 to the solver but uses classical charges between waters."""
    config = _config(solvent=PE_WATER_PNA6W1, n_waters=3)
    assert config.uses_run_sqd
    spy = _Spy()
    _, states = _states(PE_WATER_PNA6W1, n=3)
    result = sqd_mc.create_sqd_step_callback(config, solver=spy)(
        states, config.molecule.coords_array
    )
    coords, m0 = spy.kwargs["mm_coords"], spy.kwargs["mm_charges"]
    assert np.abs(m0[::3] - _TIP3P_Q[0]).max() > 1e-3
    want = _independent_solvent_solvent(coords, np.tile(_TIP3P_Q, 3))
    assert abs(_independent_solvent_solvent(coords, m0) - want) > 1e-8
    assert abs(result.e_mm_sol_sol - want) <= 1e-10


class _RecordingSpy(_Spy):
    def __init__(self) -> None:
        super().__init__()
        self.charges: list[np.ndarray] = []

    def __call__(self, *args, **kwargs):
        self.charges.append(np.asarray(kwargs["mm_charges"]))
        return super().__call__(*args, **kwargs)


def test_spce_run_passes_spce_oxygen_charge():
    spy = _RecordingSpy()
    sqd_mc.run_sqd_solvation(_config(solvent=SPC_E_SPECIES, n_mc_steps=10), solver=spy)
    assert len(spy.charges) == 11
    for charges in spy.charges:
        np.testing.assert_array_equal(charges[::3], [-0.8476, -0.8476])


def _solver_errors() -> list[Exception]:
    from q2m3.interfaces.polarizable_embedding import (
        FrameConvergenceError,
        InducedDipoleConvergenceError,
    )
    from q2m3.sqd.exceptions import PELoopConvergenceError

    return [
        RuntimeError("solver failed"),
        FrameConvergenceError("SCF did not converge"),
        PELoopConvergenceError("PE loop did not converge"),
        InducedDipoleConvergenceError("induced dipoles did not converge"),
        sqd_mc.SubspaceDomainError("partial subspace"),
    ]


@pytest.mark.parametrize("index", range(5), ids=["solver", "scf", "pe_loop", "dipole", "domain"])
def test_solver_errors_terminate_run(index):
    error = _solver_errors()[index]
    spy = _EmbeddedSpy(fail_at=3, error=error)
    with pytest.raises(type(error)) as excinfo:
        sqd_mc.run_sqd_solvation(_pe_config(n_mc_steps=5), solver=spy)
    assert excinfo.value is error
    assert len(spy.calls) == 3


def test_full_subspace_gap_uses_solver_reference_energy():
    """A full-subspace step has no baseline, so its gap is e_solver - e_t0."""
    # Odd calls (initial, step 1) solve the full subspace; the even call is partial.
    spy = _EmbeddedSpy(
        total_energy=lambda n: -2.0 - n,
        full_subspace=lambda n: bool(n % 2),
        e_solver=lambda n: -3.0 - n,
        baseline_energy=lambda n: None if n % 2 else -3.0 - 2 * n,
        e_t0=lambda n: -3.0 - 2 * n if n % 2 else 0.0,
    )
    config = _pe_config(n_mc_steps=2, allow_partial_subspace=True)
    result = sqd_mc.run_sqd_solvation(config, solver=spy)
    assert result.accepted.tolist() == [True, True]
    assert result.gap_warnings == (
        {"step": 0, "previous_gap_ha": 1.0, "gap_ha": 2.0},
        {"step": 1, "previous_gap_ha": 2.0, "gap_ha": 3.0},
    )


def test_partial_embedded_run_reports_gap_warnings():
    # Each call lowers the energy by 1 Ha, so every move is accepted, and moves the gap by 1 Ha.
    spy = _EmbeddedSpy(
        total_energy=lambda n: -2.0 - n,
        full_subspace=False,
        e_solver=lambda n: -3.0 - n,
        baseline_energy=lambda n: -3.0 - 2 * n,
    )
    config = _pe_config(n_mc_steps=2, allow_partial_subspace=True)
    result = sqd_mc.run_sqd_solvation(config, solver=spy)
    assert result.accepted.tolist() == [True, True]
    assert result.gap_warnings == (
        {"step": 0, "previous_gap_ha": 1.0, "gap_ha": 2.0},
        {"step": 1, "previous_gap_ha": 2.0, "gap_ha": 3.0},
    )


# --- PE quantum term against an independent reference ---------------------------------

THIRD_PARTY = Path(__file__).parents[1] / "data" / "third_party"
RESIDUAL_TOL_HA = 1e-8


def _h3o_44() -> MoleculeConfig:
    # Unequal O-H bonds keep degenerate e orbitals off the core/active boundary.
    return MoleculeConfig(
        name="H3O+",
        symbols=["O", "H", "H", "H"],
        coords=[[0.0, 0.0, 0.1], [0.97, 0.0, -0.24], [-0.47, 0.84, -0.27], [-0.49, -0.81, -0.22]],
        charge=1,
        active_electrons=4,
        active_orbitals=4,
        basis="sto-3g",
    )


def _raw_pna6w_water1() -> dict[str, np.ndarray]:
    """Sites 1-3 of the raw pna_6w.pot (Angstrom coordinates, a.u. parameters)."""
    lines = (THIRD_PARTY / "pna_6w.pot").read_text().splitlines()

    def rows(header: str, width: int) -> np.ndarray:
        start = lines.index(header) + 2
        return np.array([[float(x) for x in lines[start + k].split()[1:]] for k in range(3)])[
            :, :width
        ]

    start = lines.index("@COORDINATES") + 3
    return {
        "coords": np.array([[float(x) for x in lines[start + k].split()[1:4]] for k in range(3)]),
        "m0": rows("ORDER 0", 1)[:, 0],
        "m1": rows("ORDER 1", 3),
        "m2": rows("ORDER 2", 6),
        "alpha": rows("ORDER 1 1", 6),
    }


def _fit_rotation(mobile: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Least-squares rotation R with R @ mobile_i ~ target_i (SVD, proper rotation)."""
    p, q = mobile - mobile.mean(axis=0), target - target.mean(axis=0)
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def _rotate_sym6(tensors: np.ndarray, r: np.ndarray) -> np.ndarray:
    full = np.array([[[a, b, c], [b, d, e], [c, e, f]] for a, b, c, d, e, f in tensors])
    rotated = np.einsum("ia,nab,jb->nij", r, full, r)
    return rotated[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]


def _write_reference_potfile(waters: list[np.ndarray], path: Path) -> str:
    """Potfile of LoProp water 1 placed on each (O, H, H) site triple; no q2m3 potential."""
    raw = _raw_pna6w_water1()
    n = 3 * len(waters)
    lines = ["@COORDINATES", str(n), "AA"]
    m0, m1, m2, alpha = [], [], [], []
    for xyz in waters:
        r = _fit_rotation(raw["coords"], xyz)
        lines += [
            f"{s} {x:.12f} {y:.12f} {z:.12f}" for s, (x, y, z) in zip("OHH", xyz, strict=True)
        ]
        m0 += list(raw["m0"][:, None])
        m1 += list(raw["m1"] @ r.T)
        m2 += list(_rotate_sym6(raw["m2"], r))
        alpha += list(_rotate_sym6(raw["alpha"], r))

    def block(values: list[np.ndarray]) -> list[str]:
        return [f"{i + 1} " + " ".join(f"{x:.15e}" for x in v) for i, v in enumerate(values)]

    lines += ["@MULTIPOLES"]
    for order, values in (("0", m0), ("1", m1), ("2", m2)):
        lines += [f"ORDER {order}", str(n), *block(values)]
    lines += ["@POLARIZABILITIES", "ORDER 1 1", str(n), *block(alpha)]
    lines += ["EXCLISTS", f"{n} 3"]
    lines += [
        " ".join(str(3 * (i // 3) + k + 1) for k in (i % 3, (i + 1) % 3, (i + 2) % 3))
        for i in range(n)
    ]
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def _reference_energies(waters: list[np.ndarray], path: Path) -> tuple[float, float]:
    """E(QM+PE) by PySCF PE-CASCI on vacuum RHF orbitals, and the environment-only
    polarization as the total polarization next to a neutral pyridine 200 Angstrom away."""
    from pyscf import gto, mcscf, scf
    from pyscf.solvent import pol_embed

    potfile = _write_reference_potfile(waters, path)
    qm = _h3o_44()
    atoms = list(zip(qm.symbols, qm.coords, strict=True))
    mol = gto.M(atom=atoms, charge=qm.charge, basis=qm.basis, verbose=0)
    vacuum = scf.RHF(mol).run(conv_tol=1e-12)
    mc = pol_embed.pe_for_casci(
        mcscf.CASCI(vacuum, 4, 4), pol_embed.PolEmbed(mol, {"potfile": potfile})
    )
    mc.with_solvent.conv_tol = 1e-12
    mc.with_solvent.max_cycle = 200
    mc.verbose = 0
    e_qm_pe = float(mc.kernel()[0])

    lines = (THIRD_PARTY / "s66_18_water_pyridine.xyz").read_text().splitlines()[2:]
    rows = [line.split() for line in lines if line.strip()][3:]
    shift = 200.0 / np.sqrt(3.0)
    pyridine = gto.M(
        atom=[(r[0], [float(x) + shift for x in r[1:4]]) for r in rows], basis="sto-3g", verbose=0
    )
    mf = pol_embed.pe_for_scf(scf.RHF(pyridine), pol_embed.PolEmbed(pyridine, {"potfile": potfile}))
    mf.conv_tol = 1e-11
    mf.verbose = 0
    mf.kernel()
    assert mf.converged
    e_pol = float(sum(mf.with_solvent.cppe_state.energies["Polarization"].values()))
    return e_qm_pe, e_pol


@pytest.fixture(scope="module")
def pe_run(tmp_path_factory):
    """Accepted configurations of a real PE run: (label, waters, e_qpe, E_ref, E_pol_ref)."""
    pytest.importorskip("cppe")
    from q2m3.sqd import run_sqd_embedded

    def casci(*args, **kwargs):
        # The (4e,4o) set is the full CI space, so CASCI equals SQD without ffsim threads.
        return run_sqd_embedded(*args, **{**kwargs, "solver": "casci"})

    config = sqd_mc.SQDSolvationConfig(
        molecule=_h3o_44(),
        n_waters=2,
        n_mc_steps=4,
        initial_water_distance=3.0,
        random_seed=7,
        solvent=PE_WATER_PNA6W1,
        model="pe",
    )
    with pytest.MonkeyPatch.context() as mp:
        for name in THREAD_VARS:
            mp.setenv(name, "1")
        threads_before = _thread_count()
        result = sqd_mc.run_sqd_solvation(config, solver=casci)
        threads_after = _thread_count()
    # A thread pool left in this process would hang a later forked worker.
    assert threads_after == threads_before, (threads_before, threads_after)
    model = model_from_species(PE_WATER_PNA6W1)
    qm = np.asarray(config.molecule.coords_array, dtype=np.float64)
    initial = molecules_to_state_array(
        initialize_solvent_ring(model, 2, qm.mean(axis=0), 3.0, config.random_seed)
    )
    configs = [("initial", initial, result.initial_step.e_qpe)]
    configs += [
        (f"step{i}", result.mc.trajectory_solvent_states[i], result.mc.step_results[i].e_qpe)
        for i in np.flatnonzero(result.accepted)
    ]
    directory = tmp_path_factory.mktemp("pe_reference")
    rows = []
    for label, states, e_qpe in configs:
        waters = [m.get_atom_coords() for m in state_array_to_molecules(model, states)]
        e_ref, e_pol = _reference_energies(waters, directory / f"{label}.pot")
        rows.append((label, waters, float(e_qpe), e_ref, e_pol))
    return rows


@pytest.mark.sqd
def test_pe_quantum_term_matches_independent_reference(pe_run):
    assert len(pe_run) >= 3
    assert sum(label != "initial" for label, *_ in pe_run) >= 1
    residuals = np.array([e_qpe - (e_ref - e_pol) for _, _, e_qpe, e_ref, e_pol in pe_run])
    assert np.all(np.abs(residuals) <= RESIDUAL_TOL_HA), residuals


@pytest.mark.sqd
def test_reference_environment_polarization_resolves_subtraction(pe_run):
    e_pol = np.array([row[4] for row in pe_run])
    assert np.all(np.abs(e_pol) >= 1e-6), e_pol
    assert np.max(e_pol) - np.min(e_pol) >= 1e-7, e_pol


RSS_LIMIT_MB = 12288.0
REPEAT_TOL_HA = 1e-10


def _two_stage_history(n: int) -> tuple[SimpleNamespace, ...]:
    # Phase 1 has n steps and phase 2 one step, so each call differs and both stages count.
    return (SimpleNamespace(energies=(0.0,) * n), SimpleNamespace(energies=(0.0,)))


def test_run_records_loop_iterations_per_step():
    spy = _EmbeddedSpy(history=_two_stage_history)
    result = sqd_mc.run_sqd_solvation(_pe_config(n_mc_steps=3), solver=spy)
    # Call 1 is the initial configuration; trials are calls 2, 3 and 4.
    assert result.loop_iterations is not None
    assert np.issubdtype(result.loop_iterations.dtype, np.integer)
    np.testing.assert_array_equal(result.loop_iterations, [3, 4, 5])
    assert result.mc.callback_times.shape == (3,)
    assert np.all(result.mc.callback_times > 0.0)


def test_run_sqd_route_has_no_loop_iterations():
    result = sqd_mc.run_sqd_solvation(_config(n_mc_steps=2), solver=_Spy())
    assert result.loop_iterations is None


def _self_peak_mb() -> float:
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _child_above_self_peak(n: int) -> None:
    # At call 3 a waited-for child holds 64 MB more than this process ever did.
    if n != 3:
        return
    import subprocess
    import sys

    size = int((_self_peak_mb() + 64.0) * 2**20)
    code = "import sys; b = b'\\x01' * int(sys.argv[1])"
    subprocess.run([sys.executable, "-c", code, str(size)], check=True, timeout=120)


def test_run_records_process_tree_peak_rss():
    spy = _EmbeddedSpy(child=_child_above_self_peak)
    result = sqd_mc.run_sqd_solvation(_pe_config(n_mc_steps=3), solver=spy)
    peak = result.peak_rss_mb
    assert peak.shape == (3,)
    assert np.all(np.diff(peak) >= 0.0), peak
    # Trial index 1 is call 3, which ran the child; a self-only reading stays flat.
    assert peak[1] - peak[0] >= 32.0, peak
    assert np.all(peak <= RSS_LIMIT_MB), peak


@pytest.mark.sqd
def test_repeated_pe_run_is_reproducible():
    pytest.importorskip("cppe")
    from q2m3.sqd import run_sqd_embedded

    def casci(*args, **kwargs):
        # A full-CI set makes CASCI equal to SQD without starting ffsim threads.
        return run_sqd_embedded(*args, **{**kwargs, "solver": "casci"})

    config = sqd_mc.SQDSolvationConfig(
        molecule=_h3o_44(),
        n_waters=2,
        n_mc_steps=3,
        initial_water_distance=3.0,
        random_seed=7,
        solvent=PE_WATER_PNA6W1,
        model="pe",
    )
    threads_before = _thread_count()
    first, second = (sqd_mc.run_sqd_solvation(config, solver=casci) for _ in range(2))
    threads_after = _thread_count()
    assert threads_after == threads_before, (threads_before, threads_after)
    np.testing.assert_array_equal(first.accepted, second.accepted)
    pairs = [(first.initial_step, second.initial_step)]
    pairs += list(zip(first.mc.step_results, second.mc.step_results, strict=True))
    for a, b in pairs:
        assert abs(a.e_qpe - b.e_qpe) <= REPEAT_TOL_HA
        assert abs(a.e_mm_sol_sol - b.e_mm_sol_sol) <= REPEAT_TOL_HA
    for run in (first, second):
        assert np.all(run.peak_rss_mb <= RSS_LIMIT_MB), run.peak_rss_mb


# --- QM-MM partition guard on Monte Carlo trials ----------------------------------------

# 0.9 A above the QM oxygen; the O-O limit is 1.2 x (0.66 + 0.66) A, about 1.58 A.
CLASH_POSITION = np.array([0.0, 0.0, 1.0])


def _violating_moves(monkeypatch, steps: set[int]) -> None:
    """Move the selected water onto the QM oxygen at the given Monte Carlo steps.

    The real proposal runs first, so the random stream is the same as without the clash.
    """
    from q2m3.solvation import mc_loop

    original = mc_loop._propose_move
    calls = []

    def propose(state, rng, translation_step, rotation_step):
        new_state = original(state, rng, translation_step, rotation_step)
        if len(calls) in steps:
            new_state[:3] = CLASH_POSITION
        calls.append(new_state)
        return new_state

    monkeypatch.setattr(mc_loop, "_propose_move", propose)


@pytest.mark.parametrize(
    "overrides",
    [dict(solvent=PE_WATER_PNA6W1, model="pe"), dict(model="point_charge", frame="relaxed")],
    ids=["pe", "point_charge"],
)
def test_guard_rejected_trial_skips_solver_and_continues(monkeypatch, overrides):
    _violating_moves(monkeypatch, {1})
    # Each solver call lowers the energy by 1 Ha, so every solved trial is accepted.
    spy = _EmbeddedSpy(total_energy=lambda n: -2.0 - n)
    result = sqd_mc.run_sqd_solvation(_config(n_mc_steps=3, **overrides), solver=spy)
    assert len(spy.calls) == 3
    assert result.guard_rejected.dtype == bool
    assert result.guard_rejected.tolist() == [False, True, False]
    assert result.accepted.tolist() == [True, False, True]
    states = result.mc.trajectory_solvent_states
    np.testing.assert_array_equal(states[1], states[0])
    assert result.sqd_results[1] is None
    assert np.isnan(result.active_space_overlap[1])
    assert result.loop_iterations[1] == 0
    assert "rejected" in result.provenance["partition_guard"]


def test_guard_rejection_consumes_random_numbers_like_a_rejected_move(monkeypatch):
    spy = _EmbeddedSpy(total_energy=lambda n: 10.0 if n == 3 else -2.0 - n)
    plain = sqd_mc.run_sqd_solvation(_pe_config(n_mc_steps=3), solver=spy)
    assert plain.accepted.tolist() == [True, False, True]
    _violating_moves(monkeypatch, {1})
    guarded = sqd_mc.run_sqd_solvation(
        _pe_config(n_mc_steps=3), solver=_EmbeddedSpy(total_energy=lambda n: -2.0 - n)
    )
    assert guarded.accepted.tolist() == [True, False, True]
    np.testing.assert_array_equal(
        guarded.mc.trajectory_solvent_states[2], plain.mc.trajectory_solvent_states[2]
    )


def test_initial_configuration_violating_guard_raises():
    spy = _EmbeddedSpy()
    with pytest.raises(ValueError, match="covalent radii"):
        sqd_mc.run_sqd_solvation(_pe_config(initial_water_distance=0.5), solver=spy)
    assert spy.calls == []


@pytest.mark.parametrize("error_type", [RuntimeError, TypeError, MemoryError])
@pytest.mark.parametrize(
    "overrides",
    [dict(solvent=PE_WATER_PNA6W1, model="pe"), dict(model="point_charge", frame="relaxed")],
    ids=["pe", "point_charge"],
)
@pytest.mark.parametrize("stage, solver_calls", [("initial", 0), ("trial", 1)])
def test_guard_non_value_error_propagates(monkeypatch, stage, solver_calls, overrides, error_type):
    """Only a partition ValueError rejects a trial; any other guard error ends the run."""
    import q2m3.sqd.embedded as embedded

    error = error_type("guard internal failure")
    checks = []

    def check(*args):
        checks.append(args)
        if stage == "initial" or len(checks) > 1:
            raise error

    monkeypatch.setattr(embedded, "_check_partition", check)
    spy = _EmbeddedSpy()
    with pytest.raises(error_type) as excinfo:
        sqd_mc.run_sqd_solvation(_config(n_mc_steps=2, **overrides), solver=spy)
    assert excinfo.value is error
    assert len(spy.calls) == solver_calls


def test_solver_value_error_terminates_run():
    error = ValueError("solver rejected the active space")
    spy = _EmbeddedSpy(fail_at=3, error=error)
    with pytest.raises(ValueError) as excinfo:
        sqd_mc.run_sqd_solvation(_pe_config(n_mc_steps=5), solver=spy)
    assert excinfo.value is error
    assert len(spy.calls) == 3


def test_run_sqd_route_has_no_partition_guard(monkeypatch):
    _violating_moves(monkeypatch, {1})
    calls = []

    def solver(*args, **kwargs):
        calls.append(kwargs)
        return _Spy()(*args, **kwargs)

    result = sqd_mc.run_sqd_solvation(_config(n_mc_steps=3), solver=solver)
    assert len(calls) == 4
    assert result.guard_rejected is None


# --- Per-step result size ----------------------------------------------------------------

LONG_CURVE = tuple((i + 1, i + 1) for i in range(1000))


@dataclasses.dataclass(frozen=True)
class _InnerResult:
    seed: int
    baseline_tier: str
    baseline_method: str
    unique_dets_vs_shots: tuple | None


@dataclasses.dataclass(frozen=True)
class _OuterResult:
    total_energy: float
    environment_polarization_ha: float
    reference_scf_energy: float
    full_subspace: bool
    e_solver: float
    baseline_energy: float
    e_t0: float
    baseline_tier: str
    baseline_method: str
    active_orbitals_lowdin: np.ndarray
    history: tuple
    sqd_result: _InnerResult


class _CurveSpy:
    """Return frozen embedded results whose inner result carries ``curve``."""

    def __init__(self, curve):
        self.curve, self.returned = curve, []

    def __call__(self, *args, **kwargs):
        n = len(self.returned) + 1
        angle = 0.01 * n
        lowdin = np.array([[1.0, 0.0], [0.0, np.cos(angle)], [0.0, np.sin(angle)]])
        result = _OuterResult(
            total_energy=-2.0 - n,
            environment_polarization_ha=-1e-3,
            reference_scf_energy=-1.9 - n,
            full_subspace=False,
            e_solver=-3.0 - n,
            baseline_energy=-3.0 - 2 * n,
            e_t0=-3.5 - n,
            baseline_tier=f"tier{n}",
            baseline_method=f"method{n}",
            active_orbitals_lowdin=lowdin,
            history=(SimpleNamespace(energies=(0.0,) * n),),
            sqd_result=_InnerResult(n, f"inner{n}", f"im{n}", self.curve),
        )
        self.returned.append(result)
        return result


def _curve_run(curve):
    spy = _CurveSpy(curve)
    config = _pe_config(n_mc_steps=3, allow_partial_subspace=True)
    return sqd_mc.run_sqd_solvation(config, solver=spy), spy


def test_embedded_run_downsamples_nested_unique_dets_curve():
    result, spy = _curve_run(LONG_CURVE)
    kept = [result.initial_step.sqd_result, *result.sqd_results]
    assert len(kept) == len(spy.returned) == 4
    for got, want in zip(kept, spy.returned, strict=True):
        points = got.sqd_result.unique_dets_vs_shots
        assert len(points) <= sqd_mc._CURVE_POINTS
        assert points[0] == LONG_CURVE[0]
        assert points[-1] == LONG_CURVE[-1]
        for f in dataclasses.fields(want):
            if f.name != "sqd_result":
                assert getattr(got, f.name) is getattr(want, f.name), f.name
        for f in dataclasses.fields(want.sqd_result):
            if f.name != "unique_dets_vs_shots":
                assert getattr(got.sqd_result, f.name) == getattr(want.sqd_result, f.name)


def test_embedded_run_downsampling_keeps_read_outputs():
    (long, _), (short, _) = _curve_run(LONG_CURVE), _curve_run(None)
    assert long.active_space_overlap is not None and short.active_space_overlap is not None
    np.testing.assert_array_equal(long.active_space_overlap, short.active_space_overlap)
    np.testing.assert_array_equal(long.loop_iterations, short.loop_iterations)
    assert len(long.gap_warnings) == 3
    assert long.gap_warnings == short.gap_warnings
    wall = re.compile(r"^- Step wall clock: .*$", re.M)
    report = [wall.sub("", sqd_mc.render_sqd_mc_summary(r)) for r in (long, short)]
    assert "| method4 |" in report[0]
    assert report[0] == report[1]

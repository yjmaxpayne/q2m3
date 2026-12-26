# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""Tests for the vacuum and relaxed reference frames with an active-space choice."""

from __future__ import annotations

import ast
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pyscf import df, fci, gto, lib, mcscf, qmmm, scf

from q2m3.environment import PE_WATER_PNA6W1, MMEnvironment, PEPotential, PlacedMolecule
from q2m3.environment import _kabsch_rotation as kabsch_rotation
from q2m3.interfaces.embedded_frame import (
    ActiveSpaceSpec,
    FrameData,
    IntegralSpec,
    active_integrals,
    build_frame,
)
from q2m3.interfaces.polarizable_embedding import FrameConvergenceError

S66_18 = Path(__file__).parents[1] / "data" / "third_party" / "s66_18_water_pyridine.xyz"
TOL_HA = 1e-8
PI_LABELS = ("N 2py", "C 2py")
PE_OPTIONS = {"iso_pol": True}


def _s66_atoms() -> list[tuple[str, np.ndarray]]:
    rows = [line.split() for line in S66_18.read_text().splitlines()[2:] if line.strip()]
    return [(r[0], np.array([float(x) for x in r[1:4]])) for r in rows]


@pytest.fixture(scope="module")
def pyridine() -> gto.Mole:
    return gto.M(atom=_s66_atoms()[3:], basis="sto-3g", verbose=0)


@pytest.fixture(scope="module")
def pyridine_631gs() -> gto.Mole:
    return gto.M(atom=_s66_atoms()[3:], basis="6-31g*", verbose=0)


@pytest.fixture(scope="module")
def water_env() -> MMEnvironment:
    target = np.array([xyz for _, xyz in _s66_atoms()[:3]])
    rotation = kabsch_rotation(PE_WATER_PNA6W1.local_coords, target)
    return MMEnvironment((PlacedMolecule(PE_WATER_PNA6W1, rotation, target[0]),))


@pytest.fixture
def cppe_available() -> None:
    pytest.importorskip("cppe")


def _occupied_density(frame: FrameData, mol: gto.Mole) -> np.ndarray:
    occ = frame.mo_coeff[:, : mol.nelectron // 2]
    return 2.0 * occ @ occ.T


def _potfile(potential: PEPotential, path: Path) -> Path:
    """Write the PyFraME potfile format independently of the adapter under test."""
    n = len(potential.symbols)

    def block(values: np.ndarray) -> list[str]:
        return [f"{i + 1} " + " ".join(f"{x:.12f}" for x in row) for i, row in enumerate(values)]

    xyz = [
        f"{s} {x:.12f} {y:.12f} {z:.12f}"
        for s, (x, y, z) in zip(potential.symbols, potential.coords, strict=True)
    ]
    excl = [" ".join(str(k + 1) for k in (i, *e)) for i, e in enumerate(potential.exclusions)]
    lines = ["@COORDINATES", str(n), "AA", *xyz, "@MULTIPOLES", "ORDER 0", str(n)]
    lines += block(potential.m0[:, None]) + ["ORDER 1", str(n), *block(potential.m1)]
    lines += ["ORDER 2", str(n), *block(potential.m2), "@POLARIZABILITIES", "ORDER 1 1", str(n)]
    lines += block(potential.polarizability) + ["EXCLISTS", f"{n} {n}", *excl]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_vacuum_frame_matches_pyscf_rhf(pyridine, water_env) -> None:
    """The vacuum frame ignores the environment and uses the vacuum RHF orbitals."""
    ref = scf.RHF(pyridine).set(conv_tol=1e-10).run()
    active = ActiveSpaceSpec.contiguous(6, 6)

    frame = build_frame(pyridine, "vacuum", "point_charge", water_env, active, None)

    assert frame.frame_source == "vacuum_rhf"
    assert abs(frame.scf_energy - ref.e_tot) <= TOL_HA
    assert np.max(np.abs(_occupied_density(frame, pyridine) - ref.make_rdm1())) <= TOL_HA
    assert frame.n_core == 18
    assert frame.active_indices == tuple(range(18, 24))


def test_relaxed_point_charge_frame_matches_pyscf_qmmm_rhf(pyridine, water_env) -> None:
    """The point-charge relaxed frame is the PySCF QM/MM-RHF with the QM-MM charges."""
    coords, charges = water_env.qmmm_charges()
    ref = qmmm.mm_charge(scf.RHF(pyridine), coords, charges, unit="Angstrom")
    ref.conv_tol = 1e-10
    ref.kernel()
    vacuum = scf.RHF(pyridine).set(conv_tol=1e-10).run()
    assert abs(ref.e_tot - vacuum.e_tot) > 1e-4

    frame = build_frame(
        pyridine, "relaxed", "point_charge", water_env, ActiveSpaceSpec.contiguous(6, 6), None
    )

    assert frame.frame_source == "qmmm_rhf"
    assert abs(frame.scf_energy - ref.e_tot) <= TOL_HA
    assert np.max(np.abs(_occupied_density(frame, pyridine) - ref.make_rdm1())) <= TOL_HA


def test_relaxed_pe_frame_matches_pyscf_pe_rhf(
    cppe_available, pyridine, water_env, tmp_path
) -> None:
    """The PE relaxed frame is the PySCF PE-RHF with the caller's cppe options."""
    from pyscf.solvent import pol_embed

    potfile = _potfile(water_env.pe_potential(), tmp_path / "ref.pot")
    ref = pol_embed.pe_for_scf(
        scf.RHF(pyridine), pol_embed.PolEmbed(pyridine, {**PE_OPTIONS, "potfile": str(potfile)})
    )
    ref.conv_tol = 1e-10
    ref.kernel()
    default = pol_embed.pe_for_scf(scf.RHF(pyridine), {"potfile": str(potfile)})
    default.conv_tol = 1e-10
    default.kernel()
    assert abs(ref.e_tot - default.e_tot) > 1e-7

    frame = build_frame(
        pyridine, "relaxed", "pe", water_env, ActiveSpaceSpec.contiguous(6, 6), PE_OPTIONS
    )

    assert frame.frame_source == "pe_rhf"
    assert abs(frame.scf_energy - ref.e_tot) <= TOL_HA
    assert np.max(np.abs(_occupied_density(frame, pyridine) - ref.make_rdm1())) <= TOL_HA


def test_avas_pyridine_pi_space_reconstructs_scf_density(pyridine_631gs) -> None:
    """AVAS on the pi labels gives (6e, 6o); core plus active rebuilds the SCF density."""
    mol = pyridine_631gs
    ref = scf.RHF(mol).set(conv_tol=1e-10).run()
    s = mol.intor("int1e_ovlp")

    frame = build_frame(mol, "vacuum", None, None, ActiveSpaceSpec.avas(PI_LABELS), None)

    assert len(frame.active_indices) == 6
    assert mol.nelectron - 2 * frame.n_core == 6
    c_act = frame.active_coeff
    gamma = c_act.T @ s @ ref.make_rdm1() @ s @ c_act
    density = frame.core_density + c_act @ gamma @ c_act.T
    assert abs(np.trace(density @ s) - mol.nelectron) <= 1e-10
    assert np.max(np.abs(density - ref.make_rdm1())) <= TOL_HA


def test_mo_signs_are_canonical(pyridine) -> None:
    """The largest-magnitude coefficient of every AVAS orbital is positive."""
    from pyscf.mcscf import avas

    mf = scf.RHF(pyridine).set(conv_tol=1e-10).run()
    raw = avas.avas(mf, list(PI_LABELS), verbose=0)[2]
    assert np.any(raw[np.argmax(np.abs(raw), axis=0), np.arange(raw.shape[1])] < 0)

    mo = build_frame(pyridine, "vacuum", None, None, ActiveSpaceSpec.avas(PI_LABELS), None).mo_coeff

    assert np.all(mo[np.argmax(np.abs(mo), axis=0), np.arange(mo.shape[1])] > 0)


def test_relaxed_frame_requires_model(pyridine) -> None:
    with pytest.raises(ValueError, match="model"):
        build_frame(pyridine, "relaxed", None, None, ActiveSpaceSpec.contiguous(6, 6), None)


@pytest.mark.parametrize("model", ["point_charge", "pe"])
def test_relaxed_frame_requires_environment(pyridine, model) -> None:
    with pytest.raises(ValueError, match="environment"):
        build_frame(pyridine, "relaxed", model, None, ActiveSpaceSpec.contiguous(6, 6), None)


@pytest.mark.parametrize(
    "make",
    [
        lambda: ActiveSpaceSpec.contiguous(7, 6),
        lambda: ActiveSpaceSpec.avas(()),
        lambda: ActiveSpaceSpec("other", n_electrons=2, n_orbitals=2),
    ],
)
def test_contiguous_spec_rejects_invalid_space(pyridine, make) -> None:
    with pytest.raises(ValueError):
        build_frame(pyridine, "vacuum", None, None, make(), None)


def test_relaxed_scf_failure_raises_frame_convergence_error(pyridine, water_env, monkeypatch):
    monkeypatch.setattr(scf.hf.RHF, "max_cycle", 1)
    with pytest.raises(FrameConvergenceError):
        build_frame(
            pyridine, "relaxed", "point_charge", water_env, ActiveSpaceSpec.contiguous(6, 6), None
        )


def _fci_energy(h1: np.ndarray, h2: np.ndarray, ecore: float) -> float:
    solver = fci.direct_spin1.FCI()
    solver.conv_tol = 1e-12
    return float(solver.kernel(h1, h2, h1.shape[0], (3, 3), ecore=ecore)[0])


def _casci_energy(mf, mo: np.ndarray) -> float:
    """PySCF CASCI (6e, 6o) on the orbitals ``mo`` with the hcore and energy_nuc of ``mf``."""
    mc = mcscf.CASCI(mf, 6, 6)
    mc.verbose = 0
    mc.fcisolver.conv_tol = 1e-12
    return float(mc.kernel(mo)[0])


def _environment_reference(mol, vacuum, model, water_env, tmp_path):
    """Return the environment mean field, V, delta_nuclear and the relaxed orbitals.

    The mean field carries hcore + V and the nuclear energy plus delta_nuclear,
    so that PySCF CASCI on it is the reference with a fixed environment operator.
    """
    if model is None:
        return vacuum, np.zeros_like(vacuum.get_hcore()), 0.0, vacuum.mo_coeff
    if model == "point_charge":
        coords, charges = water_env.qmmm_charges()
        mf = qmmm.mm_charge(scf.RHF(mol), coords, charges, unit="Angstrom")
        mf.conv_tol = 1e-10
        mf.kernel()
        delta_nuclear = mf.energy_nuc() - mol.energy_nuc()
        assert abs(delta_nuclear) > 1e-3
        return mf, mf.get_hcore() - vacuum.get_hcore(), delta_nuclear, mf.mo_coeff
    from pyscf.solvent import pol_embed

    potfile = _potfile(water_env.pe_potential(), tmp_path / "ref.pot")
    pe = pol_embed.pe_for_scf(
        scf.RHF(mol), pol_embed.PolEmbed(mol, {**PE_OPTIONS, "potfile": str(potfile)})
    )
    pe.conv_tol = 1e-10
    pe.kernel()
    v_pe = pe.with_solvent.kernel(pe.make_rdm1())[1]
    fixed = scf.RHF(mol)
    hcore = vacuum.get_hcore() + v_pe
    fixed.get_hcore = lambda *args: hcore
    return fixed, v_pe, 0.0, pe.mo_coeff


@pytest.mark.parametrize(
    "frame_kind, model",
    [
        ("vacuum", None),
        ("vacuum", "point_charge"),
        ("relaxed", "point_charge"),
        ("vacuum", "pe"),
        ("relaxed", "pe"),
    ],
    ids=["vacuum-none", "vacuum-point_charge", "relaxed-point_charge", "vacuum-pe", "relaxed-pe"],
)
def test_active_integrals_reconstruct_casci_energy(
    pyridine, water_env, tmp_path, frame_kind, model
) -> None:
    """FCI on the active integrals equals PySCF CASCI on independently built orbitals.

    The constants split into the vacuum core energy and the environment part.
    """
    if model == "pe":
        pytest.importorskip("cppe")
    vacuum = scf.RHF(pyridine).set(conv_tol=1e-10).run()
    env_mf, v_ao, delta_nuclear, relaxed_mo = _environment_reference(
        pyridine, vacuum, model, water_env, tmp_path
    )
    reference_mo = relaxed_mo if frame_kind == "relaxed" else vacuum.mo_coeff
    expected = _casci_energy(env_mf, reference_mo)
    if model is not None:
        assert np.max(np.abs(v_ao)) > 1e-3
    if frame_kind == "relaxed":
        assert abs(_casci_energy(env_mf, vacuum.mo_coeff) - expected) > 1e-6

    frame = build_frame(
        pyridine,
        frame_kind,
        model,
        water_env,
        ActiveSpaceSpec.contiguous(6, 6),
        PE_OPTIONS if model == "pe" else None,
    )
    h1, h2, vacuum_core, delta_core = active_integrals(pyridine, frame, v_ao, delta_nuclear)

    assert h2.shape == (6, 6, 6, 6)
    assert abs(_fci_energy(h1, h2, vacuum_core + delta_core) - expected) <= TOL_HA
    d_core = frame.core_density
    assert abs(vacuum_core - vacuum.energy_tot(dm=d_core)) <= TOL_HA
    assert abs(vacuum_core + delta_core - env_mf.energy_tot(dm=d_core)) <= TOL_HA


def test_h2_index_order_without_accidental_symmetry(pyridine) -> None:
    """h2 is chemist order (pq|rs); the physicist order gives a different energy.

    A random rotation of the active orbitals removes the point-group zeros of h2.
    """
    vacuum = scf.RHF(pyridine).set(conv_tol=1e-10).run()
    frame = build_frame(pyridine, "vacuum", None, None, ActiveSpaceSpec.contiguous(6, 6), None)
    active = list(frame.active_indices)
    rotation = np.linalg.qr(np.random.default_rng(7).normal(size=(6, 6)))[0]
    mo = frame.mo_coeff.copy()
    mo[:, active] = mo[:, active] @ rotation
    rotated = FrameData(mo, frame.active_indices, frame.n_core, frame.frame_source, 0.0)
    c = mo[:, active]
    expected = np.einsum("mnls,mp,nq,lr,st->pqrt", pyridine.intor("int2e"), c, c, c, c)
    assert np.min(np.abs(expected)) > 1e-6
    zero = np.zeros((pyridine.nao, pyridine.nao))

    h1, h2, vacuum_core, delta_core = active_integrals(pyridine, rotated, zero, 0.0)

    ecore = vacuum_core + delta_core
    right = _fci_energy(h1, expected, ecore)
    assert abs(right - _fci_energy(h1, expected.transpose(0, 2, 1, 3), ecore)) > 1e-3
    assert np.max(np.abs(h2 - expected)) <= 1e-10
    assert abs(_fci_energy(h1, h2, ecore) - _casci_energy(vacuum, mo)) <= TOL_HA


@pytest.fixture(scope="module")
def vacuum_frame(pyridine) -> FrameData:
    return build_frame(pyridine, "vacuum", None, None, ActiveSpaceSpec.contiguous(6, 6), None)


@pytest.mark.parametrize(
    "v_shape_offset, v_fill, delta_nuclear",
    [(1, 0.0, 0.0), (0, np.nan, 0.0), (0, 0.0, np.inf)],
    ids=["wrong-shape", "nan-potential", "inf-delta-nuclear"],
)
def test_active_integrals_rejects_invalid_input(
    pyridine, vacuum_frame, v_shape_offset, v_fill, delta_nuclear
) -> None:
    n = pyridine.nao - v_shape_offset
    with pytest.raises(ValueError):
        active_integrals(pyridine, vacuum_frame, np.full((n, n), v_fill), delta_nuclear)


def _recomputed_integrals(mol, frame_data, v_ao, delta_nuclear):
    """Reference copy of ``active_integrals`` that rebuilds every term on each call."""
    from pyscf import ao2mo, scf

    n_ao = frame_data.mo_coeff.shape[0]
    v = np.asarray(v_ao, dtype=float)
    if mol.nao != n_ao or v.shape != (n_ao, n_ao):
        raise ValueError(f"v_ao must have shape ({n_ao}, {n_ao}), got {v.shape}")
    if not (np.all(np.isfinite(v)) and np.isfinite(delta_nuclear)):
        raise ValueError("v_ao and delta_nuclear must be finite")

    c_act = frame_data.active_coeff
    n_act = c_act.shape[1]
    d_core = frame_data.core_density
    h_vacuum = scf.hf.get_hcore(mol)
    j_core, k_core = scf.hf.get_jk(mol, d_core)
    g_core = j_core - 0.5 * k_core

    h1 = c_act.T @ (h_vacuum + g_core + v) @ c_act
    h2 = ao2mo.full(mol, c_act, compact=False).reshape(n_act, n_act, n_act, n_act)
    vacuum_core = mol.energy_nuc() + np.einsum("ij,ji->", d_core, h_vacuum + 0.5 * g_core)
    delta_core = np.einsum("ij,ji->", v, d_core) + float(delta_nuclear)
    return h1, h2, float(vacuum_core), float(delta_core)


@pytest.mark.parametrize("stored", [True, False], ids=["stored", "not-stored"])
@pytest.mark.parametrize(
    "frame_kind, model", [("vacuum", None), ("relaxed", "point_charge"), ("relaxed", "pe")]
)
def test_active_integrals_equal_previous_version(
    pyridine, water_env, frame_kind, model, stored
) -> None:
    """Stored vacuum integrals give the same bits as a rebuild, for changing V.

    Threaded J/K sums have no fixed order, so the comparison uses one thread.
    """
    if model == "pe":
        pytest.importorskip("cppe")
    rng = np.random.default_rng(5)
    with lib.with_omp_threads(1):
        frame = build_frame(
            pyridine, frame_kind, model, water_env, ActiveSpaceSpec.contiguous(6, 6), None
        )
        if not stored:
            frame = replace(frame, vacuum=None)
        assert (frame.vacuum is not None) is stored
        for delta_nuclear in (0.3, -0.7):
            v = 0.1 * rng.normal(size=(pyridine.nao, pyridine.nao))
            actual = active_integrals(pyridine, frame, v, delta_nuclear)
            expected = _recomputed_integrals(pyridine, frame, v, delta_nuclear)
            for name, a, e in zip(
                ("h1", "h2", "vacuum_core", "delta_core"), actual, expected, strict=True
            ):
                assert np.shape(a) == np.shape(e), name
                assert np.asarray(a).tobytes() == np.asarray(e).tobytes(), name


def test_frame_rejects_vacuum_of_other_orbitals(pyridine, water_env, vacuum_frame) -> None:
    """The vacuum integrals must come from the orbitals and active space of the frame."""
    relaxed = build_frame(
        pyridine, "relaxed", "point_charge", water_env, ActiveSpaceSpec.contiguous(6, 6), None
    )
    assert np.max(np.abs(relaxed.mo_coeff - vacuum_frame.mo_coeff)) > 1e-4
    changes = [
        ("mo_coeff", {"mo_coeff": vacuum_frame.mo_coeff.copy()}),
        ("active_indices", {"active_indices": vacuum_frame.active_indices[::-1]}),
        ("n_core", {"n_core": vacuum_frame.n_core - 1}),
        ("mo_coeff", {"vacuum": relaxed.vacuum}),
    ]
    for field, change in changes:
        with pytest.raises(ValueError, match=f"vacuum integrals.*{field}"):
            replace(vacuum_frame, **change)

    assert replace(vacuum_frame, scf_energy=0.0).vacuum is vacuum_frame.vacuum


def test_active_integrals_rejects_other_molecule(pyridine, vacuum_frame) -> None:
    """An equal copy of the molecule is rejected: the check compares objects."""
    zero = np.zeros((pyridine.nao, pyridine.nao))
    other = pyridine.copy()
    assert other.nao == pyridine.nao
    with pytest.raises(ValueError, match="molecule"):
        active_integrals(other, vacuum_frame, zero, 0.0)


@pytest.mark.parametrize(
    "active",
    [ActiveSpaceSpec.contiguous(6, 6), ActiveSpaceSpec.avas(PI_LABELS)],
    ids=["contiguous", "avas"],
)
def test_shared_frame_arrays_are_read_only(pyridine, active) -> None:
    """Every step of a loop shares these arrays, so a write must fail."""
    frame = build_frame(pyridine, "vacuum", None, None, active, None)
    zero = np.zeros((pyridine.nao, pyridine.nao))
    h2 = active_integrals(pyridine, frame, zero, 0.0)[1]
    for array in (frame.mo_coeff, frame.vacuum.mo_coeff, frame.vacuum.f_core, frame.vacuum.h2, h2):
        with pytest.raises(ValueError, match="read-only"):
            array[(0,) * array.ndim] = 1.0


@pytest.mark.parametrize(
    "make, message",
    [
        (lambda: IntegralSpec("cholesky"), "unknown integral method"),
        (lambda: IntegralSpec("exact", "weigend"), "exact integrals"),
        (lambda: IntegralSpec("density_fitting"), "auxiliary basis"),
        (lambda: IntegralSpec.density_fitting(" "), "auxiliary basis"),
    ],
    ids=["unknown-method", "exact-with-auxbasis", "no-auxbasis", "blank-auxbasis"],
)
def test_integral_spec_rejects_invalid_values(make, message) -> None:
    assert IntegralSpec.exact().auxbasis is None
    assert IntegralSpec.density_fitting().auxbasis == "def2-universal-jkfit"
    with pytest.raises(ValueError, match=message):
        make()


@pytest.mark.parametrize(
    ("n_core", "frame_kind", "model"),
    [(18, "vacuum", None), (0, "vacuum", None), (18, "relaxed", "point_charge")],
    ids=["core", "no-core", "relaxed"],
)
def test_fitted_core_density_is_tagged(
    pyridine, water_env, monkeypatch, n_core, frame_kind, model
) -> None:
    """The fitted exchange is fast only for a density with ``mo_coeff`` and ``mo_occ``.

    The energy does not depend on the tags, so the test reads them. The SCF of
    PySCF also calls ``get_jk``. Only the calls from q2m3 code count.
    """
    mol, active = pyridine, ActiveSpaceSpec.contiguous(6, 6)
    if n_core == 0:
        mol = gto.M(atom=_s66_atoms()[:3], basis="sto-3g", verbose=0)
        active = ActiveSpaceSpec.contiguous(10, 7)
    densities = []
    get_jk = df.DF.get_jk

    def recording_get_jk(self, dm, *args, **kwargs):
        if sys._getframe(1).f_globals["__name__"].startswith("q2m3."):
            densities.append(dm)
        return get_jk(self, dm, *args, **kwargs)

    monkeypatch.setattr(df.DF, "get_jk", recording_get_jk)
    environment = None if model is None else water_env
    fitted = IntegralSpec.density_fitting()
    frame = build_frame(mol, frame_kind, model, environment, active, None, fitted)

    assert frame.n_core == n_core
    assert len(densities) == 1
    (density,) = densities
    assert np.array_equal(density.mo_coeff, frame.mo_coeff)
    assert density.mo_occ.tolist() == [2.0] * n_core + [0.0] * (mol.nao - n_core)
    assert np.array_equal(np.asarray(density), frame.core_density)
    if n_core == 0:
        assert np.max(np.abs(frame.vacuum.f_core - scf.hf.get_hcore(mol))) <= 1e-12
        assert abs(frame.vacuum.core_energy - mol.energy_nuc()) <= 1e-12


def test_fitted_frame_needs_vacuum_integrals(pyridine) -> None:
    """The fitted tensor is gone after ``build_frame``: a rebuild would be exact."""
    fitted = build_frame(
        pyridine,
        "vacuum",
        None,
        None,
        ActiveSpaceSpec.contiguous(6, 6),
        None,
        IntegralSpec.density_fitting(),
    )
    zero = np.zeros((pyridine.nao, pyridine.nao))
    active_integrals(pyridine, fitted, zero, 0.0)
    with pytest.raises(ValueError, match="fitted frame.*vacuum integrals"):
        active_integrals(pyridine, replace(fitted, vacuum=None), zero, 0.0)


def test_frame_data_rejects_vacuum_of_other_integrals(vacuum_frame) -> None:
    """The integral method and the auxiliary basis both identify the vacuum integrals."""
    fitted, other = IntegralSpec.density_fitting(), IntegralSpec.density_fitting("weigend")
    assert vacuum_frame.integrals == IntegralSpec.exact()
    with pytest.raises(ValueError, match="vacuum integrals.*integrals="):
        replace(vacuum_frame, integrals=fitted)

    vacuum = replace(vacuum_frame.vacuum, integrals=fitted)
    assert replace(vacuum_frame, integrals=fitted, vacuum=vacuum).vacuum is vacuum
    with pytest.raises(ValueError, match="vacuum integrals.*integrals="):
        replace(vacuum_frame, integrals=other, vacuum=vacuum)


@pytest.mark.parametrize(
    "frame_kind, model", [("vacuum", None), ("relaxed", "point_charge"), ("relaxed", "pe")]
)
def test_invalid_auxbasis_stops_before_scf(water_env, monkeypatch, frame_kind, model) -> None:
    """An unknown name and a missing element (Li) both stop the run before the SCF."""
    if model == "pe":
        pytest.importorskip("cppe")
    mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", verbose=0)
    runs = []
    kernel = scf.hf.kernel
    monkeypatch.setattr(scf.hf, "kernel", lambda *a, **k: runs.append(1) or kernel(*a, **k))

    def build(auxbasis):
        spec = IntegralSpec.density_fitting(auxbasis)
        active = ActiveSpaceSpec.contiguous(2, 2)
        return build_frame(mol, frame_kind, model, water_env, active, None, spec)

    # PySCF raises FileNotFoundError for the second name.
    for auxbasis in ("not-a-basis", "6-31g(zz)", "cc-pvdz-jkfit"):
        with pytest.raises(ValueError, match="auxiliary basis") as info:
            build(auxbasis)
        assert auxbasis in str(info.value)
        assert info.value.__cause__ is not None
    assert runs == []
    build("def2-universal-jkfit")
    assert runs == [1]


INTERFACES = Path(__file__).parents[2] / "src" / "q2m3" / "interfaces"


def _call_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    return func.attr if isinstance(func, ast.Attribute) else None


def _sqd_imports(source: str, package: str = "q2m3.interfaces") -> list[str]:
    """Return the module names under ``q2m3.sqd`` that the source imports."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            parts = package.split(".")
            base = parts[: len(parts) - node.level + 1] if node.level else []
            module = ".".join([*base, *([node.module] if node.module else [])])
            names = [module, *(f"{module}.{alias.name}" for alias in node.names)]
        elif (
            isinstance(node, ast.Call)
            and _call_name(node.func) in ("import_module", "__import__")
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            names = [node.args[0].value]
        else:
            continue
        found += [name for name in names if name == "q2m3.sqd" or name.startswith("q2m3.sqd.")]
    return found


@pytest.mark.parametrize(
    "source, imports_sqd",
    [
        ("import q2m3.sqd", True),
        ("import q2m3.sqd.config", True),
        ("import q2m3.sqd as s", True),
        ("from q2m3 import sqd", True),
        ("from q2m3 import sqd as s", True),
        ("from q2m3.sqd.config import SQDConfig", True),
        ("from .. import sqd", True),
        ("from ..sqd import run_sqd", True),
        ("importlib.import_module('q2m3.sqd')", True),
        ("__import__('q2m3.sqd.result')", True),
        ("def f():\n    from q2m3.sqd import run_sqd", True),
        ("import q2m3.sqdx", False),
        ("from q2m3 import solvation", False),
        ("from .fixed_mo_embedding import resolve_active_space", False),
        ("from . import sqd_helpers", False),
        ("importlib.import_module('q2m3.solvation')", False),
    ],
)
def test_sqd_import_detector_covers_import_forms(source, imports_sqd) -> None:
    assert bool(_sqd_imports(source)) is imports_sqd


def test_interfaces_do_not_import_sqd() -> None:
    """No module of q2m3.interfaces imports q2m3.sqd, statically or dynamically."""
    scanned = {path.name: _sqd_imports(path.read_text()) for path in INTERFACES.rglob("*.py")}

    assert "embedded_frame.py" in scanned
    assert {name: found for name, found in scanned.items() if found} == {}

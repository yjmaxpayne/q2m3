# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""Tests for the cppe polarizable-embedding adapter."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from q2m3.environment import PE_WATER_PNA6W1, MMEnvironment, PEPotential, PlacedMolecule

pytest.importorskip("cppe")

from pyscf import df, gto, lib, qmmm, scf  # noqa: E402
from pyscf.solvent import pol_embed  # noqa: E402

from q2m3.interfaces import polarizable_embedding as pe  # noqa: E402

RAW_POTFILE = Path(__file__).parents[1] / "data" / "third_party" / "pna_6w.pot"
SRC_ROOT = Path(pe.__file__).parents[1]
TOL_HA = 1e-8
BLOCKS = {"ORDER 0": "m0", "ORDER 1": "m1", "ORDER 2": "m2", "ORDER 1 1": "pol", "EXCLISTS": "excl"}


def _read_raw_potential(path: Path) -> PEPotential:
    """Parse the PyFraME potfile into a PEPotential without unit conversion."""
    rows = [line.split() for line in path.read_text().splitlines()]
    blocks: dict[str, list[list[str]]] = {}
    for i, row in enumerate(rows):
        if row and row[0] == "@COORDINATES":
            assert rows[i + 2] == ["AA"]
            blocks["xyz"] = rows[i + 3 : i + 3 + int(rows[i + 1][0])]
        name = BLOCKS.get(" ".join(row))
        if name is not None:
            blocks[name] = rows[i + 2 : i + 2 + int(rows[i + 1][0])]
    xyz = blocks["xyz"]
    values = {k: np.array([[float(x) for x in r[1:]] for r in blocks[k]]) for k in blocks}
    exclusions = tuple(tuple(int(j) - 1 for j in r[1:]) for r in blocks["excl"])
    return PEPotential(
        coords=np.array([[float(x) for x in r[1:4]] for r in xyz]),
        symbols=tuple(r[0] for r in xyz),
        molecule_index=np.array([min(i, *e) for i, e in enumerate(exclusions)]),
        m0=values["m0"][:, 0],
        m1=values["m1"],
        m2=values["m2"],
        polarizability=values["pol"],
        exclusions=exclusions,
    )


@pytest.fixture(scope="module")
def potential() -> PEPotential:
    return _read_raw_potential(RAW_POTFILE)


@pytest.fixture(scope="module")
def mol() -> gto.Mole:
    # QM water placed 3.86 Angstrom from the nearest site of pna_6w.pot.
    o = np.array([8.051, 1.156, -0.935])
    atoms = [["O", o], ["H", o + [0.9572, 0.0, 0.0]], ["H", o + [-0.24, 0.927, 0.0]]]
    return gto.M(atom=atoms, basis="sto-3g", verbose=0)


@pytest.fixture(scope="module")
def reference(mol: gto.Mole) -> scf.hf.RHF:
    mf = pol_embed.pe_for_scf(scf.RHF(mol), {"potfile": str(RAW_POTFILE)})
    mf.conv_tol = 1e-10
    mf.kernel()
    assert mf.converged
    return mf


def test_pe_rhf_matches_pyscf_with_raw_potfile(mol, potential, reference) -> None:
    """The adapter potfile must reproduce the raw PyFraME file in PySCF."""
    mf = pe.pe_rhf(mol, potential, None)

    assert mf.converged
    assert abs(mf.e_tot - reference.e_tot) <= TOL_HA


def test_pe_energy_operator_matches_pyscf_and_cppe_split(mol, potential, reference) -> None:
    """E_PE, V_PE and the cppe term split must match the raw-potfile reference."""
    dm = reference.make_rdm1()
    ref_embed = pol_embed.PolEmbed(mol, {"potfile": str(RAW_POTFILE)})
    e_ref, v_ref = ref_embed.kernel(dm)
    energies = ref_embed.cppe_state.energies

    e_pe, v_pe, components = pe.pe_energy_operator(mol, potential, dm, None)

    assert abs(e_pe - e_ref) <= TOL_HA
    assert np.max(np.abs(v_pe - v_ref)) <= TOL_HA
    assert abs(components["electrostatic"] - sum(energies["Electrostatic"].values())) <= TOL_HA
    assert abs(components["induction"] - sum(energies["Polarization"].values())) <= TOL_HA
    nuclear = energies["Electrostatic"]["Nuclear"] + energies["Polarization"]["Nuclear"]
    assert abs(components["nuclear"] - nuclear) <= TOL_HA
    assert abs(components["electrostatic"] + components["induction"] - e_pe) <= 1e-12


def test_written_potfile_has_angstrom_header_and_orders_0_1_2(potential, tmp_path) -> None:
    """Orders 1 and 2 are written even when zero; values are not converted."""
    zeroed = PEPotential(
        coords=potential.coords,
        symbols=potential.symbols,
        molecule_index=potential.molecule_index,
        m0=potential.m0,
        m1=np.zeros_like(potential.m1),
        m2=np.zeros_like(potential.m2),
        polarizability=potential.polarizability,
        exclusions=potential.exclusions,
    )
    path = tmp_path / "zeroed.pot"
    pe._write_potfile(zeroed, path)
    lines = path.read_text().splitlines()

    assert lines[lines.index("@COORDINATES") + 2] == "AA"
    for order in ("ORDER 0", "ORDER 1", "ORDER 2", "ORDER 1 1"):
        assert order in lines
    first_site = lines[lines.index("@COORDINATES") + 3].split()
    np.testing.assert_allclose([float(x) for x in first_site[1:4]], potential.coords[0])
    first_pol = lines[lines.index("ORDER 1 1") + 2].split()
    np.testing.assert_allclose([float(x) for x in first_pol[1:]], potential.polarizability[0])


def test_pe_options_passed_through_without_mutation(mol, potential) -> None:
    """cppe receives the caller options unchanged and damping stays off by default."""
    options = {"eef": False, "maxiter": 77, "induced_thresh": 1e-9}
    snapshot = dict(options)

    mf = pe.pe_rhf(mol, potential, options)
    default = pe.pe_rhf(mol, potential, None)

    assert options == snapshot
    received = mf.with_solvent.cppe_state.options
    assert received["maxiter"] == 77
    assert received["induced_thresh"] == pytest.approx(1e-9)
    assert default.with_solvent.cppe_state.options["damp_induced"] is False
    assert default.with_solvent.cppe_state.options["damp_multipole"] is False


def test_pe_rhf_with_density_fitting_matches_pyscf(mol, potential, reference) -> None:
    """With an auxiliary basis, the SCF is the PySCF DF-PE-RHF on the raw potfile."""
    fitted = scf.RHF(mol).density_fit(auxbasis="def2-universal-jkfit")
    expected = pol_embed.pe_for_scf(fitted, {"potfile": str(RAW_POTFILE)})
    expected.conv_tol = 1e-10
    expected.kernel()
    assert abs(expected.e_tot - reference.e_tot) > 1e-6

    mf = pe.pe_rhf(mol, potential, None, auxbasis="def2-universal-jkfit")

    assert mf.converged
    assert abs(mf.e_tot - expected.e_tot) <= TOL_HA


def test_pe_rhf_raises_frame_convergence_error(mol, potential, monkeypatch) -> None:
    """An unconverged PE-RHF must not be returned as a frame."""
    monkeypatch.setattr(scf.hf.SCF, "max_cycle", 1)

    with pytest.raises(pe.FrameConvergenceError):
        pe.pe_rhf(mol, potential, None)
    assert issubclass(pe.FrameConvergenceError, RuntimeError)


def _backend_imports(tree: ast.AST) -> list[ast.stmt]:
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            names = [base] + [f"{base}.{a.name}" for a in node.names]
        else:
            continue
        if any(n == "cppe" or n.startswith(("cppe.", "pyscf.solvent.pol_embed")) for n in names):
            found.append(node)
    return found


def test_cppe_imported_only_inside_adapter_functions() -> None:
    """cppe and pol_embed are imported only in function bodies of the adapter."""
    adapter = Path(pe.__file__).resolve()
    violations = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text())
        in_function = {
            id(n)
            for f in ast.walk(tree)
            if isinstance(f, ast.FunctionDef | ast.AsyncFunctionDef)
            for n in ast.walk(f)
        }
        for node in _backend_imports(tree):
            if path.resolve() != adapter or id(node) not in in_function:
                violations.append(f"{path.relative_to(SRC_ROOT)}:{node.lineno}")

    assert violations == []


def _waters(*placements: tuple[np.ndarray, list[float]]) -> PEPotential:
    return MMEnvironment(
        [PlacedMolecule(PE_WATER_PNA6W1, rot, np.array(origin)) for rot, origin in placements]
    ).pe_potential()


def _without_exclusions(potential: PEPotential) -> PEPotential:
    """Return a copy whose exclusion lists are empty; this bypasses the constructor check."""
    broken = replace(potential)
    object.__setattr__(broken, "exclusions", tuple(() for _ in potential.exclusions))
    return broken


def _fmt(values: np.ndarray) -> str:
    return " ".join(f"{float(x):.15e}" for x in values)


def _independent_env_only(potential: PEPotential, tmp_path: Path) -> float:
    """Env-only polarization of a test-written potfile (Bohr, hand-written exclusions)."""
    n = len(potential.symbols)
    xyz = potential.coords / lib.param.BOHR
    lines = ["@COORDINATES", str(n), "AU"]
    lines += [
        f"{s} {x:.14f} {y:.14f} {z:.14f}"
        for s, (x, y, z) in zip(potential.symbols, xyz, strict=True)
    ]
    lines += ["@MULTIPOLES"]
    for tag, values in (("0", potential.m0[:, None]), ("1", potential.m1), ("2", potential.m2)):
        lines += [f"ORDER {tag}", str(n)] + [f"{i + 1} {_fmt(v)}" for i, v in enumerate(values)]
    lines += ["@POLARIZABILITIES", "ORDER 1 1", str(n)]
    lines += [f"{i + 1} {_fmt(v)}" for i, v in enumerate(potential.polarizability)]
    lines += ["EXCLISTS", f"{n} 3"]
    lines += [
        " ".join(str(3 * (i // 3) + k + 1) for k in ((i % 3), (i + 1) % 3, (i + 2) % 3))
        for i in range(n)
    ]
    path = tmp_path / "independent.pot"
    path.write_text("\n".join(lines) + "\n")
    ghost = gto.M(atom=[["ghost-H", (60.0, 60.0, 60.0)]], basis="sto-3g", verbose=0)
    embed = pol_embed.PolEmbed(ghost, {"potfile": str(path)})
    embed.kernel(np.zeros((ghost.nao, ghost.nao)))
    return float(sum(embed.cppe_state.energies["Polarization"].values()))


def test_environment_polarization_single_water_checks_exclusions() -> None:
    """One molecule returns 0.0 only after its exclusion set is checked."""
    single = replace(_waters((np.eye(3), [0.0, 0.0, 0.0])), molecule_index=np.full(3, 7))

    assert pe.environment_polarization(single, None) == 0.0
    with pytest.raises(ValueError, match="exclusion"):
        pe.environment_polarization(_without_exclusions(single), None)


def test_environment_polarization_far_waters_is_zero() -> None:
    """Two waters 100 Angstrom apart do not polarize each other; missing exclusions are rejected."""
    far = _waters((np.eye(3), [0.0, 0.0, 0.0]), (np.eye(3), [100.0, 0.0, 0.0]))

    assert abs(pe.environment_polarization(far, None)) <= TOL_HA
    with pytest.raises(ValueError, match="exclusion"):
        pe.environment_polarization(_without_exclusions(far), None)


def test_environment_polarization_close_waters_matches_independent_potfile(tmp_path) -> None:
    """Waters 3.0 Angstrom apart match a hand-written potfile, so no pair is wrongly excluded."""
    close = _waters((np.eye(3), [0.0, 0.0, 0.0]), (np.eye(3), [3.0, 0.0, 0.0]))
    expected = _independent_env_only(close, tmp_path)

    assert expected < -1e-6
    assert abs(pe.environment_polarization(close, None) - expected) <= TOL_HA


def test_pe_energy_operator_solves_single_water_with_exact_cppe_guess(mol, reference) -> None:
    """A single water whose cppe start guess is exact must give mu = alpha F, not an error.

    With alpha = 2 I, alpha^-1 (alpha F) equals F bit for bit, so the cppe 0.3.4 start
    residual is exactly zero for every field. cppe then divides 0 by 0 and fails. One
    molecule has no induced-field coupling, so mu = alpha F solves the equations exactly.
    """
    water = _waters((np.eye(3), [0.0, 0.0, 0.0]))
    polarizable = replace(water, polarizability=np.tile([2.0, 0, 0, 2.0, 0, 2.0], (3, 1)))
    static = replace(water, polarizability=np.zeros_like(water.polarizability))
    dm = reference.make_rdm1()

    e_pe, v_pe, parts = pe.pe_energy_operator(mol, polarizable, dm, None)

    e_static, v_static, _ = pe.pe_energy_operator(mol, static, dm, None)
    state = pe._pol_embed(mol, polarizable, None).cppe_state
    fake = gto.fakemol_for_charges(state.positions_polarizable)
    j3c = df.incore.aux_e2(mol, fake, intor="int3c2e_ip1")
    elec = np.einsum("aijg,ij->ga", j3c, dm) + np.einsum("aijg,ji->ga", j3c, dm)
    field = elec + (state.nuclear_fields + state.multipole_fields).reshape(-1, 3)
    mu = 2.0 * field
    v_ind = -np.einsum("aijg,ga->ij", j3c, mu)
    assert abs(e_pe - (e_static - 0.5 * np.sum(mu * field))) <= 1e-12
    assert np.max(np.abs(v_pe - (v_static + v_ind + v_ind.T))) <= 1e-12
    assert abs(parts["induction"] + 0.5 * np.sum(mu * field)) <= 1e-12


def test_decoupled_moments_use_full_anisotropic_tensor(mol) -> None:
    """The direct solve must rebuild the full symmetric alpha from the 6 stored values.

    An anisotropic alpha with off-diagonal parts catches a rebuild that drops the lower
    triangle. alpha = 2 I cannot, because its off-diagonal parts are zero.
    """
    water = _waters((np.eye(3), [0.0, 0.0, 0.0]))
    six = [2.0, 0.3, -0.2, 1.5, 0.1, 1.0]
    polarizable = replace(water, polarizability=np.tile(six, (len(water.polarizability), 1)))
    state = pe._pol_embed(mol, polarizable, None).cppe_state
    proxy = pe._DecoupledInducedDipoles(state)
    field = np.random.default_rng(7).normal(size=(len(state.positions_polarizable), 3))
    alpha = np.array([[2.0, 0.3, -0.2], [0.3, 1.5, 0.1], [-0.2, 0.1, 1.0]])

    proxy.update_induced_moments(field.ravel(), True)

    mu = field @ alpha
    assert np.max(np.abs(proxy.get_induced_moments().reshape(-1, 3) - mu)) <= 1e-14
    assert abs(state.energies["Polarization"]["Electronic"] + 0.5 * np.sum(mu * field)) <= 1e-14


def test_global_rotation_leaves_pe_energies_unchanged() -> None:
    """Rotating QM and MM together leaves PE-RHF and env-only energies unchanged."""
    qm = np.array([[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.24, 0.927, 0.0]])
    origins = np.array([[3.2, 0.3, 0.0], [0.2, -3.3, 0.6], [-0.5, 0.8, 3.4]])
    rotations = Rotation.random(3, random_state=0).as_matrix()
    turn = Rotation.random(random_state=11).as_matrix()
    energies = []
    for g in (np.eye(3), turn):
        potential = _waters(*((g @ r, g @ o) for r, o in zip(rotations, origins, strict=True)))
        mol = gto.M(
            atom=[(s, g @ x) for s, x in zip("OHH", qm, strict=True)], basis="sto-3g", verbose=0
        )
        energies.append(
            (pe.pe_rhf(mol, potential, None).e_tot, pe.environment_polarization(potential, None))
        )

    (e_rhf, e_env), (e_rhf_rot, e_env_rot) = energies
    assert e_env < -1e-6
    assert abs(e_rhf_rot - e_rhf) <= TOL_HA
    assert abs(e_env_rot - e_env) <= TOL_HA


@pytest.fixture(scope="module")
def charges_only(potential: PEPotential) -> PEPotential:
    """The raw potential with M0 only: no dipoles, quadrupoles or polarizabilities."""
    return replace(
        potential,
        m1=np.zeros_like(potential.m1),
        m2=np.zeros_like(potential.m2),
        polarizability=np.zeros_like(potential.polarizability),
    )


def _point_charge_rhf(mol: gto.Mole, potential: PEPotential) -> scf.hf.RHF:
    """PySCF point-charge embedding; it reads the coordinates in Angstrom."""
    mf = qmmm.mm_charge(scf.RHF(mol), potential.coords, potential.m0)
    mf.conv_tol = 1e-10
    return mf


def test_m0_only_pe_matches_point_charges_in_vacuum_frame(mol, charges_only) -> None:
    """At the vacuum HF density, M0-only PE equals point-charge embedding."""
    vacuum = scf.RHF(mol)
    vacuum.conv_tol = 1e-10
    dm = vacuum.run().make_rdm1()

    e_pe, _, _ = pe.pe_energy_operator(mol, charges_only, dm, None)
    expected = _point_charge_rhf(mol, charges_only).energy_tot(dm)

    assert abs(vacuum.energy_tot(dm) + e_pe - expected) <= TOL_HA


def test_m0_only_pe_matches_point_charges_in_relaxed_frame(mol, charges_only) -> None:
    """The M0-only PE-RHF energy equals the point-charge RHF energy."""
    expected = _point_charge_rhf(mol, charges_only).run()

    assert expected.converged
    assert abs(pe.pe_rhf(mol, charges_only, None).e_tot - expected.e_tot) <= TOL_HA


LOAD_POTFILE = """
import sys
import numpy as np
from pyscf import gto
from pyscf.solvent import pol_embed
mol = gto.M(atom="He 30 30 30", basis="sto-3g", verbose=0)
embed = pol_embed.PolEmbed(mol, {"potfile": sys.argv[1]})
print("energy", embed.kernel(np.zeros((mol.nao, mol.nao)))[0])
"""


def _load_in_subprocess(path: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    return subprocess.run(
        [sys.executable, "-c", LOAD_POTFILE, str(path)],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )


def test_raw_potfile_without_order_1_crashes_cppe_in_subprocess(tmp_path) -> None:
    """cppe 0.3.4 cannot load a potfile with order 2 but no order 1.

    The failure is not deterministic: a SIGSEGV or a ``std::bad_alloc``. It is
    tested only in a subprocess.
    """
    lines = RAW_POTFILE.read_text().splitlines()
    start = lines.index("ORDER 1")
    end = start + 2 + int(lines[start + 1])
    path = tmp_path / "no_order_1.pot"
    path.write_text("\n".join(lines[:start] + lines[end:]) + "\n")

    result = _load_in_subprocess(path)

    assert "energy" not in result.stdout
    assert result.returncode < 0 or (
        result.returncode == 1 and "std::bad_alloc" in result.stderr
    ), (result.returncode, result.stderr[-500:])


def test_written_potfile_with_zero_dipoles_loads_in_subprocess(potential, tmp_path) -> None:
    """The adapter writes order 1 even when all dipoles are zero, so cppe loads it."""
    path = tmp_path / "zero_dipoles.pot"
    pe._write_potfile(replace(potential, m1=np.zeros_like(potential.m1)), path)

    result = _load_in_subprocess(path)

    assert result.returncode == 0, result.stderr[-500:]
    assert np.isfinite(float(result.stdout.split()[-1]))


ADAPTER_CALLS = {
    "pe_energy_operator": lambda mol, p, options: pe.pe_energy_operator(
        mol, p, np.zeros((mol.nao, mol.nao)), options
    ),
    "pe_rhf": lambda mol, p, options: pe.pe_rhf(mol, p, options),
    "environment_polarization": lambda mol, p, options: pe.environment_polarization(p, options),
}


@pytest.mark.parametrize("name", ADAPTER_CALLS)
def test_induced_dipole_failure_maps_to_dedicated_error(name, mol, potential) -> None:
    """A real cppe induced-dipole failure becomes InducedDipoleConvergenceError."""
    with pytest.raises(pe.InducedDipoleConvergenceError) as info:
        ADAPTER_CALLS[name](mol, potential, {"maxiter": 1})

    assert issubclass(pe.InducedDipoleConvergenceError, RuntimeError)
    assert "Failed to converge induced dipole moments" in str(info.value)
    assert type(info.value.__cause__) is RuntimeError


@pytest.mark.parametrize("name", ADAPTER_CALLS)
def test_other_runtime_errors_pass_through_unchanged(name, mol, potential, monkeypatch) -> None:
    """A different RuntimeError from cppe is raised unchanged, even if it mentions convergence."""
    sentinel = RuntimeError("Failed to converge the multipole fields.")

    def fail(self, dm, *args, **kwargs):
        raise sentinel

    monkeypatch.setattr(pol_embed.PolEmbed, "kernel", fail)

    with pytest.raises(RuntimeError) as info:
        ADAPTER_CALLS[name](mol, potential, None)

    assert info.value is sentinel

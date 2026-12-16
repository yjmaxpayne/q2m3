# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT
"""Relaxation-energy recovery of point charges and PE for one water (S66 #18).

QM region: pyridine. Environment: the S66 #18 water. The supermolecule
relaxation energy is E_SCF(dimer) - E_HL, where E_HL is the energy of the
Loewdin-orthogonalized product of the counterpoise-corrected monomer
determinants (Heitler-London). Each QM/MM relaxation energy is the embedded
SCF energy minus the energy of the vacuum density in the static (frozen)
environment. The recovery is the ratio of the two relaxation energies; total
interaction energies are not compared.

The point charges are the LoProp M0 values of the PE parameters. The pass
criterion uses the HF relaxed frame of the full PE potential (M0-M2 and
polarizabilities). The vacuum-frame energy and the M0 + polarizability variant
are reported only. Run with ``python -m examples.sqd.pe_water_calibration``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from pyscf import gto, qmmm, scf

from q2m3.environment import (
    PE_WATER_PNA6W1,
    MMEnvironment,
    PEParams,
    PlacedMolecule,
    SolventSpecies,
)
from q2m3.interfaces.polarizable_embedding import pe_energy_operator, pe_rhf

ROOT = Path(__file__).resolve().parents[2]
GEOMETRY = ROOT / "tests/data/third_party/s66_18_water_pyridine.xyz"
HARTREE_TO_KCAL = 627.509474
SCF_TOL = 1e-10
N_WATER_ATOMS = 3
RECOVERY_MARGIN = 0.25


# Copied from src/q2m3/environment.py (private helpers; examples use public API only).
def _sym6_to_matrix(v: np.ndarray) -> np.ndarray:
    xx, xy, xz, yy, yz, zz = v
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


# Copied from src/q2m3/environment.py.
def _rotate_sym6(tensors: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Rotate symmetric six-component tensors as R T R^T."""
    rotated = [rotation @ _sym6_to_matrix(v) @ rotation.T for v in tensors]
    upper = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    return np.array([[m[i, j] for i, j in upper] for m in rotated]).reshape(tensors.shape)


# Copied from src/q2m3/environment.py.
def _kabsch_rotation(mobile: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Equal-weight proper rotation R that best maps mobile_i onto target_i (centroids removed)."""
    h = (mobile - mobile.mean(axis=0)).T @ (target - target.mean(axis=0))
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def load_dimer(path: Path = GEOMETRY) -> tuple[list[str], np.ndarray]:
    """Return the atom symbols and Angstrom coordinates; water atoms come first."""
    rows = [line.split() for line in path.read_text().splitlines()[2:] if line.strip()]
    return [r[0] for r in rows], np.array([[float(x) for x in r[1:4]] for r in rows])


def _mole(symbols, coords, basis: str, ghost: set[int] = frozenset()) -> gto.Mole:
    atoms = [
        (f"ghost-{s}" if i in ghost else s, tuple(c))
        for i, (s, c) in enumerate(zip(symbols, coords, strict=True))
    ]
    return gto.M(atom=atoms, basis=basis, unit="Angstrom", verbose=0)


def _rhf(mol: gto.Mole) -> scf.hf.RHF:
    mf = scf.RHF(mol)
    mf.conv_tol = SCF_TOL
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f"RHF did not converge for {mol.nelectron} electrons")
    return mf


def heitler_london(symbols, coords, basis: str) -> dict:
    """Return the dimer, CP monomer and Heitler-London energies (Hartree) and density."""
    n = len(symbols)
    water, pyridine = set(range(N_WATER_ATOMS)), set(range(N_WATER_ATOMS, n))
    dimer = _mole(symbols, coords, basis)
    mf_dimer = _rhf(dimer)
    mf_a = _rhf(_mole(symbols, coords, basis, ghost=pyridine))
    mf_b = _rhf(_mole(symbols, coords, basis, ghost=water))
    c = np.hstack([mf.mo_coeff[:, mf.mo_occ > 0] for mf in (mf_a, mf_b)])
    w, v = np.linalg.eigh(c.T @ dimer.intor("int1e_ovlp") @ c)
    c_orth = c @ v @ np.diag(w**-0.5) @ v.T
    density = 2 * c_orth @ c_orth.T
    return {
        "dimer_mol": dimer,
        "hl_density": density,
        "energies": {
            "dimer": mf_dimer.e_tot,
            "water_cp": mf_a.e_tot,
            "pyridine_cp": mf_b.e_tot,
            "heitler_london": scf.RHF(dimer).energy_tot(density),
        },
    }


def calibration_species(water_coords: np.ndarray) -> SolventSpecies:
    """Water at the S66 geometry with the PNA6W1 LoProp parameters rotated onto it.

    The point-charge and PE runs both take their charges from this species.
    """
    raw = PE_WATER_PNA6W1.pe
    template = PE_WATER_PNA6W1.local_coords
    rotation = _kabsch_rotation(template, water_coords)
    return SolventSpecies(
        name="PE_WATER_PNA6W1_S66",
        symbols=PE_WATER_PNA6W1.symbols,
        local_coords=water_coords,
        charges=raw.multipoles[0],
        lj_sigma=np.zeros(N_WATER_ATOMS),
        lj_epsilon=np.zeros(N_WATER_ATOMS),
        net_charge=0.0,
        source=raw.source,
        pe=PEParams(
            multipoles={
                0: raw.multipoles[0],
                1: raw.multipoles[1] @ rotation.T,
                2: _rotate_sym6(raw.multipoles[2], rotation),
            },
            polarizability=_rotate_sym6(raw.polarizability, rotation),
            source=raw.source,
        ),
    )


def point_charges(species: SolventSpecies) -> tuple[np.ndarray, str]:
    """Return the point charges and their parameter source: the LoProp M0 of the PE side."""
    return np.asarray(species.pe.multipoles[0]), species.pe.source


def _potential(species: SolventSpecies, orders: tuple[int, ...], polarizable: bool):
    pe = species.pe
    variant = SolventSpecies(
        name=species.name,
        symbols=species.symbols,
        local_coords=species.local_coords,
        charges=species.charges,
        lj_sigma=species.lj_sigma,
        lj_epsilon=species.lj_epsilon,
        net_charge=species.net_charge,
        source=species.source,
        pe=PEParams(
            multipoles={k: pe.multipoles[k] for k in orders},
            polarizability=pe.polarizability if polarizable else np.zeros_like(pe.polarizability),
            source=pe.source,
        ),
    )
    placed = PlacedMolecule(variant, rotation=np.eye(3), origin=np.zeros(3))
    return MMEnvironment(molecules=(placed,)).pe_potential()


def _pe_relaxation(mol, species, orders, e_vac: float, dm_vac: np.ndarray) -> dict:
    full = _potential(species, orders, polarizable=True)
    static = _potential(species, orders, polarizable=False)
    e_static_ref = e_vac + pe_energy_operator(mol, static, dm_vac, None)[0]
    return {
        "potential": full,
        "source": species.pe.source,
        "e_relaxed": pe_rhf(mol, full, None).e_tot,
        "e_vacuum_frame": e_vac + pe_energy_operator(mol, full, dm_vac, None)[0],
        "e_static_reference": e_static_ref,
    }


def calibrate(basis: str = "6-31g*") -> dict:
    """Run the calibration and return energies (Hartree), recoveries and the recovery criterion."""
    symbols, coords = load_dimer()
    result = heitler_london(symbols, coords, basis)
    energies = result["energies"]
    water = coords[:N_WATER_ATOMS]
    species = calibration_species(water)
    pyridine = _mole(symbols[N_WATER_ATOMS:], coords[N_WATER_ATOMS:], basis)
    mf_vac = _rhf(pyridine)
    energies["vacuum"] = mf_vac.e_tot
    dm_vac = mf_vac.make_rdm1()

    charges, source = point_charges(species)
    mf_pc = qmmm.mm_charge(scf.RHF(pyridine), water, charges)
    mf_pc.conv_tol = SCF_TOL
    mf_pc.kernel()
    pc = {
        "charges": charges,
        "source": source,
        "e_relaxed": mf_pc.e_tot,
        "e_frozen": mf_pc.energy_tot(dm_vac),
    }
    pe_full = _pe_relaxation(pyridine, species, (0, 1, 2), mf_vac.e_tot, dm_vac)
    pe_m0 = _pe_relaxation(pyridine, species, (0,), mf_vac.e_tot, dm_vac)

    relaxation = {
        "supermolecule": energies["dimer"] - energies["heitler_london"],
        "point_charge": pc["e_relaxed"] - pc["e_frozen"],
        "pe_full_relaxed": pe_full["e_relaxed"] - pe_full["e_static_reference"],
        "pe_full_vacuum_frame": pe_full["e_vacuum_frame"] - pe_full["e_static_reference"],
        "pe_m0_polarizability_relaxed": pe_m0["e_relaxed"] - pe_m0["e_static_reference"],
    }
    recovery = {
        k: v / relaxation["supermolecule"] for k, v in relaxation.items() if k != "supermolecule"
    }
    difference = recovery["pe_full_relaxed"] - recovery["point_charge"]
    result.update(
        basis=basis,
        point_charge=pc,
        pe_full=pe_full,
        pe_m0_polarizability=pe_m0,
        relaxation=relaxation,
        recovery=recovery,
        recovery_criterion={
            "level": "HF",
            "frame": "relaxed",
            "basis": basis,
            "recovery_pe": recovery["pe_full_relaxed"],
            "recovery_point_charge": recovery["point_charge"],
            "difference": difference,
            "threshold": RECOVERY_MARGIN,
            "passed": difference >= RECOVERY_MARGIN,
            "pe_source": pe_full["source"],
            "point_charge_source": pc["source"],
        },
    )
    return result


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("basis", nargs="?", default="6-31g*")
    result = calibrate(args.parse_args().basis)
    e = result["energies"]
    print(f"basis {result['basis']}, HF")
    print(
        f"E_int (CP, SCF)  {(e['dimer'] - e['water_cp'] - e['pyridine_cp']) * HARTREE_TO_KCAL:9.3f} kcal/mol"
    )
    print(
        f"E_int (CP, HL)   {(e['heitler_london'] - e['water_cp'] - e['pyridine_cp']) * HARTREE_TO_KCAL:9.3f} kcal/mol"
    )
    for key, value in result["relaxation"].items():
        ratio = result["recovery"].get(key)
        tail = "" if ratio is None else f"  recovery {ratio:6.3f}"
        print(f"dE_relax {key:30s} {value * HARTREE_TO_KCAL:9.3f} kcal/mol{tail}")
    report = result["recovery_criterion"]
    print(
        f"Recovery criterion (HF, relaxed frame, full PE): {report['recovery_pe']:.3f} - "
        f"{report['recovery_point_charge']:.3f} = {report['difference']:.3f} "
        f"(threshold {report['threshold']}, passed={report['passed']})"
    )
    print(f"parameter source: {report['pe_source']}")


if __name__ == "__main__":
    main()

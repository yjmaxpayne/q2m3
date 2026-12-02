# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""Neutral MM environment data model.

A solvent species holds two charge sets. Classical site charges serve the
solvent-solvent term. Optional polarizable-embedding (PE) parameters supply the
QM-MM charges (M0), the higher multipoles and the polarizabilities. All checks
run in the constructors, so every consumer sees validated data.

Conventions:
    - Coordinates are in Angstrom.
    - PE parameters use atomic units in the molecule-fixed frame.
    - Symmetric tensors use six components: xx, xy, xz, yy, yz, zz.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib.resources import files

import numpy as np

from q2m3.constants import (
    TIP3P_EPSILON_OO,
    TIP3P_HOH_ANGLE,
    TIP3P_HYDROGEN_CHARGE,
    TIP3P_OH_BOND_LENGTH,
    TIP3P_OXYGEN_CHARGE,
    TIP3P_SIGMA_OO,
)

CHARGE_SUM_TOLERANCE = 1e-6  # e
MAX_MULTIPOLE_ORDER = 2
_ROTATION_TOLERANCE = 1e-10
_N_COMPONENTS = {1: 3, 2: 6}


def _frozen_array(name: str, value, shape: tuple[int, ...]) -> np.ndarray:
    """Return a read-only float copy of value; reject a wrong shape or non-finite data."""
    array = np.array(value, dtype=float)
    if array.shape != shape:
        raise ValueError(f"{name} has shape {array.shape}; expected {shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    array.flags.writeable = False
    return array


def _check_charge_sum(name: str, charges: np.ndarray, net_charge: float) -> None:
    total = float(charges.sum())
    if not abs(total - net_charge) <= CHARGE_SUM_TOLERANCE:
        raise ValueError(
            f"{name} sum {total:.8f} e differs from the net charge {net_charge} e "
            f"by more than {CHARGE_SUM_TOLERANCE} e"
        )


def _sym6_to_matrix(v: np.ndarray) -> np.ndarray:
    xx, xy, xz, yy, yz, zz = v
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def _rotate_sym6(tensors: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Rotate symmetric six-component tensors as R T R^T."""
    rotated = [rotation @ _sym6_to_matrix(v) @ rotation.T for v in tensors]
    upper = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    return np.array([[m[i, j] for i, j in upper] for m in rotated]).reshape(tensors.shape)


@dataclass(frozen=True)
class SolventAtom:
    """
    Single atom in a solvent model.

    Attributes:
        symbol: Atomic symbol (e.g., "O", "H")
        local_coord: Position in molecule-fixed frame (Angstrom)
        charge: Partial charge (elementary charge units)
        lj_sigma: Lennard-Jones sigma parameter (Angstrom), 0 if no LJ
        lj_epsilon: Lennard-Jones epsilon parameter (kcal/mol), 0 if no LJ
    """

    symbol: str
    local_coord: tuple[float, float, float]
    charge: float
    lj_sigma: float = 0.0
    lj_epsilon: float = 0.0

    @property
    def local_coord_array(self) -> np.ndarray:
        return np.array(self.local_coord)


@dataclass(frozen=True)
class SolventModel:
    """
    Solvent model definition containing geometry, charges, and LJ parameters.

    This is an immutable data structure that defines a solvent type.
    Actual solvent molecule instances are represented by SolventMolecule.

    Attributes:
        name: Model identifier (e.g., "TIP3P", "SPC/E")
        atoms: Tuple of SolventAtom defining the molecule structure
        reference: Literature reference for the model parameters
    """

    name: str
    atoms: tuple[SolventAtom, ...]
    reference: str = ""

    @property
    def n_atoms(self) -> int:
        return len(self.atoms)

    @property
    def symbols(self) -> list[str]:
        return [atom.symbol for atom in self.atoms]

    @property
    def charges(self) -> np.ndarray:
        return np.array([atom.charge for atom in self.atoms])

    @property
    def local_coords(self) -> np.ndarray:
        """Local coordinates as (n_atoms, 3) array."""
        return np.array([atom.local_coord for atom in self.atoms])

    def get_lj_params(self, atom_idx: int) -> tuple[float, float]:
        """Get (sigma, epsilon) for atom at given index."""
        atom = self.atoms[atom_idx]
        return (atom.lj_sigma, atom.lj_epsilon)


@dataclass(frozen=True)
class PEParams:
    """Polarizable-embedding parameters of one species (molecule-fixed frame, a.u.).

    Attributes:
        multipoles: Map from order to per-site components. Order 0 is required.
            Order 1 has 3 components and order 2 has 6. A missing order counts as zero.
        polarizability: Per-site symmetric dipole-dipole polarizability, 6 components.
        source: Origin of the parameters.
    """

    multipoles: Mapping[int, np.ndarray]
    polarizability: np.ndarray
    source: str


@dataclass(frozen=True)
class SolventSpecies:
    """Rigid solvent species with classical charges, site LJ and optional PE parameters.

    Attributes:
        name: Species identifier.
        symbols: Element symbol of each site.
        local_coords: Site positions in the molecule-fixed frame (Angstrom), shape (n, 3).
        charges: Classical site charges (e), used for the solvent-solvent term only.
        lj_sigma: Site LJ sigma (Angstrom).
        lj_epsilon: Site LJ epsilon (kcal/mol).
        net_charge: Registered net charge (e).
        source: Origin of the geometry, charges and LJ parameters.
        pe: Optional PE parameters.

    Raises:
        ValueError: An array has a wrong shape or a non-finite value, a charge sum
            differs from net_charge, or a multipole order is above 2.
    """

    name: str
    symbols: tuple[str, ...]
    local_coords: np.ndarray
    charges: np.ndarray
    lj_sigma: np.ndarray
    lj_epsilon: np.ndarray
    net_charge: float
    source: str
    pe: PEParams | None = None

    def __post_init__(self) -> None:
        n = len(self.symbols)
        object.__setattr__(self, "symbols", tuple(self.symbols))
        for name, shape in (
            ("local_coords", (n, 3)),
            ("charges", (n,)),
            ("lj_sigma", (n,)),
            ("lj_epsilon", (n,)),
        ):
            object.__setattr__(self, name, _frozen_array(name, getattr(self, name), shape))
        _check_charge_sum("classical charges", self.charges, self.net_charge)
        if self.pe is not None:
            object.__setattr__(self, "pe", self._validated_pe(self.pe, n))

    def _validated_pe(self, pe: PEParams, n: int) -> PEParams:
        orders = sorted(pe.multipoles)
        if any(order > MAX_MULTIPOLE_ORDER or order < 0 for order in orders):
            raise ValueError(
                f"multipole order must be 0 to {MAX_MULTIPOLE_ORDER}; got orders {orders}"
            )
        if 0 not in pe.multipoles:
            raise ValueError("PE parameters must contain order-0 multipoles (M0)")
        multipoles = {
            order: _frozen_array(f"order-{order} multipoles", pe.multipoles[order], shape)
            for order in orders
            for shape in [(n,) if order == 0 else (n, _N_COMPONENTS[order])]
        }
        _check_charge_sum("M0", multipoles[0], self.net_charge)
        alpha = _frozen_array("polarizability", pe.polarizability, (n, 6))
        return PEParams(multipoles=multipoles, polarizability=alpha, source=pe.source)

    @property
    def n_sites(self) -> int:
        return len(self.symbols)


@dataclass(frozen=True)
class PlacedMolecule:
    """One species placed by a proper rotation and an origin (Angstrom).

    Raises:
        ValueError: The rotation is not orthogonal, its determinant is not +1, or
            an array has a wrong shape or a non-finite value.
    """

    species: SolventSpecies
    rotation: np.ndarray
    origin: np.ndarray

    def __post_init__(self) -> None:
        rotation = _frozen_array("rotation", self.rotation, (3, 3))
        if not np.allclose(rotation @ rotation.T, np.eye(3), rtol=0, atol=_ROTATION_TOLERANCE):
            raise ValueError("rotation must be orthogonal")
        if not abs(np.linalg.det(rotation) - 1.0) <= _ROTATION_TOLERANCE:
            raise ValueError("rotation determinant must be +1")
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "origin", _frozen_array("origin", self.origin, (3,)))

    def _pe(self) -> PEParams:
        if self.species.pe is None:
            raise ValueError(f"species {self.species.name!r} has no PE parameters")
        return self.species.pe

    def _multipole(self, order: int) -> np.ndarray:
        multipoles = self._pe().multipoles
        if order in multipoles:
            return multipoles[order]
        return np.zeros((self.species.n_sites, _N_COMPONENTS[order]))

    @property
    def coords(self) -> np.ndarray:
        return self.species.local_coords @ self.rotation.T + self.origin

    @property
    def m0(self) -> np.ndarray:
        return self._multipole(0)

    @property
    def m1(self) -> np.ndarray:
        return self._multipole(1) @ self.rotation.T

    @property
    def m2(self) -> np.ndarray:
        return _rotate_sym6(self._multipole(2), self.rotation)

    @property
    def polarizability(self) -> np.ndarray:
        return _rotate_sym6(self._pe().polarizability, self.rotation)


@dataclass(frozen=True)
class PEPotential:
    """PE potential description with orders 0, 1 and 2 always written.

    Attributes:
        coords: Site positions (Angstrom), shape (n, 3).
        symbols: Element symbol of each site.
        molecule_index: Molecule of each site, shape (n,).
        m0: Charges, shape (n,).
        m1: Dipoles, shape (n, 3). Zero where the species has no order 1.
        m2: Quadrupoles, shape (n, 6). Zero where the species has no order 2.
        polarizability: Shape (n, 6).
        exclusions: Per site, the sorted other sites of the same molecule.

    Raises:
        ValueError: An exclusion set differs from the other sites of the same
            molecule, or an array has a wrong shape or a non-finite value.
    """

    coords: np.ndarray
    symbols: tuple[str, ...]
    molecule_index: np.ndarray
    m0: np.ndarray
    m1: np.ndarray
    m2: np.ndarray
    polarizability: np.ndarray
    exclusions: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        n = len(self.symbols)
        object.__setattr__(self, "symbols", tuple(self.symbols))
        for name, shape in (
            ("coords", (n, 3)),
            ("m0", (n,)),
            ("m1", (n, 3)),
            ("m2", (n, 6)),
            ("polarizability", (n, 6)),
        ):
            object.__setattr__(self, name, _frozen_array(name, getattr(self, name), shape))
        index = np.array(self.molecule_index, dtype=int)
        if index.shape != (n,):
            raise ValueError(f"molecule_index has shape {index.shape}; expected {(n,)}")
        index.flags.writeable = False
        object.__setattr__(self, "molecule_index", index)
        exclusions = tuple(tuple(int(j) for j in sites) for sites in self.exclusions)
        expected = _same_molecule_exclusions(index)
        if len(exclusions) != n:
            raise ValueError(f"exclusions has {len(exclusions)} entries; expected {n}")
        for site, (got, want) in enumerate(zip(exclusions, expected, strict=True)):
            if tuple(sorted(got)) != want:
                raise ValueError(
                    f"exclusion set of site {site} is {got}; it must be the other sites "
                    f"of molecule {index[site]}: {want}"
                )
        object.__setattr__(self, "exclusions", tuple(tuple(sorted(e)) for e in exclusions))


def _same_molecule_exclusions(molecule_index: np.ndarray) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(int(j) for j in np.flatnonzero(molecule_index == m) if j != i)
        for i, m in enumerate(molecule_index)
    )


@dataclass(frozen=True)
class MMEnvironment:
    """A sequence of placed molecules."""

    molecules: Sequence[PlacedMolecule] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "molecules", tuple(self.molecules))

    def _coords(self) -> np.ndarray:
        if not self.molecules:
            return np.zeros((0, 3))
        return np.concatenate([mol.coords for mol in self.molecules]).reshape(-1, 3)

    def qmmm_charges(self) -> tuple[np.ndarray, np.ndarray]:
        """Return site coordinates (Angstrom) and QM-MM charges (M0 if PE, else classical)."""
        charges = [
            mol.m0 if mol.species.pe is not None else mol.species.charges for mol in self.molecules
        ]
        return self._coords(), np.concatenate(charges) if charges else np.zeros(0)

    def classical_charges(self) -> np.ndarray:
        """Return the classical site charges for the solvent-solvent term only."""
        charges = [mol.species.charges for mol in self.molecules]
        return np.concatenate(charges) if charges else np.zeros(0)

    def pe_potential(self) -> PEPotential:
        """Build the PE potential description.

        Raises:
            ValueError: A molecule has no PE parameters.
        """
        for mol in self.molecules:
            if mol.species.pe is None:
                raise ValueError(f"species {mol.species.name!r} has no PE parameters")
        index = np.concatenate(
            [np.full(mol.species.n_sites, i) for i, mol in enumerate(self.molecules)]
        )
        return PEPotential(
            coords=self._coords(),
            symbols=tuple(s for mol in self.molecules for s in mol.species.symbols),
            molecule_index=index,
            m0=np.concatenate([mol.m0 for mol in self.molecules]),
            m1=np.concatenate([mol.m1 for mol in self.molecules]),
            m2=np.concatenate([mol.m2 for mol in self.molecules]),
            polarizability=np.concatenate([mol.polarizability for mol in self.molecules]),
            exclusions=_same_molecule_exclusions(index),
        )


def _tip3p_local_coords() -> np.ndarray:
    """TIP3P sites O, H, H in the molecule-fixed frame (Angstrom); O at the origin."""
    half = np.radians(TIP3P_HOH_ANGLE / 2)
    along, across = TIP3P_OH_BOND_LENGTH * np.cos(half), TIP3P_OH_BOND_LENGTH * np.sin(half)
    return np.array([[0.0, 0.0, 0.0], [along, across, 0.0], [along, -across, 0.0]])


def _kabsch_rotation(mobile: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Equal-weight proper rotation R that best maps mobile_i onto target_i (centroids removed)."""
    h = (mobile - mobile.mean(axis=0)).T @ (target - target.mean(axis=0))
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


def _load_pe_water_pna6w1() -> SolventSpecies:
    """Build TIP3P water with the water-1 PE parameters of pna_6w.pot in the TIP3P frame.

    The parameter file is LGPL-3.0 data; see ``q2m3/data/README.md``. The tensors are
    rotated by the Kabsch alignment of the source O, H, H sites onto the TIP3P sites.
    """
    raw = json.loads(files("q2m3").joinpath("data/pe_water_pna6w1.json").read_text())
    coords = _tip3p_local_coords()
    rotation = _kabsch_rotation(np.array(raw["coords_angstrom"]), coords)
    multipoles = {
        0: np.array(raw["m0"]),
        1: np.array(raw["m1"]) @ rotation.T,
        2: _rotate_sym6(np.array(raw["m2"]), rotation),
    }
    alpha = _rotate_sym6(np.array(raw["polarizability"]), rotation)
    return SolventSpecies(
        name="PE_WATER_PNA6W1",
        symbols=tuple(raw["symbols"]),
        local_coords=coords,
        charges=[TIP3P_OXYGEN_CHARGE, TIP3P_HYDROGEN_CHARGE, TIP3P_HYDROGEN_CHARGE],
        lj_sigma=[TIP3P_SIGMA_OO, 0.0, 0.0],
        lj_epsilon=[TIP3P_EPSILON_OO, 0.0, 0.0],
        net_charge=0.0,
        source="TIP3P geometry, charges and LJ: Jorgensen et al., J. Chem. Phys. 79, 926 (1983)",
        pe=PEParams(multipoles=multipoles, polarizability=alpha, source=raw["source"]),
    )


PE_WATER_PNA6W1 = _load_pe_water_pna6w1()

# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""Optional polarizable-embedding backend based on PySCF and cppe.

cppe and ``pyscf.solvent.pol_embed`` are imported only inside the functions of
this module, so that the core package works without the ``pe`` extra.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from q2m3.environment import PEPotential

SCF_CONV_TOL = 1e-10
GHOST_OFFSET_ANGSTROM = 10.0
INDUCED_DIPOLE_FAILURE = "Failed to converge induced dipole moments"
# Memory for the three-center tensor and its construction, decimal MB (1e6 bytes).
TENSOR_BUDGET_MB = 3700.0


class FrameConvergenceError(RuntimeError):
    """The SCF that defines an orbital frame did not converge."""


class TensorOnDiskError(RuntimeError):
    """PySCF wrote the three-center tensor to a file, because its memory budget was too small."""


class InducedDipoleConvergenceError(RuntimeError):
    """cppe did not converge the induced dipole moments of the environment."""


@contextmanager
def _induced_dipole_errors() -> Iterator[None]:
    """Raise InducedDipoleConvergenceError for the cppe induced-dipole failure.

    Other ``RuntimeError`` objects are raised unchanged.
    """
    try:
        yield
    except RuntimeError as error:
        if INDUCED_DIPOLE_FAILURE in str(error):
            raise InducedDipoleConvergenceError(str(error)) from error
        raise


class _DecoupledInducedDipoles:
    """cppe state proxy that solves block-diagonal induced-dipole equations directly.

    When every polarizable site excludes all other sites, the induced dipoles are
    ``mu_i = alpha_i F_i``. cppe 0.3.4 starts its conjugate gradient at this value. If
    the start residual is exactly zero, cppe computes 0/0 and reports a failure.
    """

    def __init__(self, state: Any) -> None:
        self._state = state
        self._moments = np.zeros(0)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._state, name)

    def update_induced_moments(self, elec_fields: np.ndarray, elec_only: bool) -> None:
        state = self._state
        fields = {"Electronic": np.asarray(elec_fields)}
        if not elec_only:
            fields |= {"Nuclear": state.nuclear_fields, "Multipoles": state.multipole_fields}
        total = sum(fields.values()).reshape(-1, 3)
        rows = np.triu_indices(3)
        alphas = []
        for site in state.potentials:
            if site.is_polarizable:
                alpha = np.zeros((3, 3))
                alpha[rows] = site.polarizability.values
                alphas.append(alpha + np.triu(alpha, 1).T)
        moments = np.einsum("sij,sj->si", np.array(alphas), total).ravel()
        if not np.all(np.isfinite(moments)):
            raise RuntimeError(f"{INDUCED_DIPOLE_FAILURE}: non-finite fields")
        self._moments = moments
        for key, field in fields.items():
            state.energies["Polarization"][key] = -0.5 * float(moments @ field)

    def get_induced_moments(self) -> np.ndarray:
        return self._moments


def _rows(values: np.ndarray) -> list[str]:
    return [f"{i + 1} " + " ".join(f"{x:.12f}" for x in row) for i, row in enumerate(values)]


def _write_potfile(potential: PEPotential, path: Path) -> None:
    """Write a cppe potfile with the ``AA`` unit header and orders 0, 1 and 2.

    Coordinates are in Angstrom. Multipoles and polarizabilities are written in
    atomic units without conversion. Exclusion lists use 1-based site numbers
    and are padded with 0. When all polarizabilities are zero, the
    polarizability and exclusion sections are not written, because cppe does not
    converge for sites with zero polarizability.
    """
    n = len(potential.symbols)
    lines = ["! q2m3 polarizable-embedding potential", "@COORDINATES", str(n), "AA"]
    lines += [
        f"{s} " + " ".join(f"{x:.12f}" for x in xyz) + f" {i + 1}"
        for i, (s, xyz) in enumerate(zip(potential.symbols, potential.coords, strict=True))
    ]
    lines += ["@MULTIPOLES", "ORDER 0", str(n), *_rows(potential.m0[:, None])]
    lines += ["ORDER 1", str(n), *_rows(potential.m1)]
    lines += ["ORDER 2", str(n), *_rows(potential.m2)]
    if not np.any(potential.polarizability):
        path.write_text("\n".join(lines) + "\n")
        return
    lines += ["@POLARIZABILITIES", "ORDER 1 1", str(n), *_rows(potential.polarizability)]
    width = 1 + max(len(e) for e in potential.exclusions)
    lines += ["EXCLISTS", f"{n} {width}"]
    for i, excluded in enumerate(potential.exclusions):
        ids = [i + 1, *(j + 1 for j in excluded)]
        lines.append(" ".join(str(k) for k in ids + [0] * (width - len(ids))))
    path.write_text("\n".join(lines) + "\n")


def _pol_embed(mol: Any, potential: PEPotential, options: Mapping[str, Any] | None) -> Any:
    """Create a PySCF ``PolEmbed`` object; cppe reads the potfile only here."""
    from pyscf.solvent import pol_embed

    with tempfile.TemporaryDirectory(prefix="q2m3_pe_") as tmp:
        path = Path(tmp) / "potential.pot"
        _write_potfile(potential, path)
        return pol_embed.PolEmbed(mol, {**(options or {}), "potfile": str(path)})


def pe_energy_operator(
    mol: Any, potential: PEPotential, dm: np.ndarray, options: Mapping[str, Any] | None
) -> tuple[float, np.ndarray, dict[str, float]]:
    """Evaluate the PE energy and AO operator at a fixed density.

    Args:
        mol: PySCF ``Mole`` of the QM region.
        potential: PE potential of the environment.
        dm: Spin-summed AO 1-RDM.
        options: cppe options, passed through unchanged. ``None`` uses the cppe
            defaults, which do not enable damping.

    Returns:
        ``(E_PE, V_PE_ao, components)``. ``components`` has ``electrostatic`` and
        ``induction`` (the sums of the cppe ``Electrostatic`` and ``Polarization``
        terms, which add up to ``E_PE``) and ``nuclear`` (the sum of the two cppe
        ``Nuclear`` terms; it is part of the other two and is for reporting only).

    Raises:
        InducedDipoleConvergenceError: cppe did not converge the induced dipoles.
            For a single-molecule environment, a cppe failure is not raised. The
            induced dipoles are then ``alpha_i F_i``, the exact solution.
    """
    embed = _pol_embed(mol, potential, options)
    try:
        with _induced_dipole_errors():
            energy, v_ao = embed.kernel(np.asarray(dm))
    except InducedDipoleConvergenceError:
        if np.unique(potential.molecule_index).size != 1:
            raise
        embed.cppe_state = _DecoupledInducedDipoles(embed.cppe_state)
        with _induced_dipole_errors():
            energy, v_ao = embed.kernel(np.asarray(dm))
    energies = embed.cppe_state.energies
    components = {
        "electrostatic": float(sum(energies["Electrostatic"].values())),
        "induction": float(sum(energies["Polarization"].values())),
        "nuclear": float(
            energies["Electrostatic"]["Nuclear"] + energies["Polarization"]["Nuclear"]
        ),
    }
    return float(energy), np.asarray(v_ao), components


def _auxiliary_mol(mol: Any, auxbasis: str) -> Any:
    """Create the PySCF ``Mole`` of the auxiliary basis.

    Raises:
        ValueError: The auxiliary basis is unknown or does not cover every element.
    """
    from pyscf import df

    try:
        return df.addons.make_auxmol(mol, auxbasis)
    except Exception as error:  # PySCF raises several types for a bad basis name
        raise ValueError(
            f"auxiliary basis {auxbasis!r} is unknown or does not cover every element: {error}"
        ) from error


def _rhf(mol: Any, auxbasis: str | None) -> Any:
    """Create an RHF object. With ``auxbasis``, all its J/K terms are fitted.

    Add the environment to the returned object, not before the density fitting.
    The fitted object may use ``TENSOR_BUDGET_MB`` more memory than this process uses now.

    Raises:
        ValueError: The auxiliary basis is unknown or does not cover every element.
    """
    from pyscf import lib, scf

    mf = scf.RHF(mol)
    if auxbasis is None:
        return mf
    _auxiliary_mol(mol, auxbasis)
    mf = mf.density_fit(auxbasis=auxbasis)
    # PySCF subtracts the same reading from ``max_memory``. The RSS of the process tree
    # would give another budget.
    mf.with_df.max_memory = lib.current_memory()[0] + TENSOR_BUDGET_MB
    return mf


def _release_tensor(mf: Any) -> None:
    """Release the three-center tensor of ``mf``. Without density fitting, do nothing."""
    with_df = getattr(mf, "with_df", None)
    if with_df is not None:
        with_df.reset()


@contextmanager
def _release_on_error(mf: Any) -> Iterator[None]:
    """Release the three-center tensor of ``mf`` when the block raises."""
    try:
        yield
    except BaseException:
        _release_tensor(mf)
        raise


def pe_rhf(
    mol: Any,
    potential: PEPotential,
    options: Mapping[str, Any] | None,
    auxbasis: str | None = None,
) -> Any:
    """Run a converged PE-RHF calculation with PySCF and cppe.

    Args:
        mol: PySCF ``Mole`` of the QM region.
        potential: PE potential of the environment.
        options: cppe options, passed through unchanged. ``None`` uses the cppe
            defaults, which do not enable damping.
        auxbasis: Auxiliary basis for density fitting, or ``None`` for exact integrals.

    Returns:
        The converged PySCF PE-RHF object. Its SCF energy tolerance is 1e-10 Ha.
        With ``auxbasis``, ``with_df`` holds the three-center tensor. Call
        ``with_df.reset()`` to release it.

    Raises:
        ValueError: The auxiliary basis is unknown or does not cover every element.
        FrameConvergenceError: The SCF did not converge.
        InducedDipoleConvergenceError: cppe did not converge the induced dipoles.
    """
    from pyscf.solvent import pol_embed

    mf = pol_embed.pe_for_scf(_rhf(mol, auxbasis), _pol_embed(mol, potential, options))
    mf.conv_tol = SCF_CONV_TOL
    with _release_on_error(mf):
        with _induced_dipole_errors():
            mf.kernel()
        if not mf.converged:
            raise FrameConvergenceError(f"PE-RHF did not converge in {mf.max_cycle} cycles")
    return mf


def environment_polarization(potential: PEPotential, options: Mapping[str, Any] | None) -> float:
    """Return the environment-only polarization energy (Hartree).

    The energy is the cppe polarization energy with a zero-charge ghost atom and a
    zero density, so only the environment multipoles polarize the environment.

    Args:
        potential: PE potential of the environment.
        options: cppe options, passed through unchanged.

    Returns:
        The energy. A single-molecule environment returns 0.0 after the check of its
        exclusion sets; cppe does not converge for it.

    Raises:
        ValueError: An exclusion set differs from the other sites of the same molecule.
        InducedDipoleConvergenceError: cppe did not converge the induced dipoles.
    """
    potential = replace(potential)  # re-runs the exclusion check of the constructor
    if np.unique(potential.molecule_index).size == 1:
        return 0.0
    from pyscf import gto

    ghost = potential.coords.max(axis=0) + GHOST_OFFSET_ANGSTROM
    mol = gto.M(atom=[["ghost-H", ghost]], basis="sto-3g", verbose=0)
    embed = _pol_embed(mol, potential, options)
    with _induced_dipole_errors():
        embed.kernel(np.zeros((mol.nao, mol.nao)))
    return float(sum(embed.cppe_state.energies["Polarization"].values()))


def check_pe_environment() -> None:
    """Check that the polarizable-embedding backend can be imported.

    The check imports the PySCF module because that module also needs ``packaging``.
    In a development environment, run ``uv sync --inexact --extra pe``. Without
    ``--inexact``, uv removes the packages of the other extras.

    Raises:
        ImportError: The import of ``pyscf.solvent.pol_embed`` fails.
    """
    try:
        import pyscf.solvent.pol_embed  # noqa: F401
    except ImportError as error:
        raise ImportError(
            f"Cannot import the polarizable-embedding backend: {error}. "
            "Install it with: uv sync --extra pe"
        ) from error

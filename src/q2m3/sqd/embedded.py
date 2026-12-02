# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""Single embedded active-space step at a fixed input density.

One step builds the environment operator V at the input density D_in, the
active-space integrals in V, solves the active space, and evaluates the output
density D_out and the total energy

    E = E_solver[V(D_in)] - Tr[V(D_in) D_out] + E_PE(D_out)

for polarizable embedding. Point-charge and vacuum steps use E = E_solver.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from q2m3.environment import MMEnvironment, PEPotential
from q2m3.interfaces.embedded_frame import ActiveSpaceSpec, FrameData, active_integrals, build_frame
from q2m3.molecule import MoleculeConfig
from q2m3.sqd.ansatz import _SeedInventory, build_ccsd_seed_from_integrals
from q2m3.sqd.config import IntegralContext, LUCJConfig, ReferenceConfig
from q2m3.sqd.diagonalize import kernel_fixed_space
from q2m3.sqd.integrals import _frame_id, hamiltonian_id
from q2m3.sqd.orchestrator import _execute, _run
from q2m3.sqd.reference import _rss_mb
from q2m3.sqd.resources import guard_allocation

_SOLVERS = ("hf", "casci", "sqd")
# Each row is one legal (model, environment, frame) combination.
_ROWS: dict[str | None, tuple[bool, tuple[str, ...]]] = {
    None: (False, ("vacuum",)),
    "point_charge": (True, ("vacuum", "relaxed")),
    "pe": (True, ("vacuum", "relaxed")),
}
_EMBEDDING_MODES = {None: "vacuum", "point_charge": "full_oneelectron", "pe": "polarizable"}
_CASCI_CONV_TOL = 1e-12
# Absolute tolerance for the symmetry and trace of the returned SQD 1-RDM.
_RDM_TOL = 1e-8


@dataclass(frozen=True)
class EmbeddedProblem:
    """Validated inputs of an embedded step. The integrals are not stored."""

    qm: MoleculeConfig
    mol: Any
    frame_data: FrameData
    nelec: tuple[int, int]
    model: Literal["point_charge", "pe"] | None
    frame: Literal["vacuum", "relaxed"]
    solver: Literal["hf", "casci", "sqd"]
    pe_potential: PEPotential | None
    mm_coords: np.ndarray | None
    mm_charges: np.ndarray | None
    delta_nuclear: float
    pe_options: Mapping[str, Any] | None
    lucj: Any = None
    reference: Any = None
    seed: int | None = None
    allow_partial_subspace: bool = False


@dataclass(frozen=True)
class StepOutput:
    """Result of one embedded step. The arrays are read-only."""

    e_solver: float
    determinants: tuple[np.ndarray, np.ndarray] | None
    gamma: np.ndarray
    d_out: np.ndarray
    e_total: float
    components: Mapping[str, float]
    sqd_result: Any = None


def _merge_qm(parts: Sequence[MoleculeConfig]) -> MoleculeConfig:
    """Flatten QM molecules in input order: concatenate atoms and add the charges."""
    if not parts:
        raise ValueError("the QM region needs at least one molecule")
    bases = {part.basis for part in parts}
    if len(bases) != 1:
        raise ValueError(f"all QM molecules must use one basis, got {sorted(bases)}")
    return MoleculeConfig(
        name="+".join(part.name for part in parts),
        symbols=[s for part in parts for s in part.symbols],
        coords=[list(map(float, xyz)) for part in parts for xyz in part.coords],
        charge=sum(int(part.charge) for part in parts),
        active_electrons=parts[0].active_electrons,
        active_orbitals=parts[0].active_orbitals,
        basis=parts[0].basis,
    )


def _check_combination(
    model: Any, environment: Any, frame: Any, solver: Any, sqd_only: Mapping[str, Any]
) -> None:
    if model not in _ROWS:
        raise ValueError(f"model must be 'point_charge', 'pe' or None, got {model!r}")
    if solver not in _SOLVERS:
        raise ValueError(f"solver must be one of {_SOLVERS}, got {solver!r}")
    needs_environment, frames = _ROWS[model]
    if (environment is not None) is not needs_environment:
        state = "needs" if needs_environment else "does not accept"
        raise ValueError(f"model={model!r} {state} an environment")
    if frame not in frames:
        raise ValueError(f"model={model!r} allows frame in {frames}, got {frame!r}")
    if solver != "sqd":
        for name, value in sqd_only.items():
            if value not in (None, False):
                raise ValueError(f"{name} applies only to solver='sqd', got {value!r}")


def build_embedded_problem(
    qm: MoleculeConfig | Sequence[MoleculeConfig],
    *,
    active: ActiveSpaceSpec,
    environment: MMEnvironment | None,
    model: Literal["point_charge", "pe"] | None,
    frame: Literal["vacuum", "relaxed"],
    solver: Literal["hf", "casci", "sqd"],
    pe_options: Mapping[str, Any] | None = None,
    lucj: Any = None,
    reference: Any = None,
    seed: int | None = None,
    allow_partial_subspace: bool = False,
) -> EmbeddedProblem:
    """Validate an embedded calculation and build its reference frame.

    Raises:
        ValueError: The (model, environment, frame) row is not legal, the solver
            is unknown, or a non-SQD solver gets an SQD-only argument.
        FrameConvergenceError: The reference SCF did not converge.
        InducedDipoleConvergenceError: cppe did not converge the induced dipoles.
    """
    from pyscf import gto, qmmm, scf

    sqd_only = {
        "lucj": lucj,
        "reference": reference,
        "seed": seed,
        "allow_partial_subspace": allow_partial_subspace,
    }
    _check_combination(model, environment, frame, solver, sqd_only)
    qm = qm if isinstance(qm, MoleculeConfig) else _merge_qm(list(qm))
    options = None if pe_options is None else MappingProxyType(dict(pe_options))
    mol = gto.M(
        atom=list(zip(qm.symbols, qm.coords, strict=True)),
        basis=qm.basis,
        charge=qm.charge,
        unit="Angstrom",
        verbose=0,
    )
    potential = environment.pe_potential() if model == "pe" else None
    coords = charges = None
    delta_nuclear = 0.0
    if model == "point_charge":
        coords, charges = (np.array(a, dtype=float) for a in environment.qmmm_charges())
        coords.flags.writeable = charges.flags.writeable = False
        mf = qmmm.mm_charge(scf.RHF(mol), coords, charges, unit="Angstrom")
        delta_nuclear = float(mf.energy_nuc() - mol.energy_nuc())
    frame_data = build_frame(mol, frame, model, environment, active, options)
    n_active_electrons = mol.nelectron - 2 * frame_data.n_core
    if n_active_electrons % 2:
        raise ValueError(
            f"closed-shell active space needs even electrons, got {n_active_electrons}"
        )
    return EmbeddedProblem(
        qm=qm,
        mol=mol,
        frame_data=frame_data,
        nelec=(n_active_electrons // 2,) * 2,
        model=model,
        frame=frame,
        solver=solver,
        pe_potential=potential,
        mm_coords=coords,
        mm_charges=charges,
        delta_nuclear=delta_nuclear,
        pe_options=options,
        **sqd_only,
    )


def _integral_context(
    problem: EmbeddedProblem,
    h1: np.ndarray,
    h2: np.ndarray,
    vacuum_core: float,
    delta_core: float,
) -> IntegralContext:
    """Describe the step integrals for the SQD entry point."""
    import pyscf

    fd, qm = problem.frame_data, problem.qm
    fixed = problem.frame == "vacuum"
    e_core = float(vacuum_core + delta_core)
    return IntegralContext(
        frame_id=_frame_id(qm, fd.mo_coeff, fd.active_indices, fd.n_core),
        hamiltonian_id=hamiltonian_id(h1, h2, e_core, norb=h1.shape[0], nelec=problem.nelec),
        active_indices=fd.active_indices,
        n_core_orbitals=fd.n_core,
        vacuum_core_constant=float(vacuum_core),
        delta_core_constant=float(delta_core),
        embedding_mode=_EMBEDDING_MODES[problem.model],
        fixed_mo=fixed,
        two_electron_tensor_fixed=fixed,
        hf_reference_kind="fixed_frame_determinant",
        source={
            "producer": "embedded_step",
            "frame_version": "q2m3.orbital-frame.v1",
            "hamiltonian_version": "q2m3.hamiltonian.v1",
            "basis": qm.basis,
            "symbols": list(qm.symbols),
            "coordinates_angstrom": qm.coords_array,
            "charge": int(qm.charge),
            "pyscf_version": pyscf.__version__,
            "frame_source": fd.frame_source,
            "tensor_convention": "chemist",
        },
    )


def _environment_operator(problem: EmbeddedProblem, d_in: np.ndarray) -> np.ndarray:
    """Return V in the AO basis. Polarizable embedding evaluates V at D_in."""
    from pyscf import qmmm, scf

    mol = problem.mol
    if problem.model is None:
        return np.zeros((mol.nao, mol.nao))
    if problem.model == "point_charge":
        mf = qmmm.mm_charge(scf.RHF(mol), problem.mm_coords, problem.mm_charges, unit="Angstrom")
        return mf.get_hcore() - scf.hf.get_hcore(mol)
    from q2m3.interfaces.polarizable_embedding import pe_energy_operator

    return pe_energy_operator(mol, problem.pe_potential, d_in, problem.pe_options)[1]


def _solve(
    solver: str, h1: np.ndarray, h2: np.ndarray, e_core: float, nelec: tuple[int, int]
) -> tuple[float, np.ndarray]:
    norb = h1.shape[0]
    if solver == "hf":
        occ = range(nelec[0])
        energy = e_core + 2 * sum(h1[i, i] for i in occ)
        energy += sum(2 * h2[i, i, j, j] - h2[i, j, j, i] for i in occ for j in occ)
        gamma = np.diag([2.0 if i < nelec[0] else 0.0 for i in range(norb)])
        return float(energy), gamma
    from pyscf import fci

    cis = fci.direct_spin1.FCI()
    cis.conv_tol = _CASCI_CONV_TOL
    energy, civec = cis.kernel(h1, h2, norb, nelec, ecore=e_core)
    return float(energy), np.asarray(cis.make_rdm1(civec, norb, nelec))


def _checked_strings(
    strings: Any, norb: int, nelec: tuple[int, int], error: type[Exception], label: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return read-only int64 copies of an (alpha, beta) determinant set or raise ``error``."""
    if not isinstance(strings, tuple) or len(strings) != 2:
        raise error(f"{label} must be an (alpha, beta) pair")
    checked = []
    for sector, electrons in zip(strings, nelec, strict=True):
        sector = np.asarray(sector)
        if sector.ndim != 1 or not sector.size or sector.dtype.kind not in "iu":
            raise error(f"{label} sectors must be nonempty one-dimensional integer arrays")
        if np.any(sector < 0) or np.any(sector >= 1 << norb):
            raise error(f"{label} contain a string outside the orbital range of {norb}")
        if any(int(s).bit_count() != electrons for s in sector):
            raise error(f"{label} contain a string with the wrong particle count")
        if np.any(sector[1:] <= sector[:-1]):
            raise error(f"{label} sectors must be strictly ascending")
        out = np.array(sector, dtype=np.int64)
        out.flags.writeable = False
        checked.append(out)
    return checked[0], checked[1]


def _checked_diagnostics(
    result: Any, norb: int, nelec: tuple[int, int]
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Read gamma and the SQD determinant set from ``result.diagnostics``."""
    diagnostics = result.diagnostics
    for key in ("rdm1_active", "sqd_ci_strings"):
        if key not in diagnostics:
            raise RuntimeError(f"SQD diagnostics lack {key!r}")
    gamma = np.asarray(diagnostics["rdm1_active"], dtype=float)
    if gamma.shape != (norb, norb):
        raise RuntimeError(f"SQD diagnostics rdm1_active has shape {gamma.shape}, not {norb}")
    if not np.all(np.isfinite(gamma)):
        raise RuntimeError("SQD diagnostics rdm1_active is not finite")
    if np.max(np.abs(gamma - gamma.T)) > _RDM_TOL:
        raise RuntimeError("SQD diagnostics rdm1_active is not symmetric")
    if abs(np.trace(gamma) - sum(nelec)) > _RDM_TOL:
        raise RuntimeError(f"SQD diagnostics rdm1_active trace is not {sum(nelec)}")
    label = "SQD diagnostics sqd_ci_strings"
    strings = _checked_strings(diagnostics["sqd_ci_strings"], norb, nelec, RuntimeError, label)
    if tuple(len(s) for s in strings) != tuple(result.subspace_dims):
        raise RuntimeError(f"{label} lengths do not match subspace_dims {result.subspace_dims}")
    return gamma, strings


def _host_cap_mb(reference: ReferenceConfig) -> float:
    meminfo = Path("/proc/meminfo").read_text().splitlines()
    available = next(
        int(x.split()[1]) * 1024 / 1e6 for x in meminfo if x.startswith("MemAvailable:")
    )
    return min(reference.rss_budget_mb, available, 8192.0)


def _seed_guard(norb: int, nelec: tuple[int, int], *, parent_pid: int, total_cap: float) -> float:
    """Reject the CCSD seed before allocation. Return the checked estimate in MB.

    The estimate is the RSS of the parent and of this worker, which are live at
    the same time, plus the CCSD inventory bound.
    """
    return guard_allocation(
        norb,
        nelec,
        stage="ccsd",
        model=_SeedInventory(norb),
        host_available_mb=total_cap,
        retained_mb=_rss_mb(parent_pid) + _rss_mb(os.getpid()),
    )


def _sample_in_worker(
    h1,
    h2,
    e_core,
    *,
    norb,
    nelec,
    context,
    lucj,
    reference,
    seed,
    parent_pid,
    total_cap,
    cap,
    deadline,
):
    """Run in the ``_run`` worker: build the CCSD seed of these integrals, then sample."""
    _seed_guard(norb, nelec, parent_pid=parent_pid, total_cap=total_cap)
    seed_data = build_ccsd_seed_from_integrals(
        h1,
        h2,
        e_core,
        norb=norb,
        nelec=nelec,
        context=context,
        host_available_mb=cap,
        rss_budget_mb=cap,
    )
    return _execute(
        h1,
        h2,
        e_core,
        norb=norb,
        nelec=nelec,
        context=context,
        seed_data=seed_data,
        lucj=lucj,
        reference=reference,
        seed=seed,
        allow_large=False,
        mode="full",
        cap=cap,
        deadline=deadline,
        timings={},
        provenance={"entry": "embedded_step"},
    )


def _solve_sqd(
    problem: EmbeddedProblem,
    h1: np.ndarray,
    h2: np.ndarray,
    vacuum_core: float,
    delta_core: float,
    determinants: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[float, np.ndarray, tuple[np.ndarray, np.ndarray], Any]:
    """Solve on the injected set, or sample a set in a supervised worker."""
    norb, nelec = h1.shape[0], problem.nelec
    e_core = float(vacuum_core + delta_core)
    reference = (problem.reference or ReferenceConfig()).validate()
    if determinants is not None:
        from pyscf.fci import selected_ci

        fixed = kernel_fixed_space(
            h1,
            h2,
            e_core,
            determinants,
            norb=norb,
            nelec=nelec,
            host_available_mb=_host_cap_mb(reference),
            rss_budget_mb=reference.rss_budget_mb,
        )
        civec = selected_ci._as_SCIvector(fixed.amplitudes, fixed.ci_strings)
        gamma = np.asarray(selected_ci.make_rdm1(civec, norb, nelec))
        return float(fixed.energy), gamma, determinants, None
    context = _integral_context(problem, h1, h2, vacuum_core, delta_core)
    result = _run(
        _sample_in_worker,
        (h1, h2, e_core),
        dict(
            norb=norb,
            nelec=nelec,
            context=context,
            lucj=problem.lucj or LUCJConfig(),
            reference=reference,
            seed=0 if problem.seed is None else problem.seed,
            parent_pid=os.getpid(),
            total_cap=_host_cap_mb(reference),
        ),
        reference,
    )
    gamma, strings = _checked_diagnostics(result, norb, nelec)
    return float(result.sqd_energy), gamma, strings, result


def _read_only(array: np.ndarray) -> np.ndarray:
    out = np.array(array, dtype=float)
    out.flags.writeable = False
    return out


def embedded_step(
    problem: EmbeddedProblem,
    d_in: np.ndarray,
    determinants: tuple[np.ndarray, np.ndarray] | None = None,
) -> StepOutput:
    """Solve one embedded active-space step at the input density D_in.

    Args:
        problem: Problem from ``build_embedded_problem``.
        d_in: Spin-summed AO 1-RDM D_in.
        determinants: Determinant set to inject. Only ``solver="sqd"`` accepts it.

    Returns:
        E_solver, gamma, D_out, the total energy and its components ``qm``,
        ``electrostatic`` and ``induction`` at D_out. For ``solver="sqd"`` also
        the determinant set, and the ``SQDResult`` of a sampled step. The
        arrays are read-only.

    Raises:
        ValueError: D_in has the wrong shape or is not finite, a non-SQD
            solver gets determinants, or the injected set does not fit the
            active space.
        RuntimeError: The SQD result diagnostics lack the 1-RDM or the
            determinant set, or either one is invalid.
        InducedDipoleConvergenceError: cppe did not converge the induced dipoles.
        ReferenceTimeoutError: The SQD worker exceeds the wall budget.
        ResourceLimitError: The SQD worker exceeds the memory budget.
    """
    n_ao = problem.mol.nao
    d_in = np.asarray(d_in, dtype=float)
    if d_in.shape != (n_ao, n_ao) or not np.all(np.isfinite(d_in)):
        raise ValueError(f"d_in must be a finite ({n_ao}, {n_ao}) array, got {d_in.shape}")
    fd = problem.frame_data
    if determinants is not None:
        if problem.solver != "sqd":
            raise ValueError(f"determinants apply only to solver='sqd', got {problem.solver!r}")
        norb = fd.active_coeff.shape[1]
        determinants = _checked_strings(
            determinants, norb, problem.nelec, ValueError, "determinants"
        )

    v = _environment_operator(problem, d_in)
    h1, h2, vacuum_core, delta_core = active_integrals(problem.mol, fd, v, problem.delta_nuclear)
    strings = sqd_result = None
    if problem.solver == "sqd":
        e_solver, gamma, strings, sqd_result = _solve_sqd(
            problem, h1, h2, vacuum_core, delta_core, determinants
        )
    else:
        e_solver, gamma = _solve(problem.solver, h1, h2, vacuum_core + delta_core, problem.nelec)
    c_act = fd.active_coeff
    d_out = fd.core_density + c_act @ gamma @ c_act.T
    v_out = float(np.einsum("ij,ji->", v, d_out))

    if problem.model == "pe":
        from q2m3.interfaces.polarizable_embedding import pe_energy_operator

        e_pe, _, parts = pe_energy_operator(
            problem.mol, problem.pe_potential, d_out, problem.pe_options
        )
        qm_term = e_solver - v_out
        e_total = qm_term + e_pe
        components = {
            "qm": qm_term,
            "electrostatic": parts["electrostatic"],
            "induction": parts["induction"],
        }
    else:
        electrostatic = v_out + problem.delta_nuclear if problem.model else 0.0
        e_total = e_solver
        components = {"qm": e_solver - electrostatic, "electrostatic": electrostatic}
        components["induction"] = 0.0

    return StepOutput(
        e_solver=e_solver,
        determinants=strings,
        gamma=_read_only(gamma),
        d_out=_read_only(d_out),
        e_total=float(e_total),
        components=MappingProxyType({k: float(x) for k, x in components.items()}),
        sqd_result=sqd_result,
    )

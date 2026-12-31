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

import math
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from q2m3 import tcsir
from q2m3.constants import BANNED_TERMS, HARTREE_TO_KCAL_MOL
from q2m3.environment import MMEnvironment, PEPotential
from q2m3.interfaces import polarizable_embedding
from q2m3.interfaces.embedded_frame import (
    ActiveSpaceSpec,
    FrameData,
    IntegralSpec,
    _stage,
    _stage_clock,
    active_integrals,
    build_frame,
)
from q2m3.interfaces.polarizable_embedding import (
    InducedDipoleConvergenceError,
    TensorOnDiskError,
    check_pe_environment,
)
from q2m3.molecule import MoleculeConfig
from q2m3.profiling.memory import _proc_rss_bytes, _process_tree_pids
from q2m3.sqd.ansatz import _SeedInventory, build_ccsd_seed_from_integrals
from q2m3.sqd.config import IntegralContext, LUCJConfig, ReferenceConfig
from q2m3.sqd.diagonalize import kernel_fixed_space
from q2m3.sqd.embedded_contract import (
    RESULT_SCHEMA,
    UNITS,
    EmbeddedInput,
    error_terms,
    null_reasons,
    package_versions,
)
from q2m3.sqd.exceptions import (
    PELoopConvergenceError,
    ResourceModelDomainError,
    SubspaceDomainError,
)
from q2m3.sqd.integrals import _frame_id, hamiltonian_id
from q2m3.sqd.orchestrator import _EXECUTION_END, _check_fork_safety, _execute, _run
from q2m3.sqd.reference import _rss_mb, run_reference
from q2m3.sqd.resources import HARD_RSS_MB, guard_allocation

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
# Self-consistent loop: convergence thresholds and the iteration cap.
_LOOP_TOL_HA = 1e-8
_LOOP_TOL_DENSITY = 1e-6
_COINCIDENT_TOL_ANGSTROM = 1e-6
# Split-bond guard factor on Cordero et al. (2008) covalent radii.
_COVALENT_FACTOR = 1.2
_LOOP_MAX_ITER = 15
# Measured (max AO, max PE sites) boxes; a run is in the domain when one box holds it.
# Every measured point peaked below 8192 MB, i.e. the 12288 MB cap with a 1.5 margin.
_RESOURCE_DOMAIN = ((96, 24), (112, 3))
# The boxes for density fitting. The memory estimate also limits these runs.
_FITTED_RESOURCE_DOMAIN = ((96, 24), (112, 3), (438, 0))
_TENSOR_BUDGET_SHARE = 0.8


@dataclass(frozen=True)
class EmbeddedProblem:
    """Validated inputs of an embedded step.

    ``frame_data.vacuum`` holds the integrals that do not depend on the environment.
    The terms with V(D_in) are not stored. Each step computes them.
    ``resource_domain`` is the measured (max AO, max PE sites) box that holds the run.
    The builder sets it. Direct callers from v0.5.0 can omit it.
    """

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
    resource_domain: tuple[int, int] | None = None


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


def _check_partition(qm: MoleculeConfig, mm_symbols: Sequence[str], mm_xyz: np.ndarray) -> None:
    """Reject coincident QM-MM atoms and QM-MM pairs closer than 1.2 x covalent radii."""
    if not len(mm_symbols):
        return
    from pyscf.data.elements import charge
    from pyscf.data.radii import COVALENT
    from pyscf.lib import param

    BOHR = param.BOHR

    mm_symbols = list(mm_symbols)
    symbols = list(qm.symbols) + mm_symbols
    z = []
    for s in symbols:
        try:
            z.append(charge(s))
        except KeyError:
            raise ValueError(f"no covalent radius for element label {s!r}") from None
    unknown = sorted({s for s, n in zip(symbols, z, strict=True) if not 0 < n < len(COVALENT)})
    if unknown:
        raise ValueError(f"no covalent radius for element(s) {unknown}")
    r = np.asarray(COVALENT)[z] * BOHR
    n_qm = len(qm.symbols)
    qm_xyz = np.asarray(qm.coords, dtype=float)
    mm_xyz = np.asarray(mm_xyz, dtype=float)
    d = np.linalg.norm(qm_xyz[:, None] - mm_xyz[None], axis=2)
    if np.any(d < _COINCIDENT_TOL_ANGSTROM):
        raise ValueError(f"QM and MM atoms coincide (distance < {_COINCIDENT_TOL_ANGSTROM} A)")
    threshold = _COVALENT_FACTOR * (r[:n_qm, None] + r[None, n_qm:])
    i, j = np.unravel_index(np.argmin(d / threshold), d.shape)
    if d[i, j] < threshold[i, j]:
        raise ValueError(
            f"QM atom {i} ({symbols[i]}) and MM atom {j} ({mm_symbols[j]}) are "
            f"{d[i, j]:.4f} A apart, below {_COVALENT_FACTOR} x covalent radii "
            f"({threshold[i, j]:.4f} A); keep each molecule in one region"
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


def _process_tree_rss_mb() -> float:
    """Return the resident memory of this process and its live descendants, decimal MB."""
    return sum(_proc_rss_bytes(pid) for pid in _process_tree_pids(os.getpid())) / 1e6


def _check_resource_domain(n_ao: int, n_sites: int, method: str = "exact") -> tuple[int, int]:
    """Return the first measured box that holds the run, or reject the run.

    With exact integrals, also reject a process tree at the RSS cap. A fitted run
    needs ``_check_fitting_memory`` for its memory.
    """
    domain = _RESOURCE_DOMAIN if method == "exact" else _FITTED_RESOURCE_DOMAIN
    box = next((b for b in domain if n_ao <= b[0] and n_sites <= b[1]), None)
    if box is None:
        boxes = ", or ".join(f"AO <= {ao} and sites <= {sites}" for ao, sites in domain)
        raise ResourceModelDomainError(
            f"{n_ao} AO and {n_sites} PE sites are outside the measured domain ({boxes})"
        )
    if method != "exact":
        return box
    rss_mb = _process_tree_rss_mb()
    if not rss_mb < HARD_RSS_MB:
        raise ResourceModelDomainError(
            f"process tree RSS {rss_mb:.0f} MB reaches the {HARD_RSS_MB:.0f} MB cap"
        )
    return box


def _fitting_memory_mb(n_ao: int, n_aux: int) -> tuple[float, float]:
    """Return the size of the three-center tensor and the peak memory increment, decimal MB.

    PySCF ``cholesky_eri`` allocates the tensor first. Then it gives the rest of 98% of
    its budget to at most three buffers, and together they are at most 3 tensors large.
    """
    tensor = n_aux * n_ao * (n_ao + 1) / 2 * 8 / 1e6
    metric = n_aux**2 * 8 / 1e6
    free = 0.98 * polarizable_embedding.TENSOR_BUDGET_MB - metric - tensor
    return tensor, metric + tensor + min(3 * tensor, max(free, 0.0))


def _check_fitting_memory(mol: Any, auxbasis: str, solver: str, reference: Any) -> None:
    """Reject a fitted frame that could exceed its memory limits, before any allocation.

    Raises:
        ValueError: The auxiliary basis is unknown or does not cover every element,
            or ``reference`` is not valid.
        ResourceModelDomainError: The tensor needs more than 80% of its budget, or the
            process tree RSS plus the estimated increment reaches the cap of the solver.
    """
    n_aux = polarizable_embedding._auxiliary_mol(mol, auxbasis).nao
    tensor_mb, increment_mb = _fitting_memory_mb(mol.nao, n_aux)
    rss_mb = _process_tree_rss_mb()
    limit_mb = _TENSOR_BUDGET_SHARE * polarizable_embedding.TENSOR_BUDGET_MB
    if not tensor_mb <= limit_mb:
        raise ResourceModelDomainError(
            f"the fitted three-center tensor needs an estimated {tensor_mb:.0f} MB, above "
            f"{limit_mb:.0f} MB ({_TENSOR_BUDGET_SHARE:.0%} of the tensor budget); "
            f"process tree RSS is {rss_mb:.0f} MB"
        )
    cap_mb = HARD_RSS_MB
    if solver == "sqd":
        cap_mb = _host_cap_mb((reference or ReferenceConfig()).validate())
    if not rss_mb + increment_mb < cap_mb:
        raise ResourceModelDomainError(
            f"density fitting needs an estimated {increment_mb:.0f} MB; with the process tree "
            f"RSS of {rss_mb:.0f} MB it reaches the {cap_mb:.0f} MB cap for solver={solver!r}"
        )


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
    integrals: IntegralSpec = IntegralSpec.exact(),
) -> EmbeddedProblem:
    """Validate an embedded calculation and build its reference frame.

    Raises:
        ValueError: The (model, environment, frame) row is not legal, the solver
            is unknown, a non-SQD solver gets an SQD-only argument, or the auxiliary
            basis is unknown or does not cover every element.
        FrameConvergenceError: The reference SCF did not converge.
        InducedDipoleConvergenceError: cppe did not converge the induced dipoles.
        ResourceModelDomainError: The AO and PE site counts are outside the measured
            domain of the integral method, or the process tree RSS reaches 12288 MB.
            With density fitting, the RSS includes the estimated increment of the
            frame, and SQD uses the lower cap of its reference configuration. The
            estimated tensor must also fit in 80% of its budget.
            Checked before any SCF or integral allocation. Also raised after the
            SCF, when PySCF stored the fitted tensor on disk.
        RuntimeError: ``solver="sqd"``, and ffsim already started its thread pool in
            this process. Checked before the SCF.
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
    potential = environment.pe_potential() if model == "pe" else None
    if potential is not None:
        _check_partition(qm, potential.symbols, potential.coords)
    elif model == "point_charge":
        mm_symbols = [s for mol in environment.molecules for s in mol.species.symbols]
        _check_partition(qm, mm_symbols, environment.qmmm_charges()[0])
    options = None if pe_options is None else MappingProxyType(dict(pe_options))
    mol = gto.M(
        atom=list(zip(qm.symbols, qm.coords, strict=True)),
        basis=qm.basis,
        charge=qm.charge,
        unit="Angstrom",
        verbose=0,
    )
    n_sites = 0 if potential is None else len(potential.coords)
    box = _check_resource_domain(mol.nao, n_sites, integrals.method)
    if integrals.auxbasis is not None:
        _check_fitting_memory(mol, integrals.auxbasis, solver, reference)
    if solver == "sqd":
        _check_fork_safety()
    coords = charges = None
    delta_nuclear = 0.0
    if model == "point_charge":
        coords, charges = (np.array(a, dtype=float) for a in environment.qmmm_charges())
        coords.flags.writeable = charges.flags.writeable = False
        mf = qmmm.mm_charge(scf.RHF(mol), coords, charges, unit="Angstrom")
        delta_nuclear = float(mf.energy_nuc() - mol.energy_nuc())
    try:
        frame_data = tcsir.prepare(
            frame,
            "reference_frame",
            lambda: build_frame(mol, frame, model, environment, active, options, integrals),
            mol,
        )
    except TensorOnDiskError as error:
        raise ResourceModelDomainError(
            f"{error}, because too little of the {polarizable_embedding.TENSOR_BUDGET_MB:.0f} MB "
            "tensor budget was free"
        ) from error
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
        resource_domain=box,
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
            "integral_method": fd.integrals.method,
            "auxbasis": fd.integrals.auxbasis,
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
    """Run in the ``_run`` worker: build the CCSD seed of these integrals, then sample.

    The result also reports the stages ``worker_start``, ``ccsd`` and ``assemble``.
    ``_run`` adds ``result_return``.
    """
    # ``_run`` sets deadline = start + wall_budget_s. With an earlier start than that one,
    # the sum of the stages could exceed the total. The sum is rounded, so add one spacing
    # of floats. For very large budgets, the start of this worker is the only estimate.
    run_start = min(time.monotonic(), deadline - reference.wall_budget_s + math.ulp(deadline))
    _seed_guard(norb, nelec, parent_pid=parent_pid, total_cap=total_cap)
    ccsd_start = time.monotonic()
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
    timings = {"ccsd": time.monotonic() - ccsd_start}
    result = _execute(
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
        timings=timings,
        provenance={"entry": "embedded_step"},
    )
    execution_end = time.monotonic()
    by_caller = {f"timings_s.{name}": "executed_by_caller" for name in ("geometry", "integrals")}
    return replace(
        result,
        timings_s=dict(result.timings_s)
        | {"worker_start": ccsd_start - run_start, "assemble": timings["assemble"]},
        null_reasons=dict(result.null_reasons) | by_caller,
        diagnostics=dict(result.diagnostics) | {_EXECUTION_END: execution_end},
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

    with _stage("environment_operator"):
        v = _environment_operator(problem, d_in)
    h1, h2, vacuum_core, delta_core = active_integrals(problem.mol, fd, v, problem.delta_nuclear)
    strings = sqd_result = None
    if problem.solver == "sqd":
        with _stage("solver"):
            e_solver, gamma, strings, sqd_result = _solve_sqd(
                problem, h1, h2, vacuum_core, delta_core, determinants
            )
    else:
        e_core = vacuum_core + delta_core
        with _stage("solver"):
            e_solver, gamma = _solve(problem.solver, h1, h2, e_core, problem.nelec)
    c_act = fd.active_coeff
    d_out = fd.core_density + c_act @ gamma @ c_act.T
    v_out = float(np.einsum("ij,ji->", v, d_out))

    if problem.model == "pe":
        from q2m3.interfaces.polarizable_embedding import pe_energy_operator

        with _stage("environment_operator"):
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


@dataclass(frozen=True)
class _StageRecord:
    """Inputs and outputs of every step of one loop stage, in call order."""

    d_ins: tuple[np.ndarray, ...]
    outputs: tuple[StepOutput, ...]

    @property
    def delta_d(self) -> tuple[float, ...]:
        """max|D_out - D_in| of every step."""
        return tuple(
            float(np.max(np.abs(o.d_out - d)))
            for d, o in zip(self.d_ins, self.outputs, strict=True)
        )

    @property
    def last_delta_e(self) -> float | None:
        """Total energy of the last step minus that of the step before, or None for one step."""
        if len(self.outputs) < 2:
            return None
        return self.outputs[-1].e_total - self.outputs[-2].e_total

    @property
    def single_shot_energy(self) -> float | None:
        """Last minus first total energy (signed), or None for one step."""
        if len(self.outputs) < 2:
            return None
        return self.outputs[-1].e_total - self.outputs[0].e_total

    @property
    def single_shot_density(self) -> float | None:
        """max|D_out(last) - D_out(first)|, or None for one step."""
        if len(self.outputs) < 2:
            return None
        return float(np.max(np.abs(self.outputs[-1].d_out - self.outputs[0].d_out)))

    @property
    def seeds(self) -> tuple[int | None, ...]:
        """``SQDResult.seed`` of every sampled step; None for other steps."""
        return tuple(None if o.sqd_result is None else o.sqd_result.seed for o in self.outputs)

    @property
    def set_sizes(self) -> tuple[tuple[int, int] | None, ...]:
        """(n_alpha, n_beta) strings of every SQD step; None for other solvers."""
        return tuple(
            None if o.determinants is None else (len(o.determinants[0]), len(o.determinants[1]))
            for o in self.outputs
        )


@dataclass(frozen=True)
class _SQDRecord(_StageRecord):
    """SQD loop: the stage of the main result, the sampling stage and the rerun."""

    phase1: _StageRecord
    determinants_frozen_at: int | None = None
    freeze_sensitivity_ha: float | None = None
    freeze_sensitivity_reason: str | None = None

    @property
    def sampled_iteration(self) -> int:
        """1-based phase-1 step that sampled the set of the main result."""
        return 1 if self.determinants_frozen_at else len(self.phase1.outputs)

    @property
    def sampled_result(self) -> Any:
        """``SQDResult`` of the step that sampled the set of the main result."""
        return self.phase1.outputs[self.sampled_iteration - 1].sqd_result


def _reference_density(problem: EmbeddedProblem) -> np.ndarray:
    """D0: AO density of the frame reference determinant."""
    fd = problem.frame_data
    c_act = fd.active_coeff
    occ = np.zeros(c_act.shape[1])
    occ[: problem.nelec[0]] += 1.0
    occ[: problem.nelec[1]] += 1.0
    return _read_only(fd.core_density + (c_act * occ) @ c_act.T)


def _stage_converged(stage: _StageRecord) -> bool:
    delta_e = stage.last_delta_e
    # NaN fails both comparisons, so a NaN energy or density never converges.
    return (
        delta_e is not None
        and abs(delta_e) < _LOOP_TOL_HA
        and stage.delta_d[-1] < _LOOP_TOL_DENSITY
    )


def _stage_record(steps: tuple[tcsir.Step, ...]) -> _StageRecord:
    return _StageRecord(
        tuple(step.state["d_in"] for step in steps), tuple(step.output for step in steps)
    )


def _run_stage(
    problem: EmbeddedProblem, determinants: tuple[np.ndarray, np.ndarray] | None = None
) -> tuple[_StageRecord, bool]:
    """Run one stage from D0 on the current execution and report whether it converged.

    A polarizable run feeds each D_out back as the next D_in and takes at most 15 steps.
    V does not depend on the density in other runs, so one step completes them.
    """
    # Orbitals without electrons do not change D0, so the state also holds the active orbitals.
    start = {
        "d_in": _reference_density(problem),
        "active_coeff": problem.frame_data.active_coeff,
    }
    if determinants is not None:
        start["alpha"], start["beta"] = determinants

    def step(state: Mapping[str, np.ndarray]) -> StepOutput:
        fixed_set = None if determinants is None else (state["alpha"], state["beta"])
        return embedded_step(problem, state["d_in"], fixed_set)

    def advance(state: Mapping[str, np.ndarray], output: StepOutput) -> dict[str, np.ndarray]:
        return {**state, "d_in": output.d_out}

    one_step = problem.model != "pe"
    steps, status = tcsir.current_execution().iterate(
        "sampled_set" if determinants is None else "fixed_set",
        start,
        step,
        advance,
        stop=lambda steps: one_step or _stage_converged(_stage_record(steps)),
        max_steps=1 if one_step else _LOOP_MAX_ITER,
    )
    return _stage_record(steps), status == "converged"


def _stage_error(name: str, stage: _StageRecord) -> PELoopConvergenceError:
    return PELoopConvergenceError(
        f"The {name} did not converge in {_LOOP_MAX_ITER} steps: "
        f"last |dE| = {abs(stage.last_delta_e):.3e} Ha, last dD = {stage.delta_d[-1]:.3e}"
    )


def _rerun_sensitivity(
    problem: EmbeddedProblem, determinants: tuple[np.ndarray, np.ndarray], e_main: float
) -> tuple[float | None, str | None]:
    """Energy of the loop on the last sampled set minus the main energy, or the failure."""
    try:
        stage, converged = _run_stage(problem, determinants)
    except InducedDipoleConvergenceError as exc:
        return (
            None,
            f"The rerun on the last sampled set raised InducedDipoleConvergenceError: {exc}",
        )
    if not converged:
        return None, str(_stage_error("rerun on the last sampled set", stage))
    return stage.outputs[-1].e_total - e_main, None


def _run_program(problem: EmbeddedProblem) -> _StageRecord:
    """Run the stages of the self-consistent loop in one TCSIR execution.

    The execution calls ``embedded_step`` for every step. Point-charge and vacuum
    runs call it once at D0. Polarizable runs start at D0, feed each D_out back as
    the next D_in without mixing, and stop at the first step with |dE| < 1e-8 Ha
    and max|D_out - D_in| < 1e-6.

    ``solver="sqd"`` returns an ``_SQDRecord``. Phase 1 samples a new set in every
    step. When phase 1 does not converge, phase 2 restarts at D0 on the set of
    the first phase-1 step, and a diagnostic rerun on the set of the last
    phase-1 step gives the freeze sensitivity.

    Raises:
        PELoopConvergenceError: 15 steps do not converge (for SQD: in phase 2).
            The execution then ends with the status ``max_steps``.
        InducedDipoleConvergenceError: cppe did not converge the induced dipoles
            outside the diagnostic rerun.
    """
    with tcsir.execution_scope(problem, PELoopConvergenceError):
        phase1, converged = _run_stage(problem)
        if problem.solver != "sqd":
            if not converged:
                raise _stage_error(f"{problem.solver!r} embedded loop", phase1)
            return phase1
        if converged:
            return _SQDRecord(phase1.d_ins, phase1.outputs, phase1=phase1)
        phase2, converged = _run_stage(problem, phase1.outputs[0].determinants)
        if not converged:
            raise _stage_error("SQD embedded loop on the first sampled set", phase2)
        sensitivity, reason = _rerun_sensitivity(
            problem, phase1.outputs[-1].determinants, phase2.outputs[-1].e_total
        )
        return _SQDRecord(phase2.d_ins, phase2.outputs, phase1, 1, sensitivity, reason)


@dataclass(frozen=True)
class LoopHistory:
    """Per-step records of one loop stage, in call order.

    Attributes:
        energies: Total energy of every step (Hartree).
        delta_d: max|D_out - D_in| of every step.
        seeds: ``SQDResult.seed`` of every sampled step; None for other steps.
        set_sizes: (n_alpha, n_beta) strings of every SQD step; None for other solvers.
    """

    energies: tuple[float, ...]
    delta_d: tuple[float, ...]
    seeds: tuple[int | None, ...]
    set_sizes: tuple[tuple[int, int] | None, ...]


def _history(stage: _StageRecord) -> LoopHistory:
    return LoopHistory(
        tuple(o.e_total for o in stage.outputs), stage.delta_d, stage.seeds, stage.set_sizes
    )


@dataclass(frozen=True)
class EmbeddedSQDResult:
    """Result of ``run_sqd_embedded``; the fields of the last step of the main stage.

    Energies are in Hartree, densities are spin-summed AO 1-RDMs. SQD-only fields
    are None for ``solver="hf"`` and ``solver="casci"``.

    Attributes:
        total_energy: Total energy E.
        components: ``qm``, ``electrostatic`` and ``induction`` at D_out.
        density_in: D_in of the last step.
        density_out: D_out of the last step.
        gamma: Active-space 1-RDM of the last step.
        e_solver: E_solver of the last step.
        determinants: Determinant set of the last step (SQD only).
        determinants_frozen_at: 1 when phase 2 ran on the first sampled set, else None.
        freeze_sensitivity_ha: Rerun energy on the last sampled set minus ``total_energy``.
        freeze_sensitivity_reason: Why ``freeze_sensitivity_ha`` is None after phase 2.
        sampled_iteration: 1-based phase-1 step that sampled the final set (SQD only).
        environment_polarization_ha: Environment-only polarization (PE only).
        frame: ``"vacuum"`` or ``"relaxed"``.
        frame_source: Origin of the frame orbitals.
        frame_loss_ha: E(vacuum) - E(relaxed) when requested.
        solver: ``"hf"``, ``"casci"`` or ``"sqd"``.
        history: One ``LoopHistory`` per stage: phase 1, then phase 2 if it ran.
        last_delta_e: Last total-energy change, or None for one step.
        last_delta_d: Last max|D_out - D_in|.
        single_shot_energy: Last minus first total energy, or None for one step.
        single_shot_density: max|D_out(last) - D_out(first)|, or None for one step.
        reference_scf_energy: SCF energy of the frame.
        e_t0: Exact CASCI energy at the last-step integrals (SQD only).
        residual: ``e_solver - e_t0``; neither term has the PE correction (SQD only).
        baseline_energy: Reference-ladder energy at the last-step integrals, for a
            partial subspace only.
        baseline_tier: Tier of ``baseline_energy``, as in ``SQDResult``.
        baseline_method: Method of ``baseline_energy``, as in ``SQDResult``.
        active_space: (electrons, orbitals, selection method).
        subspace_dims: (alpha, beta) dimensions of the final set (SQD only).
        full_subspace: True when ``subspace_dims`` spans the full CI space (SQD only).
        sqd_result: ``SQDResult`` of the step that sampled the final set (SQD only).
        parameter_sources: Species name -> (parameter source, PE parameter source).
        pe_options: cppe options.
        wall_s: Wall-clock time of the call (s).
        active_orbitals_lowdin: Active orbitals in the symmetrically orthogonalized AO
            basis, S^(1/2) C_act, shape (n_ao, n_active).
        timings_s: Wall-clock time of each stage (s), summed over both frames when the
            frame loss is requested. A stage that did not run is None. The stages do not
            overlap. ``wall_s`` minus their sum is the time that no stage reports.
        schema_version: ``"embedded.result.v1"``.
        units: Units of the energies, coordinates, densities and times.
        input: Inputs of the call, with the values that took effect.
        resource_domain: Measured (max AO, max PE sites) box that holds the main frame.
        errors: Error terms (Hartree). Only ``solver`` of an SQD run has a value, which
            is ``residual``. The error of fitted integrals is never estimated here.
        versions: Package versions, read during the call. cppe only for PE.
        null_reasons: Dotted path of each null value -> reason. It covers the fields of
            this class and the entries of ``input``, ``errors`` and ``timings_s``.
            ``sqd_result`` has its own ``null_reasons``.
    """

    total_energy: float
    components: Mapping[str, float]
    density_in: np.ndarray
    density_out: np.ndarray
    gamma: np.ndarray
    e_solver: float
    determinants: tuple[np.ndarray, np.ndarray] | None
    determinants_frozen_at: int | None
    freeze_sensitivity_ha: float | None
    freeze_sensitivity_reason: str | None
    sampled_iteration: int | None
    environment_polarization_ha: float | None
    frame: str
    frame_source: str
    frame_loss_ha: float | None
    solver: str
    history: tuple[LoopHistory, ...]
    last_delta_e: float | None
    last_delta_d: float
    single_shot_energy: float | None
    single_shot_density: float | None
    reference_scf_energy: float
    active_space: tuple[int, int, str]
    subspace_dims: tuple[int, int] | None
    full_subspace: bool | None
    sqd_result: Any
    parameter_sources: Mapping[str, tuple[str, str | None]]
    pe_options: Mapping[str, Any] | None
    wall_s: float
    e_t0: float | None = None
    residual: float | None = None
    baseline_energy: float | None = None
    baseline_tier: str | None = None
    baseline_method: str | None = None
    active_orbitals_lowdin: np.ndarray | None = None
    timings_s: Mapping[str, float | None] = field(default_factory=lambda: MappingProxyType({}))
    schema_version: str = RESULT_SCHEMA
    units: Mapping[str, str] = field(default_factory=lambda: UNITS)
    input: EmbeddedInput | None = None
    resource_domain: tuple[int, int] | None = None
    errors: Mapping[str, float | None] = field(default_factory=lambda: MappingProxyType({}))
    versions: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    null_reasons: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))


def _lowdin_active_orbitals(mol: Any, frame_data: FrameData) -> np.ndarray:
    eigenvalues, vectors = np.linalg.eigh(mol.intor_symmetric("int1e_ovlp"))
    root = (vectors * np.sqrt(eigenvalues)) @ vectors.T
    return _read_only(root @ frame_data.active_coeff)


def _checked_subspace(
    problem: EmbeddedProblem, loop: _StageRecord
) -> tuple[tuple[int, int] | None, bool | None]:
    """Return the subspace dimensions and the full-subspace flag of an SQD loop.

    Raises:
        SubspaceDomainError: The set is smaller than the full CI space and
            ``allow_partial_subspace`` is False.
    """
    if problem.solver != "sqd":
        return None, None
    norb = len(problem.frame_data.active_indices)
    dims = tuple(len(s) for s in loop.outputs[-1].determinants)
    full_dims = tuple(math.comb(norb, n) for n in problem.nelec)
    full = dims == full_dims
    if not full and not problem.allow_partial_subspace:
        raise SubspaceDomainError(
            f"SQD subspace {dims} is smaller than the full CI space {full_dims}; "
            "set allow_partial_subspace=True to accept it"
        )
    return dims, full


def _last_step_report(
    problem: EmbeddedProblem, loop: _StageRecord, full: bool | None
) -> tuple[float | None, float | None, Any]:
    """Return E_T0, the residual E_SQD - E_T0 and the baseline result of an SQD loop.

    All three use the integrals of the last step, V(D_in) of that step. The
    baseline runs only for a partial subspace. Other solvers get three Nones.
    """
    if problem.solver != "sqd":
        return None, None, None
    with _stage("environment_operator"):
        v = _environment_operator(problem, loop.d_ins[-1])
    h1, h2, vacuum_core, delta_core = active_integrals(
        problem.mol, problem.frame_data, v, problem.delta_nuclear
    )
    e_core = float(vacuum_core + delta_core)
    with _stage("exact_reference"):
        e_t0 = _solve("casci", h1, h2, e_core, problem.nelec)[0]
    baseline = None
    if not full:
        reference = (problem.reference or ReferenceConfig()).validate()
        cap = _host_cap_mb(reference)
        context = _integral_context(problem, h1, h2, vacuum_core, delta_core)
        with _stage("baseline"):
            baseline = run_reference(
                h1,
                h2,
                e_core,
                norb=h1.shape[0],
                nelec=problem.nelec,
                context=context,
                config=reference,
                seed=0 if problem.seed is None else problem.seed,
                host_available_mb=cap,
                rss_budget_mb=cap,
            )
    return e_t0, loop.outputs[-1].e_solver - e_t0, baseline


def _parameter_sources(environment: MMEnvironment | None) -> Mapping[str, Any]:
    sources: dict[str, tuple[str, str | None]] = {}
    for placed in () if environment is None else environment.molecules:
        species = placed.species
        sources[species.name] = (species.source, None if species.pe is None else species.pe.source)
    return MappingProxyType(sources)


def run_sqd_embedded(
    qm: MoleculeConfig | Sequence[MoleculeConfig],
    *,
    active: ActiveSpaceSpec,
    environment: MMEnvironment | None,
    model: Literal["point_charge", "pe"] | None,
    frame: Literal["vacuum", "relaxed"],
    solver: Literal["hf", "casci", "sqd"],
    report_frame_loss: bool = False,
    pe_options: Mapping[str, Any] | None = None,
    lucj: Any = None,
    reference: Any = None,
    seed: int | None = None,
    allow_partial_subspace: bool = False,
    integrals: IntegralSpec = IntegralSpec.exact(),
    cell: Any = None,
) -> EmbeddedSQDResult:
    """Run the self-consistent embedded active-space workflow.

    The loop of each reference frame runs on one TCSIR execution. By default, the executions stay
    in memory. In a block of ``q2m3.tcsir.execution_factory``, the factory supplies them. Another
    call or another frame on the same execution raises ``RuntimeError``.

    Args:
        qm: QM region; several molecules are joined in input order.
        active: Active-space choice.
        environment: MM environment, or None for ``model=None``.
        model: ``"point_charge"``, ``"pe"`` or None (vacuum).
        frame: Reference frame, ``"vacuum"`` or ``"relaxed"``.
        solver: ``"hf"``, ``"casci"`` or ``"sqd"``.
        report_frame_loss: Also solve the other frame and report E(vacuum) - E(relaxed).
        pe_options: cppe options for the frame, the loop and the environment polarization.
        lucj: LUCJ configuration (SQD only).
        reference: Reference configuration (SQD only).
        seed: Sampling seed (SQD only).
        allow_partial_subspace: Accept an SQD set smaller than the full CI space.
        integrals: Exact or fitted two-electron integrals, for both frames.
        cell: Unit cell. Periodic systems are not supported, so it must be None.

    Returns:
        The ``EmbeddedSQDResult`` of the main frame.

    Raises:
        ValueError: The arguments are not a legal combination,
            ``report_frame_loss`` is True for ``model=None``, or the auxiliary basis
            is unknown or does not cover every element.
        NotImplementedError: ``cell`` is not None. Checked before any SCF.
        SubspaceDomainError: The SQD set is not the full CI space and
            ``allow_partial_subspace`` is False.
        PELoopConvergenceError: The polarizable loop did not converge.
        FrameConvergenceError: The frame SCF did not converge.
        InducedDipoleConvergenceError: cppe did not converge the induced dipoles.
        ImportError: ``model="pe"`` and the polarizable-embedding backend is missing.
        ResourceModelDomainError: The AO and PE site counts are outside the measured
            domain of the integral method. Exact integrals: the process tree RSS
            reaches 12288 MB. Density fitting: the estimated memory exceeds a limit,
            or PySCF stored the fitted tensor on disk.
        ReferenceTimeoutError: The SQD worker exceeds the wall budget.
        ResourceLimitError: The SQD worker exceeds the memory budget.
        RuntimeError: ``solver="sqd"``, and ffsim already started its thread pool in
            this process.
    """
    start = time.perf_counter()
    if model == "pe":
        check_pe_environment()
    if report_frame_loss and model is None:
        raise ValueError("report_frame_loss=True needs an environment model, got model=None")
    qm = qm if isinstance(qm, MoleculeConfig) else _merge_qm(list(qm))
    samples = solver == "sqd"
    record = EmbeddedInput(
        qm=qm,
        active=active,
        environment=environment,
        cell=cell,
        model=model,
        frame=frame,
        solver=solver,
        integrals=integrals,
        report_frame_loss=report_frame_loss,
        pe_options=pe_options,
        lucj=(lucj or LUCJConfig()) if samples else None,
        reference=(reference or ReferenceConfig()) if samples else None,
        seed=(0 if seed is None else seed) if samples else None,
        allow_partial_subspace=allow_partial_subspace if samples else None,
    )
    kwargs = dict(
        active=active,
        environment=environment,
        model=model,
        solver=solver,
        pe_options=pe_options,
        lucj=lucj,
        reference=reference,
        seed=seed,
        allow_partial_subspace=allow_partial_subspace,
        integrals=integrals,
    )
    with _stage_clock() as clock:
        problem = build_embedded_problem(qm, frame=frame, **kwargs)
        loop = _run_program(problem)
        dims, full = _checked_subspace(problem, loop)
        e_t0, residual, baseline = _last_step_report(problem, loop, full)
        frame_loss = None
        if report_frame_loss:
            other = "relaxed" if frame == "vacuum" else "vacuum"
            other_problem = build_embedded_problem(qm, frame=other, **kwargs)
            other_loop = _run_program(other_problem)
            _checked_subspace(other_problem, other_loop)
            energies = {frame: loop.outputs[-1].e_total, other: other_loop.outputs[-1].e_total}
            frame_loss = energies["vacuum"] - energies["relaxed"]
        e_pol = None
        if model == "pe":
            with _stage("environment_polarization"):
                e_pol = float(
                    polarizable_embedding.environment_polarization(
                        problem.pe_potential, problem.pe_options
                    )
                )
    is_sqd = isinstance(loop, _SQDRecord)
    stages = (loop.phase1, loop) if is_sqd and loop.determinants_frozen_at else (loop,)
    last = loop.outputs[-1]
    fd = problem.frame_data
    values = dict(
        total_energy=last.e_total,
        components=last.components,
        density_in=_read_only(loop.d_ins[-1]),
        density_out=last.d_out,
        gamma=last.gamma,
        e_solver=last.e_solver,
        determinants=last.determinants,
        determinants_frozen_at=loop.determinants_frozen_at if is_sqd else None,
        freeze_sensitivity_ha=loop.freeze_sensitivity_ha if is_sqd else None,
        freeze_sensitivity_reason=loop.freeze_sensitivity_reason if is_sqd else None,
        sampled_iteration=loop.sampled_iteration if is_sqd else None,
        environment_polarization_ha=e_pol,
        frame=frame,
        frame_source=fd.frame_source,
        frame_loss_ha=frame_loss,
        solver=solver,
        history=tuple(_history(stage) for stage in stages),
        last_delta_e=loop.last_delta_e,
        last_delta_d=loop.delta_d[-1],
        single_shot_energy=loop.single_shot_energy,
        single_shot_density=loop.single_shot_density,
        reference_scf_energy=fd.scf_energy,
        active_space=(sum(problem.nelec), len(fd.active_indices), active.method),
        subspace_dims=dims,
        full_subspace=full,
        sqd_result=loop.sampled_result if is_sqd else None,
        parameter_sources=_parameter_sources(environment),
        pe_options=problem.pe_options,
        wall_s=time.perf_counter() - start,
        e_t0=e_t0,
        residual=residual,
        baseline_energy=None if baseline is None else baseline.energy,
        baseline_tier=None if baseline is None else baseline.tier,
        baseline_method=None if baseline is None else baseline.method,
        active_orbitals_lowdin=_lowdin_active_orbitals(problem.mol, fd),
        timings_s=MappingProxyType(clock.seconds),
        schema_version=RESULT_SCHEMA,
        units=UNITS,
        input=record,
        resource_domain=problem.resource_domain,
        errors=error_terms(residual),
        versions=package_versions(model),
    )
    return EmbeddedSQDResult(**values, null_reasons=null_reasons(values))


def _energy(label: str, value_ha: float | None) -> str:
    """One energy line in Hartree, with the explicit kcal/mol conversion when it exists."""
    if value_ha is None:
        return f"- {label}: n/a"
    return f"- {label}: {value_ha:.8f} Ha ({value_ha * HARTREE_TO_KCAL_MOL:.9f} kcal/mol)"


def _required_sqd_values(result: EmbeddedSQDResult) -> dict[str, Any]:
    """Return the SQD values that the report needs; raise when one is missing."""
    values = {
        "full_subspace": result.full_subspace,
        "e_t0": result.e_t0,
        "residual": result.residual,
        "seed": getattr(result.sqd_result, "seed", None),
    }
    if result.full_subspace is False:
        values["baseline_energy"] = result.baseline_energy
    missing = [name for name, value in values.items() if value is None]
    if missing:
        raise ValueError(f"SQD report is missing required fields: {missing}")
    return values


def render_embedded_report(result: EmbeddedSQDResult) -> str:
    """Render a Markdown report of one ``run_sqd_embedded`` result.

    Energies are shown in Hartree. Energy differences also show the value in
    kcal/mol, converted with ``q2m3.constants.HARTREE_TO_KCAL_MOL``.

    Args:
        result: Output of ``run_sqd_embedded``.

    Returns:
        Markdown text.

    Raises:
        ValueError: An SQD result has no full-subspace flag, E_T0, residual or seed;
            a partial-subspace SQD result has no baseline energy; or the text contains
            a term from ``q2m3.constants.BANNED_TERMS`` (case-insensitive).
    """
    electrons, orbitals, method = result.active_space
    lines = ["## Embedded active-space run", "", "### Parameter sources", ""]
    for name, (source, pe_source) in result.parameter_sources.items():
        lines.append(f"- {name}: {source}; PE {pe_source or 'none'}")
    lines += [
        "",
        "### Setup",
        "",
        f"- Frame: {result.frame} ({result.frame_source})",
        f"- Active space: {electrons} electrons, {orbitals} orbitals ({method})",
        f"- Solver: {result.solver}",
        f"- cppe options: {dict(result.pe_options or {})}",
        f"- Loop iterations: {sum(len(stage.energies) for stage in result.history)}",
        f"- Wall clock: {result.wall_s:.1f} s",
        "",
        "### Energies",
        "",
        f"- Total energy: {result.total_energy:.8f} Ha",
        f"- Reference SCF energy: {result.reference_scf_energy:.8f} Ha",
        *(f"- Component {k}: {v:.8f} Ha" for k, v in result.components.items()),
        _energy("Environment polarization", result.environment_polarization_ha),
        _energy("Frame loss E(vacuum) - E(relaxed)", result.frame_loss_ha),
        _energy("Self-consistent - single shot energy", result.single_shot_energy),
    ]
    if result.solver == "sqd":
        values = _required_sqd_values(result)
        lines += [
            "",
            "### SQD",
            "",
            f"- Subspace dimensions: {result.subspace_dims}",
            f"- Full subspace: {values['full_subspace']}",
            f"- SQD seed: {values['seed']}",
            f"- E_solver (SQD): {result.e_solver:.8f} Ha",
            f"- E_T0 (exact CASCI): {values['e_t0']:.8f} Ha",
            _energy("Residual E_SQD - E_T0", values["residual"]),
        ]
        if not values["full_subspace"]:
            lines.append(
                f"- Baseline: {values['baseline_energy']:.8f} Ha "
                f"(tier {result.baseline_tier}, method {result.baseline_method})"
            )
    text = "\n".join(lines) + "\n"
    folded = text.casefold()
    found = [term for term in BANNED_TERMS if term.casefold() in folded]
    if found:
        raise ValueError(f"embedded report contains banned terms: {found}")
    return text

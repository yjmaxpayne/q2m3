# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""Monte Carlo solvation driven by sample-based quantum diagonalization (SQD).

Each Monte Carlo trial calls the SQD solver with the current MM point charges.
The Metropolis acceptance energy is ``E_sqd + E_mm(sol-sol) + E_LJ(QM-MM)``.
This entry point is independent of the QPE workflow in ``run_solvation``.
The SQD backend loads only when a step runs, so importing this module needs
no optional extra.
"""

from __future__ import annotations

import os
import platform
import resource
import time
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from q2m3.constants import BANNED_TERMS, BOLTZMANN_CONSTANT

from .analysis import detect_equilibration
from .energy import StepResult
from .mc_loop import MCResult, create_mc_loop
from .solvent import (
    TIP3P_SPECIES,
    SolventMolecule,
    compute_mm_energy,
    environment_from_states,
    get_mm_embedding_data,
    initialize_solvent_ring,
    model_from_species,
    molecules_to_state_array,
    qm_mm_lj_energy,
    state_array_to_molecules,
    validate_qm_mm_lj_elements,
)

if TYPE_CHECKING:
    import q2m3.molecule
    from q2m3.environment import SolventSpecies
    from q2m3.interfaces.embedded_frame import ActiveSpaceSpec

FULL_SUBSPACE_STATEMENT = (
    "In this domain SQD equals exact diagonalization; the sampler adds no information "
    "beyond CASCI."
)
"""Summary statement for runs where every SQD subspace spans the full CI space."""

THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
"""Environment variables that must equal ``"1"`` before an SQD run."""

ENERGY_MODEL = "E_sqd + E_mm(sol-sol) + E_LJ(QM-MM)"
LJ_MODEL = "QM-MM Lennard-Jones, Lorentz-Berthelot rules, QM_MM_LJ_PARAMETERS + TIP3P sites"
FULL_SUBSPACE_DOMAIN = "full_subspace_exact_diagonalization"
PARTIAL_SUBSPACE_DOMAIN = "partial_subspace"
_EMBEDDING_MODES = ("diagonal", "full_oneelectron")
_MODELS = ("point_charge", "pe")
_FRAMES = ("vacuum", "relaxed")
_LEGAL_ROWS = frozenset(
    {("diagonal", "point_charge", "vacuum")}
    | {("full_oneelectron", model, frame) for model in _MODELS for frame in _FRAMES}
)
"""Legal ``(embedding_mode, model, frame)`` rows of ``SQDSolvationConfig``."""
_CURVE_POINTS = 256
ACTIVE_SPACE_SWITCH_LIMIT = 0.9
ACTIVE_SPACE_WARNING_LIMIT = 0.999
NO_TRACKING_STATEMENT = (
    "not tracked: the run_sqd route uses fixed vacuum orbitals of the rigid QM region"
)
PARTITION_GUARD_STATEMENT = (
    "each trial passes the QM-MM partition check (1.2 x covalent radii) before the solver; "
    "a failed trial is rejected without a solver call, with infinite acceptance energy"
)
NO_PARTITION_GUARD_STATEMENT = "not checked: the run_sqd route has no QM-MM partition check"


def __getattr__(name: str) -> Any:
    """Load ``SubspaceDomainError`` on first access, so importing this module loads no backend."""
    if name == "SubspaceDomainError":
        from q2m3.sqd.exceptions import SubspaceDomainError

        return SubspaceDomainError
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass(frozen=True)
class SQDSolvationConfig:
    """Settings for an SQD-driven Monte Carlo solvation run.

    The step and temperature defaults match ``SolvationConfig``. The object
    satisfies the settings protocol of ``create_mc_loop``.

    Attributes:
        molecule: QM solute (``q2m3.molecule.MoleculeConfig``). Coordinates in Angstrom.
        n_waters: Number of solvent molecules (the name is kept for the loop protocol).
        n_mc_steps: Number of Monte Carlo steps after the initial evaluation.
        temperature: Temperature in Kelvin.
        translation_step: Maximum water translation per step in Angstrom.
        rotation_step: Maximum water rotation per step in radians.
        initial_water_distance: Radius of the initial water ring in Angstrom.
        random_seed: Seed for the initial ring orientations and the Monte Carlo RNG.
        embedding_mode: MM embedding passed to the SQD solver.
        sqd_seed: SQD sampling seed. Every step uses the same value.
        lucj: LUCJ ansatz settings (``q2m3.sqd.LUCJConfig``), or None for defaults.
        reference: Classical reference settings (``q2m3.sqd.ReferenceConfig``),
            or None for defaults.
        allow_partial_subspace: If False, a step whose SQD subspace is smaller
            than the full CI space raises ``SubspaceDomainError``.
        solvent: Solvent species (``q2m3.environment.SolventSpecies``).
        model: QM-MM model, ``"point_charge"`` or ``"pe"`` (needs PE parameters).
        frame: Orbital frame, ``"vacuum"`` or ``"relaxed"``.
        pe_options: cppe options; only for ``model="pe"``.
        active: Active space (``ActiveSpaceSpec``), or None for the contiguous
            window of ``molecule``.

    With ``active=None``, ``model="point_charge"`` and ``frame="vacuum"`` each step
    calls ``q2m3.sqd.run_sqd``. Every other setting calls ``q2m3.sqd.run_sqd_embedded``.
    """

    molecule: q2m3.molecule.MoleculeConfig
    n_waters: int = 8
    n_mc_steps: int = 500
    temperature: float = 300.0
    translation_step: float = 0.3
    rotation_step: float = 0.2618
    initial_water_distance: float = 3.5
    random_seed: int = 42
    embedding_mode: Literal["diagonal", "full_oneelectron"] = "full_oneelectron"
    sqd_seed: int = 0
    lucj: LUCJConfig | None = None  # noqa: F821
    reference: ReferenceConfig | None = None  # noqa: F821
    allow_partial_subspace: bool = False
    solvent: SolventSpecies = TIP3P_SPECIES
    model: Literal["point_charge", "pe"] = "point_charge"
    frame: Literal["vacuum", "relaxed"] = "vacuum"
    pe_options: Mapping[str, Any] | None = None
    active: ActiveSpaceSpec | None = None

    @property
    def uses_run_sqd(self) -> bool:
        """True if each step calls ``run_sqd``; False if it calls ``run_sqd_embedded``."""
        return self.active is None and self.model == "point_charge" and self.frame == "vacuum"

    @property
    def kt(self) -> float:
        """Thermal energy k_B * T in Hartree."""
        return BOLTZMANN_CONSTANT * self.temperature

    @property
    def acceptance_uses_hf_reference(self) -> bool:
        """Always False: the acceptance energy uses the SQD energy."""
        return False

    def validate(self) -> SQDSolvationConfig:
        """Check the settings and the runtime environment.

        Returns:
            This configuration.

        Raises:
            ValueError: If a count, step, distance or temperature is not positive,
                if ``embedding_mode``, ``model`` or ``frame`` is unknown, if the
                ``(embedding_mode, model, frame)`` row is not legal (``"diagonal"``
                needs ``"point_charge"`` and ``"vacuum"``), if ``active`` is set with
                ``"diagonal"``, if ``model="pe"`` and the solvent has no PE parameters,
                if ``pe_options`` is set without ``model="pe"``, if an element has no QM-MM
                Lennard-Jones parameters, if no solute atom has epsilon > 0,
                if the platform is not Linux x86_64,
                or if a thread variable in ``THREAD_VARIABLES`` is not ``"1"``.
        """
        for name in (
            "n_waters",
            "n_mc_steps",
            "temperature",
            "translation_step",
            "rotation_step",
            "initial_water_distance",
        ):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)!r}")
        if self.embedding_mode not in _EMBEDDING_MODES:
            raise ValueError(
                f"embedding_mode must be one of {_EMBEDDING_MODES}, got {self.embedding_mode!r}"
            )
        if self.model not in _MODELS:
            raise ValueError(f"model must be one of {_MODELS}, got {self.model!r}")
        if self.frame not in _FRAMES:
            raise ValueError(f"frame must be one of {_FRAMES}, got {self.frame!r}")
        if (self.embedding_mode, self.model, self.frame) not in _LEGAL_ROWS:
            raise ValueError(
                "diagonal embedding requires model='point_charge' and frame='vacuum', got "
                f"model={self.model!r}, frame={self.frame!r}"
            )
        if self.active is not None and self.embedding_mode != "full_oneelectron":
            raise ValueError(
                "an active space requires embedding_mode='full_oneelectron', "
                f"got {self.embedding_mode!r}"
            )
        if self.model == "pe" and self.solvent.pe is None:
            raise ValueError(
                f"model='pe' needs PE parameters; solvent {self.solvent.name!r} "
                "has no PE parameters"
            )
        if self.pe_options is not None and self.model != "pe":
            raise ValueError(f"pe_options requires model='pe', got model={self.model!r}")
        validate_qm_mm_lj_elements(self.molecule.symbols)
        if platform.system() != "Linux" or platform.machine() != "x86_64":
            raise ValueError("SQD Monte Carlo solvation requires Linux x86_64")
        for name in THREAD_VARIABLES:
            if os.environ.get(name) != "1":
                raise ValueError(f"SQD requires {name}=1 before interpreter start")
        return self


@dataclass(frozen=True)
class SQDMCResult:
    """Result of ``run_sqd_solvation``.

    Attributes:
        mc: Monte Carlo result with the per-step decisions and step results.
        initial_step: Step result of the initial solvent configuration.
        sqd_results: SQD result (``q2m3.sqd.SQDResult``) of every Monte Carlo trial.
            None for a trial that the QM-MM partition check rejected. The
            ``unique_dets_vs_shots`` curve of each kept result, and of the inner
            ``sqd_result`` of an embedded result, holds at most 256 log-spaced
            points of the solver curve, first and last point included.
        accepted: Metropolis decision of every step, shape (n_mc_steps,).
        min_qm_mm_A: Nearest QM-MM atom distance in Angstrom of the configuration
            after each step's decision, shape (n_mc_steps,).
        gap_warnings: One entry per pair of adjacent accepted states whose gap
            ``sqd_energy - baseline_energy`` changes by more than kT. Filled only
            when partial subspaces are allowed.
        provenance: Domain, energy model, seeds, embedding mode and thread settings.
        active_space_overlap: Minimum singular value of the overlap between the active
            orbitals of each trial and of the last accepted state before it, shape
            (n_mc_steps,). None for the ``run_sqd`` route, whose orbitals do not change.
        loop_iterations: Steps of the self-consistent embedding loop of each trial,
            summed over all stages, shape (n_mc_steps,). None for the ``run_sqd`` route.
        peak_rss_mb: Peak resident set size in MB after each trial, shape (n_mc_steps,):
            the larger of this process and its largest waited-for child process. The
            value is a high-water mark since process start, so it never decreases.
        guard_rejected: True for each trial that the QM-MM partition check rejected
            before the solver, shape (n_mc_steps,). None for the ``run_sqd`` route.
    """

    mc: MCResult
    initial_step: StepResult
    sqd_results: tuple[Any, ...]
    accepted: np.ndarray
    min_qm_mm_A: np.ndarray
    gap_warnings: tuple[dict[str, float], ...] = ()
    provenance: dict[str, Any] = field(default_factory=dict)
    active_space_overlap: np.ndarray | None = None
    loop_iterations: np.ndarray | None = None
    peak_rss_mb: np.ndarray = field(default_factory=lambda: np.zeros(0))
    guard_rejected: np.ndarray | None = None


def _peak_rss_mb() -> float:
    # Linux reports ru_maxrss in KiB.
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return max(own, children) / 1024.0


def create_sqd_step_callback(
    config: SQDSolvationConfig,
    *,
    solver: Callable[..., Any] | None = None,
) -> Callable[[np.ndarray, np.ndarray], StepResult]:
    """Create a Monte Carlo step callback that evaluates the QM energy with SQD.

    Args:
        config: Run settings.
        solver: Callable with the signature of the entry that ``config`` selects:
            ``q2m3.sqd.run_sqd`` if ``config.uses_run_sqd``, else
            ``q2m3.sqd.run_sqd_embedded``. None loads that entry from the ``sqd`` extra.

    Returns:
        Callback ``(solvent_states, qm_coords) -> StepResult``. The embedded entry
        always uses the coordinates of ``config.molecule``. ``qm_coords`` can be
        flat or of shape (n_qm, 3), in Angstrom. Exceptions from the solver
        propagate unchanged. The kept SQD result has its ``unique_dets_vs_shots``
        curve reduced to at most 256 log-spaced points, including the first and
        last points. All other fields are unchanged.

    Raises:
        ImportError: If ``solver`` is None and the ``sqd`` extra is not installed.
    """
    if not config.uses_run_sqd:
        return _embedded_step_callback(config, solver)
    solve: Callable[..., Any]
    if solver is None:
        from q2m3.sqd import run_sqd as solve
    else:
        solve = solver

    molecule = config.molecule
    symbols = list(molecule.symbols)
    solvent_model = model_from_species(config.solvent)

    def step(solvent_states: np.ndarray, qm_coords: np.ndarray) -> StepResult:
        """Evaluate one solvent configuration.

        Raises:
            RuntimeError: If the SQD run did not complete with a finite energy.
            SubspaceDomainError: If the subspace is partial and not allowed.
        """
        start = time.perf_counter()
        qm = np.asarray(qm_coords, dtype=np.float64).reshape(-1, 3)
        molecules = state_array_to_molecules(solvent_model, solvent_states)
        mm_coords, _ = get_mm_embedding_data(molecules)
        _, mm_charges = environment_from_states(config.solvent, solvent_states).qmmm_charges()

        solver_start = time.perf_counter()
        result = solve(
            symbols,
            qm,
            active_electrons=molecule.active_electrons,
            active_orbitals=molecule.active_orbitals,
            charge=molecule.charge,
            basis=molecule.basis,
            lucj=config.lucj,
            reference=config.reference,
            mm_charges=mm_charges,
            mm_coords=mm_coords,
            embedding_mode=config.embedding_mode,
            seed=config.sqd_seed,
            verbose=False,
        )
        solver_time = time.perf_counter() - solver_start

        energy = result.sqd_energy
        if result.status != "completed" or energy is None or not np.isfinite(energy):
            raise RuntimeError(
                f"SQD step did not complete: status={result.status!r}, sqd_energy={energy!r}"
            )
        if not config.allow_partial_subspace and result.subspace_dim != result.full_ci_dim:
            from q2m3.sqd.exceptions import SubspaceDomainError

            raise SubspaceDomainError(
                f"SQD subspace dimension {result.subspace_dim} is smaller than the full CI "
                f"dimension {result.full_ci_dim}. Set allow_partial_subspace=True to accept it."
            )

        e_mm_sol_sol = compute_mm_energy(molecules)
        e_qmmm_vdw = qm_mm_lj_energy(symbols, qm, molecules)
        return StepResult(
            e_qpe=float(energy),
            e_mm_sol_sol=e_mm_sol_sol,
            e_hf_ref=result.hf_energy,
            callback_time=time.perf_counter() - start,
            qpe_time=solver_time,
            quantum_method="sqd",
            e_qmmm_vdw=e_qmmm_vdw,
            sqd_result=_with_short_curve(result),
        )

    return step


def _embedded_step_callback(
    config: SQDSolvationConfig, solver: Callable[..., Any] | None
) -> Callable[[np.ndarray, np.ndarray], StepResult]:
    solve: Callable[..., Any]
    if solver is None:
        from q2m3.sqd import run_sqd_embedded

        solve = run_sqd_embedded
    else:
        solve = solver
    from q2m3.interfaces.embedded_frame import ActiveSpaceSpec

    molecule = config.molecule
    symbols = list(molecule.symbols)
    solvent_model = model_from_species(config.solvent)
    active = config.active
    if active is None:
        active = ActiveSpaceSpec.contiguous(molecule.active_electrons, molecule.active_orbitals)

    def step(solvent_states: np.ndarray, qm_coords: np.ndarray) -> StepResult:
        """Evaluate one solvent configuration with the embedded workflow.

        Raises:
            RuntimeError: If the total energy is not finite, or if ``model="pe"`` and
                the environment-only polarization is missing or not finite.
        """
        start = time.perf_counter()
        qm = np.asarray(qm_coords, dtype=np.float64).reshape(-1, 3)
        molecules = state_array_to_molecules(solvent_model, solvent_states)
        solver_start = time.perf_counter()
        result = solve(
            molecule,
            active=active,
            environment=environment_from_states(config.solvent, solvent_states),
            model=config.model,
            frame=config.frame,
            solver="sqd",
            pe_options=config.pe_options,
            lucj=config.lucj,
            reference=config.reference,
            seed=config.sqd_seed,
            allow_partial_subspace=config.allow_partial_subspace,
        )
        solver_time = time.perf_counter() - solver_start
        energy = result.total_energy
        if energy is None or not np.isfinite(energy):
            raise RuntimeError(f"embedded SQD step has a non-finite energy: {energy!r}")
        if config.model == "pe":
            # The environment-only polarization depends only on the MM configuration.
            e_pol = result.environment_polarization_ha
            if e_pol is None or not np.isfinite(e_pol):
                raise RuntimeError(
                    f"PE step has no finite environment-only polarization: {e_pol!r}"
                )
            energy = energy - e_pol
        return StepResult(
            e_qpe=float(energy),
            e_mm_sol_sol=compute_mm_energy(molecules),
            e_hf_ref=result.reference_scf_energy,
            callback_time=time.perf_counter() - start,
            qpe_time=solver_time,
            quantum_method="sqd",
            e_qmmm_vdw=qm_mm_lj_energy(symbols, qm, molecules),
            sqd_result=_with_short_nested_curve(result),
        )

    return step


def _parameter_sets(config: SQDSolvationConfig) -> dict[str, str]:
    species = config.solvent
    if config.model == "pe" and species.pe is not None:
        quantum = (
            f"{species.name} PE parameters ({species.pe.source}); "
            "E(QM+PE) - E_pol(environment only)"
        )
    else:
        source = species.pe.source if species.pe is not None else species.source
        quantum = f"{species.name} QM-MM point charges ({source})"
    return {
        "quantum": quantum,
        "solvent_solvent": f"{species.name} classical charges and site LJ ({species.source})",
        "qm_mm_lj": LJ_MODEL,
    }


def _with_short_curve(result: Any) -> Any:
    # A full curve holds one point per shot (about 9 MB); a run keeps one result per step.
    curve = getattr(result, "unique_dets_vs_shots", None)
    if curve is None or len(curve) <= _CURVE_POINTS:
        return result
    picks = np.unique(np.rint(np.geomspace(1, len(curve), _CURVE_POINTS)).astype(int) - 1)
    return replace(result, unique_dets_vs_shots=tuple(curve[i] for i in picks))


def _with_short_nested_curve(result: Any) -> Any:
    # The embedded result keeps the inner SQD result, whose curve dominates its size.
    inner = getattr(result, "sqd_result", None)
    short = _with_short_curve(inner)
    return result if short is inner else replace(result, sqd_result=short)


def _partition_guard(config: SQDSolvationConfig) -> Callable[[np.ndarray], None] | None:
    """Return the QM-MM partition check of the embedded route, or None for ``run_sqd``.

    The check uses the same MM sites as ``build_embedded_problem``: the PE sites for
    ``model="pe"`` and the solvent atoms for ``model="point_charge"``.
    """
    if config.uses_run_sqd:
        return None
    from q2m3.sqd.embedded import _check_partition

    def check(solvent_states: np.ndarray) -> None:
        environment = environment_from_states(config.solvent, solvent_states)
        if config.model == "pe":
            potential = environment.pe_potential()
            _check_partition(config.molecule, potential.symbols, potential.coords)
        else:
            symbols = [s for mol in environment.molecules for s in mol.species.symbols]
            _check_partition(config.molecule, symbols, environment.qmmm_charges()[0])

    return check


def _guard_rejected_step(callback_time: float) -> StepResult:
    # Infinite acceptance energy: Metropolis draws its random number and always rejects.
    return StepResult(
        e_qpe=float("inf"),
        e_mm_sol_sol=0.0,
        e_hf_ref=float("inf"),
        callback_time=callback_time,
        qpe_time=0.0,
        quantum_method="sqd",
    )


def _min_qm_mm_distance(qm_coords: np.ndarray, molecules: list[SolventMolecule]) -> float:
    mm_coords, _ = get_mm_embedding_data(molecules)
    return float(np.linalg.norm(qm_coords[:, None, :] - mm_coords[None, :, :], axis=-1).min())


def _track_active_space(
    initial: Any, sqd_results: tuple[Any, ...], accepted: np.ndarray
) -> np.ndarray:
    """Return the active-space overlap of every trial with the last accepted state.

    Raises:
        ActiveSpaceSwitchError: If an overlap is below ``ACTIVE_SPACE_SWITCH_LIMIT``
            or is not a number.
    """
    from q2m3.sqd.exceptions import ActiveSpaceSwitchError

    reference = initial.active_orbitals_lowdin
    overlaps = np.empty(len(sqd_results))
    for index, (is_accepted, result) in enumerate(zip(accepted, sqd_results, strict=True)):
        if result is None:  # rejected by the partition check, never accepted
            overlaps[index] = np.nan
            continue
        current = result.active_orbitals_lowdin
        overlap = float(np.linalg.svd(reference.T @ current, compute_uv=False).min())
        overlaps[index] = overlap
        if not overlap >= ACTIVE_SPACE_SWITCH_LIMIT:
            raise ActiveSpaceSwitchError(
                f"Monte Carlo step {index} changed the active space: minimum singular "
                f"value {overlap!r} is below {ACTIVE_SPACE_SWITCH_LIMIT}"
            )
        if overlap < ACTIVE_SPACE_WARNING_LIMIT:
            warnings.warn(
                f"Monte Carlo step {index} rotated the active space: minimum singular "
                f"value {overlap!r} is below {ACTIVE_SPACE_WARNING_LIMIT}",
                RuntimeWarning,
                stacklevel=3,
            )
        if is_accepted:
            reference = current
    return overlaps


def _gap(result: Any, embedded: bool) -> float:
    if not embedded:
        return result.sqd_energy - result.baseline_energy
    # The embedded workflow runs the baseline only for a partial subspace.
    baseline = result.baseline_energy if result.baseline_energy is not None else result.e_t0
    return result.e_solver - baseline


def _gap_warnings(
    initial: Any, sqd_results: tuple[Any, ...], accepted: np.ndarray, kt: float, embedded: bool
) -> list[dict[str, float]]:
    warnings = []
    previous = _gap(initial, embedded)
    for index, (is_accepted, result) in enumerate(zip(accepted, sqd_results, strict=True)):
        if not is_accepted:
            continue
        gap = _gap(result, embedded)
        if abs(gap - previous) > kt:
            warnings.append({"step": index, "previous_gap_ha": previous, "gap_ha": gap})
        previous = gap
    return warnings


def run_sqd_solvation(
    config: SQDSolvationConfig,
    *,
    solver: Callable[..., Any] | None = None,
) -> SQDMCResult:
    """Run Monte Carlo solvation with SQD energies of the QM region.

    The initial water ring reseeds the global ``np.random`` state with
    ``config.random_seed``. The Monte Carlo loop uses its own generator.

    Args:
        config: Run settings.
        solver: Callable with the signature of the entry that ``config`` selects
            (see ``create_sqd_step_callback``). None loads that entry from the ``sqd`` extra.

    Returns:
        Per-step SQD results, Monte Carlo decisions and run provenance. With
        ``model="pe"`` the quantum term of each step is E(QM+PE) minus the
        environment-only polarization of the same configuration. The solvent-solvent
        term always uses the classical charges and site LJ of ``config.solvent``.
        ``provenance["parameter_sets"]`` names the parameters of each term.

    Raises:
        ValueError: If ``config.validate()`` fails, or if the embedded route has an
            initial configuration that fails the QM-MM partition check.
        SubspaceDomainError: If a step has a partial subspace that is not allowed.
            The initial configuration is checked before the first Monte Carlo step.
        RuntimeError: If an SQD step does not complete with a finite energy.
        ActiveSpaceSwitchError: If the embedded route has a step whose active-space
            overlap with the last accepted state is below 0.9. The check runs after
            the Monte Carlo loop. An overlap in [0.9, 0.999) emits a ``RuntimeWarning``.
        ImportError: If ``solver`` is None and the ``sqd`` extra is not installed.

    Every exception from the solver, the SCF, the PE loop or the induced dipoles
    stops the run. A failed step is never counted as a rejected move. On the embedded
    route, a trial that fails the QM-MM partition check is the only exception: the
    solver is not called and Metropolis rejects the trial (``guard_rejected``).
    """
    config.validate()
    qm_coords = np.asarray(config.molecule.coords_array, dtype=np.float64)
    solvent_model = model_from_species(config.solvent)
    molecules = initialize_solvent_ring(
        solvent_model,
        config.n_waters,
        qm_coords.mean(axis=0),
        config.initial_water_distance,
        config.random_seed,
    )
    initial_states = molecules_to_state_array(molecules)
    step = create_sqd_step_callback(config, solver=solver)
    guard = _partition_guard(config)
    peak_rss: list[float] = []
    guard_rejected: list[bool] = []

    def recorded_step(solvent_states: np.ndarray, qm: np.ndarray) -> StepResult:
        start = time.perf_counter()
        rejected = False
        if guard is not None:
            try:
                guard(solvent_states)
            except ValueError:
                rejected = True
        if rejected:
            result = _guard_rejected_step(time.perf_counter() - start)
        else:
            result = step(solvent_states, qm)
        guard_rejected.append(rejected)
        peak_rss.append(_peak_rss_mb())
        return result

    if guard is not None:
        guard(initial_states)
    initial_step = step(initial_states, qm_coords.flatten())
    mc = create_mc_loop(config, recorded_step)(
        initial_states,
        qm_coords.flatten(),
        config.random_seed,
        initial_step.acceptance_energy(config.acceptance_uses_hf_reference),
    )

    sqd_results = tuple(r.sqd_result for r in mc.step_results)
    min_qm_mm = np.array(
        [
            _min_qm_mm_distance(qm_coords, state_array_to_molecules(solvent_model, states))
            for states in mc.trajectory_solvent_states
        ]
    )
    all_results: tuple[Any, ...] = (initial_step.sqd_result, *sqd_results)
    if config.uses_run_sqd:
        full = all(r.subspace_dim == r.full_ci_dim for r in all_results)
    else:
        full = all(r.full_subspace for r in all_results if r is not None)
    overlaps = None
    loop_iterations = None
    if not config.uses_run_sqd:
        overlaps = _track_active_space(initial_step.sqd_result, sqd_results, mc.accepted)
        loop_iterations = np.array(
            [
                0 if r is None else sum(len(stage.energies) for stage in r.history)
                for r in sqd_results
            ],
            dtype=int,
        )
    gap_warnings = []
    if config.allow_partial_subspace:
        gap_warnings = _gap_warnings(
            initial_step.sqd_result, sqd_results, mc.accepted, config.kt, not config.uses_run_sqd
        )

    provenance = {
        "domain": FULL_SUBSPACE_DOMAIN if full else PARTIAL_SUBSPACE_DOMAIN,
        "energy_model": ENERGY_MODEL,
        "lj_model": LJ_MODEL,
        "sqd_seed": config.sqd_seed,
        "random_seed": config.random_seed,
        "embedding_mode": config.embedding_mode,
        "parameter_sets": _parameter_sets(config),
        "active_space_tracking": (
            NO_TRACKING_STATEMENT if config.uses_run_sqd else "minimum singular value per step"
        ),
        "partition_guard": (
            NO_PARTITION_GUARD_STATEMENT if config.uses_run_sqd else PARTITION_GUARD_STATEMENT
        ),
        **{name: os.environ.get(name) for name in THREAD_VARIABLES},
    }
    return SQDMCResult(
        mc=mc,
        initial_step=initial_step,
        sqd_results=sqd_results,
        accepted=mc.accepted,
        min_qm_mm_A=min_qm_mm,
        gap_warnings=tuple(gap_warnings),
        provenance=provenance,
        active_space_overlap=overlaps,
        loop_iterations=loop_iterations,
        peak_rss_mb=np.array(peak_rss),
        guard_rejected=None if guard is None else np.array(guard_rejected, dtype=bool),
    )


def _format_delta(delta: float | None) -> str:
    return "n/a" if delta is None else f"{delta:.2f}"


def _step_delta(sqd: Any) -> str:
    # SQDResult carries delta_mHa. EmbeddedSQDResult carries the solver energy and
    # the baseline at the same integrals, both without the PE correction.
    if hasattr(sqd, "delta_mHa"):
        return _format_delta(sqd.delta_mHa)
    if sqd.baseline_energy is None:
        return "-"
    return _format_delta(1000 * (sqd.e_solver - sqd.baseline_energy))


def _drift_diagnostic(quantum_energies: np.ndarray) -> str:
    # Trials rejected by the partition check carry a non-finite energy.
    energies = np.asarray(quantum_energies, dtype=float)
    drift = detect_equilibration(energies[np.isfinite(energies)])
    if drift is None:
        return "fewer than 10 finite energies"
    return (
        f"drift {drift.qpe_drift_mha:.3f} mHa over {drift.n_windows} windows, "
        f"monotonic {'yes' if drift.is_monotonic else 'no'}"
    )


def render_sqd_mc_summary(result: SQDMCResult) -> str:
    """Render a Markdown summary of an SQD Monte Carlo run.

    The summary lists the acceptance rate, the step count, the smallest nearest
    QM-MM distance of the configurations kept after each step, the charge sets, seeds,
    loop iterations, wall clock, the ``detect_equilibration`` drift of the finite trial
    energies, and per step the SQD error in mHa against the classical baseline with the
    baseline tier and method ("-" when the step has no baseline).

    Args:
        result: Output of ``run_sqd_solvation``.

    Returns:
        Markdown text.

    Raises:
        ValueError: If the text contains a term from ``q2m3.constants.BANNED_TERMS``
            (case-insensitive).
    """
    accepted = np.asarray(result.accepted, dtype=bool)
    min_distance = float(np.min(result.min_qm_mm_A)) if len(result.min_qm_mm_A) else float("nan")
    parameter_sets = result.provenance.get("parameter_sets", {})
    overlap = "not tracked"
    if result.active_space_overlap is not None and len(result.active_space_overlap):
        overlap = f"{float(np.min(result.active_space_overlap)):.3f}"
    iterations = "not tracked"
    if result.loop_iterations is not None and len(result.loop_iterations):
        loops = np.asarray(result.loop_iterations)
        iterations = f"total {int(loops.sum())}, max {int(loops.max())}"
    lines = [
        "## SQD Monte Carlo solvation",
        "",
        f"- Steps: {len(accepted)}",
        f"- Acceptance rate: {accepted.mean() if len(accepted) else 0.0:.3f}",
        f"- Minimum nearest QM-MM distance: {min_distance:.3f} Angstrom",
        f"- Domain: {result.provenance.get('domain')}",
        f"- Gap warnings: {len(result.gap_warnings)}",
        f"- QM-MM charges: {parameter_sets.get('quantum')}",
        f"- Solvent-solvent charges: {parameter_sets.get('solvent_solvent')}",
        f"- SQD seed: {result.provenance.get('sqd_seed')}",
        f"- MC seed: {result.provenance.get('random_seed')}",
        f"- Minimum active-space overlap: {overlap}",
        f"- Drift diagnostic (detect_equilibration): "
        f"{_drift_diagnostic(result.mc.quantum_energies)}",
        f"- Loop iterations: {iterations}",
        f"- Step wall clock: {float(np.sum(result.mc.callback_times)):.1f} s",
        "",
        "| Step | Accepted | delta_mHa | baseline_tier | baseline_method |",
        "|------|----------|-----------|---------------|-----------------|",
    ]
    for index, (is_accepted, sqd) in enumerate(zip(accepted, result.sqd_results, strict=True)):
        if sqd is None:
            lines.append(f"| {index} | no | partition check failed | - | - |")
            continue
        lines.append(
            f"| {index} | {'yes' if is_accepted else 'no'} | {_step_delta(sqd)} "
            f"| {sqd.baseline_tier} | {sqd.baseline_method} |"
        )
    if result.provenance.get("domain") == FULL_SUBSPACE_DOMAIN:
        lines += ["", FULL_SUBSPACE_STATEMENT]
    text = "\n".join(lines) + "\n"

    folded = text.casefold()
    found = [term for term in BANNED_TERMS if term.casefold() in folded]
    if found:
        raise ValueError(f"SQD Monte Carlo summary contains banned terms: {found}")
    return text

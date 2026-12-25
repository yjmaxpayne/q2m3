# Copyright (c) 2026 Ye Jun <yjmaxpayne@hotmail.com>
# SPDX-License-Identifier: MIT

"""Reference frames for embedded active-space calculations.

A frame is the orbital set of a reference SCF: the vacuum RHF, or a relaxed
RHF in the field of the environment (QM/MM point charges or polarizable
embedding). The active space is selected on that orbital set.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from q2m3.interfaces.fixed_mo_embedding import _canonicalize_mo_signs, resolve_active_space
from q2m3.interfaces.polarizable_embedding import (
    SCF_CONV_TOL,
    FrameConvergenceError,
    TensorOnDiskError,
    _release_on_error,
    _release_tensor,
    _rhf,
    pe_rhf,
)

if TYPE_CHECKING:
    from q2m3.environment import MMEnvironment

FRAME_SOURCES = {None: "vacuum_rhf", "point_charge": "qmmm_rhf", "pe": "pe_rhf"}
# Keys of ``EmbeddedSQDResult.timings_s``.
_STAGES = (
    "reference_scf",
    "vacuum_integrals",
    "environment_operator",
    "solver",
    "exact_reference",
    "baseline",
    "environment_polarization",
)


class _StageClock:
    """Wall-clock seconds of each stage of one ``run_sqd_embedded`` call."""

    def __init__(self) -> None:
        self.seconds: dict[str, float | None] = dict.fromkeys(_STAGES)
        self.running: str | None = None


_CLOCK: ContextVar[_StageClock | None] = ContextVar("q2m3_embedded_stage_clock", default=None)


@contextmanager
def _stage_clock() -> Iterator[_StageClock]:
    """Install a new clock for the block."""
    clock = _StageClock()
    token = _CLOCK.set(clock)
    try:
        yield clock
    finally:
        _CLOCK.reset(token)


@contextmanager
def _stage(name: str) -> Iterator[None]:
    """Add the time of the block to the stage ``name``. Without a clock, do nothing.

    Use it at call sites only: the solver functions may call each other.

    Raises:
        RuntimeError: Another stage is running. Stages must not overlap.
    """
    clock = _CLOCK.get()
    if clock is None:
        yield
        return
    if clock.running is not None:
        raise RuntimeError(f"Stage {name!r} started inside stage {clock.running!r}")
    clock.running = name
    start = time.perf_counter()
    try:
        yield
    finally:
        clock.seconds[name] = (clock.seconds[name] or 0.0) + time.perf_counter() - start
        clock.running = None


@dataclass(frozen=True)
class ActiveSpaceSpec:
    """Active-space choice: a contiguous window or AVAS projection.

    Use the ``contiguous`` or ``avas`` constructors.

    Raises:
        ValueError: The method is unknown or its parameters are missing.
    """

    method: Literal["contiguous", "avas"]
    n_electrons: int | None = None
    n_orbitals: int | None = None
    ao_labels: tuple[str, ...] = ()
    threshold: float = 0.2

    def __post_init__(self) -> None:
        if self.method == "contiguous":
            if self.n_electrons is None or self.n_orbitals is None:
                raise ValueError("contiguous active space needs n_electrons and n_orbitals")
        elif self.method == "avas":
            if not self.ao_labels:
                raise ValueError("avas active space needs at least one AO label")
        else:
            raise ValueError(f"unknown active-space method {self.method!r}")

    @classmethod
    def contiguous(cls, n_electrons: int, n_orbitals: int) -> ActiveSpaceSpec:
        """Select n_orbitals canonical MOs above the doubly occupied core."""
        return cls("contiguous", n_electrons=n_electrons, n_orbitals=n_orbitals)

    @classmethod
    def avas(cls, ao_labels: tuple[str, ...], threshold: float = 0.2) -> ActiveSpaceSpec:
        """Select the AVAS orbitals of PySCF ``mcscf.avas`` for the given AO labels."""
        return cls("avas", ao_labels=tuple(ao_labels), threshold=threshold)


@dataclass(frozen=True)
class IntegralSpec:
    """Two-electron integral choice: exact or density fitting.

    Use the ``exact`` or ``density_fitting`` constructors.

    Raises:
        ValueError: The method is unknown, exact integrals have an auxiliary
            basis, or density fitting has none.
    """

    method: Literal["exact", "density_fitting"]
    auxbasis: str | None = None

    def __post_init__(self) -> None:
        if self.method == "exact":
            if self.auxbasis is not None:
                raise ValueError(f"exact integrals take no auxiliary basis, got {self.auxbasis!r}")
        elif self.method == "density_fitting":
            if not (isinstance(self.auxbasis, str) and self.auxbasis.strip()):
                raise ValueError(
                    f"density fitting needs an auxiliary basis name, got {self.auxbasis!r}"
                )
        else:
            raise ValueError(f"unknown integral method {self.method!r}")

    @classmethod
    def exact(cls) -> IntegralSpec:
        """Use exact four-center integrals."""
        return cls("exact")

    @classmethod
    def density_fitting(cls, auxbasis: str = "def2-universal-jkfit") -> IntegralSpec:
        """Fit the reference SCF, the core field and the active integrals.

        Args:
            auxbasis: PySCF name of the auxiliary basis. The program does not check
                the purpose of the basis. Use a set for Coulomb and exchange
                fitting (JK-fit). Other sets can give large energy errors.
        """
        return cls("density_fitting", auxbasis)


@dataclass(frozen=True)
class VacuumIntegrals:
    """Integrals of a frame that do not depend on the environment.

    ``mol``, ``mo_coeff``, ``active_indices``, ``n_core`` and ``integrals`` identify
    the origin.
    ``f_core`` is the core Hamiltonian plus the core J - K/2 in the AO basis.
    ``h2`` holds the active two-electron integrals in chemist order (pq|rs).
    ``core_energy`` is the nuclear repulsion plus the core energy without environment.
    """

    mol: Any
    mo_coeff: np.ndarray
    active_indices: tuple[int, ...]
    n_core: int
    f_core: np.ndarray
    h2: np.ndarray
    core_energy: float
    integrals: IntegralSpec


@dataclass(frozen=True)
class FrameData:
    """Orbitals of a reference frame after the active-space choice.

    The core orbitals are columns ``0 .. n_core - 1`` of ``mo_coeff``.
    ``vacuum`` holds the integrals that all steps on this frame share. Without
    them, ``active_integrals`` computes every term on each call. That is possible
    only for exact ``integrals``.

    Raises:
        ValueError: ``vacuum`` belongs to another ``mo_coeff`` array, or its
            ``active_indices``, ``n_core`` or ``integrals`` differ from the frame.
    """

    mo_coeff: np.ndarray
    active_indices: tuple[int, ...]
    n_core: int
    frame_source: str
    scf_energy: float
    vacuum: VacuumIntegrals | None = None
    integrals: IntegralSpec = IntegralSpec.exact()

    def __post_init__(self) -> None:
        if self.vacuum is None:
            return
        if self.vacuum.mo_coeff is not self.mo_coeff:
            raise ValueError("vacuum integrals belong to another mo_coeff array")
        for name in ("active_indices", "n_core", "integrals"):
            stored, own = getattr(self.vacuum, name), getattr(self, name)
            if stored != own:
                raise ValueError(f"vacuum integrals have {name}={stored}, the frame has {own}")

    @property
    def active_coeff(self) -> np.ndarray:
        """Active orbital coefficients C_act, shape ``(n_ao, n_active)``."""
        return self.mo_coeff[:, list(self.active_indices)]

    @property
    def core_density(self) -> np.ndarray:
        """Doubly occupied core density D_core in the AO basis."""
        core = self.mo_coeff[:, : self.n_core]
        return 2.0 * core @ core.T


def _reference_scf(
    mol: Any,
    model: str | None,
    environment: MMEnvironment | None,
    pe_options: Mapping[str, Any] | None,
    auxbasis: str | None,
) -> Any:
    from pyscf import qmmm

    if model == "pe":
        return pe_rhf(mol, environment.pe_potential(), pe_options, auxbasis)
    mf = _rhf(mol, auxbasis)
    if model == "point_charge":
        coords, charges = environment.qmmm_charges()
        mf = qmmm.mm_charge(mf, coords, charges, unit="Angstrom")
    mf.conv_tol = SCF_CONV_TOL
    with _release_on_error(mf):
        mf.kernel()
        if not mf.converged:
            raise FrameConvergenceError(f"reference RHF did not converge in {mf.max_cycle} cycles")
    return mf


def _select_active(mf: Any, active: ActiveSpaceSpec) -> tuple[np.ndarray, tuple[int, ...], int]:
    mol = mf.mol
    if active.method == "contiguous":
        indices, n_core = resolve_active_space(
            n_electrons=mol.nelectron,
            n_orbitals=mf.mo_coeff.shape[1],
            active_electrons=active.n_electrons,
            active_orbitals=active.n_orbitals,
        )
        return mf.mo_coeff, indices, n_core

    from pyscf.mcscf import avas

    n_active, n_active_electrons, mo = avas.avas(
        mf, list(active.ao_labels), threshold=active.threshold, verbose=0
    )
    n_core = (mol.nelectron - n_active_electrons) // 2
    return mo, tuple(range(n_core, n_core + n_active)), n_core


def _vacuum_integrals(mol: Any, frame_data: FrameData, with_df: Any = None) -> VacuumIntegrals:
    """Build the vacuum integrals from ``with_df``, or from exact integrals without it."""
    from pyscf import ao2mo, lib, scf

    c_act = frame_data.active_coeff
    n_act = c_act.shape[1]
    d_core = frame_data.core_density
    h_vacuum = scf.hf.get_hcore(mol)
    if with_df is None:
        j_core, k_core = scf.hf.get_jk(mol, d_core)
        h2 = ao2mo.full(mol, c_act, compact=False)
    else:
        # With the orbital tags, the fitted exchange scales with the core orbitals.
        occupations = np.zeros(frame_data.mo_coeff.shape[1])
        occupations[: frame_data.n_core] = 2.0
        tagged = lib.tag_array(d_core, mo_coeff=frame_data.mo_coeff, mo_occ=occupations)
        j_core, k_core = with_df.get_jk(tagged)
        h2 = with_df.ao2mo(c_act, compact=False)
    g_core = j_core - 0.5 * k_core
    core_energy = mol.energy_nuc() + np.einsum("ij,ji->", d_core, h_vacuum + 0.5 * g_core)
    return VacuumIntegrals(
        mol=mol,
        mo_coeff=frame_data.mo_coeff,
        active_indices=frame_data.active_indices,
        n_core=frame_data.n_core,
        f_core=h_vacuum + g_core,
        h2=h2.reshape(n_act, n_act, n_act, n_act),
        core_energy=float(core_energy),
        integrals=frame_data.integrals,
    )


def build_frame(
    mol: Any,
    frame: Literal["vacuum", "relaxed"],
    model: Literal["point_charge", "pe"] | None,
    environment: MMEnvironment | None,
    active: ActiveSpaceSpec,
    pe_options: Mapping[str, Any] | None,
    integrals: IntegralSpec = IntegralSpec.exact(),
) -> FrameData:
    """Build the reference orbitals of a frame and select the active space.

    Args:
        mol: PySCF ``Mole`` of the QM region (Angstrom).
        frame: ``"vacuum"`` uses the vacuum RHF. ``"relaxed"`` uses the RHF in the
            field of the environment.
        model: ``"point_charge"`` (QM/MM-RHF), ``"pe"`` (PE-RHF) or ``None``.
            Only the relaxed frame uses it.
        environment: Environment of the relaxed frame.
        active: Active-space choice on the reference orbitals.
        pe_options: cppe options for the PE-RHF, passed through unchanged.
        integrals: Exact or fitted two-electron integrals. With density fitting, the
            reference SCF, the core field and ``h2`` use one three-center tensor.
            The function releases the tensor before it returns or raises.

    Returns:
        The full sign-fixed orbitals after the active-space choice, the active
        indices, the core count, the frame source, the reference SCF energy and
        the vacuum integrals. ``mo_coeff``, ``vacuum.f_core`` and ``vacuum.h2``
        are read-only, because all steps on the frame share them.

    Raises:
        ValueError: The frame or model is unknown, the relaxed frame has no model
            or environment, the active space is invalid, or the auxiliary basis is
            unknown or does not cover every element.
        FrameConvergenceError: The reference SCF did not converge.
        InducedDipoleConvergenceError: cppe did not converge the induced dipoles.
        TensorOnDiskError: The fitted three-center tensor did not fit in its memory budget.
    """
    if frame not in ("vacuum", "relaxed"):
        raise ValueError(f"frame must be 'vacuum' or 'relaxed', got {frame!r}")
    if model not in FRAME_SOURCES:
        raise ValueError(f"model must be 'point_charge', 'pe' or None, got {model!r}")
    if frame == "relaxed" and (model is None or environment is None):
        raise ValueError("the relaxed frame needs a model and an environment")

    reference_model = model if frame == "relaxed" else None
    mf = None
    try:
        with _stage("reference_scf"):
            mf = _reference_scf(mol, reference_model, environment, pe_options, integrals.auxbasis)
            with_df = getattr(mf, "with_df", None)
            if with_df is not None and not isinstance(with_df._cderi, np.ndarray):
                raise TensorOnDiskError("PySCF stored the fitted three-center tensor on disk")
            mo, indices, n_core = _select_active(mf, active)
        frame_data = FrameData(
            mo_coeff=_canonicalize_mo_signs(np.asarray(mo)),
            active_indices=tuple(int(i) for i in indices),
            n_core=int(n_core),
            frame_source=FRAME_SOURCES[reference_model],
            scf_energy=float(mf.e_tot),
            integrals=integrals,
        )
        with _stage("vacuum_integrals"):
            vacuum = _vacuum_integrals(mol, frame_data, with_df)
    finally:
        _release_tensor(mf)
    for array in (frame_data.mo_coeff, vacuum.f_core, vacuum.h2):
        array.flags.writeable = False
    return replace(frame_data, vacuum=vacuum)


def active_integrals(
    mol: Any, frame_data: FrameData, v_ao: np.ndarray, delta_nuclear: float
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Build the active-space integrals of a frame in a fixed environment operator.

    Only the terms with V are computed when the frame holds vacuum integrals.

    Args:
        mol: PySCF ``Mole`` of the QM region. Pass the object that ``build_frame`` got.
        frame_data: Frame orbitals from ``build_frame``.
        v_ao: Environment operator V in the AO basis. Use zeros without environment.
        delta_nuclear: Nuclear-environment energy. Polarizable embedding passes 0.

    Returns:
        ``(h1, h2, vacuum_core, delta_core)``. h1 contains the core field and V.
        h2 is in chemist order (pq|rs), and read-only when the frame holds it.
        ``vacuum_core`` is the nuclear repulsion plus the core energy without
        environment. ``delta_core`` is Tr(V D_core) + ``delta_nuclear``. The core
        energy e_core is their sum.

    Raises:
        ValueError: V does not have the AO shape of the frame, V or
            ``delta_nuclear`` is not finite, ``mol`` is not the molecule of the
            vacuum integrals, or a fitted frame has no vacuum integrals.
    """
    n_ao = frame_data.mo_coeff.shape[0]
    v = np.asarray(v_ao, dtype=float)
    if mol.nao != n_ao or v.shape != (n_ao, n_ao):
        raise ValueError(f"v_ao must have shape ({n_ao}, {n_ao}), got {v.shape}")
    if not (np.all(np.isfinite(v)) and np.isfinite(delta_nuclear)):
        raise ValueError("v_ao and delta_nuclear must be finite")

    vacuum = frame_data.vacuum
    if vacuum is None:
        if frame_data.integrals != IntegralSpec.exact():
            raise ValueError("a fitted frame needs its vacuum integrals")
        vacuum = _vacuum_integrals(mol, frame_data)
    elif vacuum.mol is not mol:
        raise ValueError("mol is not the molecule object of the vacuum integrals")

    c_act = frame_data.active_coeff
    h1 = c_act.T @ (vacuum.f_core + v) @ c_act
    delta_core = np.einsum("ij,ji->", v, frame_data.core_density) + float(delta_nuclear)
    return h1, vacuum.h2, vacuum.core_energy, float(delta_core)
